// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// © 2026 Miguel Elías Flores. Código de la sonda, sin distribuir pesos.
// API pública de llama.cpp b13802, cf8334daa97a30a5ec5bae9c16469afbf5999e58.
// Uso: comun9 humo|serie 1|2 modelo.gguf directorio_de_bibliotecas hilos [segundos]
// El lanzador limita hilos a min(3, número de CPU de su afinidad).
// Se requiere C++17, include/, ggml/include/ y -lllama -lggml -lggml-base.
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using Reloj = std::chrono::steady_clock;
using Us = std::chrono::microseconds;
using I = std::int64_t;
using Tokens = std::vector<llama_token>;
constexpr I segundo = 1000000;
constexpr I reposo = 12 * segundo;
constexpr I ventana = 22 * segundo;
constexpr int generar = 2;
static_assert(Reloj::is_steady && sizeof(float) == 4);

I unix_us() {
    return std::chrono::duration_cast<Us>(std::chrono::system_clock::now().time_since_epoch()).count();
}

I lapso(Reloj::time_point inicio) {
    return std::chrono::duration_cast<Us>(Reloj::now() - inicio).count();
}

// Cada línea se puede recuperar sin ver las palabras ni sus identificadores.
template<class... T>
void marca(const char *tipo, const T&... campos) {
    std::cout << unix_us() << " VIDA3 " << tipo;
    ((std::cout << ' ' << campos), ...);
    std::cout << '\n' << std::flush;
}

struct Fallo { const char *codigo; };
void exigir(bool ok, const char *codigo) {
    if (!ok) throw Fallo{codigo};
}

struct Limite {
    Reloj::time_point fin;
    I restante() const { return std::chrono::duration_cast<Us>(fin - Reloj::now()).count(); }
    void comprobar(I margen = 0) const { exigir(restante() > margen, "PRESUPUESTO"); }
    static bool abortar(void *p) { return static_cast<Limite *>(p)->restante() <= 0; }
    static bool continuar(float, void *p) { return !abortar(p); }
};

void silencio(ggml_log_level, const char *, void *) {}

// El número de versión semántica y el commit de GGML los comunica la
// biblioteca cargada. La huella del binario se verifica en el lanzador.
std::string version(const char *valor) {
    std::string v = valor && *valor ? valor : "NA";
    const std::string permitidos = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.+-_";
    for (char& c : v) if (permitidos.find(c) == std::string::npos) c = '_';
    return v.substr(0, 64);
}

struct Backend {
    explicit Backend(const char *directorio) {
        llama_log_set(silencio, nullptr);
        ggml_log_set(silencio, nullptr);
        ggml_backend_load_all_from_path(directorio);
        exigir(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) != nullptr, "CPU");
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};

struct Decision {
    llama_token token;
    std::vector<float> logits;
};
struct Resultado {
    std::vector<std::vector<Decision>> decisiones;
    I trabajo = 0, prefijos = 0, exportar = 0;
    std::size_t bytes = 0;
    int entrada = 0, evaluados = 0, generados = 0, eog = 0;
};
struct Cola {
    Tokens prefijo;
    std::vector<Tokens> sufijos;
};

struct Sonda {
    Limite& limite;
    ggml_backend_dev_t dispositivos[1] = {nullptr};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> modelo{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> lote{nullptr, llama_batch_ext_free};
    const llama_vocab *vocab = nullptr;
    llama_memory_t memoria = nullptr;
    int n_vocab = 0;

    Sonda(const char *ruta, int hilos, Limite& tope) : limite(tope) {
        auto mp = llama_model_default_params();
        mp.devices = dispositivos;     // Lista explícita sin aceleradores.
        mp.n_gpu_layers = 0;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu = -1;
        mp.progress_callback = Limite::continuar;
        mp.progress_callback_user_data = &limite;
        modelo.reset(llama_model_load_from_file(ruta, mp));
        limite.comprobar();
        exigir(modelo != nullptr, "CARGA");
        char arch[64]{};
        exigir(llama_model_meta_val_str(modelo.get(), "general.architecture", arch, sizeof(arch)) > 0
               && std::string(arch) == "qwen35" && llama_model_is_hybrid(modelo.get())
               && llama_model_n_layer(modelo.get()) == 32 && llama_model_n_embd(modelo.get()) == 4096,
               "ARQUITECTURA");
        vocab = llama_model_get_vocab(modelo.get());
        exigir(vocab && (n_vocab = llama_vocab_n_tokens(vocab)) > 0, "VOCABULARIO");

        auto cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = cp.n_ubatch = 128;
        cp.n_seq_max = 1;
        cp.n_rs_seq = 0;
        cp.n_threads = cp.n_threads_batch = hilos;
        cp.offload_kqv = cp.op_offload = false;
        cp.no_perf = true;
        cp.abort_callback = Limite::abortar;
        cp.abort_callback_data = &limite;
        ctx.reset(llama_init_from_model(modelo.get(), cp));
        exigir(ctx != nullptr, "CONTEXTO");
        memoria = llama_get_memory(ctx.get());
        lote.reset(llama_batch_ext_init(ctx.get()));
        exigir(memoria && lote && llama_n_ctx(ctx.get()) >= 256 && llama_n_batch(ctx.get()) >= 128,
               "LOTE");
        const int h1 = llama_n_threads(ctx.get()), h2 = llama_n_threads_batch(ctx.get());
        marca("VER", version(llama_version()), version(ggml_version()), version(ggml_commit()),
              llama_model_n_params(modelo.get()), llama_model_n_layer(modelo.get()),
              llama_model_n_embd(modelo.get()), n_vocab, h1, h2);
        exigir(h1 == hilos && h2 == hilos, "HILOS");
    }

    Tokens codificar(const std::string& texto, bool inicio) const {
        Tokens v(256);
        int n = llama_tokenize(vocab, texto.data(), int(texto.size()), v.data(), int(v.size()),
                               inicio, false);
        exigir(n > 0 && n <= int(v.size()), "TOKENIZACION");
        v.resize(n);
        return v;
    }

    void limpiar() {
        llama_memory_clear(memoria, true);
        exigir(llama_memory_seq_pos_max(memoria, 0) == -1, "LIMPIEZA");
    }

    // Posiciones absolutas iguales en ambos brazos. Sólo se piden los logits
    // usados en una decisión. No se necesita una predicción tras el prefijo.
    void procesar(const llama_token *ids, int n, int desde, bool salida) {
        limite.comprobar();
        exigir(n > 0 && n <= 128 && desde >= 0 && desde + n <= 256, "LONGITUD");
        llama_batch_ext_clear(lote.get());
        for (int i = 0; i < n; ++i) {
            const llama_pos pos = desde + i;
            int j = llama_batch_ext_add_token(lote.get(), 0, ids[i]);
            exigir(j == i && llama_batch_ext_set_pos(lote.get(), j, &pos)
                   && llama_batch_ext_set_output_logits(lote.get(), j, salida && i + 1 == n),
                   "POSICION");
        }
        int codigo = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, lote.get());
        limite.comprobar();
        exigir(codigo == 0, "INFERENCIA");
        llama_synchronize(ctx.get());
        exigir(llama_memory_seq_pos_max(memoria, 0) == desde + n - 1, "LONGITUD_ESTADO");
    }

    Decision siguiente() const {
        const float *p = llama_get_logits_ith(ctx.get(), -1);
        exigir(p != nullptr, "LOGITS");
        Decision d{0, std::vector<float>(p, p + n_vocab)};
        for (int j = 0; j < n_vocab; ++j) {
            exigir(std::isfinite(p[j]), "NO_FINITO");
            if (p[j] > p[d.token]) d.token = j; // Gana el menor índice si hay empate.
        }
        return d;
    }

    void ejecutar(const Cola& c, bool reutilizar, Resultado& r) {
        const int n = int(c.prefijo.size());
        std::vector<uint8_t> copia;   // Vida limitada a un solo brazo.
        r.decisiones.resize(c.sufijos.size());
        for (std::size_t i = 0; i < c.sufijos.size(); ++i) {
            const Tokens& sufijo = c.sufijos[i];
            limpiar();
            if (!reutilizar || i == 0) {
                const auto t = Reloj::now();
                procesar(c.prefijo.data(), n, 0, false);
                r.prefijos += lapso(t);
                r.evaluados += n;
            }
            if (reutilizar) {
                if (i == 0) {
                    const auto t = Reloj::now();
                    // Estado completo de la secuencia 0, con atención y memoria
                    // recurrente. Se incluyen la asignación, lectura y copia.
                    r.bytes = llama_state_seq_get_size(ctx.get(), 0);
                    exigir(r.bytes > 0 && r.bytes <= 512u * 1024u * 1024u, "TAM_ESTADO");
                    copia.resize(r.bytes);
                    exigir(llama_state_seq_get_data(ctx.get(), copia.data(), copia.size(), 0) == r.bytes,
                           "EXPORTAR");
                    r.exportar = lapso(t);
                    limpiar(); // También se restaura para la primera petición.
                }
                exigir(llama_state_seq_set_data(ctx.get(), copia.data(), copia.size(), 0) == r.bytes
                       && llama_memory_seq_pos_max(memoria, 0) == n - 1, "RESTAURAR");
            }
            int pos = n + int(sufijo.size());
            procesar(sufijo.data(), int(sufijo.size()), n, true);
            r.entrada += pos;
            r.evaluados += int(sufijo.size());
            auto& salida = r.decisiones[i];
            salida.reserve(generar);
            for (int paso = 0; paso < generar; ++paso) {
                salida.emplace_back(siguiente());
                const llama_token id = salida.back().token;
                if (llama_vocab_is_eog(vocab, id)) {
                    ++r.eog;
                    break;
                }
                ++r.generados;
                // La última decisión ya es la respuesta. No pedir otra fila.
                if (paso + 1 < generar) {
                    procesar(&id, 1, pos++, true);
                    ++r.evaluados;
                }
            }
        }
    }
};

// Textos públicos completos. Se comprueba el corte con el propio tokenizador.
std::vector<Cola> preparar(const Sonda& s) {
    const char *prefijos[] = {
        "Name two objects of this color:",
        "Give two examples of everyday objects that are usually this color:",
        "Help a child learn about colors. Name two ordinary objects that are often this color:",
        "A class is learning the names of colors. Give two examples of objects the children can find at home that are usually this color:",
        "We are writing a short lesson for a group of young children. They have learned the names of several colors. Give two clear examples of ordinary objects that are usually this color:",
        "The students in our class are learning about colors. They are going to draw pictures of objects they can find at home or in the park. Give two examples using simple words. Choose only familiar objects that are usually this color:",
        "A group of children is making a picture book about colors in the natural world. Each page of the book will show two objects that are easy to draw and recognize. The teacher wants the examples to be familiar to children who live in different places. Using simple words, give two examples of ordinary objects that are usually this color:",
        "The students in a small school are creating a picture book to help younger children learn the names of colors. Each page has room for two simple drawings and a short caption. The students want to draw real objects that are easy to recognize, such as things they can find in a garden, a park, or a kitchen. Use common words and give just two examples of objects that are usually this color:"
    };
    std::vector<Cola> colas;
    for (const std::string texto : prefijos) {
        Cola c;
        c.prefijo = s.codificar(texto, true);
        for (const std::string color : {" red\n", " blue\n", " green\n", " yellow\n", " orange\n"}) {
            Tokens sufijo = s.codificar(color, false);
            Tokens junto = c.prefijo;
            junto.insert(junto.end(), sufijo.begin(), sufijo.end());
            exigir(junto == s.codificar(texto + color, true), "CORTE");
            exigir(c.sufijos.empty() || sufijo.size() == c.sufijos.front().size(), "SUFIJOS");
            exigir(std::find(c.sufijos.begin(), c.sufijos.end(), sufijo) == c.sufijos.end(), "REPETIDO");
            c.sufijos.push_back(std::move(sufijo));
        }
        exigir(c.prefijo.size() <= 128 && c.prefijo.size() + c.sufijos.front().size() + generar <= 256,
               "CONTEXTO_CORTO");
        colas.push_back(std::move(c));
    }
    return colas;
}

struct Par {
    bool aa, b_primero;
};
template<typename V>
void barajar(V& v, std::mt19937& g) {
    for (int i = int(v.size()) - 1; i > 0; --i)
        std::swap(v[i], v[std::uniform_int_distribution<int>(0,i)(g)]);
}

std::vector<Par> agenda(int serie, char fase) {
    std::mt19937 g(91230 + 100 * serie + (fase == 'T' ? 1 : 2));
    std::array<bool, 4> orden_aa{false, false, true, true};
    barajar(orden_aa, g);
    // Equilibrar globalmente los ocho órdenes permite las 70 asignaciones
    // de cuatro A primero, sin forzar una pareja de cada tipo por terna.
    std::array<int,8> orden_ab{0,0,0,0,1,1,1,1};
    barajar(orden_ab,g);
    int j=0;
    std::vector<Par> pares;
    for (bool b_primero : orden_aa) {
        const bool a=orden_ab[j++]!=0;
        const bool b=orden_ab[j++]!=0;
        std::array<Par, 3> terna{{{false, a}, {false, b}, {true, b_primero}}};
        barajar(terna, g);
        pares.insert(pares.end(), terna.begin(), terna.end());
    }
    return pares;
}

void brazo(Sonda& s, const Cola& c, char fase, int par, Par tipo, char rol, int turno, Resultado& r) {
    const bool termica = fase == 'T';
    s.limite.comprobar(termica ? reposo + ventana : 0);
    const I t0 = unix_us();
    if (termica) std::this_thread::sleep_for(Us(reposo));
    const I t1 = unix_us();
    const auto inicio = Reloj::now();
    s.ejecutar(c, rol == 'B' && !tipo.aa, r);
    r.trabajo = lapso(inicio);
    const I t2 = unix_us();
    if (termica) std::this_thread::sleep_until(inicio + Us(ventana));
    const I t3 = termica ? unix_us() : t2;
    marca("RUN", fase, par, tipo.aa ? "AA" : "AB", rol, turno, t0, t1, t2, t3,
          r.trabajo, c.sufijos.size(), r.entrada, r.evaluados, r.generados, r.eog, r.bytes);
    exigir(t0 <= t1 && t1 <= t2 && t2 <= t3 && std::abs(t2 - t1 - r.trabajo) < 250000, "RELOJ");
    exigir(!termica || (r.trabajo <= ventana && std::abs(t3 - t1 - ventana) < 250000
                        && std::abs(t1 - t0 - reposo) < 250000), "VENTANA");
    s.limite.comprobar();
}

// Se cotejan todas las filas necesarias para decidir cada token, incluidos
// los finales naturales. El análisis se hace fuera del tiempo de cada brazo.
void cotejar(const Resultado& a, const Resultado& b, char fase, int par) {
    exigir(a.decisiones.size() == b.decisiones.size() && a.entrada == b.entrada, "TRABAJO");
    I total = 0, bits = 0, tokens = 0;
    double maximo = 0;
    for (std::size_t i = 0; i < a.decisiones.size(); ++i) {
        const auto& u = a.decisiones[i];
        const auto& v = b.decisiones[i];
        tokens += std::max(u.size(), v.size()) - std::min(u.size(), v.size());
        for (std::size_t j = 0; j < std::min(u.size(), v.size()); ++j) {
            tokens += u[j].token != v[j].token;
            const auto& x = u[j].logits;
            const auto& y = v[j].logits;
            exigir(x.size() == y.size(), "COLUMNAS");
            total += x.size();
            for (std::size_t k = 0; k < x.size(); ++k) {
                bits += std::memcmp(&x[k], &y[k], sizeof(float)) != 0;
                maximo = std::max(maximo, std::abs(double(x[k]) - double(y[k])));
            }
        }
    }
    marca("EQ", fase, par, total, bits, maximo, tokens);
    exigir(total > 0 && tokens == 0 && bits == 0 && a.eog == b.eog && a.generados == b.generados,
           "PARIDAD");
}

void ejecutar_par(Sonda& s, const Cola& c, char fase, int par, Par tipo, Resultado& a, Resultado& b) {
    for (int turno = 1; turno <= 2; ++turno) {
        const bool segundo = (turno == 1) == tipo.b_primero;
        brazo(s, c, fase, par, tipo, segundo ? 'B' : 'A', turno, segundo ? b : a);
    }
    cotejar(a, b, fase, par);
}

// Los 12 pares térmicos ya ocupan exactamente 816 s nominales. En los
// 12 de velocidad, 16 brazos reconstruyen y 8 reutilizan la secuencia.
struct Eleccion { int indice, q; };
Eleccion calibrar(const std::vector<Cola>& colas, const Resultado& a, const Resultado& b,
                  double longitud_piloto, I restante) {
    const double disponible = double(restante - 24 * (reposo + ventana) - 6 * segundo);
    const double fijo_a = (a.trabajo - a.prefijos) / 2.0;
    const double fijo_b = (b.trabajo - b.prefijos - b.exportar) / 2.0;
    std::tuple<bool, int, int, int> mejor{false, 0, 0, 0};
    Eleccion eleccion{-1, 0};
    for (int i = 0; i < int(colas.size()); ++i) {
        const int n = int(colas[i].prefijo.size());
        const double r = n / longitud_piloto;
        const double p = std::max(r, 0.35 + 0.65 * r) * std::max(a.prefijos / 2.0, double(b.prefijos));
        for (int q = 2; q <= 5; ++q) {
            const double ta = q * (p + fijo_a);
            const double tb = p + b.exportar + q * fijo_b;
            if (std::max(ta, tb) > 14 * segundo || 16 * ta + 8 * tb > 0.85 * disponible) continue;
            const auto prioridad = std::make_tuple(q >= 3, (q - 1) * n, q, n);
            if (prioridad > mejor) {
                mejor = prioridad;
                eleccion = {i, q};
            }
        }
    }
    exigir(eleccion.indice >= 0, "SIN_MARGEN");
    return eleccion;
}

void ensayo(Sonda& s, int serie, int hilos, bool humo, int& completos) {
    const auto colas = preparar(s);
    const auto termica = agenda(serie, 'T');
    const auto libre = agenda(serie, 'V');
    // Cargar las páginas del modelo antes de cronometrar el piloto.
    s.limpiar();
    s.procesar(colas.front().prefijo.data(), int(colas.front().prefijo.size()), 0, true);
    Cola piloto = colas[2];
    piloto.sufijos.resize(2);
    Resultado a, b;
    ejecutar_par(s, piloto, 'P', 0, {false, false}, a, b);
    const I restante = s.limite.restante();
    // Para reproducir la elección se necesitan los tiempos parciales y las
    // longitudes reales que obtuvo el tokenizador. El piloto usa la tercera.
    marca("CAL", a.prefijos, b.prefijos, b.exportar, restante,
          colas[0].prefijo.size(), colas[1].prefijo.size(), colas[2].prefijo.size(),
          colas[3].prefijo.size(), colas[4].prefijo.size(), colas[5].prefijo.size(),
          colas[6].prefijo.size(), colas[7].prefijo.size());
    const Eleccion e = humo ? Eleccion{2, 3} :
        calibrar(colas, a, b, double(piloto.prefijo.size()), restante);
    marca("PLAN", serie, hilos, e.q, colas[e.indice].prefijo.size(), generar, reposo, ventana,
          a.trabajo, b.trabajo, b.bytes);
    for (char fase : {'T', 'V'}) {
        if (humo && fase == 'T') continue;
        const auto& orden = fase == 'T' ? termica : libre;
        for (int i = 1; i <= (humo ? 1 : 12); ++i) {
            Cola c = colas[e.indice];
            std::mt19937 g(735000 + 100 * serie + (fase == 'T' ? 0 : 20) + i);
            barajar(c.sufijos, g);
            c.sufijos.resize(e.q);
            const Par tipo = humo ? Par{false, serie == 2} : orden[i - 1];
            Resultado x, y;
            ejecutar_par(s, c, fase, i, tipo, x, y);
            ++completos;
        }
    }
}

int entero(const char *s) {
    std::string v(s);
    exigir(!v.empty() && v.size() <= 4 && v.find_first_not_of("0123456789") == std::string::npos,
           "ARGUMENTOS");
    return std::stoi(v);
}
} // namespace

int main(int argc, char **argv) {
    const auto inicio = Reloj::now();
    std::cout << std::setprecision(17);
    int completos = 0;
    try {
        exigir(argc == 6 || argc == 7, "ARGUMENTOS");
        const std::string modo = argv[1];
        const int serie = entero(argv[2]);
        const int hilos = entero(argv[5]);
        const int segundos = argc == 7 ? entero(argv[6]) : 1030;
        exigir((modo == "serie" || modo == "humo") && (serie == 1 || serie == 2)
               && hilos >= 1 && hilos <= 3 && segundos >= 30 && segundos <= 1190, "ARGUMENTOS");
        Limite limite{inicio + Us((segundos - 3) * segundo)};
        {
            Backend backend(argv[4]);
            Sonda s(argv[3], hilos, limite);
            ensayo(s, serie, hilos, modo == "humo", completos);
        }
        exigir(completos == (modo == "humo" ? 1 : 24) && lapso(inicio) <= segundos * segundo,
               "INCOMPLETO");
        marca("FIN", "OK", completos);
        return 0;
    } catch (const Fallo& f) {
        marca("ERROR", f.codigo);
    } catch (...) {
        marca("ERROR", "INTERNO");
    }
    // Un resultado inconcluso también debe conservarse en las notas del
    // servicio. La autoridad para el análisis es FIN, no el código de salida.
    marca("FIN", "INCONCLUSO", completos);
    return 0;
}
