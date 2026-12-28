// © 2026 Miguel Elías Flores · MIT + NO CLAUDE 1.0 · LICENSE
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <vector>

#if !defined(__AVX2__) || !defined(__x86_64__)
#error "Se necesita GCC para x86-64 con -mavx2."
#endif

namespace vida {
using P = std::array<int, 7>;
inline constexpr int lote = 16;

inline bool valido(P p) {
    auto en = [](int x, std::initializer_list<int> s) {
        return std::find(s.begin(), s.end(), x) != s.end();
    };
    return en(p[0], {1,2,3,4,6,8,12,16}) && en(p[1], {1,2,4,8,16,32,64,128})
        && en(p[2], {64,128,256,512,1024,2048,4096}) && en(p[3], {0,1,2})
        && en(p[4], {0,1,2,4,8,16}) && en(p[5], {0,1,2}) && en(p[6], {0,1});
}

// El relleno hasta 32 no añade trabajo matemático. Sus entradas son cero.
// w3 tiene ocho códigos por cada tres bytes, empezando por el bit bajo.
struct Datos {
    const int m, k, paso;
    std::vector<std::uint8_t> x, w3;

    Datos(int M, int K, std::uint64_t semilla)
        : m(M), k(K), paso(K > 0 && K <= 16384 ? (K+31)/32*32 : 0) {
        if (m <= 0 || m > 8192 || !paso)
            throw std::invalid_argument("Dimensiones fuera del intervalo admitido");
        x.resize(lote*paso);
        w3.resize(std::size_t(m)*paso/8*3);
        std::mt19937_64 gen(semilla);
        for (int v=0; v<lote; ++v)
            for (int c=0; c<k; ++c) x[v*paso+c] = std::uint8_t(gen());
        for (auto& b : w3) b = std::uint8_t(gen());
    }
    std::size_t bytes() const { return x.size() + w3.size(); }
};

namespace detalle {
// Los cuatro bytes de una entrada de tabla son pesos con signo.
constexpr auto tabla12() {
    std::array<std::int32_t, 4096> t{};
    for (int i=0; i<4096; ++i) {
        std::uint32_t word = 0;
        for (int j=0; j<4; ++j) {
            int q = (i >> (3*j)) & 7;
            word |= std::uint32_t(std::uint8_t(2*q - 7)) << (8*j);
        }
        t[i] = std::int32_t(word);
    }
    return t;
}
alignas(64) inline constexpr auto tabla = tabla12();

// Dos lecturas solapadas permanecen dentro de los 12 bytes del grupo,
// incluso en el último grupo de la última fila.
inline __m256i compacto(const std::uint8_t* w) {
    std::uint64_t a, b;
    std::memcpy(&a, w, 8);
    std::memcpy(&b, w+4, 8);
    b >>= 16;
    return _mm256_setr_epi32(
        tabla[a & 4095], tabla[(a>>12) & 4095],
        tabla[(a>>24) & 4095], tabla[(a>>36) & 4095],
        tabla[b & 4095], tabla[(b>>12) & 4095],
        tabla[(b>>24) & 4095], tabla[b>>36]);
}

template<int F> inline constexpr int ancho = F == 0 ? 12 : (F == 1 ? 32 : 16);

template<int F> inline __m256i leer(const std::uint8_t* w) {
    if constexpr (F == 0) return compacto(w);
    if constexpr (F == 1)
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    // Cada medio byte vale 2*q + 1. Al separar sus dos mitades y
    // restar 8 se recuperan dos enteros con signo sin redondeo.
    auto pares = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w));
    auto a = _mm256_cvtepu8_epi16(pares);
    auto b = _mm256_or_si256(_mm256_and_si256(a, _mm256_set1_epi16(15)),
        _mm256_and_si256(_mm256_slli_epi16(a,4), _mm256_set1_epi16(0x0f00)));
    return _mm256_sub_epi8(b, _mm256_set1_epi8(8));
}

inline int reducir(__m256i a) {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a,1));
    s = _mm_add_epi32(s, _mm_srli_si128(s,8));
    s = _mm_add_epi32(s, _mm_srli_si128(s,4));
    return _mm_cvtsi128_si32(s);
}

// Este es el mismo producto interior para la referencia y las propuestas.
// Una pareja aporta a lo sumo 3570 en valor absoluto. Ocho grupos juntos
// aportan 28560 como máximo en cada carril de 16 bits. Después ampliamos.
template<int V, int F, bool Anticipar, bool Directo=false>
inline void producto(const std::uint8_t* w, const std::uint8_t* x, int paso,
                     int grupos, int disponibles, int anticipo,
                     std::int32_t* destino, int salto, bool sumar) {
    __m256i total[V];
    for (int i=0; i<V; ++i) total[i] = _mm256_setzero_si256();
    for (int base=0; base<grupos; base+=8) {
        __m256i par[V];
        for (int i=0; i<V; ++i) par[i] = _mm256_setzero_si256();
        const int hasta = std::min(base+8, grupos);
        for (int g=base; g<hasta; ++g) {
            if constexpr (Anticipar) {
                if (g+anticipo < disponibles)
                    _mm_prefetch(reinterpret_cast<const char*>(w+(g+anticipo)*ancho<F>), _MM_HINT_T0);
            }
            auto pesos = leer<F>(w+g*ancho<F>);
            for (int i=0; i<V; ++i) {
                auto z = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i*paso+g*32));
                par[i] = _mm256_add_epi16(par[i], _mm256_maddubs_epi16(z,pesos));
            }
        }
        for (int i=0; i<V; ++i)
            total[i] = _mm256_add_epi32(total[i], _mm256_madd_epi16(par[i], _mm256_set1_epi16(1)));
    }
    for (int i=0; i<V; ++i) {
        auto& out = destino[i*salto];
        if constexpr (Directo) out = reducir(total[i]);
        else out = reducir(total[i]) + (sumar ? out : 0);
    }
}
} // namespace detalle

// Mantener d vivo, conservar pesos y tamaño. Cambiar entradas entre llamadas.
class Motor {
    using Metodo = void (Motor::*)();
    const Datos& d;
    P p{};
    Metodo metodo = &Motor::referencia;
    std::vector<std::uint8_t> alterno;
    std::vector<std::int32_t> temporal;

    // Referencia dedicada con toda la fila, sin teselas, transposición,
    // anticipación, restos de vectores ni decisiones sobre el formato.
    void referencia() {
        const int n = d.paso/32;
        for (int v=0; v<lote; v+=4) {
            const auto* x = d.x.data()+v*d.paso;
            for (int r=0; r<d.m; ++r)
                detalle::producto<4,0,false,true>(d.w3.data()+r*n*12,x,d.paso,
                    n,n,0,y.data()+v*d.m+r,d.m,false);
        }
    }

    void preparar() {
        if (p[6]) temporal.resize(y.size());
        if (p[5] == 0) return;
        const int n = d.m*(d.paso/32);
        alterno.resize(n * (p[5] == 1 ? 32 : 16));
        for (int g=0; g<n; ++g) {
            auto pesos = detalle::compacto(d.w3.data()+12*g);
            if (p[5] == 1) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(alterno.data()+32*g),pesos);
            } else {
                auto t = _mm256_add_epi8(pesos, _mm256_set1_epi8(8));
                auto a = _mm256_and_si256(t, _mm256_set1_epi16(15));
                auto b = _mm256_and_si256(_mm256_srli_epi16(t,4), _mm256_set1_epi16(0xf0));
                auto u = _mm256_or_si256(a,b);
                auto bytes = _mm_packus_epi16(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u,1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(alterno.data()+16*g), bytes);
            }
        }
    }

    template<int V, int F, bool A>
    void ejecutar() {
        const int filas=p[1], tramo=p[2], n=d.paso/32;
        const int sr = p[6] ? lote : 1, sv = p[6] ? 1 : d.m;
        const auto* pesos = F == 0 ? d.w3.data() : alterno.data();
        auto* sal = p[6] ? temporal.data() : y.data();
        auto bloque = [&](int rb, int v, int c) {
            const int inicio=c/32, restantes=n-inicio;
            const int grupos=std::min(tramo/32,restantes);
            const auto* x = d.x.data()+v*d.paso+c;
            const int fin = std::min(rb+filas,d.m);
            for (int r=rb; r<fin; ++r) {
                auto* out = sal+r*sr+v*sv;
                const auto* w = pesos+(r*n+inicio)*detalle::ancho<F>;
                if constexpr (lote % V != 0) {
                    if (v+V>lote) {
                        detalle::producto<lote%V,F,A>(w,x,d.paso,grupos,restantes,p[4],out,sv,c!=0);
                        continue;
                    }
                }
                detalle::producto<V,F,A>(w,x,d.paso,grupos,restantes,p[4],out,sv,c!=0);
            }
        };
        switch (p[3]) {
        case 0:
            for (int r=0; r<d.m; r+=filas)
                for (int v=0; v<lote; v+=V)
                    for (int c=0; c<d.paso; c+=tramo) bloque(r,v,c);
            break;
        case 1:
            for (int v=0; v<lote; v+=V)
                for (int r=0; r<d.m; r+=filas)
                    for (int c=0; c<d.paso; c+=tramo) bloque(r,v,c);
            break;
        case 2:
            for (int c=0; c<d.paso; c+=tramo)
                for (int r=0; r<d.m; r+=filas)
                    for (int v=0; v<lote; v+=V) bloque(r,v,c);
            break;
        }
        if (p[6])
            for (int r=0; r<d.m; ++r)
                for (int v=0; v<lote; ++v) y[v*d.m+r]=temporal[r*lote+v];
    }

public:
    std::vector<std::int32_t> y;
    explicit Motor(const Datos& datos) : d(datos), y(lote*d.m) {}
    Motor(const Datos& datos, P propuesta) : d(datos), p(propuesta), y(lote*d.m) {
        if (!valido(p)) throw std::invalid_argument("Parámetros K inválidos");
        constexpr P unica{VIDA_SOLO};
        if (p != unica) throw std::invalid_argument("Variante ajena al ensayo");
        metodo = &Motor::ejecutar<unica[0],unica[5],(unica[4]!=0)>;
        preparar();
    }
    Motor(const Motor&) = delete;
    Motor& operator=(const Motor&) = delete;
    // Barrera sólo para el compilador. Ninguna reserva, copia de pesos ni
    // lectura del reloj forma parte de la operación matemática.
    void procesar() {
        (this->*metodo)();
        asm volatile("" : : "r"(y.data()) : "memory");
    }
    std::size_t bytes() const {
        return (y.size()+temporal.size())*sizeof(std::int32_t)+alterno.size();
    }
};
} // namespace vida
