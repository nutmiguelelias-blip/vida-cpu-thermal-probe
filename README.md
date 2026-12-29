# VIDA · CPU y prefijos compartidos en Qwen3.5-9B

[MIT + NO CLAUDE 1.0](LICENSE) · LicenseRef-MITNC-1.0 · © 2026 Miguel Elías Flores en el programa de prueba y la documentación propios. [Texto oficial de la licencia](https://github.com/the-shop/mitnc/blob/c60939f0d38bcd3368c16680de33d2cf96adb87a/LICENSE).

Una comparación de inferencia completa de texto en CPU Linux x86-64. La pregunta es si merece la pena calcular una sola vez el inicio idéntico de varias solicitudes y conservar su estado. El modelo procesa todos los sufijos por separado. No se guardan respuestas para reutilizarlas. La fase libre compara la capacidad de completar una cola. La fase de entregas periódicas permite a un instrumento externo comparar temperatura y energía durante la misma ventana de servicio.

## Material

- Modelo de texto [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), con la [cuantización Q4_0 de Unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5), bajo los términos Apache 2.0 publicados en esas fichas. El archivo GGUF mide 5.379.417.312 bytes y se comprueba por SHA-256 antes de cargarlo.
- [llama.cpp b13802](https://github.com/ggml-org/llama.cpp/releases/tag/b13802) y sus cabeceras de la revisión [cf8334d](https://github.com/ggml-org/llama.cpp/tree/cf8334daa97a30a5ec5bae9c16469afbf5999e58), con su [licencia MIT](https://github.com/ggml-org/llama.cpp/blob/cf8334daa97a30a5ec5bae9c16469afbf5999e58/LICENSE). El propio motor permite guardar y restaurar el estado de una secuencia.
- El programa descarga las dependencias públicas en un directorio efímero. El repositorio no distribuye pesos, bibliotecas de terceros, datos de usuarios ni credenciales. Los derechos previos se conservan.

## Prueba

El sistema necesita Bash, GNU coreutils, GCC con C++17, curl con TLS, tar y espacio libre para el modelo. Se usan hasta tres hilos según la CPU disponible. El archivo de escenario limita la duración total. En un equipo de laboratorio dedicado se puede realizar una prueba corta con `bash sonda.sh humo 1`. Para la prueba completa se usa `bash sonda.sh serie 1`. El último número admite 1 o 2 para fijar el orden. Un tercer argumento opcional puede indicar una carpeta temporal absoluta vacía, reutilizable sólo entre ejecuciones propias de este mismo experimento.

A recalcula cada inicio. B lo calcula una vez en cada tramo, lo exporta a RAM y lo restaura antes de cada consulta. Se cuentan la creación y la restauración del estado. Los textos sobre colores se generan dentro del programa. Se cotejan el corte exacto del prefijo por el tokenizador y las puntuaciones de todo el vocabulario en cada decisión codiciosa. La prueba mide un servicio de salidas muy breves con prefijos idénticos. Su ventaja depende de la proporción de tokens comunes.

Cada fase completa contiene ocho pares A/B y cuatro pares A/A, con orden equilibrado. Un piloto elige la longitud de la entrada y el número de peticiones según el presupuesto de tiempo. En cada tramo térmico T se dejan 12 segundos de reposo y 22 segundos para el trabajo y la holgura restante. V retira las esperas. No se cambian frecuencias, voltajes, firmware o ventiladores.

Cada marca contiene hora Unix en microsegundos, el literal `VIDA3` y sus campos. VER identifica el modelo y el motor. CAL y PLAN registran la calibración. RUN incluye tiempos, volumen lógico, tokens evaluados, decisiones y memoria del estado. EQ compara los resultados de ambos métodos. La última marca de un ensayo completo válido es `FIN OK 24`. Un cierre inconcluso debe conservarse aunque el proceso devuelva cero. Las mediciones de temperatura y potencia corresponden al proveedor externo. Los tiempos de ejecución por sí solos no permiten deducir grados ni calor disipado.
