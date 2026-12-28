# VIDA CPU Thermal Probe

[MIT + NO CLAUDE 1.0](LICENSE) · LicenseRef-MITNC-1.0 · © 2026 Miguel Elías Flores para el material propio. [Texto oficial](https://github.com/the-shop/mitnc/blob/c60939f0d38bcd3368c16680de33d2cf96adb87a/LICENSE).

Prueba sintética mínima, autocontenida, de un solo hilo en Linux x86-64 con AVX2. Se calcula una proyección de 16 vectores con pesos artificiales de tres bits y enteros de 32 bits como resultado. Se coteja cada salida con un cálculo independiente. No se usan redes, credenciales, datos de personas ni modelos de lenguaje en la prueba.

El registro incluye la duración del cálculo sin pausas y ventanas a igual cadencia. Los sensores externos del servidor deben medir temperatura del procesador y energía. No se modifican frecuencias ni ventiladores. La prueba no necesita acceso a registros de hardware desde el contenedor.

## Comparación

Cada operación proyecta 16 vectores disponibles de 4.096 entradas sobre una matriz sintética. A es una referencia AVX2 dedicada que comparte la descodificación compacta por grupos de cuatro vectores. B es una única variante indicada por los siete enteros de `VIDA_SOLO`. El programa comprueba las salidas completas de 32 bits frente a una referencia escalar. Se alternan cuatro juegos de entradas y se vuelve a calcular cada resultado.

La serie 1 usa 512 filas y aísla la preparación de pesos con signo de un byte frente a los índices compactos. Las series de transferencia pueden usar una segunda configuración elegida previamente con datos independientes, a tamaños distintos. Los pesos y las entradas se generan dentro del programa. Es una prueba de cálculo entero. No se extrapola su rendimiento a un modelo completo.

## Medición en ScenarioRunner

El archivo `usage_scenario.yml` compila la sonda en el contenedor antes de medir. El programa se fija en la primera CPU permitida. Cada línea de salida empieza con tiempo Unix en microsegundos y la marca VIDA2. La fase libre incluye 16 pares de comparación y cuatro pares de la referencia consigo misma. La fase térmica contiene ocho pares de comparación en orden equilibrado y cuatro pares nulos. Cada segmento térmico comprende 24 segundos de reposo y 24 segundos de trabajo. Antes de medir se estima una cadencia común conservadora, idéntica para los dos métodos. Se incluye el coste de preparar B al inicio de cada segmento activo.

Los registros de temperatura se comparan durante los últimos 12 segundos de actividad, con los ocho segundos finales del reposo precedente como referencia. Se requieren las mismas entregas, igualdad de salidas, cero plazos perdidos, controles nulos estables y tiempos de cómputo sin penalización. Las mediciones del paquete RAPL y de la toma eléctrica permiten calcular energía por operación. No se suman. Es posible medir menor temperatura sin haber medido directamente el flujo de calor.

## Formato de las notas

| Registro | Campos posteriores |
| --- | --- |
| PLAN | Serie, filas, columnas, CPU, orden libre y orden térmico |
| CAL | Tiempo estimado A y B, repeticiones por intervalo y libres, preparación A y B, bytes comunes y adicionales de A y B |
| LIBRE | Par, posición, orden, operaciones, tiempo real, tiempo activo de hilo y percentil 95 por operación |
| REPOSO e INICIO | Par, posición y orden. INICIO incluye las repeticiones por intervalo |
| FIN | Par, posición, orden, operaciones, tiempo real y de hilo, percentil 95 de cálculo por intervalo, retrasos, peor exceso de plazo y preparación |
| COMPLETA | Serie y total de operaciones de la fase térmica y de la fase libre |

Los tiempos de duración se expresan en nanosegundos. Los índices de par y posición empiezan en cero. A indica el orden AB, B indica BA y N indica AA. La carga es finita, sin servicios permanentes ni escrituras fuera del entorno temporal.
