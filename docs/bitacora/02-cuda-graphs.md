# Bitácora 02 – CUDA Graphs en las dos versiones CUDA

Rama `perf/cuda-graphs`. Máquina: AMD Ryzen 5 5600X, 16 GB RAM, NVIDIA GeForce RTX 5070 Ti
(16 GB, driver 610.88), Windows 10 Pro, CUDA Toolkit 13.3, MSVC 14.41, build Release
(`ninja-release`; el CMake compila para `sm_75;86;89`, la GPU ejecuta el código sobre esa base).
Lo medido y lo esperado van separados: las secciones 5 y 6 son hechos medidos; la 7 y la 8
contienen interpretaciones y preguntas abiertas.

## 1. El problema y por qué importa

Un frame de estas dos pipelines CUDA es una cadena de pasos en la GPU. Algunos pasos necesitan
un número que calculó el paso anterior: en el *binning* es la cantidad de pares (tesela, entidad)
que generó la clasificación; en *out-of-core* es la cantidad de bloques visibles que encontró el
recorrido del octree. Ese número decide el tamaño del **radix sort** (ordenamiento por dígitos
de CUB, que recibe la cantidad de elementos como argumento desde el CPU) y el tamaño de los
lanzamientos siguientes.

Por eso, hoy, el CPU **espera** (`cudaStreamSynchronize`, una *sincronización de host*) hasta que la
GPU termine ese paso, lee el número, y recién entonces lanza el resto. Mientras espera, la GPU
queda sin trabajo encolado y, además, cada lanzamiento de kernel cuesta tiempo de CPU. En
escenas rápidas (≈2 ms por frame) ese costo fijo pesa mucho. Es relevante para la tesis porque
la comparación entre pipelines mezcla trabajo útil de la GPU con estos costos de orquestación.

## 2. La idea

Un **CUDA Graph** es una lista de operaciones de GPU (kernels, memsets, copias) con sus
dependencias, que se registra una vez y luego se lanza de una sola vez, con menos costo de CPU.
Un **nodo condicional** (*switch*) permite que la propia GPU decida qué subgrafo ejecutar
según un valor que está en memoria de GPU, sin pasar por el CPU.

Como el sort necesita un tamaño fijo al registrarse, se registra una vez por *bucket*: tamaños
potencia de dos (el último es la capacidad máxima). Un kernel de un solo hilo lee el contador
en la GPU y elige el bucket más chico que lo contiene. El hueco entre el contador real y el
tamaño del bucket se resuelve así:

* Binning: se rellena con pares de una tesela que no existe (el id mayor); al ordenar quedan al
  final y el kernel que expande grupos de trabajo los ignora.
* Out-of-core: las claves de relleno valen +infinito (quedan al final) y todos los kernels
  posteriores leen la cantidad real de bloques en la GPU y salen si el hilo está fuera de rango.

Desde el 2026-12-19 la opción está **encendida por defecto en binning** y **apagada en out-of-core** (ver sección 9). Se cambia con la casilla "CUDA graph (no host sync)",
`--cuda-graph` / `--cuda-graph 0` o `RS_CUDA_GRAPH=1` / `0`. Las mediciones de esta entrada son anteriores: ahí, sin la opción, corre el stream. Con la opción apagada se ejecuta el mismo camino de siempre.

## 3. Qué se consideró y se descartó

* **Hacer un solo grafo en out-of-core**, incluyendo la espera al copy stream (`publishUploads`).
  Se descartó sin probarlo: se supuso (no se verificó) que esperar dentro de la captura un
  evento grabado fuera de ella no es posible en el modo de captura usado, y habría que usar
  nodos de evento externos y rehacer el streaming. En su lugar son dos
  grafos con `publishUploads` en el stream entre ambos; así no cambian las garantías de orden de
  los slots (README de out-of-core, "Seguridad de los slots").
* **Un solo tamaño (cota superior) en vez de buckets.** El ordenamiento de la cota completa
  costaría siempre el máximo; los buckets cuestan una captura más grande (≈1–4 ms de construcción,
  medido) a cambio de ordenar solo lo necesario. No se midió la alternativa de cota única.
* **Meter el streaming (disco, mapa de slots) en el grafo:** ahí decide el CPU (qué subir), no
  tiene sentido en un grafo.
* Primer intento de compilar la captura: `cudaStreamGetCaptureInfo` fallaba con "invalid argument"
  al pasar punteros nulos para el estado; se corrigió pasando el estado y el grafo de captura.

## 4. Cómo funciona, paso a paso

Código compartido: `kernels/common/graph_buckets.{h,cu}` (`cudagraph::capture`, `addBucketSwitch`,
kernel de selección de bucket). Necesita compilación separable (`cudaGraphSetConditional` es
de la librería de device runtime, `cudadevrt`); ambos targets ya la usaban.

**Binning** (`kernels/hybrid_binning/binning_graph.cu`): limpiar visibility buffer → por tipo
(esferas, cilindros) en ramas paralelas: clasificar → {raster de entidades pequeñas, que lee su
contador en la GPU; switch por la cantidad de pares: relleno, sort, RLE, scan, expandir grupos,
raster por teselas}. Las constantes y el resolve quedan en el stream. Hay 2 frames en vuelo con
eventos; los contadores (para estadísticas y para detectar que el buffer de pares se llenó) se
leen cuando el evento del frame ya terminó. Si se detecta desborde, el buffer crece *después*, y
el grafo se reconstruye: **el frame que desbordó y el siguiente (si ya estaba encolado) pueden
carecer de primitivas**. No se rehace ese frame (ya se mostró).

**Out-of-core** (`executables/cuda_outofcore/ooc_graph.*`): grafo de *culling* = BFS del octree
(todos los niveles) → switch por bloques visibles {sort por profundidad, profundidad+área,
oclusión}; luego, en el stream, `publishUploads`; grafo de *dibujo* = contadores a cero → switch
por bloques filtrados {requests, lista de dibujo, raster} en paralelo con el raster de los
proxies LOD (que leen su conteo en la GPU); luego `markFrameEnd`. `beginUploads` (decisión del
CPU) se hace mientras la GPU ejecuta el grafo de culling. Con cámara quieta solo se lanza el
grafo de dibujo (la lista y sus conteos siguen en la GPU). Los cinco métodos de oclusión entran
en el grafo; si el grafo no se puede construir, se usa el camino con stream y la GUI lo dice.
Los resultados de un frame llegan al CPU 1–2 frames después (antes, con el sync, casi siempre
1), lo que atrasa un poco la información del LRU; se vio `dropped=0` en las pruebas hechas.

Los grafos guardan punteros a buffers: se reconstruyen tras `setScene`, `resize`, crecimiento de
buffer o cambio de tipos activos.

Cambio en el camino con stream: los kernels de out-of-core posteriores al BFS ahora leen el
conteo en la GPU y reciben la cota solo para el tamaño del lanzamiento (el stream pasa el valor
exacto que ya leía). `Renderer::toggleOption` permite que `--toggle cuda_graph` cambie la
opción durante una corrida automática.

## 5. Cómo se midió

Comandos (desde la raíz del repo; las corridas toman el candado global de la GPU):

```
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ./verification/build.ps1 -Targets cuda_hybrid_binning_pipeline,cuda_outofcore_pipeline -Jobs 8"
# una corrida (480 frames cronometrados; warmup 60 en binning y 150 en out-of-core):
powershell -File verification/run_one.ps1 -Target cuda_hybrid_binning_pipeline -Config package_552k -OutDir out/m_g1 -Frames 480 -Warmup 60 -ExtraArgs '--cuda-graph'
powershell -File verification/run_one.ps1 -Target cuda_outofcore_pipeline -Config package_552k_ooc_hiz -OutDir out/m_s1 -Frames 480 -Warmup 150
python verification/check_ooc_occlusion.py out/m_g1 --configs package_552k_ooc_hiz package_552k
```

Protocolo: 3 rondas, cada una con una corrida *stream* y una *graph* (intercaladas) de cada
configuración; 480 frames con poses repartidas a lo largo de la trayectoria de la cámara
(modo determinista del arnés), ventana 1024×1024, vsync apagado. Tabla: mediana de las tres
medianas (también para media y p95). Carga de CPU medida antes/después de cada corrida (en el
`result.json`): entre 2 % y 94 %, porque otro trabajador compilaba en la misma máquina; las
medianas de las tres rondas coinciden dentro de ≈2–3 % en casi todo, ver los valores por ronda.
Imágenes: poses 0, 195 y −1; un píxel "difiere" si algún canal cambia en más de 8 de 255.

## 6. Resultados (todos, incluidos los poco favorables)

Tiempos por frame (ms), mediana de las 3 rondas:

| pipeline | config | stream mediana / media / p95 | graph mediana / media / p95 | cambio de la mediana |
|---|---|---|---|---|
| binning | loaded_1aga | 0.662 / 0.72 / 1.07 | 0.467 / 0.51 / 0.72 | −29.6 % |
| binning | package_552k | 2.162 / 2.20 / 3.20 | 1.659 / 1.72 / 2.57 | −23.2 % |
| out-of-core | loaded_1aga | 2.316 / 4.96 / 16.14 | 2.280 / 4.91 / 16.01 | −1.5 % |
| out-of-core | package_552k | 1.975 / 33.37 / 184.43 | 1.767 / 33.40 / 190.70 | −10.5 % |
| out-of-core | package_552k_ooc_none | 2.593 / 34.13 / 181.74 | 2.277 / 34.23 / 184.57 | −12.2 % |
| out-of-core | package_552k_ooc_hiz | 2.022 / 33.66 / 184.55 | 1.803 / 33.31 / 179.96 | −10.8 % |
| out-of-core | package_552k_ooc_evict | 1.551 / 7.33 / 22.62 | 1.489 / 6.54 / 25.95 | −4.0 % |

Medianas por ronda (ms), stream | graph:
binning loaded_1aga 0.653/0.662/0.667 | 0.465/0.478/0.467; binning package_552k 2.179/2.161/2.162 |
1.653/1.670/1.659; OOC loaded_1aga 2.316/2.327/2.307 | 2.280/2.292/2.255; OOC package_552k
1.970/1.975/2.041 | 1.767/1.742/1.775; OOC none 2.593/2.645/2.515 | 2.277/2.232/2.289; OOC hiz
2.022/2.043/1.984 | 1.812/1.793/1.803; OOC evict 1.565/1.551/1.531 | 1.489/1.479/1.508.

Imágenes: los 21 pantallazos por ronda (7 configuraciones × 3 poses) de las 3 rondas graph
fueron **idénticos** (0 píxeles distintos) a los de la ronda stream 1, y las rondas stream 2 y 3
también (ruido stream-vs-stream = 0). `check_ooc_occlusion.py` en modo graph: 0.000–0.003 % de
píxeles cubiertos que faltan (límite 0.05 %), aprobado.
En pruebas cortas aparte (120 frames) con `--toggle cuda_graph` (graph→stream y stream→graph a mitad
de la corrida) y con `--toggle cylinders|spheres|cylinder_caps`: binning idéntico al stream
en todas; out-of-core idéntico salvo un 0.0083 % de píxeles en la pose 0 (dentro de la rejilla,
donde influye el orden de llegada de los bloques del disco).
Redimensionar la ventana en vivo (3 tamaños, con `--cuda-graph`) reconstruyó el grafo cada vez
y la corrida siguió sin errores en ambas pipelines (probado con `SetWindowPos` desde PowerShell;
no se comparó la imagen tras el cambio de tamaño).
Construir el grafo tardó 1–4 ms en binning y 0.3–1.1 ms en out-of-core.

## 7. Qué significan los números

* **Binning:** con graph baja la mediana 23–30 %. Es consistente con que el stream estaba
  limitado por la espera y por el costo de lanzar kernels desde el CPU, no por la GPU. No se
  separó cuánto se debe a quitar la espera y cuánto a lanzar menos veces (no hay medición de
  ambos efectos por separado).
* **Out-of-core:** la mediana baja 10–12 % en la escena grande, pero la **media y el p95 no
  cambian** (media ≈33 ms, p95 ≈180–190 ms). La media la dominan las poses dentro de la rejilla,
  donde el frame cuesta ≈150–190 ms: ahí la GPU es el límite (raster) y quitar la espera no ayuda.
  Con la escena pequeña (`loaded_1aga`, mediana 2.3 ms) el cambio es −1.5 %, es decir, casi nada:
  no se midió qué la limita (sospecha: el costo del propio frame en GPU o del resolve, sin
  verificar; no había Nsight disponible en la máquina).
* No se presenta ruido como ganancia: las rondas coinciden entre sí, y las diferencias de las
  columnas de media/p95 de out-of-core (±2 %, y el p95 de graph en `package_552k` es 3 % peor)
  están dentro de la variación entre rondas, así que se consideran **sin cambio**.

## 8. Límites y preguntas abiertas

* Con graph el desborde del buffer de pares (binning) se corrige uno o dos frames tarde.
* Los conteos para el LRU y las estadísticas de out-of-core llegan más tarde; no se midió su
  efecto con pools mucho más chicos que la escena más allá de la config `evict` (sin `dropped`
  visibles en las pruebas de 120 frames; no se miró la corrida larga).
* La cota del grafo de dibujo de out-of-core usa buckets desde 16 bloques y la del culling desde
  64; no se probaron otros valores.
* No se probó: pantallas distintas de 1024×1024 con medición de tiempo, escenas más grandes
  que `package_552k`, ni la comparación de
  imagen después de redimensionar. `--toggle` alterna una sola vez, así que no se probó
  "esferas apagadas y luego encendidas" en el grafo de out-of-core.
* Pregunta abierta: cuánto de la mejora de binning viene de quitar la espera y cuánto de la
  reducción de lanzamientos (habría que medir con un camino stream sin espera o con Nsight).
* Pregunta abierta: ¿ayuda un grafo con cota única en out-of-core cuando la escena sea mucho
  mayor que el pool? No medido.

## 9. Trayectorias, y por qué queda encendida en binning (2026-12-19)

**Por qué se probó.** Con una trayectoria los átomos se mueven: `updateSpheres` copia posiciones nuevas mientras el grafo
anterior puede seguir trabajando. Si el orden estuviera mal se verían átomos de dos momentos mezclados. Faltaba comprobarlo
antes de encender los grafos por defecto.

**Cómo.** Se añadió `--toggle trajectory`, que reproduce un archivo de varios pasos avanzando uno por cada cuadro dibujado,
para que dos corridas dibujen los mismos átomos. Se usaron dos trayectorias sintéticas de 20 000 átomos y 37 pasos
(`02-cuda-graphs-material/make_trajectories.py`): una donde cada átomo oscila y otra donde la nube se abre y se cierra, que
cambia mucho la cantidad de pares por tile. Cuatro poses y dos momentos por trayectoria: 16 imágenes.

**Resultado (medido).** 0 píxeles distintos entre grafo y stream en las 16. En 14 de ellas la imagen cambia respecto de la
escena quieta (entre 138 742 y 1 045 670 píxeles); en las otras 2 la captura cayó justo en el primer paso, así que no prueban
el movimiento.

**Unión con el arreglo de bordes (entrada 07).** En `package_552k` y `loaded_1aga`, 3 poses: 0 píxeles distintos entre
`main` antes de unir, stream y grafo, en binning y en out-of-core.

**Decisión.** Encendida en binning: misma imagen y mediana más baja. Apagada en out-of-core: allí solo mejoró la mediana.

**Límites.** Solo esferas (al reproducir una trayectoria los enlaces no se mueven) y escenas pequeñas: el buffer de pares no
llegó a llenarse, así que no se probó una trayectoria que lo haga crecer.
