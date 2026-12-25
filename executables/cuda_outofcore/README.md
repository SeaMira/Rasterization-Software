# Out-of-Core Octree Streaming Pipeline

Pipeline CUDA para renderizado interactivo de datasets atomísticos masivos
que exceden la capacidad de la VRAM, basado en streaming bajo demanda con
coordinación CPU–GPU.

## Fundamentos teóricos

La implementación combina ideas de dos papers:

1. **Sharma et al., "Scalable and portable visualization of large atomistic
   datasets" (CPC 2004)**: Frustum culling jerárquico basado en octree y
   occlusion culling probabilístico basado en densidad y profundidad.

2. **Crassin et al., "GigaVoxels: Ray-Guided Streaming for Efficient and
   Detailed Voxel Rendering" (I3D 2009)**: Pool de bloques con LRU,
   doble buffering y coordinación CPU–GPU para streaming.

## Arquitectura

```
┌──────────────────────────────────────────────────────────┐
│  PREPROCESAMIENTO (una vez, escena estática)             │
│                                                          │
│  Átomos ──→ BVH con SAH ──→ Bloques (512, llenos)       │
│         ──→ Block file (.bin) ──→ Jerarquía de 8 hijos  │
│  (o, con outofcore.hierarchy = "octree": Morton + octree)│
└──────────────────────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│  POR FRAME                                               │
│                                                          │
│  1. GPU: Frustum culling BFS sobre octree               │
│     → Lista de block IDs visibles                        │
│                                                          │
│  2. GPU: Oclusión (Hi-Z; la probabilística es opcional)  │
│     → Lista de bloques a dibujar + lista de rechazados   │
│                                                          │
│  3. Con hiz_two_phase, después de dibujar: se repite la  │
│     prueba a los rechazados con la profundidad de ESTE   │
│     frame y se dibujan los que aparecen                  │
│                                                          │
│  4. Hilo de E/S + copy stream (en paralelo, sin esperar) │
│     → Los bloques leídos del disco se suben al pool      │
│     → El render stream espera solo ese evento y publica  │
│       los cambios del slot map                           │
│                                                          │
│  5. GPU: Rasterizar los bloques leyendo el pool          │
│     → Sin copiar átomos: cada grupo de hilos toma un     │
│       bloque de la lista y lee su slot                   │
│     → Visibility buffer de 64 bits                       │
│       (profundidad << 32 | posición) con atomicMin       │
│     → Las esferas de muchos píxeles van a una lista y se │
│       dibujan después por tiles de 16×16                 │
│     → Resolve: sombrea cada píxel y escribe las texturas │
│       del Renderer (color, y profundidad/entidad si se   │
│       piden)                                             │
│                                                          │
│  6. CPU, uno o dos frames después y sin esperar: las     │
│     lista del frame refresca el LRU y encola los bloques │
│     que faltan, los de más pantalla primero, y luego     │
│     los que verá la cámara dentro de unos frames         │
└──────────────────────────────────────────────────────────┘
```

## Estructura de archivos

```
include/outofcore/
  outofcore_types.h      – Tipos compartidos (nodos, bloques, constantes)
  morton.h               – Codificación Morton 3D (CPU + device)
  block_file_io.h        – Lectura/escritura del archivo de bloques
  octree_builder.h       – Construcción del octree reducido (jerarquía "octree")
  bvh_builder.h          – BVH con SAH sobre átomos que define los bloques (jerarquía "bvh")
  parallel_for.h         – Pool de hilos pequeño para el preprocesado
  preprocessor.h         – Pipeline de preprocesamiento completo
  preprocess_parts.h     – Lo mismo para escenas que no caben en RAM
  atom_source.h          – De dónde salen los átomos, por rangos (moléculas colocadas)
  color_table.h          – Paleta de hasta 256 colores
  async_block_loader.h   – Hilos de E/S + anillo de staging pinned
  streaming_manager.h    – LRU, copy stream, eventos y prioridades
  prefetch.h             – Cámara extrapolada y bloques que verá (precarga)
  prefetch_worker.h      – Hilo que calcula la precarga
  stand_ins.h            – Qué esfera se dibuja mientras llega cada bloque
  pool_codec.h           – Pasa un bloque a la forma comprimida del pool
  ellipsoids.h           – Los elipsoides que representan grupos de átomos
  data_disk.h            – Discos del equipo y dónde va el archivo de bloques

src/outofcore/
  block_file_io.cpp      – Implementación de I/O binario
  octree_builder.cpp     – Construcción recursiva del octree
  bvh_builder.cpp        – SAH por bins sobre átomos y colapso a nodos de 8 hijos
  preprocessor.cpp       – Orden de átomos (BVH o Morton) → bloques → jerarquía → LOD
  preprocess_parts.cpp   – Reparto en partes, un BVH por parte, árbol que las une, índice
  preprocess_internal.h  – Lo que comparten los dos: escritura de bloques y proxies
  atom_source.cpp, color_table.cpp
  async_block_loader.cpp – Lectura de disco en varios hilos dedicados
  streaming_manager.cpp  – Gestión del pool con LRU
  prefetch.cpp           – Recorrido de la jerarquía en CPU para la precarga
  prefetch_worker.cpp, stand_ins.cpp, data_disk.cpp
  pool_codec.cpp
  ellipsoids.cpp         – Ajuste a los átomos de cada bloque y archivo donde se guardan

kernels/outofcore/
  outofcore_kernels.cu   – Kernels: frustum cull, depth/area, oclusión (Hi-Z
                           en una o dos fases, probabilística)
  visibility_ooc.cu      – Visibility buffer: raster de esferas, resolve, HiZ
  streaming_scatter.cu   – Reparto del staging a los slots del pool
  ooc_packed_atom.cuh    – Un átomo del pool en 8 bytes
  ooc_ellipsoid.cuh      – Un elipsoide en 16 bytes: su extensión en pantalla y su prueba con un rayo
  ooc_raster_constants.h – Constantes del raster/resolve (usa common/raycast.cuh)

executables/cuda_outofcore/
  outofcore_pipeline.cpp – main: llama a render::runViewer
  outofcore_renderer.*   – OutOfCoreRenderer (implementa render::Renderer):
                           escena, frames en vuelo, GUI
  ooc_frame_passes.*     – Los pasos de GPU de un frame (cull, oclusión,
                           raster, segunda fase) y sus constantes
  ooc_graph.*            – Los mismos pasos como CUDA graphs
  ooc_gpu_resources.*    – Buffers de dispositivo independientes de la pantalla
  ooc_targets.*          – Texturas GL compartidas con CUDA (color, profundidad, entidad)
  ooc_stats_log.*        – CSV de estadísticas por lote y de preprocesado/VRAM
  ooc_cuda.h, ooc_kernels.h – RAII de CUDA y declaraciones de los lanzadores
  CMakeLists.txt         – Target de CMake
```

## Integración con el viewer

El ejecutable usa `render::runViewer`; la ventana, la cámara, la carga de escena,
el benchmark y el profiler son del viewer.

- **Solo esferas.** Los enlaces (cilindros) no forman parte del octree: no se
  dibujan, las estadísticas de cilindros son 0 y `drawGui` lo indica. Los
  interruptores de cilindros y tapas no tienen efecto.
- **`setScene`** vuelve a ejecutar todo el preprocesado (orden de átomos, archivo de
  bloques, jerarquía, LOD) y **bloquea** hasta terminar; imprime un mensaje al empezar.
  El combo "Hierarchy" de la GUI cambia `outofcore.hierarchy` y vuelve a llamar a
  `setScene` con la última escena (el viewer la mantiene viva). Al alternar la
  oclusión con la tecla el viewer crea otro renderer con la configuración del
  archivo, así que esa elección del combo se pierde.
- **`updateSpheres`** devuelve `false`: el octree depende de las posiciones, así
  que no hay reproducción de trayectorias.
- **Colores.** Cada átomo lleva **1 byte** dentro de su bloque: su posición en una paleta
  de 256 colores. Ese byte viaja con el bloque, así que la GPU solo guarda los colores del
  pool. Si la escena tiene más de 256 colores distintos se redondean a 3-3-2 bits. Los
  proxies LOD llevan el color medio de su bloque.
- **`entityId`** (solo con `auxiliaryTargets`): índice original de la esfera;
  `NO_ENTITY` para los proxies LOD (no son un único átomo) y donde no hay nada.
  `viewDepth` es la distancia al plano de la cámara. Ambos se escriben solo si
  el viewer los pide.
- **Variable de entorno `OOC_VERBOSE=1`** sustituye al antiguo `-v`: imprime el
  octree durante el preprocesado y el estado cada 60 frames.

## Jerarquía y bloques (`outofcore.hierarchy`)

Hay dos constructores; `"bvh"` es el predeterminado y `"octree"` se conserva para
la comparación de la tesis.

**`octree`** (el original). Ordena los átomos por código Morton y corta bloques de
512 átomos consecutivos; luego reparte los bloques en octantes por su centroide.
Un bloque puede cruzar varios octantes: en la cápside del VIH (3J3Q, 2,4 M átomos) la caja
del peor bloque mide 950 Å de diagonal, casi toda la molécula. Como los nodos son la
unión de las cajas de sus bloques, mejorar solo el árbol no ayuda: hay que cambiar los bloques.

**`bvh`**. Divide los **átomos** de arriba hacia abajo con SAH (*surface area heuristic*:
elige el corte que minimiza `área(izq)·bloques(izq) + área(der)·bloques(der)`), con 64
bins en los 3 ejes, y cuenta el costo en bloques enteros. La posición del corte se
ajusta a un múltiplo de `atoms_per_block`, de modo que **todos los bloques están llenos
salvo el último**, y la recursión llega hasta un solo bloque. Después colapsa el árbol
binario a nodos de hasta 8 hijos abriendo primero el hijo de mayor área; un subárbol de
`blocks_per_leaf` bloques o menos es una hoja. Se emite en el mismo `OocOctreeNode` (hijos
contiguos desde `childBaseIndex`, `childMask` con los n bits bajos), así que los kernels no cambian.

- Los bloques se numeran y escriben en el orden del árbol, así que el `blockIndexBuffer`
  es la identidad y los vecinos en el espacio son vecinos en disco.
- Dentro de un bloque los átomos van en el orden de su número si está comprimido, y por Morton local si no.
- Los niveles del BFS de la GPU salen de la profundidad real del árbol
  (`PreprocessResult::treeDepth`), no de `max_octree_depth` (que solo vale para `octree`).
- Escala como el preprocesado anterior: 4 B por átomo para el orden más 4 B de
  borrador (el octree usaba 16 B por átomo en el pico), sin copia ordenada de los
  átomos y con escritura del archivo en streaming. Los nodos grandes se parten
  con todos los hilos (selección exacta del k-ésimo por histogramas); los
  subárboles de hasta 131072 átomos se copian a un arreglo local y los construye un hilo.
  `OOC_THREADS=n` fija el número de hilos. Las cifras están en `docs/bitacora/04-bvh-bloques.md`.

### Proxies LOD

Un nodo interno lejano se dibuja con hasta 64 proxies (una esfera por bloque, submuestreadas
por igual en orden de árbol). El radio de un proxy cubre el área proyectada de su bloque:
`r = sqrt(0,8 · superficie_caja / 6 / π)`, y al submuestrear el área de los descartados
pasa a los que quedan (`r` crece con `sqrt(n/kept)`). Antes era el radio medio del átomo,
y las moléculas lejanas desaparecían. Solo los nodos internos guardan proxies (el recorrido
nunca dibuja los de una hoja).

## Escenas que no caben en RAM (`preprocess_parts`)

Una escena `ASSEMBLY_SCENE`, o una con `scene.copies_x/y/z`, se describe como moléculas y el
sitio de cada una. Los átomos nunca están todos en RAM:

1. Se cuentan los átomos en una rejilla de 128³ y se parte el espacio con SAH hasta que cada
   parte tiene como mucho `outofcore.atoms_per_part` átomos (32 Mi por defecto).
2. Cada átomo se escribe en el archivo temporal de su parte (21 bytes por átomo).
3. Por cada parte: se lee, se construye su BVH y se añaden sus bloques al archivo. La parte
   siguiente se lee mientras tanto.
4. Un árbol de hasta 8 hijos une las partes, con sus propios proxies.

El resultado son `parts_blocks.bin` y `parts_index.bin` en `outofcore.data_dir`. Si la escena y los
parámetros son los mismos, el arranque siguiente lee el índice y no prepara nada.

- **Disco**: unos 21 bytes por átomo mientras se prepara y unos 8 después (21 con `compact_blocks` apagado). El archivo temporal de una parte se borra antes de
  escribir sus bloques, así que el total casi no crece. Se comprueba el espacio antes de empezar. Conviene un SSD.
- **Límite**: 2³² − 2 átomos, porque el número de átomo tiene 32 bits.
- Siempre usa `bvh`; `outofcore.hierarchy` no tiene efecto aquí.

Las cifras están en `docs/bitacora/20-preparar-por-partes.md`.

## Dónde se guardan los datos (`outofcore.data_dir`)

Con `"auto"` (por defecto) se usa el disco más rápido en el que quepa la escena: NVMe, SSD, mecánico y, por
último, externo. La lista "Disk" de la GUI (o `--toggle disk=S:`) lo cambia en marcha y lo recuerda en
`ooc_disk.txt`; "Automatic" lo olvida. También se puede poner un disco (`"S:"`) o una carpeta.

Los archivos van a `ooc_data` si es el disco de trabajo, a `%LOCALAPPDATA%/rasterization_ooc/<id>` en el del
sistema y a `<disco>/rasterization_ooc/<id>` en los demás. `<id>` depende de la carpeta de trabajo, para que dos copias del
programa no escriban el mismo archivo.

## Pasos siguientes (no implementados)

El diseño deja listo lo que necesitan dos pasos futuros:

1. **Culling con RT cores.** Unos pocos rayos OptiX contra las cajas de los bloques
   decidirían qué pedir al disco (en lugar de, o además de, el BFS). Las cajas ya están en la
   GPU en `GpuResources::blockMeta`: `aabbMin` y `aabbMax` son 6 floats contiguos
   (hay un `static_assert`), así que con `strideInBytes = sizeof(OocBlockMetadata)` el arreglo
   sirve como `OptixAabb` sin copiar, o se convierte con un kernel trivial. El id del bloque
   es el índice del arreglo y es estable (no cambia entre frames ni con la escena): sería el
   `primitiveIndex`/`instanceId` del acierto.
2. **Ray tracing out-of-core.** Un GAS por bloque residente y un IAS por frame. Todos los
   bloques tienen exactamente `atoms_per_block` átomos salvo el último, así que cada GAS cabe
   en una ranura de tamaño fijo del pool (reusar la ranura es reconstruir ese GAS); la
   instancia usa el id del bloque como `instanceId`, y las cajas ajustadas del paso 1 son
   las del IAS/GAS. La lista de bloques visibles que ya produce el BFS se convierte en las
   instancias del frame.

## Formato del archivo de bloques

```
[OocBlockFileHeader]
  magic        (uint64)  – 0x4F4F43424C4B4454 ("OOCBLKDT")
  numBlocks    (uint32)
  atomsPerBlock(uint32)
  sceneMin     (vec3) + version (uint32)
  sceneMax     (vec3 + pad)

[Block 0]
  aabbMin    (vec3)
  aabbMax    (vec3)
  atomCount  (uint32)
  atoms[atomCount]           (vec4 cada uno: x, y, z, radius)
  originalIndices[atomCount] (uint32: posición del átomo en la escena original)
  colors[atomCount]          (uint8: posición en la paleta)

[Block 1]
  ...
```

Con `outofcore.compact_blocks` (por defecto) cada bloque va comprimido, con la forma que describe
`include/outofcore/block_codec.h`: los átomos en el orden de su número, saltos en vez de posiciones, en pasos de
1/4096 Å, y una tabla de radios y colores. Uno de 512 átomos de una molécula ocupa menos de una página de 4 KB, y ninguno
toca más páginas de las que necesita. Un bloque que no cabe en esa forma se guarda exacto: `OocBlockMetadata::fileBytes`
dice cuál es. Las cifras están en `docs/bitacora/36-bloques-comprimidos.md`.

`version` es `OOC_BLOCK_FILE_VERSION` (hoy 4; la 1 no tenía los índices
originales, la 2 no tenía los colores y la 3 no tenía bloques comprimidos). El formato no cambia con la jerarquía: solo cambia qué átomos hay en cada
bloque y en qué orden están los bloques. `BlockFileReader::open` rechaza otras versiones, así que un archivo
viejo nunca se lee mal. El preprocesado reescribe el archivo en cada arranque o
`setScene`, salvo el de las escenas por partes, que se reutiliza.

## Compilación

```bash
cmake -B build -DBUILD_CUDA_VERSION=ON
cmake --build build --target cuda_outofcore_pipeline
```

## Modo verbose (construcción del octree paso a paso)

Para observar la construcción del octree durante el preprocesado, define la
variable de entorno `OOC_VERBOSE` antes de ejecutar (el viewer no pasa argumentos
a la pipeline):

```bash
OOC_VERBOSE=1 ./cuda_outofcore_pipeline
# PowerShell: $env:OOC_VERBOSE = 1; .\cuda_outofcore_pipeline.exe
```

En Visual Studio: **Propiedades → Depuración → Entorno** → `OOC_VERBOSE=1`.

### Contenido del modo verbose

- Cada nodo: índice, profundidad, número de bloques
- **Región espacial**: AABB de la celda del octree (`regionMin`, `regionMax`)
- **AABB bloques**: bounding box real de los bloques en ese nodo
- Partición por octante (para nodos interiores)

## Dependencias CUDA utilizadas

| Función                  | Header               | Uso                                    |
|--------------------------|----------------------|----------------------------------------|
| `cudaMemcpyToSymbolAsync`| `cuda_runtime.h`     | Subir constantes a `__constant__`      |
| `cudaMemcpyAsync`        | `cuda_runtime.h`     | Transferencias asíncronas              |
| `cudaHostAlloc`          | `cuda_runtime.h`     | Memoria pinned para readback           |
| `cudaStreamCreate`       | `cuda_runtime.h`     | Render stream y copy stream            |
| `cudaEventRecord` / `cudaStreamWaitEvent` | `cuda_runtime.h` | El render stream espera solo la subida |
| `cub::DeviceRadixSort`   | `cub/device/device_radix_sort.cuh` | Ordenar bloques por profundidad |
| `atomicAdd`              | device built-in      | Contadores atómicos en kernels         |
| `atomicMin` (64 bit)     | device built-in      | Visibility buffer: profundidad e id a la vez |
| `surf2Dwrite`            | `surface_functions.h`| Escritura a surface object (textura)   |

## Streaming asíncrono

El frame de render nunca espera al disco.

1. **Hilos de E/S** (`AsyncBlockLoader`, `outofcore.io_threads`, 32 por defecto): leen a la
   vez los bloques pedidos a un anillo de staging pinned (`cudaHostAlloc`, `3 × max_requests_per_frame`
   chunks). Los bloques pedidos que son vecinos en el archivo se leen de una vez, hasta `read_together` (8).
   Cada frame los requests nuevos reemplazan a los que aún no han
   empezado, así que no se lee lo que ya dejó de ser visible.
2. **Copy stream**: `beginUploads()` copia en una sola transferencia los bloques
   terminados al staging de la GPU y un kernel de scatter los reparte a sus
   slots. Se lanza justo después del culling, así que solapa con el sort y la
   oclusión.
3. **Evento**: `publishUploads()` hace que el render stream espere únicamente
   ese evento y aplica en un kernel las actualizaciones del slot map
   (evicciones y nuevas asignaciones).
4. En lugar de un bloque que no está en el slot map se dibuja su forma aproximada, detrás de todo (`stand_ins`).

### Pool comprimido (`compact_pool`, apagado por defecto)

Un átomo ocupa 8 bytes de la tarjeta y no 21, así que caben 2,6 veces más bloques (hay que subir
`max_block_pool_slots`). Posición, radio y color van en una palabra que se lee sola (`ooc_packed_atom.cuh`), y los índices
originales quedan en memoria pinned del host. Necesita que todos los bloques estén comprimidos en el disco; si no, avisa y usa el
pool normal (`docs/bitacora/39-bloques-comprimidos-en-la-tarjeta.md`).

### Seguridad de los slots (LRU)

Un solo pool basta (no hay doble buffer ni copia de deltas). Como el host ya no
espera a la GPU al final del frame, la seguridad la da el orden en la GPU:

- El kernel de scatter que sobrescribe slots espera (`cudaStreamWaitEvent`) al
  evento `markFrameEnd` del frame anterior, que se registra justo después del
  resolve (lo último que lee el pool). Ningún
  kernel de un frame anterior puede estar leyendo un slot que se reasigna.
- Los kernels del frame siguiente corren después de `publishUploads()`: solo ven
  slots consistentes.
- El raster y el resolve leen los átomos del **pool**: la posición en el pool es el
  índice que se guarda en el visibility buffer. Por eso el evento va después del
  resolve. Antes se copiaban los átomos a una lista de dibujo; ver la entrada 11 de
  la bitácora para lo que se ahorra.
- El LRU de la CPU solo decide a quién evictar: un slot cuyo bloque estuvo en la
  lista visible del último frame consumido se conserva; si todos se conservan, el
  bloque recién leído se descarta (`dropped`) y se volverá a pedir.
- La memoria pinned de una subida (2 conjuntos) se reutiliza solo cuando su
  evento terminó (se consulta, nunca se espera). Con ambos ocupados no hay subida
  ese frame.

### Tamaño mínimo del pool

`max_block_pool_slots` fija cuántos bloques caben en GPU y cuántos puede dibujar
un frame. Para ver toda la escena de una vez necesita al menos tantos slots como bloques filtrados
por frame (`avg_numFiltered` / `max_numFiltered` del CSV de lotes); la escena
`package_552k` tiene 1078 bloques de 512 átomos, así que cualquier pool >= 1078
la contiene entera. Con un pool menor el programa funciona pero muestra solo los
bloques que más pantalla ocupan (`stream_priorities`). Un pool de 1 slot es válido pero solo
sirve para pruebas funcionales. `max_requests_per_frame` debe ser >= 1.

## Sincronizaciones host por frame

| Sync | Dónde | Por qué se mantiene |
|------|-------|---------------------|
| 1 | Tras el BFS del octree | Los contadores de bloques visibles y de átomos LOD dimensionan el radix sort y los lanzamientos siguientes. Se leen juntos en una sola espera. |

Con la opción **CUDA graph** (casilla "CUDA graph (no host sync)", encendida por defecto;
`--cuda-graph 0` o `RS_CUDA_GRAPH=0` la apagan) esa espera desaparece.

Ya no hay sincronización al final del frame. Las texturas de GL se mapean en el
stream justo antes del resolve y se desmapean en el mismo stream, de modo que el
trabajo de GL posterior espera a la GPU, no al host. Los resultados del frame
(lista visible, requests, contadores) se copian a memoria pinned y se consumen
cuando su evento ya terminó, uno o dos frames después (hasta 3 frames en vuelo; si
la GPU va más atrasada, `render` espera al más antiguo). Con cámara quieta el
frame no tiene ninguna espera de host.

Todo lo demás es asíncrono: el número de bloques filtrados se lee en el device
(`if (idx >= *d_filteredCount) return;`), la lista de bloques que faltan es la misma lista
visible, que la CPU compara con su copia del slot map, y la oclusión usa un flag por bloque en vez
de compactar, ordenar y leer el número de supervivientes. El ordenamiento por
profundidad usa `cub::DeviceRadixSort` con memoria temporal preasignada, sin
`cudaMalloc`/`cudaFree` por frame. El `cudaDeviceSynchronize` que queda está
en `setScene` (solo para que `cudaMemGetInfo` vea todas las reservas).

## CUDA graph (sin sincronización por frame)

Encendido por defecto; se puede cambiar en ejecución. La parte de GPU de un frame
con cámara en movimiento son dos lanzamientos de grafo (`ooc_graph.*`):

1. **Grafo de culling**: el BFS del octree (todos los niveles) y, a continuación, un
   nodo condicional *switch* que elige, según el número de bloques visibles que está en
   el device, el cuerpo del tamaño adecuado (potencias de dos entre 64 y `maxVisibleBlocks`):
   profundidad + área y oclusión (y ordenar por profundidad, solo con los métodos
   probabilísticos).
2. `publishUploads()` en el stream: el render stream espera al copy stream y aplica el
   slot map, igual que antes.
3. **Grafo de dibujo**: pone a cero los contadores y, según el número de bloques filtrados,
   un *switch* con el raster de los bloques; el raster de los proxies LOD va en paralelo, con
   otro *switch* según el número de nodos que se dibujan con proxies. Después, las esferas cercanas por tiles. Con `hiz_two_phase` siguen el Hi-Z de este frame, la segunda prueba y
   otro *switch* con el raster de los bloques recuperados (y sus esferas cercanas). Después del resolve, `markFrameEnd()`.

El streaming no entra en el grafo: el host sigue decidiendo qué subir (`beginUploads`,
LRU, hilo de E/S) y los eventos y su orden son los de "Seguridad de los slots". El
`beginUploads` ahora se hace mientras la GPU ejecuta el grafo de culling. Como el host ya no
espera, los resultados de un frame (para el LRU y las estadísticas) llegan uno o dos
frames más tarde que con la sincronización. Con cámara quieta solo se lanza el grafo de
dibujo (la lista de bloques y los proxies siguen en el device, y sus conteos también).

Todos los métodos de oclusión caben en el grafo; si el grafo no se puede construir, la
GUI lo dice y se usa el camino con stream. Los grafos guardan punteros: se reconstruyen tras
`setScene`, `resize` y cuando crecen las listas de bloques visibles.

Esas listas empiezan con sitio para `outofcore.max_visible_blocks` (262144; 0 = toda la escena) y crecen solas si un frame
ve más (`growLists()`). De los proxies visibles solo se guarda el nodo (`lodNodes`).

## Visibility buffer y HiZ

El raster escribe una palabra de 64 bits por píxel: `profundidad de vista << 32 |
posición en el pool` (o, para un proxy, `slots × átomos por bloque + i`; ver `kernels/common/raycast.cuh`). Un `atomicMin`
mantiene juntos profundidad e índice. La profundidad es la distancia al plano de
la cámara, la misma que reportan las demás pipelines CUDA. El HiZ se construye
desde esa misma palabra (máximo por tesela, +infinito si hay algún píxel vacío) y
se compara con `clip.w` de las esquinas del AABB de cada bloque; un bloque que
llega al plano de la cámara nunca se descarta por HiZ.

La prueba mira **todas** las casillas del Hi-Z que toca el bloque, con un píxel de margen. La versión
anterior miraba solo 5 (el centro y las esquinas) y borraba átomos visibles.

### Esferas cercanas (`near_tiles`)

El raster da cada esfera a un hilo, que recorre sus píxeles. Una esfera de más de 1024 píxeles
(`kNearPixels`) se apunta en `GpuResources::nearSpheres` y la dibuja `launchNearRaster()`: un grupo
de 256 hilos por tile de 16×16 lee la lista entera, se queda con las que tocan su tile y cada hilo
prueba su píxel. Sin esto, los frames con la cámara dentro de la molécula tardan unos 200 ms. Está
encendido por defecto (GUI o `--toggle near_tiles`); apagado, el paso no se lanza. Si la lista se
llena (65536), las que sobran se dibujan como las demás. Los proxies LOD grandes siguen el mismo camino.

### Menos píxeles por esfera (`exact_box`, `depth_first`)

Con `exact_box` el raster recorre solo los píxeles cuyo centro puede caer dentro de la esfera, más un margen
para el redondeo del rayo que depende de la resolución (`oocExactBoxPad()`). La caja se calcula en la cámara
que tienen los rayos (`rayView`), no con la matriz de vista: lejos del origen no coinciden. Con `depth_first`
cada píxel se lee antes de calcular su rayo y se salta si ya hay algo más cerca que toda la esfera. Los dos están
encendidos por defecto (GUI o `--toggle`). No cambian la imagen; ganan en escenas densas y `depth_first` pierde un poco
en las que casi no se tapan (`docs/bitacora/33-caja-exacta-y-profundidad.md`).

### Forma de los grupos lejanos (`proxies`, `ellipsoids_per_block`, `lod_area`)

Un nodo que ocupa menos de `lod_area` de la pantalla (0,005), o un bloque que no ha llegado, se dibuja con **8 elipsoides por
bloque** ajustados a sus átomos, así que un brazo fino sigue siendo fino. Con `proxies=spheres` es una esfera por bloque, como
antes. Los elipsoides (16 bytes cada uno) se calculan leyendo el archivo de bloques y, en las escenas por partes, se
guardan en `parts_ellipsoids.bin` (`docs/bitacora/38-elipsoides.md`).

### Nodos lejanos (`proxy_occlusion`)

Con `hiz_two_phase`, los nodos que se dibujan con sus proxies pasan las mismas dos fases que los bloques
(`cullProxies()`, `testRejectedProxies()`). La caja de cada nodo se agranda con lo que sobresalen sus proxies
(`OocOctreeNode::lodRadius`), porque los proxies sobresalen. Encendido por defecto (GUI o `--toggle`); en escenas con menos
de 4096 nodos internos no se lanza (`docs/bitacora/32-oclusion-de-nodos-lejanos.md`).

### Métodos (`outofcore.occlusion_method`, combo "Occlusion", `--toggle occlusion=<nombre>`)

| Método | Qué hace | Exacto con la cámara en movimiento |
|---|---|---|
| `none` | dibuja todo lo que está en la vista | sí |
| `hiz` | prueba contra la profundidad del frame anterior | no: lo que se destapa aparece un frame tarde |
| `hiz_two_phase` (por defecto) | como `hiz`, y repite la prueba a los rechazados con la profundidad de este frame | sí |
| `hiz_probabilistic`, `probabilistic`, `probabilistic_overlap` | estiman la visibilidad por densidad; no son conservadores | no |

Cambiar de método no reconstruye el renderer ni gasta nada en los que no se usan.

## Streaming: qué se lee primero

* **Prioridades** (`stream_priorities`): se piden primero los bloques que más pantalla ocupan y, si no
  caben todos, se conservan solo los mejores.
* **Precarga** (`prefetch`): cada 2 frames un hilo aparte extrapola la cámara 12 frames, recorre la jerarquía y
  pide los bloques que faltarán. Solo usa el espacio que dejan los pedidos normales y slots libres o
  sin usar desde hace 60 frames.
* **Alrededor de la vista** (`prefetch_around`): pide también lo que queda en el sentido del giro o, si
  la cámara no gira, justo fuera de la imagen, un lado cada vez.
* **Relleno** (`stand_ins`): mientras un bloque no llega se dibuja su forma aproximada, con el
  bit 63 de la palabra de visibilidad encendido. Así queda detrás de cualquier átomo real, y el Hi-Z la toma por vacío.
* **Carga inicial** (`outofcore.preload`, apagada por defecto): llena el pool antes del primer frame.

Todas menos la última están encendidas por defecto y se cambian en la GUI o con `--toggle`.

## Cámara quieta y LOD

Con la cámara quieta (misma matriz de vista y proyección, mismo umbral de
visibilidad) se reutiliza el resultado de culling del frame anterior: la lista de
bloques filtrados y los proxies LOD siguen en el device. Con HiZ esto empieza solo
cuando la lista es definitiva: ya no faltan bloques por cargar y dos frames seguidos
de esta vista dieron el mismo número de bloques. Antes se congelaba en el segundo
frame, con la profundidad todavía incompleta, y se dibujaban bloques tapados
mientras la cámara siguiera quieta. El número de proxies LOD
se recuerda en el host junto con la cota de bloques. (Antes ese número se ponía
a 0 en esos frames y los átomos LOD desaparecían; el rasterizado de LOD dependía
de un contador local al frame que solo se calculaba en la rama de culling
completo.) Los bloques que faltan se siguen pidiendo cada frame, así que los que
llegan por streaming aparecen aunque la cámara no se mueva.

## Occlusion probabilístico

Hay dos implementaciones:

- **`launchProbabilisticOcclusion`**: Un solo thread con la recurrencia secuencial v_c = (1-D_c)*v_{c-1}. Simple y eficiente para listas moderadas.
- **`launchProbabilisticOcclusionDynamicParallelism`**: Usa *dynamic parallelism*: un kernel padre lanza kernels hijos por chunk. Cada hijo procesa un chunk de ~64 bloques. Los hijos se ejecutan secuencialmente (mismo stream). Sirve como ejemplo de dynamic parallelism; para listas grandes, un enfoque con scan paralelo puede ser más rápido.

## Parámetros ajustables

Los siguientes parámetros están en `outofcore_types.h`:

| Parámetro                    | Valor por defecto | Descripción                           |
|------------------------------|-------------------|---------------------------------------|
| `OOC_ATOMS_PER_BLOCK`       | 512               | Átomos por bloque (granularidad)      |
| `OOC_MAX_OCTREE_DEPTH`      | 10                | Profundidad máxima del octree (solo `hierarchy: "octree"`) |
| `OOC_BLOCKS_PER_LEAF`       | 4                 | Bloques máx. por hoja antes de dividir|
| `outofcore.hierarchy`       | `"bvh"`           | `"bvh"` o `"octree"` (constructor de bloques y jerarquía) |
| `OOC_MAX_BLOCK_POOL_SLOTS`  | 2048              | Slots en el pool de GPU               |
| `OOC_MAX_REQUESTS_PER_FRAME`| 1024              | Bloques a cargar por frame máximo     |
| `OOC_VISIBILITY_THRESHOLD`  | 0.01              | Umbral de visibilidad probabilística  |
