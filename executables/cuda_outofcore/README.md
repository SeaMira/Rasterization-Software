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
│  Átomos ──→ Morton codes ──→ Sort ──→ Bloques (~512)    │
│         ──→ Block file (.bin) ──→ Octree reducido       │
└──────────────────────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│  POR FRAME                                               │
│                                                          │
│  1. GPU: Frustum culling BFS sobre octree               │
│     → Lista de block IDs visibles                        │
│                                                          │
│  2. GPU: Ordenar por profundidad (CUB radix sort)        │
│     → Calcular profundidad + área proyectada             │
│                                                          │
│  3. GPU: Occlusion (probabilístico / HiZ)                │
│     v_c = (1 - D_c) · v_{c-1}, filtrar v_c < umbral     │
│     → Lista filtrada de block IDs                        │
│                                                          │
│  4. Hilo de E/S + copy stream (en paralelo, sin esperar) │
│     → Los bloques leídos del disco se suben al pool      │
│     → El render stream espera solo ese evento y publica  │
│       los cambios del slot map                           │
│                                                          │
│  5. GPU: Generar requests (bloques no en pool)           │
│     → Construir lista activa de átomos                   │
│     → Rasterizar esferas con ray-sphere intersection     │
│                                                          │
│  6. CPU: refrescar LRU con la lista visible y encolar    │
│     los requests en el hilo de E/S (llegan a tiempo      │
│     para el frame siguiente)                             │
└──────────────────────────────────────────────────────────┘
```

## Estructura de archivos

```
include/outofcore/
  outofcore_types.h      – Tipos compartidos (nodos, bloques, constantes)
  morton.h               – Codificación Morton 3D (CPU + device)
  block_file_io.h        – Lectura/escritura del archivo de bloques
  octree_builder.h       – Construcción del octree reducido
  preprocessor.h         – Pipeline de preprocesamiento completo
  async_block_loader.h   – Hilo de E/S + anillo de staging pinned
  streaming_manager.h    – LRU, copy stream y eventos

src/outofcore/
  block_file_io.cpp      – Implementación de I/O binario
  octree_builder.cpp     – Construcción recursiva del octree
  preprocessor.cpp       – Morton sort → bloques → octree
  async_block_loader.cpp – Lectura de disco en un hilo dedicado
  streaming_manager.cpp  – Gestión del pool con LRU

kernels/outofcore/
  outofcore_kernels.cu   – Kernels: frustum cull, depth/area, occlusion,
                           requests, lista activa
  screen_clear_ooc.cu    – Limpieza de pantalla
  sphere_raster_ooc.cu   – Rasterización de esferas (ray-sphere)

executables/cuda_outofcore/
  outofcore_pipeline.cpp – Ejecutable principal (render loop)
  CMakeLists.txt         – Target de CMake
```

## Formato del archivo de bloques

```
[OocBlockFileHeader]
  magic        (uint64)  – 0x4F4F43424C4B4454 ("OOCBLKDT")
  numBlocks    (uint32)
  atomsPerBlock(uint32)
  sceneMin     (vec3 + pad)
  sceneMax     (vec3 + pad)

[Block 0]
  aabbMin    (vec3)
  aabbMax    (vec3)
  atomCount  (uint32)
  atoms[atomCount] (vec4 cada uno: x, y, z, radius)

[Block 1]
  ...
```

## Compilación

```bash
cmake -B build -DBUILD_CUDA_VERSION=ON
cmake --build build --target cuda_outofcore_pipeline
```

## Modo verbose (construcción del octree paso a paso)

Para observar la construcción del octree durante el preprocesamiento, ejecuta con `-v` o `--verbose`:

```bash
./cuda_outofcore_pipeline -v
# En Windows: cuda_outofcore_pipeline.exe -v
```

### Visual Studio

1. Clic derecho en el proyecto **cuda_outofcore_pipeline** → **Propiedades**
2. **Configuración** → **Depuración** → **Argumentos de comando**
3. Escribe `-v` en el campo
4. Ejecuta con F5 (depuración) o Ctrl+F5 (sin depurador)

La salida se verá en la ventana de consola al iniciar la aplicación.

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
| `atomicMin`              | device built-in      | Depth buffer atómico                   |
| `surf2Dwrite`            | `surface_functions.h`| Escritura a surface object (textura)   |

## Streaming asíncrono

El frame de render nunca espera al disco.

1. **Hilo de E/S** (`AsyncBlockLoader`): lee los bloques pedidos directamente a
   un anillo de staging pinned (`cudaHostAlloc`, `2 × max_requests_per_frame`
   chunks). Cada frame los requests nuevos reemplazan a los que aún no han
   empezado, así que no se lee lo que ya dejó de ser visible.
2. **Copy stream**: `beginUploads()` copia en una sola transferencia los bloques
   terminados al staging de la GPU y un kernel de scatter los reparte a sus
   slots. Se lanza justo después del culling, así que solapa con el sort y la
   oclusión.
3. **Evento**: `publishUploads()` hace que el render stream espere únicamente
   ese evento y aplica en un kernel las actualizaciones del slot map
   (evicciones y nuevas asignaciones).
4. Un bloque que no está en el slot map simplemente no se dibuja ese frame.

### Seguridad de los slots (LRU)

Un solo pool basta (ya no hay doble buffer ni copia de deltas): un slot solo se
reasigna si su bloque **no estaba en la lista visible del último frame
completado**. Los kernels de ese frame ya terminaron (sync de fin de frame) y
los del siguiente se ejecutan después de `publishUploads()`, de modo que
ningún kernel lee un slot mientras se sobrescribe. Si todos los slots estaban
en uso, el bloque recién leído se descarta (`dropped` en las estadísticas) y se
volverá a pedir.

## Sincronizaciones host por frame

| Sync | Dónde | Por qué se mantiene |
|------|-------|---------------------|
| 1 | Tras el BFS del octree | Los contadores de bloques visibles y de átomos LOD dimensionan el radix sort y los lanzamientos siguientes. Se leen juntos en una sola espera. |
| 2 | Fin de frame | La textura de salida permanece mapeada para CUDA; los kernels deben haber terminado antes de que GL la lea. Aquí se consumen sin espera extra las lecturas del frame (lista visible, requests, estadísticas). |

Todo lo demás es asíncrono: el número de bloques filtrados se lee en el device
(`if (idx >= *d_filteredCount) return;`), la lista activa tiene un layout fijo
(`blockBound × atomsPerBlock`, las entradas no usadas son átomos de radio 0
detrás de la cámara que el rasterizador descarta en su primer test), la lista
de requests no necesita `sort+unique` (cada bloque pertenece a una sola hoja, no
hay duplicados) y la oclusión HiZ+probabilística usa un flag por bloque en vez
de compactar, ordenar y leer el número de supervivientes. El ordenamiento por
profundidad usa `cub::DeviceRadixSort` con memoria temporal preasignada, sin
`cudaMalloc`/`cudaFree` por frame. El `cudaDeviceSynchronize` que queda está
antes del bucle (solo para que `cudaMemGetInfo` vea todas las reservas).

## Occlusion probabilístico

Hay dos implementaciones:

- **`launchProbabilisticOcclusion`**: Un solo thread con la recurrencia secuencial v_c = (1-D_c)*v_{c-1}. Simple y eficiente para listas moderadas.
- **`launchProbabilisticOcclusionDynamicParallelism`**: Usa *dynamic parallelism*: un kernel padre lanza kernels hijos por chunk. Cada hijo procesa un chunk de ~64 bloques. Los hijos se ejecutan secuencialmente (mismo stream). Sirve como ejemplo de dynamic parallelism; para listas grandes, un enfoque con scan paralelo puede ser más rápido.

## Parámetros ajustables

Los siguientes parámetros están en `outofcore_types.h`:

| Parámetro                    | Valor por defecto | Descripción                           |
|------------------------------|-------------------|---------------------------------------|
| `OOC_ATOMS_PER_BLOCK`       | 512               | Átomos por bloque (granularidad)      |
| `OOC_MAX_OCTREE_DEPTH`      | 10                | Profundidad máxima del octree         |
| `OOC_BLOCKS_PER_LEAF`       | 4                 | Bloques máx. por hoja antes de dividir|
| `OOC_MAX_BLOCK_POOL_SLOTS`  | 2048              | Slots en el pool de GPU               |
| `OOC_MAX_REQUESTS_PER_FRAME`| 256               | Bloques a cargar por frame máximo     |
| `OOC_VISIBILITY_THRESHOLD`  | 0.01              | Umbral de visibilidad probabilística  |
