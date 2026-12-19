# Bitácora 03: una versión con ray tracing en los RT cores (OptiX)

Rama `feat/optix-baseline`, ejecutable `cuda_optix_pipeline` (opcional). Fecha de las mediciones: 2026-12-18.
Todo lo que está en las secciones "Resultados" fue **medido**; lo que es una **interpretación o expectativa** está
marcado así, para no mezclarlo.

## 1. El problema y por qué importa

La tesis compara *rasterizadores por software* (programas en CUDA que dibujan esferas y cilindros píxel a píxel) para
mostrar moléculas muy grandes. Un revisor, o uno mismo, puede preguntar: **¿y si en lugar de rasterizar se usara
ray tracing con el hardware que las GPU modernas ya traen para eso?** Sin esa respuesta, la comparación queda coja.
Esta versión es esa referencia: *la misma escena, la misma imagen, pero la visibilidad la calcula el hardware de
ray tracing*. Así la diferencia de tiempo se debe únicamente a **cómo se encuentra qué primitiva se ve en cada píxel**.

## 2. Palabras que se usan (explicadas la primera vez)

* **Visibilidad**: saber, para cada píxel, qué esfera o cilindro es el más cercano a la cámara.
* **Rasterizar**: proyectar cada primitiva a la pantalla y rellenar los píxeles que cubre (lo que hacen las otras versiones).
* **Ray tracing (trazado de rayos)**: lanzar un rayo por cada píxel y buscar el primer objeto que toca. Aquí es un
  solo rayo primario por píxel (sin sombras ni reflejos).
* **RT core**: unidad de la GPU hecha solo para ray tracing. Recorre estructuras de aceleración y hace las pruebas
  rayo-caja y, en las GPU nuevas, algunas pruebas rayo-primitiva.
* **BVH** (jerarquía de volúmenes envolventes): árbol de cajas que permite descartar casi toda la escena sin probarla.
* **AABB**: caja alineada con los ejes (*axis-aligned bounding box*); el "volumen envolvente" de cada primitiva.
* **GAS / IAS** (en OptiX): *Geometry Acceleration Structure*, el BVH de un grupo de primitivas; *Instance Acceleration
  Structure*, un BVH de instancias (referencias, con transformación) a GAS. Aquí: un GAS de esferas y un GAS de cilindros,
  los dos bajo un IAS.
* **OptiX**: biblioteca de NVIDIA para ray tracing. Viene en el driver; las cabeceras (`optix-dev`, licencia de NVIDIA)
  se descargan al configurar, **nunca se copian al repositorio**.
* **Primitiva propia (custom)**: primitiva que OptiX no conoce; se le da solo su AABB y un programa de intersección
  nuestro. **Primitiva nativa (built-in)**: OptiX conoce su forma (esfera, curva) y la intersecta él mismo.
* **Curva lineal redonda** (*round linear curve*): un segmento con un radio en cada extremo, "barrido" por una esfera.
  Es una **cápsula**: un cilindro con extremos redondeados. En Blackwell (RTX 50) la intersección se hace en hardware
  (*linear swept sphere*, LSS).
* **Buffer de visibilidad**: una palabra de 64 bits por píxel = profundidad (32 bits altos) + id de primitiva. Los
  rasterizadores lo escriben con `atomicMin`; aquí lo escribe el rayo. Después un paso común (*resolve*) lo pinta.
* **Refit**: actualizar un BVH en el sitio cuando los objetos se movieron un poco, sin reconstruirlo.
* **Compactación**: copiar el GAS a un bloque del tamaño mínimo después de construirlo (ahorra memoria).
* **Ensanchado de lo fino** (*widening*): los rasterizadores agrandan el radio de las primitivas lejanas hasta que miden
  ~1 píxel (`rc::effectiveSphereRadius/effectiveCylinderRadius`) para que no desaparezcan.

## 3. La idea

```
rayo por píxel ──> OptiX (RT cores) ──> palabra de 64 bits (profundidad << 32 | id) ──> mismo "resolve" que el binning
```

El rasterizador de *tile binning* tiene dos etapas: visibilidad (buscar la primitiva) y resolve (calcular el color).
Se reutiliza el *resolve* (el mismo código `rc::resolvePixel`), y solo se cambia la etapa de visibilidad. Las
intersecciones "propias" llaman a las **mismas funciones** que los rasterizadores (`kernels/common/raycast.cuh`), así que
si el tiempo cambia, es por la búsqueda de candidatos y no por la matemática.

Dos interruptores independientes, en tiempo de ejecución (checkbox, `--builtin-spheres`, `--builtin-cylinders`,
`RS_BUILTIN_SPHERES=1`, `RS_BUILTIN_CYLINDERS=1`); cambiarlos reconstruye las estructuras:

| | propio (por defecto) | nativo |
|---|---|---|
| esferas | cajas + `rc::intersectSphere` | esferas de OptiX |
| cilindros | cajas + `rc::intersectCylinder[Capped]` | curvas lineales redondas (cápsulas) |

## 4. Cómo funciona, paso a paso

1. **Carga** (`OptixRenderer::setScene`): sube esferas, cilindros y colores a la GPU y llama a `OptixTracer::build`.
2. **Construcción** (`optix_tracer.cpp`, `make`): para cada tipo de primitiva
   * propio: un kernel (`kernels/optix/bounds.cu`) calcula una AABB por primitiva (la del cilindro es la caja exacta de
     sus dos discos); se construye un GAS con esas cajas;
   * nativo, esferas: se pasa el buffer de esferas tal cual (centro y radio son los 4 floats de un `vec4`);
   * nativo, cilindros: un kernel arma 2 vértices `(x,y,z,radio)` por cilindro y un índice de segmento; GAS de curvas
     `ROUND_LINEAR`.
   Cada GAS se construye con `PREFER_FAST_TRACE` y se compacta. Luego un IAS con dos instancias; la **máscara de
   visibilidad** de cada instancia (1 esferas, 2 cilindros) permite apagar un tipo desde el rayo sin tocar nada.
3. **Cuadro** (`render`): sube la cámara, `optixLaunch` (un rayo por píxel; el *closest hit* escribe la palabra de
   visibilidad), y luego el *resolve* propio de este ejecutable (`kernels/optix/resolve.cu`), que es el del binning con la
   cámara pasada por valor y con la indicación de qué primitivas fueron nativas.
4. **Resolve de golpe nativo**: el resolve reconstruye el golpe de forma analítica. Con curvas el golpe puede estar en la
   parte redonda, **fuera del tubo**; si se reconstruyera como cilindro se sombrearía mal. Por eso se añadió
   `rc::intersectCapsule` (la entrada más cercana entre el tubo y las dos esferas de los extremos) y `rc::NativeHits`:
   con primitivas nativas se usa el **radio real** (OptiX no ensancha) y la cápsula. Para los rasterizadores los
   valores por defecto no cambian nada.
5. **Actualizar esferas** (`updateSpheres`, reproducción de trayectorias): la primera llamada reconstruye con
   `ALLOW_UPDATE` (las estructuras crecen); las siguientes hacen *refit* en el sitio, también del IAS. Apagado, no cuesta
   nada.
6. **Informe**: una línea en el log por construcción con tiempo, bytes finales y pico (ver sección 7).
7. `RS_STAGE_TIMES=N` imprime el tiempo de GPU de la etapa de visibilidad (también en el binning, ver abajo).

## 5. Qué se probó y se descartó (y por qué)

* **Primera implementación sin compilar** (commit "WIP" previo). Compiló a la primera, pero con la validación de OptiX
  (`RS_OPTIX_VALIDATION=1`, modo ALL) apareció que **todas** las cajas de los cilindros propios eran degeneradas: el kernel
  que las calculaba producía NaN (se imprimieron las cajas desde el host). Con `glm::min/max` sobre `vec3` en el
  dispositivo salían NaN en esta compilación (`--use_fast_math`); se reescribió con `fminf/fmaxf` escalares. La causa
  exacta dentro de GLM **no se investigó**. Efecto visible antes de arreglarlo: sin cilindros en la imagen (6 % de píxeles
  distintos en `loaded_1aga`). Después: 0.000 % en el pose 0.
* **Ensanchado de lo fino en primitivas nativas**: no existe en OptiX, y no se imitó (sería reconstruir la estructura en
  cada cuadro). Las cajas de las primitivas propias se construyen con el radio real. Ver el experimento de la sección 7.6:
  en los poses medidos el ensanchado nunca se activa.
* **`cylinder_caps` con curvas**: `OPTIX_CURVE_ENDCAP_ON` *no es válido para curvas lineales* (cabecera `optix_types.h`);
  las curvas lineales solo tienen extremos redondos. No hay alternativa: la opción no hace nada en ese modo (documentado
  en el README y en la interfaz).
* **Resolve propio en vez de modificar el del binning**: el resolve del binning (`kernels/hybrid_binning/resolve.cu`) no se
  podía tocar; se hizo un kernel de 40 líneas en `kernels/optix/` que llama a la **misma función compartida**. El código
  de sombreado no está duplicado; solo el kernel contenedor.
* **Compactación + actualización**: se probó que se pueden combinar (`ALLOW_COMPACTION | ALLOW_UPDATE`) y el refit sobre
  la estructura compactada pasa la validación de OptiX sin errores.
* **Prueba de hardware de las curvas**: no existe una consulta de API que diga "esto va en hardware". Solo se puede
  inferir por tiempos (sección 7.3). Que las curvas lineales y las esferas se aceleran en Blackwell es información de
  NVIDIA (OptiX 9.0/9.1), **no verificada aquí**.
* **Banco de bloques**: ver sección 7.7. Al construir muchos GAS seguidos OptiX falló con *"Failed to query command list
  event"* si se encolaban más de ~64 construcciones sin sincronizar; se sincroniza cada 32.

## 6. Cómo se midió

* Máquina: AMD Ryzen 5 5600X, NVIDIA GeForce RTX 5070 Ti (Blackwell), driver 610.88, Windows 10, CUDA 13.3, MSVC 14.41,
  OptiX 9.1.0 (cabeceras `optix-dev` v9.1.0). Otro trabajador compilaba en la misma máquina durante las mediciones:
  carga de CPU mediana 63 % (máx. 100 %) en las 100 corridas de tiempos; por eso se hicieron 5 pasadas intercaladas y se
  informa la mediana de las medianas (la primera pasada tuvo valores atípicos en varios casos, de ahí no usar la media).
* Escenas: `package_552k` (552,008 esferas, 519,767 cilindros, una rejilla) y `loaded_1aga` (molécula 1AGA, 126 esferas y
  142 cilindros), en `verification/configs`. Poses de la cámara: 0 (dentro de la rejilla), 195 (órbita más externa), -1
  (la esquina lejana).
* Tiempos: `verification/run_one.ps1` (toma el candado de la GPU), 480 cuadros medidos tras 60 de calentamiento, 1024×1024,
  vsync apagado, trayectoria determinista. `RS_STAGE_TIMES=480` da el tiempo de GPU (eventos CUDA) de la etapa de
  visibilidad. Ojo: la etapa de visibilidad del **binning incluye una sincronización con el host** (limpia, clasifica,
  ordena con CUB y rasteriza); la de OptiX es solo el `optixLaunch`.
* Imágenes: capturas sin interfaz en los 3 poses; un píxel "difiere" si algún canal cambia en más de 8/255
  (como `compare.py`). "Silueta" = fondo/no fondo distinto; "color" = píxeles en primer plano en ambas y canal distinto en
  más de 16.
* Para reproducir (desde la raíz del repositorio; los scripts están en `docs/bitacora/03-optix-material/`):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Targets cuda_hybrid_binning_pipeline -Optix -Jobs 8
powershell -NoProfile -ExecutionPolicy Bypass -File docs/bitacora/03-optix-material/run_perf.ps1 -First 1 -Passes 5   # tiempos
python -I docs/bitacora/03-optix-material/frame_times.py out/perf                                                   # tabla
powershell -NoProfile -ExecutionPolicy Bypass -File docs/bitacora/03-optix-material/run_pics.ps1                    # imágenes
python -I docs/bitacora/03-optix-material/picture_diff.py out/pics
powershell -NoProfile -ExecutionPolicy Bypass -File docs/bitacora/03-optix-material/run_toggles.ps1                 # interruptores
python -I docs/bitacora/03-optix-material/toggle_diff.py
powershell -NoProfile -ExecutionPolicy Bypass -File docs/bitacora/03-optix-material/run_free_ends.ps1              # extremos libres
```
  Validación: `RS_OPTIX_VALIDATION=1` con `run_one.ps1` (probado en los 4 modos × 2 escenas, sin errores ni avisos
  después de arreglar las cajas). Banco de bloques: `build_block_bench.ps1 -OptixInclude <carpeta con optix.h>` y
  ejecutar `block_bench.exe` (es un programa desechable; el código está en la misma carpeta).

## 7. Resultados (medidos)

### 7.1 Imágenes contra el binning (`results/picture_diff.md`)

% de píxeles distintos respecto de `cuda_hybrid_binning_pipeline`, mismo pose. `propio` = cajas propias; `esferas nat.` =
esferas de OptiX y cilindros propios; `curvas` = esferas propias y curvas; `ambos` = nativo ambos.

| config | pose | propio | esferas nat. | curvas | ambos |
|---|---|---|---|---|---|
| package_552k | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| package_552k | 195 | 0.196 | 0.258 | 0.197 | 0.259 |
| package_552k | -1 | 0.335 | 0.436 | 0.383 | 0.449 |
| loaded_1aga | 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| loaded_1aga | 195 | 0.007 | 0.009 | 0.010 | 0.010 |
| loaded_1aga | -1 | 0.004 | 0.005 | 0.008 | 0.009 |

La silueta (fondo/no fondo) difiere en ≤ 0.007 % en todos los casos. De los píxeles que difieren en `package_552k`
(poses 195 y -1) entre el 69 % y el 91 % son píxeles donde un lado muestra un átomo y el otro un enlace (clasificación
por color: rojo / no rojo). **Interpretación (no probada):** son empates de profundidad en las curvas de contacto
átomo-enlace, donde el rasterizador (profundidad en vista, `atomicMin`) y el rayo (distancia `t`) redondean distinto.
Se miró la imagen de diferencias: son píxeles sueltos repartidos por toda la figura, sin zonas.

### 7.2 Interruptores (`results/toggle_diff.md`)

`--toggle spheres` apaga las esferas (quedan cilindros); `--toggle cylinders` apaga los cilindros; `--toggle
cylinder_caps` activa las tapas. Se compararon los tres con el binning con el mismo interruptor. Todos funcionan en los
cuatro modos de OptiX (la imagen cambia como en el binning). % de píxeles distintos contra el binning con el mismo interruptor:

* Solo esferas (`--toggle cylinders`): 0.000–0.374 % en todos los modos y poses.
* Con tapas (`--toggle cylinder_caps`): 0.000–0.444 %; con curvas no hacen nada (el valor es el mismo que sin tapas).
* Solo cilindros (`--toggle spheres`): `loaded_1aga` 0.000–0.008 % en modo propio y con esferas nativas, y 0.45–0.74 % con
  curvas (sin átomos, los extremos redondos de las cápsulas se ven); `package_552k` pose 0: 0.08–0.09 %; pose -1: 1.4 % (propio)
  y 3.4 % (curvas); pose 195: **8.6–8.9 % en los cuatro modos, incluido el propio**: el patrón de enlaces finísimos produce
  un moiré y todos sus píxeles son borde. Se investigó después:
  **el error era del binning**, que cortaba el borde de los enlaces pequeños (el OpenGL estándar coincide con OptiX).
  Con el arreglo (PR #24, entrada 07 de la bitácora) la diferencia en el pose 195 baja de 8.64 % a 0.73 %.
Que `cylinder_caps` cambia la imagen en
el modo propio se comprobó en `free_ends` (7.4); en las escenas normales los discos quedan dentro de los átomos y no
se ven.

### 7.3 Tiempos (`results/frame_times.md`)

Cuadro = tiempo entre dos cuadros presentados; las columnas son mediana, media y p95 (ms), cada una como mediana de 5 pasadas
intercaladas. Visibilidad = tiempo de GPU de la etapa (mediana, media y p95 de la misma forma).

| escena | variante | cuadro mediana | media | p95 | visibilidad mediana | media | p95 |
|---|---|---|---|---|---|---|---|
| package_552k, esferas+cilindros | binning | 2.182 | 2.229 | 3.316 | 2.163 | 2.203 | 3.293 |
| | OptiX propio | 0.650 | 0.683 | 1.046 | 0.292 | 0.310 | 0.502 |
| | OptiX esferas nativas | 0.554 | 0.577 | 0.804 | 0.192 | 0.204 | 0.337 |
| | OptiX esferas+curvas nativas | 0.527 | 0.549 | 0.734 | 0.169 | 0.179 | 0.277 |
| | OptiX propio + curvas | 0.653 | 0.675 | 0.998 | 0.301 | 0.305 | 0.461 |
| package_552k, solo esferas | binning | 1.433 | 1.464 | 2.152 | 1.422 | 1.441 | 2.076 |
| | OptiX propio | 0.582 | 0.609 | 0.832 | 0.228 | 0.237 | 0.350 |
| | OptiX esferas nativas | 0.465 | 0.488 | 0.657 | 0.117 | 0.122 | 0.204 |
| loaded_1aga, esferas+cilindros | binning | 0.651 | 0.726 | 1.038 | 0.619 | 0.682 | 1.042 |
| | OptiX propio | 0.459 | 0.484 | 0.665 | 0.107 | 0.121 | 0.211 |
| | OptiX esferas nativas | 0.455 | 0.484 | 0.720 | 0.105 | 0.115 | 0.217 |
| | OptiX esferas+curvas nativas | 0.438 | 0.470 | 0.684 | 0.082 | 0.092 | 0.154 |
| loaded_1aga, solo esferas | binning | 0.420 | 0.458 | 0.673 | 0.368 | 0.390 | 0.567 |
| | OptiX propio | 0.417 | 0.451 | 0.607 | 0.069 | 0.078 | 0.117 |
| | OptiX esferas nativas | 0.404 | 0.436 | 0.587 | 0.058 | 0.065 | 0.069 |

La tabla completa (también "solo esferas" con curvas, y las medianas de cada pasada para ver el ruido) está en
`results/frame_times.md`. Notas de honestidad:

* En `loaded_1aga` el cuadro completo no separa las variantes (≈0.40–0.46 ms): la etapa de visibilidad es solo
  0.06–0.1 ms y el resto (resolve, presentación en OpenGL) pesa más. Los 126 átomos no son una prueba de ray tracing.
* En la primera pasada varios casos de OptiX salieron 3–5 veces más lentos (por ejemplo 2.394 ms contra 0.650 ms); se
  atribuye a la carga de la máquina, pero **no se verificó**. Por eso se usa la mediana de las pasadas.
* **Interpretación:** en `package_552k` el ray tracing propio ya es ~7× más rápido que el binning en la etapa de
  visibilidad (0.29 contra 2.16 ms) y las esferas nativas casi duplican la velocidad de las propias (0.117 contra 0.228 ms
  con solo esferas), consistente con intersección en hardware. Las **curvas no ayudan de forma clara**: el costo de
  añadir cilindros a esferas propias es 0.064 ms con cilindros propios y 0.073 ms con curvas; con esferas nativas 0.075 ms
  contra 0.052 ms. Con una sola escena de rejilla y estas variaciones no se puede afirmar una mejora.
* Sobre la justicia: el binning paga limpiar, clasificar, ordenar y una sincronización con el host; el ray tracing no
  tiene esas etapas pero su estructura de aceleración se construye antes (7.5). Con la cámara quieta no se reconstruye
  nada; con átomos moviéndose habría que sumar el *refit* (7.5) a cada cuadro.

### 7.4 Extremos libres: cápsula contra cilindro (`results/free_ends.md`)

En las escenas normales los extremos de los enlaces quedan dentro de los átomos, por eso curvas y cilindros dan casi la
misma imagen (tabla 7.1: ≤ 0.010 % en `loaded_1aga`). Para ver los extremos se usó `verification/configs/free_ends.json`
(`loaded_1aga` con cilindros de radio 0.8, más gruesos que los átomos). % de píxeles distintos:

| pose | binning contra propio, sin tapas | con tapas | binning sin tapas contra con tapas | propio sin contra con | curvas contra binning sin tapas | curvas contra binning con tapas |
|---|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 5.524 | 5.524 | 11.190 | 10.887 |
| 195 | 0.002 | 0.002 | 3.869 | 3.869 | 7.060 | 6.828 |
| -1 | 0.014 | 0.001 | 3.666 | 3.652 | 6.443 | 6.216 |

El modo propio coincide con el binning con y sin tapas (≤ 0.014 %), las tapas cambian 3.7–5.5 % de los píxeles, y las
curvas (cápsulas) difieren 6–11 % de los cilindros, como se esperaba. La imagen `results/free_ends_custom_caps_vs_curves.png`
(izquierda propio con tapas, derecha curvas, pose 195, recorte) muestra que el sombreado de la parte redonda es continuo
y coincide con lo que se golpeó: no hay manchas ni píxeles negros (la reconstrucción de la cápsula funciona).

### 7.5 Construcción, bytes y costo de actualizar (`results/update_refit.md`)

`package_552k`, 3 corridas (acuerdan a ±1 ms). "Estructuras" = bytes que quedan tras compactar (GAS esferas + GAS
cilindros + IAS); "pico" = máximo de memoria de GPU tomada desde el inicio de la construcción (con `cudaMemGetInfo`, granularidad
de 2 MB, incluye cajas/vértices de entrada y memoria temporal).

| modo | 1ª construcción ms | estructuras MB | pico MB | reconstruir permitiendo actualizar ms | estructuras MB | refit ms |
|---|---|---|---|---|---|---|
| esferas propias, cilindros propios | 12.7–13.0 | 24.6 | 98 | 6.4–6.9 | 33.0 | 2.3–2.4 |
| esferas nativas, cilindros propios | 13.1–14.0 | 24.8 | 98 | 6.7–7.1 | 43.4 | 1.3–1.5 |
| esferas propias, curvas | 13.4–14.7 | 25.5 | 100 | 7.7–7.9 | 52.1 | 1.9–2.0 |
| esferas y curvas nativas | 13.1–13.7 | 25.7 | 100 | 7.4–8.2 | 62.5 | 1.1–1.2 |

La primera construcción incluye ~5 ms de arranque perezoso de OptiX (se ve en la columna "instancias" del log); la
segunda es la construcción "caliente". **Permitir actualizaciones agranda las estructuras** (las curvas pasan de 13 a 35 MB, las
esferas nativas de 12.6 a 27 MB), por eso solo se activa en la primera llamada a `updateSpheres`. El *refit* es 3–6
veces más barato que reconstruir. `loaded_1aga` (126 esferas) construye en ≈ 1–2 ms tras el arranque.

### 7.6 Ensanchado de lo fino (`results/widening.md`)

Experimento (parche `widening_experiment.patch`, **no incluido en el código**): las cajas propias se construyen con el radio
ensanchado para la cámara de cada pose. En cada reconstrucción se contó cuántas primitivas tienen un radio ensanchado mayor
que el real: **0 esferas y 0 cilindros en las 13 reconstrucciones de cada escena** (poses 0, 195, -1 y los cuadros
intermedios), y las imágenes con y sin cajas ensanchadas difieren 0.000 % en los 18 casos. Conclusión **para estos poses y
escenas**: la falta de ensanchado no explica las diferencias de 7.1; el efecto no se pudo medir porque nunca se activa.
No se midió una cámara más lejana; **no se sabe** qué pasaría con átomos de menos de un píxel (que es justo lo que el
ensanchado resuelve). La diferencia de 0.06–0.1 puntos entre propio y esferas nativas (7.1) es entonces numérica
(la prueba de hardware redondea distinto), no de ensanchado.

### 7.7 Para el paso siguiente (out-of-core con ray tracing): bloques de 512 átomos (`results/block_bench.md`)

Programa desechable `block_bench.cpp`: GAS de exactamente 512 esferas (átomos al azar en un cubo de 20 Å, radios 1.2–1.9),
construidas una tras otra en un solo stream con la misma memoria temporal; mediana de 5 repeticiones; tiempos de GPU con
eventos. Esferas nativas, `PREFER_FAST_TRACE`:

| GAS | compactar | tiempo total GPU ms | µs por GAS | KB por GAS antes / final | temporal KB |
|---|---|---|---|---|---|
| 1 | no | 0.138 | 138 | 41.8 / 41.8 | 20.0 |
| 64 | no | 8.6 | 135 | 41.8 / 41.8 | 20.0 |
| 256 | no | 36.0 | 141 | 41.8 / 41.8 | 20.0 |
| 1024 | no | 144.5 | 141 | 41.8 / 41.8 | 20.0 |
| 1024 | sí | 149.3 + 20.2 compactando | 146 + 20 | 42.0 / 19.7 | 20.0 |

(Con cajas propias: 115–130 µs por GAS y 20.5 → 13.0 KB tras compactar; con `PREFER_FAST_BUILD`: 103–135 µs según el modo.) El costo es
casi constante por GAS (~0.13 ms) y **no baja con el lote**: a 512 átomos manda el costo fijo de cada construcción, no el
número de esferas. Construir 1024 bloques son ~145 ms, ~19.7 KB cada uno compactado (20 MB en total). Un IAS sobre esos 1024 GAS:

| instancias | tiempo GPU ms | salida KB | temporal KB |
|---|---|---|---|
| 1000 | 0.103 | 296 (FAST_TRACE) / 171 (FAST_BUILD) | 108 / 82 |
| 5000 | 0.128 | 1474 / 849 | 536 / 404 |

Es decir, reconstruir el IAS por cuadro es barato (0.1 ms para 5000 instancias); lo caro serían las construcciones de GAS
de bloques nuevos. La tabla completa (ambas banderas, esferas nativas y propias) está en `results/block_bench.md`. Ojo: estas
medidas son de un programa aparte, con esferas al azar, no de la escena real.

## 8. Qué significa (interpretación)

* El hardware de ray tracing resuelve la visibilidad de 1M de primitivas en ~0.2–0.3 ms, entre 7 y 13 veces menos que
  el binning (2.16 ms contra 0.29 con primitivas propias y 0.17 con nativas, en `package_552k`) de esta tesis, con este diseño de un rayo por píxel. Esto no dice nada de escenas que no caben en memoria,
  de sombras ni de varios rayos por píxel.
* Las primitivas nativas valen la pena para las esferas; para los cilindros no se pudo demostrar y, además, cambian la
  imagen (cápsulas).
* El costo de construir/actualizar las estructuras (7.5) es el punto débil de este enfoque si la escena se mueve cada cuadro;
  con una escena quieta es una constante inicial de ~13 ms.

## 9. Límites

* Una sola GPU, un solo driver, una sola máquina; mediciones con la CPU ocupada por otra tarea.
* Dos escenas; una de ellas (1AGA) es muy pequeña. Tres poses para las imágenes.
* Solo rayos primarios; el binning dibuja puntos de reserva para primitivas de menos de un píxel (`kPointBit`) y OptiX no.
* Las curvas son cápsulas (extremos redondos, sin tapas planas); la cámara dentro de una primitiva no se probó.
* Los tiempos de construcción incluyen el arranque perezoso de OptiX en la primera construcción.
* El tiempo "de cuadro" incluye presentación en OpenGL; sirve para comparar entre variantes, no es tiempo de ray tracing.

## 10. Preguntas abiertas

* ¿Se mantiene la ventaja de OptiX con átomos de menos de un píxel (cámara muy lejana) y con el ensanchado imitado?
* ¿Las curvas se aceleran de verdad en hardware? Con la escena actual el costo de los cilindros es demasiado pequeño para
  distinguirlo; haría falta una escena con muchos más cilindros que esferas.
* ¿Cuánto cuesta el *refit* por cuadro en trayectorias reales y cómo se compara con la ordenación del binning?
* ¿Cuál es la causa exacta de los píxeles distintos átomo/enlace en 7.1 (empates de profundidad)? Se podría comprobar
  forzando el desempate por índice.
* Para out-of-core: ¿conviene un GAS por bloque (≈0.14 ms cada uno al construir, ≈20 KB) o reconstruir un GAS grande?

## 11. Archivos

`executables/cuda_optix/`, `kernels/optix/`, `kernels/common/raycast.cuh` (cápsula), `include/utils/parallel/gpu_stage_timer.h`,
`verification/` (el ejecutable se registra, y se omite si no está compilado), y `docs/bitacora/03-optix-material/`
(scripts, banco de bloques, parche del experimento y resultados en bruto en `results/`).
