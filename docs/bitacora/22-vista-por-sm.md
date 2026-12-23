# 22. Vista por SM: qué núcleo ejecuta cada grupo

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho. Todos los números son **medidos** salvo donde se indica.
**Equipo:** RTX 5070 Ti (70 SM), controlador 610.88, Windows 10, 1024×1024, sin vsync. Escena `package_552k` (552.008 átomos,
519.767 enlaces), 60 cuadros.

## El problema

La [entrada 19](19-memoria-y-uso-de-la-gpu.md) dejó una pregunta: en fst la GPU está "ocupada al 99 %" con solo el 8 % de los
núcleos (SM) trabajando. Los sensores no dicen más, porque miden toda la GPU en medias de 200 ms. Para saber qué pasa hay que
ver cada grupo de trabajo: en qué SM corrió, cuándo empezó y cuándo terminó.

## Qué cambia

* `RS_PROFILE_SM=512`, junto a `RS_PROFILE`, graba por SM. Los compute shaders de snd, fst y std no cambian: el perfilador los
  reescribe al compilarlos (fase 3 de `rastersoft-profiler`, entrada 05 de su bitácora).
* Los 9 kernels del híbrido empiezan con `PF_SM_KERNEL();`. Esa línea solo se compila con `-DRASTER_PROFILER_SM=ON`
  (`verification/build.ps1 -ProfilerSm`); en las demás compilaciones no existe.
* `python -m rastersoft_profiler sm <carpeta>` da, por pasada, cuánto de la GPU estuvo ocupado (`busy`), cuánto más trabajó el
  SM más cargado que el promedio (`imbalance`), el tiempo típico de un grupo y su dispersión.
* `verification/check_profiler_off.py` también revisa los archivos `.cu`. Ver más abajo por qué tuvo que cambiar.

## Qué se aprendió

### fst espera a unos pocos grupos

En 25 de los 72 cuadros grabados la pasada de esferas de fst tarda entre 27 y 152 ms (mediana 70 ms). En esos cuadros:

* la GPU está ocupada un 6 % del tiempo (mediana) y el SM más cargado trabaja 15 veces más que el promedio;
* **el grupo más largo dura toda la pasada** (99,9 % de ella, mediana);
* los 5 grupos más largos suman la mitad del trabajo de los 2.157 grupos.

En el cuadro 0, el grupo 1668 ocupa el SM 54 durante 69,4 ms, mientras el SM típico trabaja 0,7 ms:

![Tiempo de trabajo de cada SM en el cuadro 0 de fst](22-material/fst_por_sm.png)

La causa está en el shader: cada hilo dibuja un átomo entero y recorre uno a uno los píxeles de su caja en pantalla
(`sphere_culling.compute`, líneas 241 a 244). Un átomo muy cerca de la cámara cubre buena parte de la pantalla y su hilo
recorre cientos de miles de píxeles, solo, mientras los otros 255 hilos del grupo y casi toda la GPU ya terminaron. Por eso los
sensores decían "ocupada" (algo corre) y "8 % de los SM" (casi nada corre).

En los otros 47 cuadros la pasada dura 1,6 ms (mediana) y ocupa el 86 % de la GPU. El problema es solo de algunas poses, pero
son las que más pesan en el tiempo total. Repartir los átomos grandes entre varios hilos o grupos lo arreglaría; no se hizo en
esta entrada.

### snd: cada tile cuesta casi lo mismo

En snd cada grupo es un tile de 16×16 píxeles. Las dos pasadas de intersección ocupan el 99 % de la GPU, con un desbalance de
1,01. Pero cada tile tarda casi lo mismo, de 1,1 a 1,6 ms en la de cilindros, haya o no algo en él:

![Costo de cada tile en la intersección de cilindros de snd](22-material/snd_costo_por_tile.png)

Cada tile lee todas las cajas de la escena en tandas y descarta las que no lo tocan (`sph_bbox_int_cull.compute`, línea 110).
El costo crece con el total de entidades, no con lo que se ve en cada tile. Es lo que el híbrido evita repartiendo antes las
entidades por tiles.

### Híbrido

| Kernel | Grupos | `busy` | Desbalance | Grupo típico | Dispersión |
|---|---|---|---|---|---|
| `tiledSphereRasterWGKernel` | 20.481 | 0,98 | 1,01 | 4,8 µs | 33 |
| `smallSphereRasterKernel` | 2.157 | 0,90 | 1,10 | 0,6 µs | 4,8 |
| `smallCylinderRasterKernel` | 2.031 | 0,93 | 1,08 | 1,0 µs | 217 |
| `expandWorkGroupsKernel` | 17 | 0,22 | 4,6 | 1,2 µs | 1,0 |
| `padPairsKernel` | 2.048 | 0,47 | 1,75 | 0,2 µs | 2,9 |
| `resolveKernel` | 4.096 | 0,84 | 1,13 | 0,7 µs | 1,5 |

Medianas por cuadro. La dispersión es el percentil 99 de un grupo sobre la mediana.

* Los kernels grandes usan bien la GPU. Sus grupos sí son muy desiguales (dispersión 33 y 217), pero hay muchos más grupos que
  SM y el reparto lo compensa.
* `expandWorkGroupsKernel` lanza solo 17 grupos: usa 17 de 70 SM. Dura 1,3 µs, así que no importa hoy.
* `padPairsKernel` ocupa la mitad de la GPU: sus grupos duran 0,2 µs y la GPU tarda más en repartirlos que en ejecutarlos.

### std

Las dos pasadas de culling ocupan el 96 % de la GPU, con desbalance 1,03. Sus shaders de vértices y fragmentos no se ven por SM.

## Pruebas

| Prueba | Resultado |
|---|---|
| Cada grupo aparece una sola vez | Sí, en snd, fst, std y el híbrido, en todos los dispatches y lanzamientos de los 60 cuadros |
| Se ven los 70 SM con carga completa | Sí, en todas las pasadas grandes |
| La imagen no cambia | 31 de 33 capturas idénticas a las de la compilación sin perfilador. Las otras 2 son de std, con 25 a 37 píxeles distintos, el ruido que std ya tenía |
| Apagado no deja rastro | `check_profiler_off.py`: 93 marcas en 20 archivos sin rastro |
| La matriz de regresión | Sin ejecuciones fallidas en los tres modos (apagado, grabando, grabando por SM) e imágenes iguales, salvo la diferencia ya conocida de `ooc_evict` frente a la base antigua. Dos avisos de tiempo en escenas diminutas (snd con 1aga apagado, seq con `package_default` grabando) eran ruido: repetidos, quedan dentro del margen. Grabando por SM, la matriz marcó tres casos de la molécula pequeña (1aga, cuadros de 0,2 a 0,7 ms) como hasta 2,4 veces más lentos. Repetidos dos veces de forma alternada no se repite: híbrido 0,64 y 0,63 ms sin SM, 0,73 y 0,65 ms con SM; snd 0,30 sin SM y 0,23 con SM. En cuadros tan cortos el ruido entre ejecuciones llega al 50 % |

### El costo de medir (3 ejecuciones alternadas, tiempo de GPU)

| Pasada | Sin SM | Con SM | Cambio | Ruido |
|---|---|---|---|---|
| snd, intersección de cilindros | 28,07 ms | 28,23 ms | +0,6 % | 0,1 % |
| snd, intersección de esferas | 11,14 ms | 11,15 ms | +0,1 % | 0,5 % |
| fst, esferas | 2,51 ms | 2,50 ms | −0,6 % | 1,1 % |
| std, culling de esferas | 10,1 µs | 10,4 µs | +2,8 % | 0,3 % |
| snd, limpieza | 6,6 µs | 11,2 µs | +70 % | 2,7 % |
| híbrido, `resolveKernel` | 11,8 µs | 18,8 µs | +59 % | 1 % |
| híbrido, `padPairsKernel` | 4,7 µs | 9,2 µs | +96 % | 5 % |
| **Cuadro de snd** | 39,8 ms | 40,0 ms | +0,6 % | 0,2 % |
| **Cuadro del híbrido** | 2,06 ms | 2,14 ms | +3,8 % | 1,7 % |

Las pasadas largas casi no cambian; las de pocos microsegundos casi duplican su tiempo. **Los tiempos se toman de otra
ejecución, sin `RS_PROFILE_SM`.**

## Lo que se probó y se descartó

* **Dejar `PF_SM_KERNEL` compilado siempre que el perfilador esté conectado.** Sin grabar solo cuesta leer un puntero y un
  salto por bloque, pero `resolveKernel` pasó de 11,8 a 13,7 µs (+16 %, igual las tres veces). Va contra la regla de que una
  técnica apagada no cueste. Por eso es una compilación aparte. Tras el cambio, la compilación normal con perfilador vuelve a
  11,85 µs.
* **Comparar los archivos objeto de CUDA byte a byte.** `check_profiler_off.py` falló en `binning_graph.cu` aunque la marca no
  dejaba rastro. Al compilar con `-rdc`, nvcc da a lo que está en un namespace anónimo un nombre con una huella del texto del
  archivo y un número que cambia en cada proceso: el mismo archivo compilado dos veces da objetos distintos. Ahora cada archivo
  de nvcc se compila dos veces; si las dos copias difieren, se compara el código de máquina (`cuobjdump -sass`) con esos nombres
  normalizados. En esos archivos las marcas de CPU no se pueden probar así y el script lo dice.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -ProfilerSm   # para el híbrido
cd out/build/ninja-release
$env:RS_PROFILE = 'D:/x/snd'; $env:RS_PROFILE_SM = '512'
./bin/snd_parallel/gpu_cull/snd_gpu_cylinders.exe --config ../../../verification/configs/package_552k.json --frames 60 --warmup 12
python -m rastersoft_profiler sm --images D:/x/img D:/x/snd
python docs/bitacora/22-material/fst_por_sm.py D:/x/fst fst_por_sm.png   # la figura de fst
```
