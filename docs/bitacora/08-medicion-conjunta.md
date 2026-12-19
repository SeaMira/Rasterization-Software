# 08. OpenGL, HTB, CUDA Graphs y OptiX medidos juntos

Fecha: 2026-12-18. Todos los números de esta entrada son **medidos**.

## El problema

Cada versión se había medido en su propia rama, en momentos distintos y a veces con otros programas usando la CPU.
Esos números sirven para saber si un cambio mejoró *su* versión, pero no para decir cuál versión es más rápida.

## Qué se hizo

Se corrieron todas en una sola sesión, sin compilaciones ni otras pruebas al mismo tiempo, con la misma escena, cámara y
resolución:

* Escena `package_552k`: 552 008 esferas y 519 767 cilindros, sin movimiento. Imagen de 1024×1024.
* 5 pasadas. En cada una se corre cada versión una vez, y el orden cambia de una pasada a otra, para que un momento
  lento de la máquina no perjudique siempre a la misma.
* 480 cuadros medidos por corrida, después de 60 de calentamiento. Tiempo entre dos cuadros presentados.
* Cada valor es la mediana de las 5 pasadas.

| Nombre | Qué es | Rama |
|---|---|---|
| `opengl` | OpenGL con descarte por frustum en la GPU | `fix/binning-cylinder-edges` |
| `opengl_occlusion` | lo mismo, con descarte por oclusión | `fix/binning-cylinder-edges` |
| `htb` | HTB (CUDA), como estaba | `perf/cuda-graphs`, graph apagado |
| `htb_edges` | HTB con el arreglo de los bordes de enlaces (entrada 07) | `fix/binning-cylinder-edges` |
| `htb_graph` | HTB con CUDA Graphs (entrada 02) | `perf/cuda-graphs`, `--cuda-graph` |
| `optix_custom` | OptiX, esferas y cilindros con programa propio | `feat/optix-baseline` |
| `optix_spheres` | OptiX, esferas nativas y cilindros propios | `feat/optix-baseline` |
| `optix_both` | OptiX, esferas nativas y enlaces como curvas nativas | `feat/optix-baseline` |

## Resultados

Esferas y cilindros (ms por cuadro):

| Versión | mediana | media | p95 | menor y mayor mediana |
|---|---|---|---|---|
| `optix_both` | 0,524 | 0,533 | 0,673 | 0,520–0,529 |
| `optix_spheres` | 0,539 | 0,556 | 0,718 | 0,532–0,542 |
| `optix_custom` | 0,641 | 0,662 | 0,858 | 0,636–0,645 |
| `htb_graph` | 1,643 | 1,681 | 2,282 | 1,636–1,653 |
| `opengl_occlusion` | 1,700 | 1,712 | 2,626 | 1,693–1,709 |
| `opengl` | 1,922 | 1,937 | 2,671 | 1,916–1,942 |
| `htb` | 2,117 | 2,148 | 3,072 | 2,108–2,135 |
| `htb_edges` | 2,168 | 2,177 | 3,101 | 2,150–2,180 |

Solo esferas (ms por cuadro):

| Versión | mediana | media | p95 | menor y mayor mediana |
|---|---|---|---|---|
| `optix_spheres` | 0,460 | 0,473 | 0,586 | 0,457–0,462 |
| `optix_custom` | 0,574 | 0,589 | 0,747 | 0,569–0,578 |
| `htb_graph` | 1,268 | 1,255 | 1,681 | 1,264–1,287 |
| `opengl_occlusion` | 1,337 | 1,327 | 1,902 | 1,326–1,348 |
| `opengl` | 1,346 | 1,353 | 1,835 | 1,318–1,356 |
| `htb` | 1,393 | 1,411 | 2,011 | 1,386–1,398 |

## Qué significan

* **OptiX es la más rápida en esta escena**: unas 3,1 veces más que la mejor de las otras (0,524 contra 1,643 ms).
* **CUDA Graphs cambia el orden entre HTB y OpenGL.** Sin graph, HTB es más lento que OpenGL (2,117 contra 1,922 ms).
  Con graph baja un 22 % y queda 15 % por debajo de OpenGL sin oclusión.
* **Contra OpenGL con oclusión la ventaja de HTB con graph es chica**: 3 % en la mediana y 2 % en la media. El p95 sí baja
  más (13 %). Los rangos de las medianas no se tocan, pero con una diferencia así no conviene generalizar.
* El arreglo de bordes cuesta 2 % (0,05 ms).

## Límites

* Es una sola escena, una GPU y una resolución. La escena es una grilla regular, no una molécula grande.
* La escena está quieta. OptiX necesita construir antes su estructura (unos 15 ms aquí) y actualizarla si los átomos se
  mueven (1,1 a 2,4 ms, entrada 03). Con movimiento la ventaja sería menor; no se midió con las demás versiones.
* HTB con graph se midió sin el arreglo de bordes, porque están en ramas distintas. Falta medirlos juntos.
* Las imágenes no son idénticas bit a bit entre versiones. Las diferencias están en las entradas 03 y 07.
* La versión out-of-core no está en la tabla. Su objetivo es dibujar escenas que no caben en la GPU, y aquí la escena cabe.
* La carga de CPU alrededor de las corridas tuvo mediana de 36 % y máximo de 99 %. Las medianas casi no variaron entre
  pasadas, así que no parece haber afectado.

## Cómo repetirlo

Compilar cada rama con `verification/build.ps1` (la de OptiX con `-Optix`) y después:

```powershell
docs/bitacora/08-medicion-conjunta-material/run_joint.ps1 -Base <rama de bordes> -Graph <rama de graphs> -Optix <rama de OptiX> -Out <carpeta>
python -I docs/bitacora/08-medicion-conjunta-material/joint_report.py <carpeta>
```

Las rutas tienen que ser absolutas. Estas mediciones son del 2026-12-18, cuando HTB arrancaba sin graph. Desde el 2026-12-19
arranca con graph, y por eso el script lo apaga de forma explícita para `htb`. La tabla original está en
[`results.md`](08-medicion-conjunta-material/results.md).
