# 21. Out-of-core: leer el disco con varios hilos

Fecha: 2026-12-23. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs y precarga.

## El problema

En la célula de 3.803 millones de átomos ([entrada 20](20-preparar-por-partes.md)) el programa iba a unos 580 fps, pero en casi
todos los cuadros del recorrido faltaba algún bloque por llegar del disco. Un bloque que falta es un hueco en la imagen.

Un solo hilo leía los bloques uno a uno. Con el disco NVMe y sin ayuda de la caché, una lectura de 10 KB tarda 146 µs. En fila
salen como mucho unas 6.800 por segundo, que es justo lo que se había medido. El disco no estaba lleno de trabajo: estaba
esperando. Un SSD atiende muchas lecturas pequeñas a la vez.

## La idea

Varios hilos leen a la vez, cada uno con su propio archivo abierto. Lo delicado es el orden. Los bloques leídos se dejan en un
anillo de memoria que se copia a la GPU de una vez, así que tienen que salir en el mismo orden en que se reservó su sitio, aunque
las lecturas terminen desordenadas. Cada hilo reserva sitio, lee sin bloquear a los demás y marca el suyo como terminado. El
dibujo se lleva los terminados desde el más antiguo hasta el primero que aún se esté leyendo.

De paso, cada bloque se lee con una sola llamada al sistema; antes eran varias.

### Lo que se descartó

* **DirectStorage o GPUDirect Storage**: el primero trabaja con Direct3D 12 y el segundo es para Linux. Aquí el límite era leer en
  fila, y eso se arregla con mucho menos.
* **Lectura asíncrona de Windows (IOCP)**: daría lo mismo con menos hilos, pero solo sirve en Windows y complica el código. Con 8
  hilos no hizo falta.

## Cómo se midió

La caché de Windows engaña: en la segunda pasada los bloques ya están en RAM (6 µs por lectura en vez de 146). Antes de **cada**
pasada se vació la caché de ese archivo con `21-material/sin_cache.py`. Así que estos números son del disco de verdad, y más
exigentes que los de las entradas 13, 18 y 20.

## Resultados

Una pasada de 12.000 cuadros por número de hilos:

| | mediana (ms) | p95 | cuadros con huecos por tramo | bloques que faltan (media) | bloques cargados |
|---|---|---|---|---|---|
| antes | 1,66 | 5,97 | 56 / 100 / 30 / 90 / 0 % | 973 | 158.076 |
| 1 hilo, código nuevo | 1,87 | 5,47 | 46 / 100 / 34 / 91 / 0 % | 698 | 176.967 |
| 4 hilos | 1,69 | 5,58 | 20 / 27 / 15 / 58 / 0 % | 56 | 320.990 |
| **8 hilos** | **1,72** | 5,31 | 17 / 14 / 14 / 55 / 0 % | **45** | 324.866 |
| 16 hilos | 1,88 | 5,02 | 17 / 14 / 13 / 51 / 0 % | 43 | 326.226 |

Con 8 se consigue casi todo; 16 apenas añade. **8 es el valor por defecto.** Repetido con tres pasadas intercaladas:

| | mediana (ms) por pasada | bloques que faltan (media) por pasada | cuadros a los que les faltan más de 10 |
|---|---|---|---|
| antes | 1,93 / 1,72 / 1,65 | 975 / 1.129 / 1.127 | 53 % |
| **8 hilos** | 1,76 / 1,69 / 1,78 | **46 / 45 / 45** | **13 %** |

![Bloques que faltan a lo largo del recorrido](21-material/huecos.png)

* **Faltan más de 20 veces menos bloques**, sin perder velocidad, aunque se suben el doble de bloques a la GPU.
* **Lo que queda está al girar.** De golpe aparecen más de mil bloques que nadie había pedido. La precarga ayuda poco porque un
  giro rápido no se adivina, y se suben como mucho 256 bloques por cuadro.
* En «llegar a una» más de la mitad de los cuadros aún tiene algún hueco, pero son pocos bloques: 28 de media.
* Los cuadros de más de 16,7 ms varían mucho: 9, 38 y 11 antes; 26, 13 y 9 ahora. Otro programa usaba la GPU por momentos durante
  estas pruebas, así que **no sirven para comparar**.

**Escenas normales**: no cambian. Tres pasadas intercaladas, mediana en ms: rejilla de 1,155 a 1,158 y VIH de 0,955 a 0,991.

**Disco mecánico** (64 cápsides, 156 millones de átomos, dos pasadas por caso): sigue sin servir. Faltan unos 4.000 bloques de
media tanto con 1 hilo (5.347 y 3.911) como con 8 (4.048 y 3.701). Leer con 8 hilos no lo empeora, así que no hace falta otro
valor.

## ¿La imagen es la correcta?

| Comparación con la versión anterior | píxeles distintos |
|---|---|
| rejilla y VIH, 14 puntos | 0 |
| célula completa, 6 puntos, tras 1.000 cuadros de espera | 0 |

Hay una prueba nueva, `test_async_block_loader`: con 1, 2, 8 y 32 hilos, cada bloque llega una sola vez, entero y en orden; un bloque
dañado se avisa y no frena a los demás; y se puede parar con el anillo lleno.

## Límites

* La cámara cruza la célula en unos 25 s, a unos 500 fps. Un vuelo más lento tendría menos huecos.
* Solo se midió con un modelo de disco NVMe.

## Lo siguiente

Para los giros: pedir también los bloques justo fuera de la vista, por los lados, cuando no haya nada más urgente. Y mientras un
bloque no llega, dibujar los proxies de su grupo en vez de dejar un hueco.

## Cómo repetirlo

```bash
python docs/bitacora/21-material/sin_cache.py <data_dir>/parts_blocks.bin
HILOS=8 bash docs/bitacora/20-material/vuelo.sh ninja-release prueba celula 12000
python docs/bitacora/20-material/vuelo.py out/study prueba
```
