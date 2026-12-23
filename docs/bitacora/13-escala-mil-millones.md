# 13. Out-of-core con más de mil millones de átomos

Fecha: 2026-12-19. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs y precarga. Es un **experimento**, en la
rama `exp/ooc-scale`; no está en la versión principal.

## La pregunta

¿Puede esta versión mostrar miles de millones de átomos de forma interactiva? Para saberlo no basta con calcular: hay que
hacerlo con una escena de ese tamaño.

## La escena

Copias de la cápside del VIH (2.440.800 átomos) en una rejilla: 8, 64 y 448 copias. 448 copias son **1.093 millones de átomos**.

**No es instancing.** Cada copia se escribe entera en el archivo de bloques, con sus propias posiciones: 21,9 GB, más que la
RAM (16 GB) y que la memoria de la GPU (16 GB). El programa las lee, filtra y dibuja como átomos distintos. Se hace así porque
preparar la escena normal necesita todos los átomos en RAM. Aquí se prepara una copia y se repite
(`src/outofcore/replicate.cpp`); encima se añade un árbol pequeño con sus proxies.

El recorrido tiene cinco tramos de 2.400 cuadros: acercarse desde lejos, entrar entre las cápsides, girar, llegar a una y
entrar en ella.

## Resultados

Archivo en un disco NVMe y pool de 65.536 bloques (33,5 millones de átomos, un 3 % de la escena mayor):

| Átomos | mediana por tramo (ms) | mediana | p95 | cuadros de más de 16,7 ms | cuadros con huecos por tramo |
|---|---|---|---|---|---|
| 19,5 millones | 1,23 / 1,26 / 1,16 / 1,37 / 1,54 | 1,30 | 2,74 | 3,2 % | 0 / 0 / 0 / 0 / 0 % |
| 156 millones | 1,25 / 1,39 / 1,33 / 1,51 / 1,61 | 1,43 | 3,25 | 3,1 % | 0 / 0 / 1 / 0 / 0 % |
| **1.093 millones** | 1,97 / 1,73 / 1,42 / 1,81 / 5,27 | **1,79** | 6,79 | 3,3 % | 0 / 4 / 29 / 0 / 0 % |

**Con 56 veces más átomos, el cuadro típico tarda 1,4 veces más.** El costo depende de lo que se ve y no del total, porque lo
lejano se dibuja con proxies y lo tapado se descarta.

Lo que aporta cada técnica con 1.093 millones:

| Variante | mediana (ms) | cuadros con huecos por tramo | bloques que faltan (media) |
|---|---|---|---|
| todo activado | 1,79 | 0 / 4 / 29 / 0 / 0 % | 17,5 |
| sin precarga | 1,73 | 46 / 100 / 90 / 79 / 5 % | 40,9 |
| sin oclusión (6.000 cuadros, el doble de rápido) | 2,07 | 8 / 60 / 42 / 26 / 0 % | 475,4 |
| archivo en disco mecánico | 1,74 | 29 / 100 / 100 / 100 / 23 % | 2.341,7 |

* **El disco importa mucho.** Con uno mecánico el programa sigue fluido, pero casi siempre faltan bloques. Hace falta un SSD.
* La oclusión ayuda sobre todo a no leer lo que no se verá.

**La imagen es correcta**: en tres puntos, tras 600 cuadros quietos para terminar de cargar, hay 0 píxeles distintos entre
`none` y `hiz_two_phase`. Con 60 cuadros de espera había hasta 101.730: eran bloques que aún venían del disco.

## Memoria con 1.093 millones

| Qué | Tamaño |
|---|---|
| Bloques / nodos / proxies | 2.136.064 / 962.377 / 4.141.056 |
| GPU: estructuras del pipeline | 520 MB |
| GPU: pool y subida | 682 MB |
| RAM: estructuras | 245 MB |
| Disco | 21,9 GB |

## Lo que falta para una escena real de ese tamaño

1. ~~**Preparar por partes.**~~ **Resuelto** en la [entrada 20](20-preparar-por-partes.md). Entonces `preprocess` necesitaba todos los átomos en RAM: solo las posiciones de mil millones son 16 GB.
   Habría que partir la escena en trozos que quepan, preparar cada uno y unirlos con un árbol encima. El experimento ya hace
   la segunda mitad.
2. ~~**Los colores.**~~ **Resuelto** en la [entrada 20](20-preparar-por-partes.md). Se guardaban 4 bytes por átomo en la GPU: 4,4 GB. Aquí **todas las copias comparten los de la primera**, así
   que el experimento no paga ese costo. Guardar el elemento (1 byte) dentro del bloque lo resolvería.
3. **Índices.** El número de átomo tiene 32 bits. El programa rechazaba más de 2.147 millones; ahora llega a 4.294. Para varios miles de
   millones haría falta guardar bloque y posición.
4. ~~**Esferas enormes.**~~ **Resuelto** en la [entrada 17](17-esferas-cercanas-por-tiles.md). Los cuadros de unos 200 ms de
   dentro de una cápside sumaban el 61 % del tiempo. Repetida la prueba, la media baja de 5,58 a 2,11 ms y los cuadros de más
   de 16,7 ms, de 390 a 18 de 12.000. Con 19,5 millones ya no queda ninguno. Las tablas de arriba son de antes del cambio.

## Límites del experimento

* Las copias están separadas y se ven huecos entre ellas. Una célula llena sería más difícil para la precarga y más fácil
  para la oclusión.
* Es una sola pasada por caso. Las diferencias de una décima de milisegundo no significan nada.
* Parte del archivo pudo quedar en la caché de Windows tras escribirlo. Como es mayor que la RAM no cabe entero, pero las
  lecturas reales de disco podrían ser más lentas que lo medido.
* Con proxies, de lejos no se ven átomos sino esferas que los representan.

## Cómo repetirlo

En la rama del experimento: `outofcore.copies_x`, `copies_y` y `copies_z` en la configuración, y `11-material/scale.sh` y
`scale.py` para el recorrido y la tabla. En la versión principal se hace con `scene.copies_x` y `20-material/`. El archivo se escribe en `out/build/<preset>/ooc_data`; conviene que sea un enlace a un disco SSD.
