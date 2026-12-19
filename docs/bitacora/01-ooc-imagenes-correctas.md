# 01. Out-of-core: imágenes correctas y una comparación justa

Código: [PR #20](https://github.com/SeaMira/Rasterization-Software/pull/20). Fecha: 18 de diciembre de 2026.

## Por qué se hizo

Antes de optimizar una versión hay que saber que dibuja bien. Si a la imagen le faltan objetos, el programa trabaja
menos y parece más rápido de lo que es. Al revisar la versión out-of-core aparecieron dos errores de ese tipo, y
además las versiones se estaban comparando con escenas distintas.

## Error 1: huecos cuando la cámara se queda quieta

**Qué se veía.** En un punto del recorrido (el 195) faltaba el 28 % de los píxeles que debían estar cubiertos.

**Por qué pasaba.** Cuando la cámara no se movía, el programa reutilizaba la lista de bloques visibles del cuadro
anterior para ahorrar trabajo. Esa lista se había calculado con el Hi-Z, y el Hi-Z usa la profundidad del cuadro
*previo*. Al detenerse la cámara, la última lista dependía de la profundidad de una vista anterior. Los bloques que
aquella vista tapaba quedaban fuera para siempre, porque la lista ya no se volvía a calcular.

Había otro detalle: «quieta» permitía un pequeño movimiento por cuadro (unos 0,25°). Un giro lento se tomaba por una
cámara quieta.

**Cómo se arregló.** La lista se reutiliza solo si se cumplen dos cosas: la vista es exactamente la misma, y la lista
se calculó con la profundidad de esa misma vista. En la práctica se calcula un cuadro más y luego se reutiliza.

**Qué se descartó.** Quitar la reutilización también arregla la imagen, pero se pierde el ahorro con la cámara quieta.

## Error 2: esferas cercanas cortadas

**Qué se veía.** Las esferas muy cercanas tenían bordes rectos, y las que cruzaban el plano cercano de la cámara
desaparecían.

**Por qué pasaba.** Para dibujar una esfera primero se calcula el rectángulo de pantalla que la contiene. Se hacía
proyectando 12 puntos del círculo que pasa por su centro. Desde cerca, el contorno visible de una esfera es más grande
que ese círculo, así que el rectángulo quedaba pequeño.

**Cómo se arregló.** Ahora se usan las rectas tangentes desde el ojo a la esfera, que dan el contorno exacto. Es el
cálculo que ya usaba el tile binning; se movió a un archivo común para que las dos versiones compartan el código.

## Cómo se comprobó (medido)

| Comprobación | Resultado |
|---|---|
| Píxeles que faltan con Hi-Z frente a no usar oclusión, 3 vistas | 0,000 % |
| Lo mismo con Hi-Z más oclusión probabilística | 0,003 % como máximo |
| Píxeles distintos entre out-of-core y tile binning, sin contar los enlaces | 0,014 % como máximo |

La oclusión probabilística no es conservadora por diseño: puede descartar bloques casi tapados. Por eso no da cero.

**Costo.** Dibujar las esferas completas es más trabajo: en la escena de 552 mil esferas la media sube de 26,7 a unos
33 ms por cuadro. La mediana no cambia. Los cuadros lentos ya existían: un solo hilo de la GPU recorre todo el
rectángulo de cada esfera, y una esfera cercana ocupa media pantalla. Una solución posible es usar el tile binning para
esas esferas; no es el foco de esta versión.

**Lección.** La herramienta de verificación comparaba con imágenes de referencia que ya tenían los huecos, así que no
podía detectarlos. Ahora `check_ooc_occlusion.py` compara dos ejecuciones entre sí: con y sin oclusión. La regla
«la oclusión no puede quitar nada visible» se puede comprobar sin una referencia perfecta.

## Comparación justa entre versiones (medido)

El out-of-core no dibuja cilindros y las mediciones antiguas mezclaban versiones con y sin ellos. Ahora hay dos grupos:
en «esferas» todas apagan los cilindros; en «ambas» solo participan las que dibujan las dos cosas. Se hicieron 3
pasadas intercaladas, de 240 cuadros cada una, para que un momento lento de la máquina no perjudique a una sola versión.

Escena `package_552k`: 552.008 esferas y 519.767 cilindros, 1024×1024, milisegundos por cuadro.

| Primitivas | Versión | Mediana | Media | p95 |
|---|---|---|---|---|
| ambas | OpenGL estándar | 1,99 | 1,98 | 2,73 |
| ambas | tile binning (HTB) | 2,21 | 2,25 | 3,40 |
| ambas | compute 1 | 3,14 | 57,5 | 232,8 |
| ambas | compute 2 | 44,8 | 47,0 | 96,2 |
| esferas | OpenGL estándar | 1,39 | 1,39 | 1,93 |
| esferas | tile binning (HTB) | 1,44 | 1,46 | 2,12 |
| esferas | out-of-core | 2,14 | 31,3 | 197,5 |
| esferas | compute 1 | 2,31 | 35,9 | 151,0 |
| esferas | compute 2 | 13,3 | 13,9 | 28,7 |

**Qué significan.**

* El OpenGL estándar es un poco más rápido que el tile binning en esta escena. Con solo esferas la diferencia es del
  3 %, del mismo tamaño que la variación entre pasadas: es casi un empate.
* La media y el p95 cuentan más que la mediana para compute 1 y out-of-core: van bien de lejos y muy mal de cerca.
* El tile binning es estable de cerca y de lejos. Frente a las otras versiones por software, esa es su ventaja.

**Límites.** Es una escena regular, una sola resolución y una sola GPU. Otros programas usaban la CPU durante las
pruebas. Las medias de la escena grande variaron un 3 % entre pasadas como máximo, salvo el out-of-core sin oclusión
(13 %). La molécula pequeña y la versión de CPU varían más y no deben usarse para conclusiones finas.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_comparable.ps1 -OutDir out/comparable
python verification/comparable_report.py out/comparable
powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_all.ps1 -OutDir out/verify -Targets cuda_outofcore_pipeline
python verification/check_ooc_occlusion.py out/verify --configs package_552k_ooc_hiz package_552k
```
