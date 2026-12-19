# 09. Out-of-core: con la cámara quieta bajaban los fps

Fecha: 2026-12-19. Todos los números son **medidos**, en `package_552k`, 1024×1024, con un pool donde cabe toda la escena.

## El problema

Al usar el programa se notó que los fps bajaban al dejar la cámara quieta. Debería pasar lo contrario: si la vista no cambia,
se puede volver a dibujar la lista de bloques del cuadro anterior y ahorrarse el descarte.

## Cómo se buscó la causa

Se añadió `--hold` al arnés. Mide siempre la misma vista, con la cámara quieta o alternando entre dos puntos casi iguales
(`--hold-step 0.001`). Así las dos mediciones ven lo mismo y solo cambia si hay movimiento. Se confirmó el problema en vistas
exteriores, y se probó por separado cada posible causa (punto 100 del recorrido):

| Prueba | mediana (ms) | bloques dibujados |
|---|---|---|
| en movimiento | 1,21 | 79 |
| quieta | 1,65 | **439** |
| quieta, sin reutilizar la lista | 1,21 | 79 |
| quieta, esperando a la GPU en cada cuadro | 1,72 | 439 |

No era la espera entre CPU y GPU. Era la lista.

## La causa

La oclusión usa la profundidad del cuadro anterior. Al llegar a una vista nueva faltan bloques por cargar, esa profundidad
tiene huecos, y por los huecos "se ven" bloques que en realidad están tapados. Cuadro a cuadro la lista se va ajustando.

El programa daba la lista por buena en el segundo cuadro de la misma vista y la congelaba. Si en ese momento aún faltaban
bloques, se quedaba con 439 y los dibujaba mientras la cámara siguiera quieta. Al mover la cámara volvía a descartar.

## El arreglo

La lista se congela solo cuando es definitiva: ya no falta ningún bloque y dos cuadros seguidos de esa vista dieron la misma
cantidad. Mientras tanto se sigue descartando, que cuesta lo mismo que con la cámara en movimiento. Si el pool es tan chico
que siempre faltan bloques, nunca se congela.

La decisión usa contadores que ya se leían de la GPU uno o dos cuadros después, así que no añade ninguna espera. Sirve igual
con CUDA Graphs y sin ellos.

## Resultados

| Vista | Modo | quieta antes | quieta ahora | en movimiento |
|---|---|---|---|---|
| 100 | stream | 1,65 | 0,90 | 1,20 |
| 100 | graph | 1,56 | 0,82 | 0,97 |
| 195 | stream | 1,24 | 0,65 | 0,97 |
| 195 | graph | no se midió | 0,66 | 0,87 |

Medianas en ms. Ahora la cámara quieta es más rápida que en movimiento en los cuatro casos.

## Comprobación de la imagen

Comparado con no usar oclusión (3 poses, `hiz` y `hiz_probabilistic`, con y sin graph): falta como máximo 0,006 % de los
píxeles cubiertos; el límite del proyecto es 0,05 %. Antes salía 0,000 % porque la lista sobrante tapaba esos casos. La causa
más probable es que Hi-Z mira solo 5 puntos por caja y puede no ver un hueco pequeño (no se comprobó). Eso ya ocurría con la
cámara en movimiento, y queda anotado para la etapa de mejoras de oclusión.

## Límites

* **Dentro de la molécula el tiempo no cambia por esto.** En los puntos 0 y 500 el cuadro tarda entre 84 y 204 ms, quieta o en
  movimiento, porque los átomos muy cercanos ocupan muchos píxeles y el rasterizador de out-of-core es caro ahí.
* Si la cantidad de bloques visibles no cabe en el pool, faltan bloques. En la última pose hacen falta 406 y con un pool de 256
  falta el 28 % de los píxeles (37 % antes de este cambio).
* Se midió una sola escena.
