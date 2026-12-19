# 12. HTB: reservar los pares de un átomo de una sola vez

Fecha: 2026-12-19. Todos los números son **medidos**, 1024×1024. El estudio previo está en
`reports/Oclusión streaming y binning en GPU.md` (copia local, no está en el repositorio).

## El problema

HTB divide la pantalla en tiles. Un átomo grande se anota en cada tile que toca, como un par (tile, átomo). Para guardar un
par, el hilo pide el siguiente lugar libre a un contador común con una operación atómica.

El programa hacía una atómica **por par**. Un átomo muy cercano toca miles de tiles, así que pedía miles de lugares uno por
uno, y todos los hilos hacían cola en el mismo contador.

## La idea

Antes de escribir ya se sabe cuántos tiles toca el átomo: ancho por alto de su rectángulo. Se piden todos los lugares con
**una sola atómica** y se escriben seguidos. Es la función `emitPairs` de
`kernels/hybrid_binning/frustum_bbox_classify.cu`, y la usan esferas y cilindros.

El contador sigue sumando la demanda real aunque no quepa todo, así que el programa todavía sabe cuándo agrandar el buffer.

## Resultados

Medianas en ms, recorrido completo:

| Escena | CUDA Graphs | antes | ahora | cambio |
|---|---|---|---|---|
| rejilla | no | 2,165 | 1,881 | −13 % |
| rejilla | sí (por defecto) | 1,641 | 1,576 | −4 % |
| VIH | no | 0,842 | 0,839 | igual |
| VIH | sí (por defecto) | 0,837 | 0,829 | igual |

* En la rejilla ayuda porque hay átomos cercanos que tocan muchos tiles.
* En el VIH no cambia nada: visto desde fuera, casi todos los átomos son más pequeños que un tile y no generan pares.
* Con graphs la ganancia es menor porque la clasificación ya se solapa con otros pasos.

**Imágenes**: 0 píxeles distintos en 48 imágenes (4 escenas, 3 puntos, con graphs y sin ellos, antes y después).

## Limpieza

Se quitó código que ya nadie llamaba: `generate_pairs.cu` (la versión anterior de este paso), las estructuras
`SphereBillboard` y `CylinderBillboard`, y la parte de `sort_and_rle.cu` que armaba una tabla con el inicio de cada tile.

## Lo que no se hizo

Una jerarquía de tiles de varios tamaños, o repartir los átomos grandes entre varios hilos. Son cambios más grandes y este
se probó primero por ser el más sencillo. Después del cambio no se volvió a medir esta etapa por separado, solo el cuadro
completo, así que no se sabe cuánto más se podría ganar.
