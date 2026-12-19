# 06. Ideas para mejorar las pruebas de oclusión

Esto es una **propuesta para más adelante**; nada está implementado. Los números son **simulados** con
`tools/block_quality` (subcomando `occlusion`), usando los bloques SAH llenos de la entrada 05.

## Dónde se pierde hoy

Cerca de la superficie de la cápside del VIH (3J3Q), media por vista:

| Paso | Bloques |
|---|---|
| Dentro de la vista | 2.938 |
| Después de un Hi-Z ideal | 1.711 |
| Aportan al menos un píxel | 911 |

Incluso un Hi-Z perfecto deja pasar casi el doble de lo necesario. La razón es que prueba la **caja** del bloque, y
la caja tiene aire: puede asomarse por un hueco aunque ninguno de sus átomos se vea.

Hay un segundo problema, de calidad y no de velocidad: el programa usa el Hi-Z del cuadro anterior. Si la cámara se
mueve, algo que acaba de quedar a la vista puede aparecer un cuadro tarde.

## Idea A. Dos pasadas (corrige un posible error)

1. Dibujar los bloques que se vieron en el cuadro anterior.
2. Construir el Hi-Z con ese dibujo, ya con la cámara actual.
3. Probar todos los demás bloques contra ese Hi-Z y dibujar los que pasen.

La prueba se hace siempre con la cámara actual, así que no puede quitar nada visible. Cuesta dibujar algunos bloques
de más. Con una cámara que gira 1,2° por cuadro:

| 3J3Q | Hi-Z ideal | Dos pasadas |
|---|---|---|
| Lejos | 2.829 | 3.162 (+12 %) |
| Cerca de la superficie | 1.711 | 1.918 (+12 %) |
| Dentro | 464 | 530 (+14 %) |

Con saltos de cámara grandes (12° por cuadro) el costo sube hasta un 57 % dentro de la cápside, porque lo visto antes ya no sirve.

## Idea B. Sub-cajas dentro de cada bloque

Guardar 8 cajas pequeñas por bloque (64 átomos cada una). El bloque pasa si alguna pasa. Son 192 bytes por bloque,
menos del 2 % de lo que ocupan sus átomos.

| 3J3Q | Una caja | 8 sub-cajas | 32 sub-cajas |
|---|---|---|---|
| Lejos | 2.829 | 2.654 (−6 %) | 2.553 (−10 %) |
| Cerca de la superficie | 1.711 | 1.553 (−9 %) | 1.467 (−14 %) |
| Dentro | 464 | 432 (−7 %) | 415 (−11 %) |

Es una mejora segura pero modesta. Serviría también para dibujar solo las partes visibles de un bloque.

## Idea C. Preguntarle a la imagen (retroalimentación)

Al colorear cada píxel ya se sabe qué átomo ganó, y por lo tanto de qué bloque es. Marcar ese bloque como «útil» cuesta
una escritura por píxel. Con esas marcas se puede:

* elegir mejor qué expulsar del pool: primero los bloques que pasaron el Hi-Z pero no pintaron nada;
* armar la lista de la primera pasada de la idea A;
* medir en el programa real la diferencia entre «pasó la prueba» y «sirvió».

## Idea D. Rayos contra las cajas, con RT cores

Se lanzan pocos rayos, por ejemplo uno por cada 16 píxeles, y se piden al disco solo los bloques que aparecen.

| 3J3Q, un rayo cada 16 píxeles | Útiles | Útiles que ningún rayo vio | Píxeles que cubren |
|---|---|---|---|
| Lejos | 1.613 | 456 | 1,46 % |
| Cerca de la superficie | 911 | 263 | 0,44 % |
| Dentro | 326 | 52 | 0,12 % |

Cerca de la superficie se pedirían 648 bloques en vez de 1.711, y faltaría el 0,44 % de los píxeles. Moviendo los
rayos un poco en cada cuadro, esos bloques deberían aparecer en los cuadros siguientes (esperado, sin comprobar).

Es una simulación optimista: los rayos se prueban contra los átomos reales. Para un bloque que todavía está en el
disco, el rayo solo puede tocar su **caja**, así que se pedirían más bloques que estos.

No es conservadora. Conviene para decidir **qué leer del disco primero**, y no para decidir qué no dibujar.

## Orden recomendado

1. **C**, porque es barata y permite medir las demás en el programa real.
2. **A**, porque elimina los errores al mover la cámara.
3. **D**, cuando esté lista la versión con OptiX. Es la de mayor reducción posible.
4. **B**, si después de lo anterior todavía sobran bloques.

## Límites

Un solo tipo de recorrido, imagen simulada de 512×512 y Hi-Z con casillas de 8×8 píxeles. El ahorro en milisegundos
está por medirse.

## Cómo repetirlo

```powershell
out\block_quality.exe occlusion out\3J3Q.bin 600 512   # cámara lenta; tarda varios minutos
out\block_quality.exe occlusion out\3J3Q.bin 60 512    # cámara rápida
```
