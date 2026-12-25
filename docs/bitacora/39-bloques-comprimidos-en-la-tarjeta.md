# 39. Bloques comprimidos también en la memoria de la tarjeta

Fecha: 2026-12-25. **Falta medir en la tarjeta**: están el código y las pruebas en la CPU. Por eso la opción viene **apagada**.

## El problema

La [entrada 36](36-bloques-comprimidos.md) comprimió los bloques en el disco: 8 bytes por átomo en vez de 21. Pero al llegar a la tarjeta se
abrían y volvían a ocupar 21 bytes: posición y radio (16), número original (4) y color (1). La memoria de la tarjeta decide cuántos bloques
pueden estar listos a la vez, y por tanto cuántos faltan al girar la cámara.

## Por qué no sirve la forma del disco

En el disco cada átomo se guarda como el salto desde el anterior. Para leer el átomo 300 hay que sumar los 299 saltos de antes. Eso
va bien al leer un bloque entero, pero la tarjeta necesita átomos sueltos: el último paso del dibujo mira, en cada píxel, el átomo que ganó. Tendría que
abrir un bloque entero por píxel.

## La forma nueva

Cada átomo ocupa **8 bytes exactos** y se lee solo, sin mirar a los demás:

* La posición es la distancia a la esquina del bloque. Todos los átomos del bloque usan el mismo número de bits.
* Los bits que quedan dicen qué clase de átomo es. Una tabla de toda la escena guarda el radio y el color de cada clase, 4096 como mucho.
* Cada bloque guarda aparte 16 bytes: su esquina y cuántos bits usa cada cosa.

Los hilos que leen el disco abren el bloque y lo pasan a esta forma. La tarjeta lo lee con un desplazamiento y una máscara.

Antes de programarlo se miró cuántos bits hacen falta en la célula de 3.800 millones de átomos (7.427.723 bloques), con el tamaño de sus cajas:

| Bits para la posición | Bloques |
|---|---|
| hasta 53 | 91,5 % |
| hasta 56 | 99,3 % |
| hasta 60 | 99,8 % |
| hasta 64 | 100 % |

Quedan 4 bits o más para la clase en el 99,8 %. En los demás, si no cabe todo, se redondea la posición al doble de paso: 0,00024 Å de error en vez de
0,00012. En el resto las posiciones son **las mismas del disco, bit a bit**, así que la imagen debería ser idéntica.

## Los números originales van a la RAM

El número original de cada átomo solo se usa para saber qué átomo se señaló y para los bordes. No cabe en los 8 bytes, y en la tarjeta serían otros 4.
Se dejan en la memoria del equipo, donde la tarjeta puede leer los pocos que necesita. Si no hay sitio en la RAM, van a la tarjeta.

| | Tarjeta, por bloque de 512 | RAM, por bloque |
|---|---|---|
| Normal | 10,5 KB | 0 |
| Comprimido | 4,0 KB | 2 KB |

Caben **2,6 veces más bloques** en la misma memoria. También se copia menos a la tarjeta: 4 KB por bloque en vez de 10,5, más 2 KB de números que van de RAM a RAM
pasando por la tarjeta.

## Cómo se usa

`outofcore.compact_pool: true`, o `--toggle compact_pool`. La opción **no** agranda la reserva por sí sola: para aprovecharla hay que subir
`max_block_pool_slots`. Necesita que todos los bloques estén comprimidos en el disco (`compact_blocks`). Si alguno no lo está, avisa y usa la forma normal.

Con la opción apagada los programas de la tarjeta son otros y no se reserva nada de esto.

## Comprobado hasta ahora

Compilan la versión out-of-core y el visor. Pasan las 21 pruebas de la CPU. Las nuevas comprueban que:

* los bloques del tamaño de una molécula salen exactos, también a 250.000 Å del origen;
* un bloque demasiado largo se redondea lo mínimo;
* varios hilos comparten la tabla de clases sin repetir ni perder ninguna;
* los bloques que llegan del disco por los hilos de lectura son los mismos átomos.

## Falta

1. Que la imagen sea idéntica con la opción encendida y apagada, y que señalar un átomo dé el mismo número.
2. Tiempo por cuadro: leer un átomo cuesta ahora tres lecturas y algunas cuentas, pero menos bytes. No se sabe qué pesa más.
3. Que con la opción apagada no se pierda tiempo: los programas de siempre se tocaron.
4. Bloques que faltan al volar por la célula, con la misma memoria y 2,6 veces más bloques.
5. Lo que cuesta leer los números de la RAM cuando están encendidos los bordes.

## Límites

* La imagen guarda la posición de cada átomo en 30 bits. Entre la reserva y las formas aproximadas no puede haber más de 1.073 millones: unos 1,9
  millones de bloques en la célula, 8 GB. **Para llenar una tarjeta de 16 GB habría que ampliar ese número.**
* La RAM reservada no se puede mandar al disco. Con un millón de bloques son 2 GB.
* Con más de 4096 clases de átomos distintas, algunos radios se aproximan al más parecido. Avisa una vez.
