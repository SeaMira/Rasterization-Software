# 37. Una fórmula rayo-esfera que no pierde decimales lejos de la cámara

Fecha: 2026-12-25. **Falta medir en la tarjeta**: por ahora están el código, la prueba en la CPU y las versiones compiladas. Los
resultados con imágenes y tiempos se añadirán aquí.

## El problema

En la [entrada 36](36-bloques-comprimidos.md) se comparó el dibujo de HIV con otro hecho en doble precisión. El programa se equivocaba en
unos 124.600 píxeles de 13,6 millones, todos en el borde de alguna esfera.

La cuenta de siempre para saber si un rayo toca una esfera es `b² − (|oc|² − r²)`: `oc` va de la esfera a la cámara y `r` es el radio.
Lejos de la cámara `b²` y `|oc|²` son enormes y casi iguales. Con un átomo a 20.000 Å, el cuadrado es 4·10⁸, y ahí un número de 32 bits salta de
32 en 32. El radio al cuadrado de un átomo es unos 3: **no cabe en ese salto**. Los píxeles del borde salen casi al azar.

## Lo que se hizo

Se calcula primero el vector que va del centro de la esfera al punto más cercano del rayo. Ese vector mide lo mismo que el radio, no lo
mismo que la distancia, así que conserva sus decimales. Después se compara con el radio. Es el método de Haines y otros, *Precision
Improvements for Ray/Sphere Intersection* (Ray Tracing Gems, 2019).

La normal sale del mismo vector, por la misma razón.

El cambio está en `intersectSphere` (`kernels/common/raycast.cuh`). La usan la versión híbrida, la out-of-core y la de OptiX con esferas propias.
Cuesta una resta y un producto de vectores más.

## Comprobado hasta ahora

* Una prueba nueva lanza 64 pares de rayos a un átomo a 20.000 Å: uno pasa un 1 % por dentro del borde y el otro un 1 % por fuera. Con la
  fórmula nueva aciertan todos. Con la vieja, la prueba falla.
* Compilan las versiones con CUDA, la de OptiX y el visor. Pasan las 19 pruebas.

## Falta

1. Píxeles distintos contra doble precisión, antes y después, en la rejilla, HIV y la célula, en la híbrida, out-of-core y OptiX.
2. Tiempo por cuadro, antes y después.
3. Las imágenes de referencia de esas versiones cambian: hay que anotarlo en `verification`.

## Límites

* **Los cilindros tienen el mismo defecto** y no se han tocado.
* Los shaders de OpenGL (fst, snd y std) y la versión secuencial tienen su propia copia de la fórmula vieja. Tampoco se han tocado.
* Las esferas nativas de OptiX las calcula la tarjeta; este cambio solo llega a su normal.
* `oocExactBoxPad` deja un margen que se midió con la fórmula vieja. Sobra, pero no se ha ajustado.
