# 38. Elipsoides en lugar de esferas grandes para los grupos de átomos

Fecha: 2026-12-25. **Falta medir en la tarjeta**: están el código, las pruebas en la CPU y el estudio previo hecho en la CPU. Las imágenes,
los tiempos y la memoria reales se añadirán aquí.

## El problema

Un grupo de átomos se dibuja de forma aproximada en dos casos: cuando ocupa menos del 0,5 % de la pantalla, y cuando su bloque todavía se está
leyendo del disco. Hasta ahora la forma era **una esfera por bloque**, o menos en los grupos muy grandes.

Al usar la versión con la célula se vio que las esferas son demasiado grandes y no se parecen a lo que reemplazan. La causa es que una esfera es
igual de ancha en todas las direcciones. Un bloque de 512 átomos casi nunca es así: un brazo fino de una molécula se convierte en una bola.

## Las opciones que se compararon

Antes de programar se hizo un estudio en la CPU con un ribosoma (4V6X), dibujado a 150 píxeles. Se comparó la silueta de cada opción con la
de los átomos: cuántos píxeles **sobran** y cuántos **faltan**.

| Forma, por bloque | Sobran | Faltan |
|---|---|---|
| Una esfera (lo de antes) | 14,2 % | 3,7 % |
| 1 elipsoide, tamaño 0,9 | 11,2 % | 3,4 % |
| 4 elipsoides, tamaño 0,85 | 8,6 % | 2,2 % |
| **8 elipsoides, tamaño 0,85** | **8,1 %** | **1,6 %** |
| 16 elipsoides, tamaño 0,9 | 8,1 % | 1,1 % |
| 8 esferas, tamaño 0,9 | 12,7 % | 1,0 % |
| 64 elipsoides | 7,1 % | 0,8 % |

Se eligió 8 porque con 16 o 64 mejora poco y la memoria se duplica o se multiplica por 8. Ocho esferas no bastan: siguen sobrando casi tantos
píxeles como con una. Lo que ayuda es que la forma pueda ser **alargada o plana**.

Es una sola molécula y un solo tamaño en pantalla. Hay que repetirlo con el programa de verdad.

## Cómo se hace

1. Cada bloque se corta por la mitad, por su lado más largo, tres veces: salen 8 grupos de 64 átomos.
2. De cada grupo se calcula el centro, cuánto se extienden los átomos en cada dirección y el color medio.
3. El elipsoide toma esas direcciones y esas medidas. Se hace un 15 % más chico que un elipsoide macizo con la misma extensión, porque los grupos
   vecinos se solapan y sin eso la figura engorda.
4. Los grupos lejanos con hasta 64 bloques usan directamente los elipsoides de sus bloques, así que no guardan nada. Los más grandes tienen una lista propia
   de 512 como mucho, que se hace juntando elipsoides vecinos de dos en dos.

Cada elipsoide ocupa **16 bytes**: 63 bits de centro, 26 de giro, 21 para los tres semiejes y 16 de color. Un semieje se equivoca un 4,4 % como mucho.

El rayo se prueba contra el elipsoide en un espacio donde es una esfera de radio 1, con la misma fórmula de la
[entrada 37](37-formula-rayo-esfera.md), que no pierde decimales lejos de la cámara. El rectángulo de píxeles sale de los planos que tocan el elipsoide, así que es
exacto y no uno que lo encierra con holgura.

### No hay que preparar otra vez las escenas

Los elipsoides se calculan leyendo el archivo de bloques que ya existe. El formato del disco no cambia. En las escenas que se preparan por partes se
guardan en `parts_ellipsoids.bin`, junto al archivo de bloques, y la próxima vez solo se leen. La primera vez hay que leer el archivo entero.

## Opciones

| Opción | Valores | Por defecto |
|---|---|---|
| `outofcore.proxies` | `ellipsoids` o `spheres` (lo de antes) | `ellipsoids` |
| `outofcore.ellipsoids_per_block` | 1, 2, 4 u 8 | 8 |
| `outofcore.lod_area` | parte de la pantalla por debajo de la cual un grupo se dibuja aproximado; 0: nunca | 0,005 |

Con `spheres` no se calculan ni se suben los elipsoides, y los programas de la tarjeta son otros: lo que no se usa no cuesta.

`lod_area` antes era un número fijo. Bajarlo es la otra forma de que las aproximaciones se noten menos, a cambio de dibujar más átomos.

## Memoria

Para la célula de 3.800 millones de átomos (7,4 millones de bloques), calculado y no medido: unos 87 millones de elipsoides, 1,4 GB. Las esferas ocupaban
0,26 GB. Con 4 por bloque son unos 0,7 GB. Es lo que se paga por la forma.

## Comprobado hasta ahora

Compilan la versión out-of-core y el visor. Pasan las 20 pruebas de la CPU. La nueva, `test_ellipsoids`, comprueba que:

* los 16 bytes guardan el centro, las direcciones, los tamaños y el color;
* un elipsoide con los tres ejes iguales da el mismo resultado que la esfera, cerca y lejos;
* todo punto de choque está sobre la superficie y mira hacia la cámara;
* el rectángulo de píxeles lo contiene entero y no sobra más de un 1 %;
* en una escena con una hélice fina, los elipsoides de la hélice siguen siendo finos;
* el archivo guardado se reutiliza, y se rehace si cambia el número por bloque.

De paso apareció un fallo de la lista de pruebas de `tests/README.md`: le faltaban tres, entre ellas `test_raycast`. Quien seguía esa lista podía ejecutar
una copia vieja de esas pruebas.

## Falta

1. Imágenes de la célula y de HIV con esferas, con elipsoides y con los átomos de verdad, y cuántos píxeles cambian.
2. Tiempo por cuadro con 1, 2, 4 y 8 por bloque. El dibujo de los grupos lejanos lanza hasta 8 veces más hilos que antes.
3. Cuánto tarda la primera lectura en la célula y cuánta memoria pide el equipo.
4. Si con mejores formas se puede subir `lod_area` y ganar velocidad sin que se note.

## Límites

* El color es el promedio del grupo. De cerca se pierde el contraste entre átomos.
* Un elipsoide es liso: no tiene la rugosidad de los átomos, y la luz se ve más suave que en el original.
