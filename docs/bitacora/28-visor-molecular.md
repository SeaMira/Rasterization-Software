# 28. El visor molecular: todas las versiones en una ventana

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho (fases 1 y 2 de la propuesta de interfaz). Números **medidos**.
**Equipo:** RTX 5070 Ti, controlador 610.88, Windows 10.

![El visor con OptiX y 552.008 átomos](28-material/552k_optix.png)

## El problema

Cada versión del rasterizador era un programa aparte. Para compararlas había que cerrar uno, abrir otro y volver a buscar la
misma vista. Las opciones estaban en una sola ventana flotante encima de la imagen.

## La idea

Un programa nuevo, `molecular_viewer`, con las siete versiones adentro y la imagen dentro de un panel, como en VTX. Los siete
programas de siempre no cambian: siguen siendo los que se usan para medir. Cómo usarlo y cómo está organizado el código está en
[docs/molecular_viewer.md](../molecular_viewer.md).

Tres decisiones y su razón:

* **Los paneles no hacen el trabajo, solo lo piden.** Escriben lo que el usuario quiere (versión, tamaño, aspecto) y una sola
  función lo aplica al empezar el cuadro. Así, el día que el celular pida un cambio usará el mismo camino que el mouse.
* **Una sola versión viva.** La anterior se destruye antes de crear la siguiente, para no ocupar memoria de la tarjeta dos veces.
  La entrada 25 ya había mostrado que esto no pierde memoria.
* **Copia propia de la última imagen.** Durante el cambio se sigue viendo la imagen anterior y no un panel vacío.

Si una versión falla al iniciar, el visor muestra el motivo y vuelve a la anterior.

## Cómo se comprobó

`tools/molecular_viewer/check.py` saca una imagen con cada programa separado y después maneja el visor sin una persona.

| Prueba | 1AGA (126 átomos) | package_552k (552.008 átomos) |
|---|---|---|
| Los 42 cambios posibles entre las 7 versiones, contra el programa separado | 0 píxeles distintos | 0 píxeles distintos |
| Errores de OpenGL o CUDA | 0 | 0 |
| Cambios de tamaño por versión, y la imagen al volver al tamaño inicial | 20, igual | 200 (40 en snd y seq), igual |
| Selección en las 4 esquinas, con el mouse, contra una búsqueda en todos los átomos | correcta en las 7 | correcta en las 7 |
| Selección en 25 puntos | 25 de 25 en las 7 | 25 de 25 en híbrida, std, OptiX y out-of-core; 23 y 24 en fst, snd y seq |

"Distinto" es un píxel con algún canal a más de 8 niveles, como en `verification/compare.py`.

Los desacuerdos de fst, snd y seq son los mismos tres puntos en las tres versiones, y todos están en el borde de un átomo: el
elegido es el vecino que empieza a **0,25 o 0,5 píxeles**. Esas versiones calculan el rayo por otro punto del píxel. No es un
error del visor, y ya era así antes.

Tiempo del cambio de versión con 552.008 átomos, desde que se destruye la anterior hasta que la nueva tiene la escena:

| ms | híbrida | std | OptiX | out-of-core | fst | snd | seq |
|---|---|---|---|---|---|---|---|
| mediana | 8 | 17 | 80 | 55 | 16 | 11 | 11 |
| máximo | 117 | 34 | 107 | 62 | 29 | 30 | 22 |

El máximo de la híbrida es la primera vez, cuando se inicia CUDA. Out-of-core ya tenía sus bloques en el disco: la primera vez
con una escena grande tarda lo que cueste prepararla, y el visor avisa antes.

## Lo que falló en el camino

* **La selección miraba un píxel más arriba del tocado.** ImGui da la posición del mouse redondeada hacia abajo y faltaba sumar
  medio píxel. Con 1AGA la prueba pasaba, porque 24 de los 25 puntos caen en el fondo. Con 552 mil átomos fallaba en las siete
  versiones a la vez, y eso señaló al visor y no a una versión.
* **Los cuadros por segundo mentían tras un cambio**, porque el promedio mezclaba la versión nueva con la anterior. Ahora la
  cuenta empieza de nuevo.

## Límites

* No se probó con una persona usando el mouse, ni con otra pantalla o escala de Windows. Las pruebas envían los gestos a ImGui.
* No se probaron aquí las trayectorias, ni escenas con copias colocadas o de miles de millones de átomos.
* Cada versión conserva su fondo y su luz. Al cambiar, el color de fondo salta (amarillo o gris oscuro). Unificarlo obliga a tocar las
  versiones y dejarían de ser idénticas a sus programas.
* Las opciones propias de cada versión siguen en inglés: las dibuja la versión misma.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix -Targets molecular_viewer
python tools/molecular_viewer/check.py loaded_1aga out/check_1aga --resizes 20
python tools/molecular_viewer/check.py package_552k out/check_552k
```

Los resultados completos están en [552k.csv](28-material/552k.csv) y [1aga.csv](28-material/1aga.csv).
