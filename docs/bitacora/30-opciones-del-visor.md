# 30. Una sola lista de opciones para el visor

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho (fase 3 de la propuesta de interfaz). Números **medidos**.
**Equipo:** RTX 5070 Ti, Windows 10.

![Las opciones de la versión out-of-core](30-material/opciones_ooc.png)

## El problema

Cada opción estaba escrita varias veces: en el panel de su versión, en la lista de `--toggle` y a veces en el archivo de
configuración. Los textos estaban en inglés en unos lados y en español en otros. Tampoco se podía guardar lo que se estaba viendo
ni deshacer un cambio. Y para manejar el visor desde el celular habría que escribir todo otra vez.

## La idea

**Cada opción se declara una sola vez**, al lado de lo que cambia: nombre, texto, límites, y cómo leerla y cambiarla. De esa
declaración salen el panel, `--toggle`, `--set`, los archivos, el buscador y el deshacer. Una opción nueva no necesita nada más.

**Todo cambio de una opción es una orden en una cola.** El panel no toca nada: deja la orden, y el visor hace todas las que esperan al empezar el
cuadro. Cualquier hilo puede dejar una, y así lo hará el celular. El mouse es la excepción: mueve la cámara directamente.

Otras decisiones y su razón:

* **Los nombres son los de los archivos de configuración que ya existían** (`outofcore.occlusion_method`). Así, lo que guarda el
  visor lo abren también los programas separados, y los archivos viejos sirven en el visor.
* **Las opciones lentas esperan un botón «Aplicar»**: abrir otra escena o preparar otros bloques puede tardar minutos, y conviene
  cambiar varias juntas.
* **Un valor imposible se rechaza y se dice por qué**, en lugar de acercarlo al límite sin avisar.
* **Deshacer no mueve la cámara.** Para eso está «Vista anterior», que vuelve a antes del último salto.
* **Las opciones de una versión que no está corriendo se guardan** hasta que empiece.

![El buscador encuentra opciones de cualquier versión; en naranjo, lo que espera](30-material/buscador.png)

## Cómo se comprobó

`tools/molecular_viewer/check.py` ahora también maneja las opciones. Pasó con 1AGA (126 átomos) y `package_552k` (552.008), en las
siete versiones:

| Prueba | Resultado |
|---|---|
| Cambiar cada opción de cada versión (de 15 a 18, y 32 en out-of-core) y deshacerla | todas quedan en el valor pedido y vuelven |
| Guardar, cambiar varias, y abrir el archivo | mismas opciones, 0 píxeles distintos |
| Los cambios desde un archivo contra los mismos como órdenes | mismas opciones, 0 píxeles distintos |
| Valores fuera de límite, mal escritos o de una opción que no existe | rechazados, con aviso |
| Escribir en una barra, una casilla de número y una de texto con el teclado | queda lo escrito, o espera «Aplicar» |
| Abrir otra molécula y deshacer | vuelve la escena anterior |

Las opciones de escena no se cambian una por una en esa prueba, porque cada cambio vuelve a cargarla.

Contra los programas separados de antes del cambio, con `package_552k`:

| Prueba | Píxeles distintos |
|---|---|
| Cinco combinaciones de `--toggle` antiguas en out-of-core e híbrida, programa nuevo contra viejo | 0 |
| Archivo guardado por el visor, abierto por híbrida, std, OptiX y out-of-core | 0 |

La lectura y escritura de valores y archivos tiene además una prueba sin tarjeta (`tests/test_param.cpp`).

**Los siete programas separados no cambiaron su resultado ni su tiempo.** Su código sí cambió, porque ahí se declaran las opciones, y
por eso se midieron otra vez: dos vueltas con main y dos con el cambio, alternadas, en los 20 casos de siempre. La mayor diferencia de imagen
es 0,002 % de los píxeles, y ningún caso pasa su tolerancia de tiempo. La mayor subida es la de snd con 1AGA, de 0,209 a 0,224 ms
(+7,3 %); en ese caso dos vueltas del mismo programa ya difieren hasta 18,7 %, así que no se puede afirmar que sea más lento. La tabla
está en [comparacion.md](30-material/comparacion.md).

## Lo que falló en el camino

* **Una prueba que no probaba.** La primera versión de «escribir en una casilla lenta» solo miraba que algo esperara, y ya esperaba
  la opción anterior. Ahora mira el valor.
* **Una falla que era de la prueba.** Pedía un archivo que no existe y esperaba un error, pero `package_552k` no lee ningún archivo.
  Además, al subir el máximo de átomos esa escena pasa de 552.008 a 571.787, que es lo correcto.
* **Las primeras mediciones de tiempo no corrieron**: `run_all.ps1` solo acepta una carpeta relativa. El informe salió vacío y se
  descartó.
* **La GPU quedó bloqueada 75 minutos.** `run_one.ps1` ya pide el turno de la tarjeta; pedirlo también por fuera hace que se espere a
  sí mismo para siempre.

## Límites

* La interfaz no la ha usado una persona todavía: el mouse y el teclado los imita la prueba.
* Los cuadros de diálogo de Windows para abrir y guardar no se prueban solos.
* Si se abre un archivo cuya escena falla, vuelven los ajustes de la escena y de los bloques, pero los demás cambios del archivo quedan.
* Dos opciones siguen aparte: el disco de out-of-core, que se recuerda entre programas, y los tamaños de grupo de los shaders,
  que tienen que coincidir con su código.
* En los programas separados, el panel de cada versión ahora tiene los textos en español.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix -Targets molecular_viewer
python tools/molecular_viewer/check.py loaded_1aga out/check_1aga --resizes 20
python tools/molecular_viewer/check.py package_552k out/check_552k --resizes 20
```

La comparación de tiempos usa `verification/run_all.ps1` y `verification/compare.py`, como en `verification/README.md`.

Los resultados completos están en [552k.csv](30-material/552k.csv) y [1aga.csv](30-material/1aga.csv).
