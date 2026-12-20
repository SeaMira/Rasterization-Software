# 18. Memoria y uso de la GPU de cada pipeline

**Fecha:** 19 de diciembre de 2026. **Estado:** hecho. Todos los números son **medidos** salvo donde se indica.
**Equipo:** RTX 5070 Ti (16 GB), Windows 10, 1024×1024, sin vsync.

## El problema

La memoria se reserva en unos 70 puntos del código y con varias capas distintas. No se podía decir cuánto usa cada técnica, en
qué, ni si algo queda sin liberar. Tampoco se sabía si la GPU trabaja entera o solo en parte, ni cuántos bloques encuentra el
out-of-core ya cargados.

## Qué cambia

* Con el perfilador conectado, **todas las reservas quedan registradas sin marcarlas**. Las de OpenGL, porque sus funciones se
  cargan a través del perfilador (una línea). Las de CUDA, porque los cinco archivos que reservan incluyen
  `render/profiling_cuda.h`.
* `PF_MEMORY` da nombre a los grupos: escena, pantalla, reparto en tiles, reserva de bloques…
* El out-of-core informa en cada cuadro de su reserva de bloques: pedidos, ausentes, residentes, cargados, expulsados y
  descartados.
* Un hilo del perfilador lee los sensores de la GPU.
* Apagado sigue sin dejar rastro: 83 marcas en 15 archivos, archivos objeto iguales byte a byte a los de una copia sin marcas.

El método, sus pruebas y lo que se descartó están en la entrada 04 de la bitácora de `rastersoft-profiler`.

## Qué se aprendió

### Nadie deja memoria sin liberar

Al cerrar, los siete pipelines tienen 0 recursos vivos en el registro.

### Memoria (552.008 átomos y 519.767 enlaces, en MiB)

| Pipeline | Escena | Pantalla | Otros | Reservado | El proceso ocupa |
|---|---|---|---|---|---|
| fst | 16,4 | 24,0 | – | 40,4 | 67,0 |
| snd | **81,3** | 20,0 | – | 101,3 | 121,5 |
| std | 20,4 | 16,0 | – | 36,4 | 75,3 |
| Híbrido | 16,4 | 20,0 | reparto en tiles **99,9** | 136,3 | 403,9 |
| Out-of-core (solo átomos) | – | 20,0 | bloques 10,5; resto 3,7 | 34,3 | 285,9 |
| OptiX | 16,4 | 20,0 | estructura 24,6, con **92,8** al construirla | 61,0 | 561,9 |

* snd guarda una caja en pantalla por cada átomo y enlace: su escena ocupa cinco veces la de fst.
* En el híbrido domina el reparto en tiles. Depende más de la pantalla que de la molécula: con 126 átomos ya ocupa 95,8 MiB.
* El pico de OptiX al construir casi cuadruplica lo que queda después. Ese pico decide qué escena cabe.
* Los pipelines con CUDA ocupan unos 250 MiB más que no son de la técnica: el contexto de CUDA (unos 170 de golpe) y lo que
  añade el controlador. **Para comparar técnicas hay que usar la columna "reservado"**, no la memoria del proceso.

### "GPU al 99 %" puede ser casi nada

Porcentajes de toda la GPU, media del recorrido:

| Pipeline | GPU ocupada | Núcleos (SM) trabajando | Potencia |
|---|---|---|---|
| fst | **99 %** | **8 %** | 70 W |
| snd | 99 % | 97 % | 218 W |
| std | 91 % | 73 % | 157 W |
| Híbrido | 94 % | 61 % | 155 W |
| Out-of-core | 88 % | 29 % | 98 W |
| OptiX | 65 % | 37 % | 75 W |

El primer número, que es el que enseña cualquier monitor, solo dice que había algo en marcha. En fst trabaja de media el 8 % de
la GPU. La causa probable *(sin comprobar)* es que reparte por átomo, y de cerca unos pocos átomos enormes ocupan unos pocos
núcleos. El out-of-core, con un 29 %, también tiene margen. Ver qué trabajo hizo cada núcleo es la fase siguiente del
perfilador.

### El out-of-core con la reserva llena

Con sitio para 256 de los 1079 bloques, y el recorrido completo en 240 cuadros (la cámara salta mucho entre uno y otro):

* En la mitad de los cuadros solo estaba cargado el **25 % de los bloques pedidos**, o menos. El resto no se dibuja en ese cuadro.
* Se cargan 76 bloques por cuadro de media, y se expulsan casi los mismos.

Con sitio para todos, solo falta algún bloque en el 9 % de los cuadros, todos entre los primeros 240, mientras carga la escena.

Es un caso extremo a propósito. Sirve de punto de partida para medir mejoras de la carga por adelantado.

## Un error de la comprobación, no del código

La prueba de que "apagado no deja rastro" falló en `streaming_manager.cpp`. Compilar dos veces **el mismo** archivo también daba
objetos distintos: `nvcc` usa archivos temporales con nombre aleatorio, y de ese nombre salen los de las lambdas. Se fijaron los
nombres temporales y se mantuvo la comparación byte a byte.

## Pruebas

* Pruebas unitarias: 13 de 13 con el perfilador apagado y 13 de 13 con él conectado.
* Apagado no deja rastro: comprobado también en los archivos de OptiX.
* Regresión completa, 20 ejecuciones por versión y ningún fallo. Apagado, ningún tiempo se sale de su tolerancia. Las imágenes
  coinciden con la referencia salvo en el caso del out-of-core con la reserva pequeña (2,77 % y 0,86 % de los píxeles), que ya
  difería en `main`: la referencia es anterior a los cambios de ese pipeline.
* Grabando y apagado dan la misma imagen en 58 de 60 capturas. Las otras dos son de std y difieren en el 0,002 % de los
  píxeles (unos 20), menos de lo que std ya variaba frente a la referencia.
* Grabando, el híbrido con 126 átomos tarda un 8 % más que la referencia. Es lo esperado: los tiempos de cuadro se miden sin
  grabar.

## Límites

* Los porcentajes son de toda la GPU, con los demás programas incluidos, y medias de 200 ms: no distinguen cuadros ni pasadas.
* fst se midió con 40 poses del recorrido y snd con 200; los demás, con 1500. De cerca son mucho más lentos.
* ImGui, SDL y OptiX reservan por su cuenta: aparece como "sin explicar".
* Una sola GPU y un solo controlador.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Profiler
cd out/build/ninja-release
$env:RS_PROFILE = "D:/sesion-1"
./bin/cuda_outofcore/cuda_outofcore_pipeline.exe --config ../../../verification/configs/package_552k.json --frames 1500 --warmup 20
python -m rastersoft_profiler memory D:/sesion-1
python -m rastersoft_profiler values D:/sesion-1
```
