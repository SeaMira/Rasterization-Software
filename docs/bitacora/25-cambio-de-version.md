# 25. Cambiar de versión dentro de un mismo programa (prueba)

Fecha: 2026-12-23. Código desechable, que no se subió (rama local `proto/version-switch`); lo reemplaza el visor de la entrada 28. Todos los números son **medidos**, 1024×1024, cámara quieta.

## La pregunta

Queremos un solo visor en el que se pueda elegir la versión del rasterizador. Hoy cada versión es un ejecutable. F7 ya
destruye y crea un renderer en la misma ventana, pero siempre de la misma versión. Faltaba saber si versiones **distintas**
(CUDA, OpenGL, OptiX y CPU) pueden turnarse en un proceso sin cambiar la imagen, sin perder memoria y sin errores.

## Cómo se probó

`version_switch` contiene seis versiones: híbrida, std, OptiX, fst, snd y seq. Para el visor es un renderer más, así que
`viewer.cpp` no cambió. Por dentro, cada cierto número de cuadros destruye la versión activa y crea la siguiente: nunca hay
dos vivas. En el último cuadro de cada visita compara la imagen con una captura del ejecutable aislado, y anota memoria,
tiempos y errores de OpenGL y CUDA.

Cada versión CUDA es una biblioteca aparte, con las mismas opciones de compilación que su ejecutable. Los siete ejecutables
no se tocaron. La versión out-of-core (OOC) quedó fuera porque otro hilo la está cambiando.

**Control:** con las referencias cambiadas a propósito, la prueba marca 99,94 % de píxeles distintos. Sí detecta diferencias.

## Resultado: se puede

| Prueba | Cambios | Imagen frente al ejecutable aislado | Errores |
|---|---|---|---|
| híbrida ↔ std, 552 mil átomos | 50 | idéntica, bit a bit | 0 |
| híbrida ↔ OptiX | 50 | idéntica | 0 |
| std ↔ OptiX | 50 | idéntica | 0 |
| híbrida, std, OptiX | 300 | idéntica | 0 |
| las seis | 36 | idéntica | 0 |
| las seis, con contornos (usan profundidad e identificadores) | 18 | idéntica (*) | 0 |
| híbrida, std, OptiX, fst, snd, con oclusión | 25 | idéntica | 0 |
| híbrida, std, OptiX, fst en 3J3Q | 24 | idéntica, salvo std: 0,137–0,152 % | 0 |

(*) Se compara la imagen antes de los contornos.

**std en 3J3Q varía por sí sola.** Siete corridas del ejecutable aislado difieren entre ellas entre 0,115 y 0,143 %, con el
mismo valor máximo de canal (208). El máximo del prototipo, 0,152 %, queda apenas por encima, y muy por debajo del límite de
`compare.py` (al menos 0,5 puntos sobre el ruido). La causa probable es el orden en que las esferas entran en la lista; no se comprobó.

## Memoria

**No crece.** Entre los cambios 5 y 50 (híbrida ↔ std) la memoria de la GPU quedó igual, 0 MiB; el límite era 10. En 300
cambios subió 0,13 MiB. La memoria del proceso se estabiliza cerca de 1.000 MiB, con subidas y bajadas de unos 30. En la prueba
de 300 pasó de 1.007 a 1.027 en la híbrida y de 1.085 a 1.061 en OptiX.

**Hay un coste fijo.** Después de usar CUDA y OptiX, sus contextos quedan abiertos. Memoria total de la tarjeta (en reposo, 587 MiB):

| Versión activa | Ejecutable aislado | Programa conjunto, tras usar las tres |
|---|---|---|
| híbrida | 972 MiB | 1.210 MiB |
| std | 674 MiB | 1.101 MiB |
| OptiX | 1.143 MiB | 1.163 MiB |

Si se abre el programa conjunto y se usa una sola versión, gasta como su ejecutable. En una tarjeta de 16 GB no molesta, pero
sí importa para OOC, que reserva memoria según la que haya libre: hay que medirlo cuando se integre.

## Tiempos

| Versión | Destruir + crear | Primer cuadro | Cuadro aislado | Cuadro en el conjunto |
|---|---|---|---|---|
| híbrida | ~5 ms | 5,6 ms | 2,06–2,07 ms | 2,06 ms |
| std | ~14 ms | 3,9 ms | 2,07–2,09 ms | 2,06 ms |
| OptiX | ~62 ms | 0,7 ms | 0,63–0,64 ms | 0,62 ms |
| fst | ~16 ms | 2,9 ms | 1,77–1,78 ms | 1,71–1,77 ms |

(552 mil átomos, punto 195 del recorrido.) El cambio normal tarda menos de 0,1 s. La primera vez que se usa una versión
cuesta más: el primer cuadro de la híbrida tardó 0,8 s. Conviene mostrar la última imagen mientras tanto.

Con oclusión, std parecía más lenta en el conjunto (0,68–1,19 ms frente a 0,28–0,46). Era por visitas de solo 15 cuadros:
std tarda en estabilizarse, también aislada. Con visitas de 100 cuadros da 0,28–0,37 ms.

## Límites

* No se probó OOC, ni cambiar el tamaño de la ventana, ni la cámara en movimiento, ni una trayectoria.
* snd (93 ms) y seq (1,6–3,3 s) son lentas en esta escena también aquí; cambiar de programa no lo arregla.
* Las cifras para publicar siguen saliendo de los ejecutables aislados.

## Decisión

El visor único es viable y no hace falta un proceso por versión. La única regla necesaria es la prevista: una versión viva a la vez.

## Reproducir

```
powershell -File verification/build.ps1 -Optix -Targets version_switch,std_gpu_cull,cuda_hybrid_binning_pipeline,fst_gpu_cylinders,snd_gpu_cylinders,seq_cylinder_proj
python tools/version_switch/run.py refs package_552k 195 out/switch
python tools/version_switch/run.py switch package_552k 195 out/switch hybrid,std 50
```

Una fila por cambio, en `25-material/`. 3J3Q hay que copiarla a `assets/molecules` del directorio de compilación.
