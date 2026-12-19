# 15. Marcas del perfilador en los pipelines

Rama: `feat/profiler-marks`. Fecha: 19 de diciembre de 2026. Todos los números son **medidos**.

Es la fase 0 del [perfilador propio](14-perfilador-propio.md): conectar los dos repositorios y demostrar que, apagado, el
perfilador no cambia nada. La grabación está en la bitácora de `rastersoft-profiler`.

## El problema

Para saber cuánto tarda cada pasada, el programa tiene que decir dónde empieza y dónde termina. Eso obliga a escribir
algo dentro del código que se quiere medir. Si ese añadido cuesta, se mide otro programa. Y si queda ahí siempre, todos
los resultados futuros lo pagan, aunque nadie esté midiendo.

## La idea

Cada pasada lleva una **marca** de una línea, por ejemplo `PF_GL("Clear");`. Hay tres estados:

| Estado | Qué queda en el programa |
|---|---|
| Apagado (por defecto) | Nada. La marca se convierte en una instrucción vacía y el perfilador ni se descarga |
| Dormido | Al entrar y al salir de la pasada, mirar si hay que grabar |
| Grabando | Dos lecturas del reloj y un registro en memoria por marca |

Donde ya había una función o una etiqueta común (la que lanza los shaders en fst y snd, y los rangos NVTX de las versiones
CUDA), la marca se puso allí dentro. Así, una pasada nueva queda marcada sin que nadie se acuerde de hacerlo.

## Cómo se comprobó que apagado no deja rastro

No basta con medir y no encontrar diferencia: una medición con ruido tampoco la encuentra. Por eso se compara el
**resultado del compilador**. `verification/check_profiler_off.py` compila cada archivo con marcas dos veces, tal como está
y con esas líneas en blanco, y exige que los dos archivos objeto sean iguales **byte a byte**.

Falta saber si esa comparación detectaría un problema. Para eso hay un control: una tercera compilación con marcas que
llaman a una función. Esa tiene que salir distinta.

| Resultado | |
|---|---|
| Marcas comprobadas | 38, en 10 archivos: los seis pipelines, OptiX, el visor, los efectos y las funciones comunes |
| Iguales byte a byte | 10 de 10 archivos compilados |
| El control se nota | En todos los que generan código a partir de una marca |

La comprobación encontró además un error en la primera versión: el perfilador se activaba solo para los archivos de C++, y
los `.cpp` del out-of-core los compila CUDA. Encendido, esa versión habría salido sin datos y sin ningún aviso.

## Regresiones

La matriz de `verification/` (18 casos) da 16 correctos y 2 avisos, los dos del out-of-core. Se compiló `main` sin estos
cambios y **da los mismos dos avisos, con los mismos números**:

| Caso | Aviso | Con las marcas | `main` sin ellas |
|---|---|---|---|
| `package_552k` | mediana frente a la referencia | de +4,3 a +9,5 % | de +8,0 a +9,6 % |
| `package_552k_ooc_evict` | píxeles distintos en dos vistas | 1,41 y 0,86 % | 1,41 y 0,86 % |

La referencia guardada se hizo el 18 de diciembre a las 17:50, antes de los PR #25 y #26, que cambiaron ese pipeline. Esa
es la causa más probable, aunque no se comprobó cuál de los cambios lo produce. Falta revisarlo y renovar la referencia.

## Cuánto cuesta encendido

| | Costo por marca | En un cuadro de snd (10 marcas, 205 µs) |
|---|---|---|
| Dormido | 0,8 ns | 0,004 % |
| Grabando | 56 ns | 0,27 % |
| Etiqueta de OpenGL que ya existía | 7 ns | |
| Rango NVTX que ya existía | 0,8 ns | |

El costo por marca se midió en un bucle. La última columna es una **cuenta**, no una medición: se intentó medir en el
programa completo y el ruido es mucho mayor que ese costo (detalles en la bitácora de `rastersoft-profiler`). Las etiquetas
que el proyecto emitía siempre cuestan tan poco que no vale la pena apagarlas. Con Nsight conectado costarán más.

## Lo que enseñan las primeras grabaciones

Las marcas guardan todavía tiempo de **CPU**, y se ve por qué eso no basta. En fst con `1aga` el cuadro dura 6,1 ms y las
pasadas suman menos de 1 µs. La CPU solo entrega las órdenes, y la espera aparece en otro sitio. Para saber qué pasada
cuesta hace falta el reloj de la GPU, que es la fase 1.

## Límites

* Igual byte a byte vale para el compilador y las opciones de esta máquina. Por eso es un programa que se puede repetir,
  y no un dato.
* La marca del Hi-Z del out-of-core falta en esta rama: el PR #27 mueve esa pasada a una función que ya queda marcada.

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix
python verification/check_profiler_off.py
```
