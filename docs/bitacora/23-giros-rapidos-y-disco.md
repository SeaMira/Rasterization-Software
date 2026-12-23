# 23. Out-of-core: giros rápidos sin huecos y elección del disco

Fecha: 2026-12-23. Números **medidos**, 1024×1024, `hiz_two_phase`, CUDA Graphs, disco NVMe con la caché vaciada antes de cada
pasada.

## El problema

Tras leer con varios hilos ([entrada 21](21-leer-con-varios-hilos.md)) quedaban huecos en un solo sitio: al girar rápido. En la
célula de 3.803 millones de átomos llegaban a faltar más de 5.000 bloques de golpe, y donde falta un bloque se ve el fondo.

Además, el archivo de bloques se guardaba siempre en la carpeta del programa. Si esa carpeta está en un disco mecánico, una
escena grande no sirve, y para cambiarlo había que saberlo y editar la configuración.

## Lo que se hizo para los giros

**1. Una esfera de relleno mientras llega el bloque** (`stand_ins`). El programa ya guarda, para cada grupo de bloques, una esfera
que lo representa de lejos (proxy). Si un bloque no ha llegado, se dibuja la de su grupo, siempre por detrás de cualquier átomo real:
solo rellena píxeles que quedarían vacíos. Tampoco cuenta para decidir qué está tapado, así que no puede esconder nada verdadero.

**2. Pedir lo que hay al lado** (`prefetch_around`). La precarga miraba 12 cuadros por delante. Ahora mira también más lejos en el
sentido del giro y, si la cámara no gira, justo fuera de la imagen por los cuatro lados, un lado cada vez. Usa como mucho 1/8 de la
memoria de bloques por lado, y nunca pasa por delante de los bloques que hacen falta ya.

**3. La precarga, en su propio hilo.** Recorrer el árbol de 7,4 millones de bloques cuesta entre 2 y 6 ms.

**4. Límites más altos.** De 256 a 1.024 bloques por cuadro y de 8 a 32 hilos de lectura.

### Lo que falló por el camino

* **Dibujar la esfera a su profundidad real.** Parecía lo natural, pero daba *más* error que el hueco: en una escena densa
  la esfera es más gruesa que lo que representa y tapaba átomos correctos. Por eso ahora queda detrás de todo.
* **Precargar en el hilo que dibuja.** Llegaban los bloques, pero cada llamada costaba de 2 a 6 ms de cuadro.
* **Precargar solo los lados, sin subir los límites.** Apenas cambiaba nada (1.213 píxeles de fondo en vez de 1.237): los bloques
  se sabían, pero no cabían por la puerta.

## Resultados

![Bloques que faltan a lo largo del recorrido](23-material/huecos.png)

Tres pasadas intercaladas de 12.000 cuadros por versión:

| | antes | ahora |
|---|---|---|
| bloques que faltan (media por pasada) | 47,4 / 47,5 / 49,1 | **15,0 / 15,8 / 14,5** |
| pico | unos 5.300 | **unos 1.870** |
| cuadros a los que les faltan más de 10 | 12–14 % | **4 %** |
| mediana (ms) | 1,79 / 1,63 / 1,97 | 2,10 / 2,03 / 2,06 |
| media (ms) | 2,15 / 2,12 / 2,33 | 2,16 / 2,12 / 2,47 |
| p95 (ms) | 5,54 / 5,83 / 5,43 | **3,25 / 2,98 / 3,36** |
| bloques subidos | 324.000 | 545.000 |

El cuadro típico es unos 0,2 ms más lento, porque se suben más bloques. Los cuadros lentos habituales mejoran más de 2 ms.

Imagen con la cámara en movimiento, comparada con la misma vista ya cargada. «Fondo de más» son los píxeles donde se ve el
fondo y no debería:

| | giro lento: fondo de más / error medio | giro rápido: fondo de más / error medio |
|---|---|---|
| nada | 261 / 1,30 | 1.237 / 3,50 |
| solo esferas de relleno | 15 / – | 6 / – |
| solo precargar los lados | 256 / – | 1.213 / – |
| **las dos** | **10 / 0,90** | **8 / 3,42** |

![Detalle durante el giro](23-material/giro.png)

*Detalle de 160×160 píxeles en el giro rápido. Izquierda: la imagen correcta. Centro: antes, con el hueco. Derecha: ahora.*

El hueco desaparece, pero **el detalle no**: en la imagen de la derecha aún faltan átomos, y en el giro rápido el error medio
apenas baja. El relleno evita el parpadeo del fondo; no sustituye a los átomos.

**Escenas normales**: igual de rápidas. Tres pasadas intercaladas de 2.000 cuadros, mediana: rejilla 1,050 ms antes y ahora; VIH
0,953 ms antes y ahora.

### Pausas aisladas: no las causa esta versión

En algunos cuadros sueltos el programa se para. En las primeras pasadas, con otros programas ocupando entre el 27 y el 77 % del
procesador, pasaba en las dos versiones y cada vez en un sitio distinto:

| | pasadas | cuadro más lento de cada pasada (ms) |
|---|---|---|
| antes | 5 | entre 134 y 1.007 |
| ahora | 8 | 92, 170, 435, 485, 513, 593, 1.014 y 4.171 |

Como la peor salió con la versión nueva, se buscó la causa el mismo día con 13 pasadas más y cronómetros dentro del programa
(`23-material/pausas`). El equipo estaba más tranquilo, y el cuadro más lento de cada pasada quedó **entre 33 y 143 ms**.

**¿Dónde se para?**

1. *¿Se para el equipo entero?* No. Un programa vigilante que solo se despierta cada milisegundo no notó casi nada (7 pasadas).
2. *¿Es nuestro código en el procesador?* Casi nunca. El hilo que dibuja está esperando a que la GPU termine el cuadro. No espera ni al
   cerrojo de los hilos de lectura ni a la precarga, que eran los sospechosos.
3. *¿Tarda la GPU en nuestro trabajo?* Tampoco. En 24 de los 26 cuadros en los que la GPU tardó más de 30 ms, casi todo ese tiempo es un
   **hueco entre un cuadro y el siguiente**, en el que nuestra cola de CUDA no ejecuta nada. Nuestros pasos suman unos 3 ms.
   En los otros 2, el tiempo se fue en el tramo de la prueba de visibilidad.
4. *¿Usa la GPU otro programa en ese momento?* No se vio ninguno que la usara más de 2 ms durante una pausa.

O sea: el trabajo está enviado, la GPU está libre y aun así tarda en empezar. Eso apunta al sistema de ventanas o al controlador
gráfico. Si es así, tiene que pasar también en versiones que no leen del disco, y pasa:

| Tres pasadas de cada uno | duración de la pasada | cuadros de más de 16,7 ms | más lento (ms) |
|---|---|---|---|
| out-of-core, VIH (todo cargado) | 19–25 s | 2 / 2 / 156 | 39 / 27 / 60 |
| híbrido (CUDA), VIH | 7–9 s | 0 / 0 / 39 | 6 / 3 / 67 |
| OpenGL estándar, sin CUDA, rejilla | 17–18 s | 10 / 35 / 0 | 42 / 49 / 7 |

**Conclusión**: las pausas no vienen de esta versión ni de leer del disco; las tiene hasta OpenGL estándar. Aparecen por rachas:
una pasada sale limpia y la siguiente no.

**Lo que no se sabe**: qué pieza de Windows o del controlador las causa. Y la pausa de 4,2 s no se ha repetido en 13 pasadas, así que
su causa concreta sigue sin demostrarse. Al publicar tiempos conviene usar la mediana y el p95 y repetir pasadas; el máximo de
una sola pasada no dice nada del programa.

## Elegir el disco

Un disco mecánico tarda unas 100 veces más que un SSD en cada lectura suelta. Ahora el programa lo resuelve solo:

* **Detecta los discos** y de qué tipo son (NVMe, SSD, mecánico, externo). Se lo pregunta a Windows, sin permisos de administrador.
* **Elige uno por defecto**: el más rápido en el que quepa la escena. Entre iguales, el de la carpeta de trabajo, y luego el que
  tenga más espacio. Los externos, solo si no hay otro.
* **Se puede cambiar en marcha** en la lista «Disk» del panel. La escena se prepara de nuevo en el otro disco, o se reutiliza
  si ya estaba allí. La elección se recuerda en `ooc_disk.txt`.
* En la configuración, `outofcore.data_dir` admite `"auto"` (lo normal), un disco (`"S:"`) o una carpeta.
* Un botón borra los datos que queden en los demás discos. Solo toca los tres archivos que escribe el programa.

Comprobado en el programa real, en un equipo con dos NVMe (C:, S:) y uno mecánico (D:, el de trabajo):

| Caso | Resultado |
|---|---|
| sin elegir nada | usa S: |
| cambiar a D: con el programa en marcha | prepara la escena allí y avisa de que es mecánico |
| arrancar de nuevo | sigue en D: |
| volver a automático | S:, y olvida la elección |
| elegir C:, donde la célula no cabe | avisa y no cambia nada |
| arrancar con C: recordado y una escena que no cabe | usa S: y dice por qué |
| la célula ya preparada en S: | la reutiliza, en medio segundo |

Los cambios se hicieron con `--toggle disk=D:`, que llama a lo mismo que la lista del panel. La lista y el botón de borrar no se
probaron con el ratón.

### ¿Y cuántos hilos en un disco mecánico?

Los 32 hilos se eligieron con un NVMe. En un disco mecánico hay una sola cabeza que se mueve, y leer muchas cosas a la vez podría
empeorar. Se midió en D: con 64 cápsides (156 millones de átomos, 3,3 GB) y la caché vaciada, tres pasadas intercaladas de 12.000
cuadros por valor:

| hilos | bloques cargados por pasada | bloques que faltan (media) por pasada | cuadros de más de 16,7 ms |
|---|---|---|---|
| 1 | 14.514 / 14.382 / 14.775 | 3.179 / 3.216 / 3.245 | 1 / 4 / 6 |
| 4 | 13.835 / 13.413 / 7.650 | 3.142 / 3.200 / 3.865 | 7 / 13 / 4 |
| 8 | 14.946 / 14.542 / 14.532 | 3.084 / 3.127 / 3.102 | 6 / 13 / 9 |
| 16 | 17.257 / 15.082 / 15.659 | 2.980 / 3.203 / 3.122 | 5 / 8 / 13 |
| **32** | **18.631 / 18.068 / 18.483** | 3.062 / 3.146 / 3.150 | 11 / 14 / 12 |

* **32 hilos no empeoran la carga: leen un 25 % más que 8.** Lo probable es que el disco ordene las peticiones que tiene a la vez para
  mover menos la cabeza *(no comprobado)*.
* **Pero no arregla nada**: faltan unos 3.100 bloques de media con cualquier valor. La mediana del cuadro es de 1,1 a 1,3 ms en todos.
* Con 32 hay unos 12 cuadros lentos de 12.000, y con 1 hilo unos 4. Son pocos y varían mucho; no se buscó la causa.
* El programa **no elige los hilos según el disco**: se quedan los 32 para todos.

El límite es otro. Se leen unos 1.000 bloques sueltos por segundo, unos 11 MB/s. Un disco así da mucho más si lee
seguido, así que lo que podría ayudar es leer de una vez bloques vecinos, no añadir hilos. Mientras tanto, para una escena que no
cabe en la memoria de bloques hace falta un SSD.

La tercera pasada de 4 hilos cargó la mitad que las otras dos y no se sabe por qué. Otros
programas del equipo compilaban o usaban la GPU entre pasadas.

## ¿La imagen es la correcta?

Con la cámara quieta y todo cargado, el resultado tiene que ser idéntico al de antes:

| Comparación con la versión anterior | píxeles distintos |
|---|---|
| rejilla y VIH, 14 vistas | 0 |
| rejilla sin las dos técnicas, y sin oclusión | 0 |
| VIH sin CUDA Graphs | 0 |
| célula completa, 6 vistas; también sin relleno; también sin precargar los lados y sin CUDA Graphs | 0 |

Pasan las 16 pruebas unitarias; `test_data_disk` es nueva.

## Límites

* En un solo disco mecánico y con una sola escena se probó de 1 a 32 hilos.
* Detectar los discos solo funciona en Windows. En otro sistema se usa la carpeta de trabajo, como antes.
* Con más bloques por cuadro, la memoria intermedia pasa de 7 a 31 MB.

## Cómo repetirlo

```bash
DATA=<carpeta con parts_blocks.bin> bash docs/bitacora/23-material/vuelo_frio.sh ninja-release ahora "" max_requests_per_frame=1024
python docs/bitacora/23-material/vuelo_resumen.py ahora
# sin las técnicas nuevas y con los límites de antes:
DATA=... bash docs/bitacora/23-material/vuelo_frio.sh ninja-release antes "'--toggle','stand_ins,prefetch_around'" io_threads=8
# hilos en un disco mecánico (la primera vez prepara la escena; 3J3Q.cif.gz va en assets/molecules):
DATA=<carpeta en el disco mecánico> bash docs/bitacora/23-material/hilos_mecanico.sh ninja-release hd_32 32
```
