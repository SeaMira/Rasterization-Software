# 29. Video en el celular por WebRTC (prueba)

Fecha: 2026-12-23. Código desechable, que no se subió (rama local `proto/version-switch`, carpeta `tools/webrtc_probe`). Los registros
de la conexión tampoco se publican, porque describen el teléfono y la red de una persona. Salvo donde se dice
«probable», los números son **medidos**.

## La pregunta

¿Puede la torre enviar video a un celular real por WebRTC, a través de Tailscale, sin instalar una aplicación y con poca espera?

## Cómo se probó

La torre envía un video H.264 ya grabado: 12 s de la cápside 3J3Q (2,4 millones de átomos, OptiX, 1080p) en un giro con
acercamiento. La librería es libdatachannel 0.25.0. El celular (Poco X5 5G, Chrome 159) abre una página y anota cada segundo
cuadros, pérdidas y tiempos.

**Espera medida.** El celular manda una marca cinco veces por segundo. El servidor anota qué cuadro es el primero que sale
después, y el celular mide cuándo se muestra. Incluye red, espera del cuadro y descompresión. **No incluye** dibujar ni
comprimir en vivo, ni lo que tarda el panel en encenderse.

No hizo falta tocar el cortafuegos: Tailscale ya permite la entrada a su propia dirección.

## Intento 1: datos móviles, 10 Mb/s fijos. Falló

En 626 segundos casi no se vio imagen (mediana de 0 cuadros por segundo). La conexión pasaba por un relé de Tailscale lejano,
que entregaba 1–1,8 Mb/s, y la ida y vuelta tardaba unos 400 ms. Se enviaba mucho más de lo que cabía y no había forma de bajar.

**Lección:** adaptar la calidad a la red no es una mejora para después. Tiene que estar en la primera versión.

## Intento 2: Wi-Fi, calidad adaptativa. Funciona, con una reserva

Siete niveles, de 640×360 a 0,5 Mb/s hasta 1080p a 20 Mb/s. Sube tras unos segundos limpios y baja cuando hay pérdidas o la
ida y vuelta crece. El celular **no** estaba en la red de la torre: llegó por internet, con conexión directa.

| | Primeros 7 minutos | Últimos 2,5 minutos |
|---|---|---|
| Calidad típica | 640×360, 0,5–0,9 Mb/s | 1080p a 60 cuadros/s, 19,6 Mb/s |
| Cortes | uno de unos 4 s cada ~28 s | uno de menos de 1 s |
| Orden → imagen, mediana | 85–91 ms | 93 ms |
| Orden → imagen, p95 | 111–193 ms | 112 ms |
| Ida y vuelta de la red | 15 ms (70 ms tras cada corte) | 17 ms |

En total, 44 de 598 segundos sin imagen. El usuario dijo que los átomos se distinguían y que hubo pocos tirones.
El WebSocket aguantó los 10 minutos sin cortarse.

**Los cortes, causa probable.** Siguen siempre el mismo dibujo: unos 4 s sin datos, 3 s con 70 ms de ida y vuelta y regreso a
15 ms. Encaja con que Tailscale pierde el camino directo, pasa por un relé y recupera el directo. No se pudo confirmar, porque
sus registros piden permisos de administrador. No era falta de velocidad: después la misma red llevó 20 Mb/s. Tampoco se sabe
por qué dejó de pasar.

**El adaptador reaccionó de más.** Trató cada corte como falta de velocidad y se quedó 7 minutos en la calidad más baja. Si la
pérdida es total y breve, debe esperar y volver al nivel anterior.

**Dónde se va el tiempo.** El celular tarda unos 10 ms en descomprimir 360p y 20 ms en 1080p. El navegador guarda menos de 10 ms.

## Calidad de imagen

Los átomos pequeños en movimiento se comprimen muy mal. A la izquierda el original, al centro 5 Mb/s, a la derecha 20 Mb/s
(recorte de 1080p a 60 cuadros por segundo):

![Original, 5 y 20 Mb/s](29-material/original_5_20mbps.jpg)

| Bitrate | PSNR media | Se ve |
|---|---|---|
| 5 Mb/s | 17,2 dB | manchas |
| 10 Mb/s | 20,2 dB | intermedio |
| 20 Mb/s | 21,6 dB | se reconocen los átomos |

Se comprimió con x264, perfil baseline, no con NVENC: hay que repetirlo con NVENC. Con poca red conviene bajar la resolución
y los cuadros por segundo antes que enviar 1080p con pocos bits.

## Decisiones

* WebRTC con libdatachannel queda elegido. No hace falta el plan B (WebCodecs por WebSocket).
* Calidad adaptativa desde la primera versión, que distinga un corte de una red lenta.
* Imagen nítida al parar la cámara: con este contenido es necesaria, no un lujo.
* Con relé (400 ms) solo tiene sentido mirar, no navegar. La página debe avisarlo.

## Límites

* **Falta la prueba en la Wi-Fi de casa**, que es el caso principal. La meta de la propuesta (mediana de 70 ms o menos) era para
  esa red; aquí, desde fuera, fueron 88.
* Falta sumar dibujo y NVENC en vivo.
* Un solo celular, una sesión por red. iPhone no se probó.

## Reproducir

`tools/webrtc_probe`: `path.py` hace el recorrido, el ejecutable de OptiX saca los cuadros (`--checkpoints`, `--poses`),
`encode.py` los comprime, `build.bat` compila `server.cpp` y `ana.py` resume el registro. Necesita libdatachannel 0.25.0 para
Windows, PyAV y dos entradas de `tailscale serve` (página y `/ws`). Con `SHAPE_KBPS` simula una red lenta.
