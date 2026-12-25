# 37. Video en vivo en el teléfono

**Fecha:** 25 de diciembre de 2026. **Estado:** programado (fase 5 de la propuesta de interfaz); **pruebas a medio hacer**: ver
«Qué falta probar». Números **medidos** en un solo PC con red simulada. **Equipo:** RTX 5070 Ti, Windows 10.

## Qué se buscaba

La fase 4 (entrada 34) mandaba imágenes JPEG sueltas mientras la escena se movía. Funcionó bien en el teléfono, por la Wi-Fi de casa. Pero cada
JPEG viaja completo, aunque se parezca al anterior, y una pérdida en la red hace esperar a todo lo que viene detrás. Un video manda solo lo que cambia.

Meta de la propuesta: en casa, a 1080p y 60 cuadros por segundo, 70 ms o menos de mediana y 120 ms o menos de p95, durante 30 minutos.

## Cómo funciona

1. OpenGL deja la imagen al tamaño en que va a viajar.
2. CUDA la copia. Nunca pasa por la memoria del PC.
3. NVENC, un circuito de la tarjeta aparte del que dibuja, la comprime en H.264. Lo hace otro hilo: el dibujo no espera.
4. Viaja por WebRTC en paquetes que no esperan a los perdidos.
5. Al parar, llega el mismo JPEG completo de antes, encima del video.

Decisiones y su razón:

* **El JPEG completo al parar se queda.** Es más nítido que cualquier video y ya funcionaba.
* **Las imágenes sueltas quedan de respaldo.** Si el video no conecta, no llega o el teléfono no lo puede mostrar, se usan solas.
* **Un mismo reloj para video e imágenes.** Así la página nunca pone algo viejo encima de algo nuevo.
* **Los gestos van por el canal rápido**, que puede perder mensajes. No importa, porque cada uno dice todo lo que se movió. El último va por el seguro.
* **La calidad sigue a la red desde el principio** (lección de la entrada 29): de 0,4 a 30 Mb/s. Con pocos bits baja el tamaño antes que llenar la imagen de manchas.
* **H.264 básico.** Todos los teléfonos lo descomprimen con su propio circuito. HEVC o AV1 gastarían menos, pero no todos los navegadores los aceptan.
* **Sin repartir bits por zonas** (AQ): se los quita a donde hay detalle, y aquí el detalle son los átomos.
* **`--minimized`** abre el visor sin tapar la pantalla.

**Seguridad.** El video solo escucha en la dirección de Tailscale de la torre y va cifrado. La forma de conectarse viaja por la página, así que solo la
recibe quien ya entró. No se usa ningún servidor ajeno. Las direcciones que manda el navegador se descartan: la torre responde, pero nunca
llama adonde le digan. Por el canal del video solo se aceptan gestos.

## Lo que se midió

Página real en Chrome, dedos simulados y una red simulada que descarta paquetes, con `package_552k` (552.008 átomos):

| Red | Dedo → imagen, mediana | p95 | Imágenes por segundo | Tamaño | Fase 4, mediana |
|---|---|---|---|---|---|
| Sin límite | 49 ms | 50 ms | 55 | 1080 × 2400 | 48 ms |
| 20 Mb/s | 50 ms | 50 ms | 55 | 648 × 1440 | – |
| 10 Mb/s | 33 ms | 50 ms | 55 | 648 × 1440 | 76 ms |
| 2 Mb/s | 50 ms | 66 ms | 29 | 270 × 600 | 257 ms |

Con una red buena la espera es parecida a la de la fase 4: entre corridas la mediana fue de 33 o 49 ms, un cuadro de diferencia. **La ganancia está en las redes
lentas.** Estos números no incluyen la Wi-Fi, la descompresión en un teléfono ni su pantalla.

| Otra medida | Resultado |
|---|---|
| Comprimir una imagen de 1080 × 2400 | 2,3 ms |
| Esperar a que la tarjeta dibuje y copie | 2 a 3 ms |
| 5 minutos casi sin parar a 30 Mb/s | mediana 33 ms, p95 50 ms; ninguna pausa de más de 100 ms en 17.161 cuadros (la mayor, 83 ms) |
| Memoria del programa tras 30 conexiones | sin crecimiento claro: 1.196 → 1.231 MB |
| Color del fondo, quieto y en video | (255, 255, 1) y (254, 255, 0) |

![Quieto; video a unos 7 Mb/s; video a 30 Mb/s](37-material/quieto_7_30mbps.png)

*Recortes del mismo tamaño: la imagen completa al parar, el video a unos 7 Mb/s y a 30 Mb/s. No son la misma vista.*

## Lo que falló en el camino

* **La calidad se hundía a 0,4 Mb/s en una red perfecta.** El navegador estima cuánto cabe según lo que recibe, y con la escena quieta no recibe nada.
  Ahora esa estimación solo cuenta si es menor que lo que se está enviando.
* **Con 3 % de pérdidas no volvía a subir.** Un paquete perdido y recuperado se contaba dos veces. Se corrigió y se permite hasta 7 %. **Falta repetir la prueba.**
* **Si se cerraba solo el camino del video, la imagen se congelaba más de 10 segundos.** WebRTC tarda en darse cuenta. Ahora, tras tres informes seguidos del teléfono
  sin paquetes (cerca de 1,5 s), se pasa a imágenes sueltas. **Falta repetir la prueba.**
* **El visor de las pruebas se abría encima de lo que se hacía en el PC**, y alguien lo cerró a mitad de una. De ahí salió `--minimized`.
* **Dos comprobaciones estaban mal**, no el visor: una tomaba un átomo por el fondo y otra medía el ritmo justo después de una pausa.

## Qué falta probar

Las pruebas se detuvieron porque la tarjeta se necesitaba para otra cosa. La última corrida completa, **anterior a los últimos arreglos**, tuvo 118
comprobaciones: con 1AGA falló una y con `package_552k`, cuatro. Las causas de cuatro de esas cinco están arriba. La quinta fue lentitud de las imágenes sueltas a 10 Mb/s: 150 ms, justo en el límite, frente a 76 ms en la
entrada 34. No está explicada.

* Repetir `check_phone.py` con las dos escenas y `check.py`, que no se ha corrido con estos cambios.
* Probarlo con Tailscale real y en el teléfono: 30 minutos en la Wi-Fi de casa, que es la meta de la propuesta.
* Memoria de la tarjeta: en 20 conexiones no se vio que creciera (946, 653 y 987 MiB), pero la prueba no terminó.
* Cuánto le quita al dibujo tener el video encendido. Sin un teléfono conectado, ese código no trabaja.

## Límites

* Solo Windows con una tarjeta NVIDIA. Sin CUDA, el programa se compila igual y usa imágenes sueltas.
* No se probó en un iPhone ni en Firefox.
* Al compilar se descarga libdatachannel ya compilada (MPL-2.0, fijada por versión y contenido). Su DLL va junto al programa.

## Reproducir

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix -Targets molecular_viewer
python tools/molecular_viewer/check_phone.py package_552k out/phone_552k
```

La prueba sin tarjeta es `tests/test_phone_rate.cpp`. Uso y mensajes: [docs/molecular_viewer.md](../molecular_viewer.md).
