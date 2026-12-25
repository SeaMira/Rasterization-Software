# 34. El visor desde el teléfono

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho (fase 4 de la propuesta de interfaz) y **probado en un teléfono real** el 25 de diciembre.
Números **medidos**, salvo donde se dice otra cosa. **Equipo:** RTX 5070 Ti, Windows 10.

![Inicio, un enlace elegido y dos pestañas de opciones](34-material/celular.png)

## Qué se buscaba

Mover la escena y cambiar opciones desde el teléfono, con la torre dibujando. El video en vivo es la fase 5. Esta fase tenía que
ser útil por sí sola, con una imagen fija al parar.

## Cómo funciona

El menú «Teléfono» muestra un código QR. El teléfono lo lee y abre una página, sin instalar nada además de Tailscale.
La página manda gestos y órdenes, y recibe imágenes.

**Se hizo más que la imagen fija del plan.** Solo con ella no se ve hacia dónde se gira. Ahora, mientras algo se mueve, llegan JPEG
más chicos por la misma conexión, y al parar llega uno completo. No reemplaza al video: gasta más datos para la misma calidad.

Decisiones y su razón:

* **El teléfono usa la misma cola de órdenes y la misma cámara que el mouse.** Sus controles salen de la declaración de las opciones
  (entrada 30), así que una opción nueva aparece sola en el teléfono.
* **Cada gesto dice todo lo que se movió desde que empezó**, no el último paso. Si uno se pierde, el siguiente lo corrige.
* **El dedo no tiene que acertar.** Se busca lo más cercano al toque, hasta un 1,2 % de la altura de la imagen.
* **La imagen toma la forma del teléfono mientras este tiene el control.** El mouse sobre la imagen lo recupera.
* **La imagen es del tamaño que la red aguanta.** Hay seis niveles, de un cuarto de resolución a completa. Se mide cuánto espera cada imagen en
  el camino. Un corte aislado no baja la calidad: esa fue la lección de la entrada 29.
* **La imagen nítida viaja en partes de 32 KB** y se abandona si la escena vuelve a moverse.
* **El dibujo nunca espera.** La tarjeta copia la imagen a un búfer, un cuadro posterior la recoge y otro hilo la comprime con el compresor de Windows.

## Quién puede entrar y qué puede pedir

Está apagado hasta que alguien lo enciende, y la barra de abajo lo avisa. El programa solo escucha en la propia torre; Tailscale lleva al
teléfono hasta él, con HTTPS y solo dentro de la red privada de la persona. La clave del código sirve una vez y dura dos minutos.

El teléfono **no puede mandar rutas ni programas**. Solo cambia opciones de una lista, con valores válidos, y abre escenas que el PC ya
ofrece. Quedan solo en el PC las opciones que abren escenas, reservan memoria o cambian los bloques del disco.

![El código en el PC](34-material/codigo.png)

## Cómo se comprobó

`tools/molecular_viewer/check_phone.py` hace 72 comprobaciones. Primero se conecta como un intruso. Después usa la página real en Chrome, con la
pantalla de un teléfono y dedos simulados. Pasó con 1AGA (126 átomos) y `package_552k` (552.008).

| Prueba | Resultado |
|---|---|
| Otra página, sin origen, otro nombre de equipo | rechazadas antes de conectar |
| Clave mala, vacía, usada o vencida | rechazadas |
| Valor fuera de límite, texto en vez de número, rutas, opciones que no son del teléfono, escena que no está en la lista | rechazados, con aviso |
| 60 órdenes seguidas | pasan 20 |
| Girar, mover, pellizcar, ver todo, vista anterior | hacen lo esperado |
| Tocar un átomo; tocar dos veces | lo elige; va hasta él |
| Cambiar entre cinco versiones | 0,6 s como máximo; sin errores de OpenGL ni CUDA |
| Cortar la red unos 10 s | la página avisa y vuelve sola |
| Página oculta | no se le manda ninguna imagen |

Velocidad con `package_552k`, girando con un dedo. **La red es simulada en el mismo PC**: no incluye Wi-Fi ni la pantalla de un teléfono.

| Red | Dedo → imagen, mediana | Imágenes por segundo | Tamaño en movimiento |
|---|---|---|---|
| Sin límite | 48 ms | 58 | 1081 × 2401 |
| 10 Mb/s | 76 ms | 48 | 378 × 840 |
| 2 Mb/s | 257 ms | 20 | 270 × 600 |

Con Tailscale real, conectando desde la propia torre: publica en 0,8 s, entra con la clave, rechaza otra página y al cerrar no deja nada
publicado. La entrada que ya usaba otro programa quedó igual. El código QR se leyó de una captura de la ventana.

El visor completo (`check.py`) también pasa, en las siete versiones y las dos escenas.

## En un teléfono real (25 de diciembre)

Poco X5 5G con Chrome, por la Wi-Fi de casa y Tailscale con conexión directa. La persona que lo usó dijo que todas las pruebas funcionaron, que la imagen
sigue bien al dedo, que ningún gesto va al revés ni a mala velocidad y que todo se lee bien. Durante la prueba cambió a OptiX y abrió otra molécula, sin
errores en el registro. **No se midieron tiempos**, y no se probó con datos móviles.

## Lo que falló o cambió en el camino

* **El visor dibujaba 1.957 cuadros por segundo sin que nadie lo mirara.** Windows no espera a la pantalla si la ventana no se ve. Ahora el
  visor se pone su propio límite. Sin eso, un visor olvidado habría alterado las mediciones de otros.
* **Llegaban 20 imágenes por segundo.** Se leía y comprimía de a una. Encadenar los dos pasos dio 30, y quitar una espera innecesaria, unas 60.
* **Las opciones tapaban la molécula.** Ahora la imagen se acomoda al espacio libre.
* **Una comprobación no podía fallar nunca** («vista anterior»). Se rehízo: la vista vuelve con 0,02 % de píxeles distintos en 1AGA y 0,37 % en
  `package_552k`, probablemente por el redondeo de la cámara.
* **Un clic se perdió una vez**, en la versión secuencial, durante la prueba del mouse. No se repitió en las tres corridas siguientes con esa escena. **No
  está explicado.**

## Además: el visor espera cuando alguien mide

Si existe el candado que usa `verification/run_one.ps1`, el visor deja de dibujar y lo dice, también en el teléfono. Sigue ocupando memoria de la
tarjeta, así que para una medición limpia conviene cerrarlo.

## Límites

* Un solo teléfono y una sola red. No se probó en un iPhone.
* Recuperar el control con el mouse no tiene prueba automática.
* No hay vuelo con joystick ni lista de vistas guardadas en el teléfono.
* Al cerrar el visor, el teléfono necesita un código nuevo.
* Si el visor se cae, la dirección queda publicada sin nada detrás. La siguiente vez que se active y desactive, se limpia.
* La imagen se comprime con funciones de Windows: en otro sistema no habría imagen.

## Reproducir

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -Optix -Targets molecular_viewer
python tools/molecular_viewer/check_phone.py package_552k out/phone_552k
```

La prueba sin tarjeta es `tests/test_phone_message.cpp`. Uso y mensajes: [docs/molecular_viewer.md](../molecular_viewer.md).
