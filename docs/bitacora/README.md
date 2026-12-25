# Bitácora de investigación

Registro de lo que se hizo en este proyecto, por qué se hizo y qué se midió, escrito con palabras simples para
poder reutilizarlo en la tesis y en publicaciones.

| Entrada | Tema | Estado |
|---|---|---|
| [01](01-ooc-imagenes-correctas.md) | Out-of-core: huecos y esferas cortadas, y una comparación justa entre versiones | hecho, [PR #20](https://github.com/SeaMira/Rasterization-Software/pull/20) |
| [02](02-cuda-graphs.md) | CUDA Graphs en las versiones con CUDA | hecho, [PR #22](https://github.com/SeaMira/Rasterization-Software/pull/22) |
| [03](03-optix.md) | Versión de trazado de rayos con OptiX | hecho, [PR #23](https://github.com/SeaMira/Rasterization-Software/pull/23) |
| [04](04-bvh-bloques.md) | Out-of-core: bloques llenos y BVH con SAH | hecho, [PR #25](https://github.com/SeaMira/Rasterization-Software/pull/25) |
| [05](05-estudio-de-bloques.md) | Estudio con simulador: cómo repartir los átomos en bloques | hecho |
| [06](06-ideas-de-oclusion.md) | Ideas para mejorar las pruebas de oclusión | propuesta, sin implementar |
| [07](07-htb-bordes-de-enlaces.md) | HTB: los enlaces pequeños perdían el borde | hecho, [PR #24](https://github.com/SeaMira/Rasterization-Software/pull/24) |
| [08](08-medicion-conjunta.md) | OpenGL, HTB, CUDA Graphs y OptiX medidos juntos | hecho |
| [09](09-camara-quieta.md) | Out-of-core: con la cámara quieta bajaban los fps | hecho, [PR #25](https://github.com/SeaMira/Rasterization-Software/pull/25) |
| [10](10-proxies-cerca-de-la-camara.md) | Out-of-core: dentro de la molécula faltaban los átomos cercanos | hecho |
| [11](11-oclusion-y-streaming.md) | Out-of-core: oclusión sin errores, dibujo directo del pool y precarga | hecho |
| [12](12-htb-reserva-de-pares.md) | HTB: reservar los pares de un átomo de una sola vez | hecho |
| [13](13-escala-mil-millones.md) | Out-of-core con más de mil millones de átomos | experimento; lo que faltaba, en la 20 |
| [14](14-perfilador-propio.md) | Estudio para un perfilador propio, y tiempos del híbrido corregidos en los resúmenes de Nsight | hecho |
| [15](15-marcas-del-perfilador.md) | Marcas del perfilador en los pipelines: apagado no deja rastro | hecho |
| [16](16-tiempo-de-gpu-por-pasada.md) | Tiempo de GPU por pasada, poses guardadas, y por qué snd y std van a dos velocidades | hecho |
| [17](17-esferas-cercanas-por-tiles.md) | Out-of-core: esferas cercanas dibujadas por tiles, sin cuadros de 200 ms | hecho, [PR #31](https://github.com/SeaMira/Rasterization-Software/pull/31) |
| [18](18-proxies-enormes.md) | Out-of-core: los últimos cuadros lentos eran proxies enormes | hecho |
| [19](19-memoria-y-uso-de-la-gpu.md) | Memoria y uso de la GPU de cada pipeline: sin fugas, y una GPU "al 99 %" que usa el 8 % | hecho |
| [20](20-preparar-por-partes.md) | Out-of-core: preparar escenas que no caben en RAM (3.803 millones de átomos) | hecho, [PR #35](https://github.com/SeaMira/Rasterization-Software/pull/35) |
| [21](21-leer-con-varios-hilos.md) | Out-of-core: leer el disco con varios hilos, 20 veces menos bloques por llegar | hecho, [PR #36](https://github.com/SeaMira/Rasterization-Software/pull/36) |
| [22](22-vista-por-sm.md) | Vista por SM: fst espera a un solo hilo, snd paga cada tile entero, y lo que cuesta medir | hecho |
| [23](23-giros-rapidos-y-disco.md) | Out-of-core: giros rápidos sin huecos, y elección automática del disco | hecho, [PR #38](https://github.com/SeaMira/Rasterization-Software/pull/38) |
| [24](24-visor-del-perfilador.md) | El visor del perfilador: 6 grupos de SM en todos los pipelines, y con CUDA los cuadros se solapan en la GPU | hecho |
| [25](25-cambio-de-version.md) | Cambiar de versión dentro de un mismo programa: imágenes iguales y sin perder memoria | prueba hecha |
| [26](26-rutas-de-camara.md) | Rutas de cámara: curva suave a velocidad constante que se repite bit a bit, capturas fuera de los cuadros medidos y cuadro de la dinámica molecular en cada pose | hecho |
| [27](27-imgui-con-paneles.md) | ImGui 1.93.1 con paneles acoplables, comprobado en los siete programas | hecho |
| [28](28-visor-molecular.md) | El visor molecular: las siete versiones en una ventana con paneles | hecho |
| [29](29-video-en-el-celular.md) | Video en el celular por WebRTC: funciona en Wi-Fi, no con un relé lento | prueba hecha |
| [30](30-opciones-del-visor.md) | Una sola lista de opciones para el visor: panel, `--set`, archivos, buscador y deshacer | hecho |
| [31](31-listas-de-lo-visible.md) | Out-of-core: listas del tamaño de lo que se ve, 808 MB menos en la célula | hecho, [PR #46](https://github.com/SeaMira/Rasterization-Software/pull/46) |
| [32](32-oclusion-de-nodos-lejanos.md) | Out-of-core: los nodos lejanos también pasan la oclusión, y por qué no hay niveles de detalle por píxeles | hecho, [PR #48](https://github.com/SeaMira/Rasterization-Software/pull/48) |
| [33](33-caja-exacta-y-profundidad.md) | Out-of-core: probar menos píxeles por esfera | hecho, [PR #47](https://github.com/SeaMira/Rasterization-Software/pull/47) |
| [34](34-control-desde-el-telefono.md) | El visor desde el teléfono: gestos, opciones y una imagen que sigue a la red | hecho; falta probarlo en un teléfono real |
| [36](36-bloques-comprimidos.md) | Out-of-core: bloques de 4 KB y lecturas de varios bloques, casi cuatro veces menos huecos | hecho, [PR #51](https://github.com/SeaMira/Rasterization-Software/pull/51) |
| [37](37-formula-rayo-esfera.md) | Una fórmula rayo-esfera que no pierde decimales lejos de la cámara | hecho; falta medir en la tarjeta |
| [38](38-elipsoides.md) | Elipsoides en lugar de esferas grandes para los grupos de átomos | hecho; falta medir en la tarjeta |
| [39](39-bloques-comprimidos-en-la-tarjeta.md) | Bloques comprimidos también en la memoria de la tarjeta | hecho y apagado; falta medir en la tarjeta |

## Cómo leer las entradas

Cada entrada sigue el mismo orden: el problema, la idea, lo que se probó y se descartó, cómo funciona, cómo se midió,
los números, lo que significan y sus límites. Hay tres tipos de números y siempre se dice cuál es cuál:

* **Medido**: sale de ejecutar el programa real en la máquina de pruebas.
* **Simulado**: sale de `tools/block_quality`, que calcula en CPU qué bloques pasarían cada prueba. Sirve para
  comparar estructuras de datos; no predice milisegundos.
* **Esperado**: es una hipótesis que todavía nadie comprobó.

## Máquina de pruebas

| Parte | Modelo |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti (arquitectura Blackwell), driver 610.88 |
| CPU | AMD Ryzen 5 5600X, 6 núcleos |
| Sistema | Windows 10 Pro, Visual Studio 2022, CUDA 13.3 |

## Glosario

* **Átomo, esfera**: aquí son lo mismo; cada átomo se dibuja como una esfera.
* **Bloque**: grupo de hasta 512 átomos. Es la unidad que se lee del disco y se copia a la GPU.
* **Pool, ranura**: memoria de la GPU reservada para bloques. Cada ranura guarda un bloque.
* **LRU**: regla para elegir qué bloque sacar del pool cuando está lleno: el que lleva más tiempo sin usarse.
* **AABB**: caja con lados paralelos a los ejes que encierra un objeto. Es barata de probar.
* **Frustum**: la parte del espacio que ve la cámara. *Frustum culling* es descartar lo que queda fuera.
* **Oclusión**: algo está dentro de la vista pero tapado por otra cosa. *Occlusion culling* es descartarlo.
* **Hi-Z**: versión reducida de la imagen de profundidad. Cada casilla guarda la profundidad más lejana de su zona.
  Si un bloque entero está detrás de ese valor en todas las casillas que toca, está tapado.
* **Conservador**: una prueba es conservadora si nunca descarta algo visible, aunque deje pasar cosas tapadas.
* **Octree**: árbol que parte el espacio en 8 cubos iguales, y cada cubo otra vez en 8.
* **BVH**: árbol de cajas en el que cada caja encierra a sus hijas. Se adapta a los objetos y no a una grilla.
* **SAH**: regla para construir un BVH. Prefiere los cortes que dejan cajas con poca superficie, porque la
  probabilidad de que un rayo toque una caja es proporcional a su superficie.
* **Orden Morton**: forma de recorrer el espacio en una sola línea, de modo que puntos cercanos suelan quedar cerca.
* **Proxy o representante**: esfera o elipsoide que se dibuja en lugar de un bloque entero cuando está muy lejos.
* **Mediana, media, p95**: la mediana es el cuadro típico; la media incluye los cuadros lentos; el 95 % de los cuadros
  tarda menos que el p95.
