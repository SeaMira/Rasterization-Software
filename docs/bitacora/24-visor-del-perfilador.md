# 24. El visor del perfilador y los grupos de SM

**Fecha:** 23 de diciembre de 2026. **Estado:** hecho. Todos los números son **medidos** salvo donde se indica.
**Equipo:** RTX 5070 Ti (70 SM), controlador 610.88, Windows 10, 1024×1024. Escena `package_552k` (552.008 átomos).

## Qué cambia

El rasterizador no cambia: solo fija la versión del perfilador que trae el visor (fase 4 de `rastersoft-profiler`, entrada 06
de su bitácora) y `docs/profiler.md` explica cómo usarlo.

```bash
pip install imgui-bundle
python -m rastersoft_profiler view <sesión> [otra ...]
```

Es otro programa, que lee las sesiones ya grabadas, también las antiguas. No hay que dejarlo abierto mientras se mide, porque
dibuja en la misma GPU.

## Lo que se vio con él

### Los 70 SM forman 6 grupos, en todos los pipelines

Al cerrar una sesión grabada por SM, el perfilador agrupa los SM según su propio reloj: cada uno cuenta al mismo ritmo, pero
empezó en otro momento, y esos desfases forman grupos. Son muy probablemente los GPC, las divisiones grandes del chip. En snd,
fst, std y el híbrido salen los mismos 6 grupos, de 10, 12, 12, 12, 12 y 12 SM, con los SM de dos en dos (0 y 1, 12 y 13...),
como en el estudio inicial del perfilador. La vista SM los muestra juntos.

El grupo de 10 SM es normal: el trabajo se reparte por igual entre grupos, así que cada SM de ese grupo recibe un poco más. No
es un problema del rasterizador.

### Con CUDA, los cuadros se solapan en la GPU

En el híbrido, el CUDA de un cuadro empieza unos 1,2 ms antes de que OpenGL termine el cuadro anterior (cuadro 12 de una
grabación por SM: el trabajo del cuadro dura 1,8 ms y el intervalo de OpenGL 1,6 ms). Por eso el tiempo de GPU de `(frame)` en
los pipelines con CUDA es el **periodo entre dos finales de cuadro**, no lo que tarda el trabajo de un cuadro. Lo mismo pasa,
en menor medida, en out-of-core (unos 0,01 ms en un cuadro de 0,74 ms).

La vista de un cuadro dibuja el intervalo de OpenGL como dos líneas y el trabajo de CUDA donde realmente ocurrió.

## Pruebas

* La compilación que descarga el perfilador desde el commit fijado graba por SM en snd y el híbrido, y sus sesiones traen los
  grupos.
* El visor abre las sesiones de las fases 1, 2 y 3 del rasterizador sin convertirlas, y dibuja sus siete vistas (prueba
  `RSP_TEST_WINDOW` del perfilador, con 8 sesiones reales).
* Sus números son los de la línea de comandos (pruebas `test_views.py` del perfilador, también con esas 8 sesiones).

## Cómo repetirlo

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verification/build.ps1 -ProfilerSm
cd out/build/ninja-release
$env:RS_PROFILE = 'D:/x/snd'; $env:RS_PROFILE_SM = '512'
./bin/snd_parallel/gpu_cull/snd_gpu_cylinders.exe --config ../../../verification/configs/package_552k.json --frames 30 --warmup 12
python -m rastersoft_profiler view D:/x/snd
```
