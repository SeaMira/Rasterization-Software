# 07. HTB: los enlaces pequeños perdían el borde

Rama: `fix/binning-cylinder-edges`. Fecha: 18 de diciembre de 2026. Todos los números son **medidos**.

## Cómo apareció

La versión con OptiX usa las mismas fórmulas de intersección que el tile binning (HTB), así que deberían dar la misma
imagen. Con átomos y enlaces casi lo hacían. Al apagar los átomos y dibujar solo los enlaces, en una vista lejana
(punto 195 de `package_552k`) difería el 8,6 % de los píxeles.

Cuando dos versiones no coinciden hace falta una tercera para saber cuál falla. Se comparó con el OpenGL estándar, que
no comparte código con ninguna de las dos: en la zona ampliada, OpenGL y OptiX mostraban las mismas franjas oscuras en
el borde de los enlaces, y en el HTB esas franjas faltaban. **El error estaba en el HTB.**

## Por qué pasaba

Para un enlace pequeño, el HTB calcula un cuadrilátero que lo encierra en la pantalla y prueba solo los píxeles de
dentro. Había dos recortes:

1. Las esquinas se convertían a números enteros quitando los decimales. Una esquina en 10,9 pasaba a ser 10: se perdía
   casi un píxel.
2. En cada fila se miraba el ancho del cuadrilátero solo a la altura del centro de los píxeles. En un enlace inclinado,
   una parte de la fila puede sobresalir de ese ancho.

El píxel del borde es el más oscuro, porque ahí la superficie queda de lado. Al perderlo se veía el enlace de detrás.

## El arreglo

Las esquinas conservan sus decimales, y en cada fila se toma el ancho del cuadrilátero en una franja de un píxel por
encima y por debajo. Sobran algunos píxeles candidatos, pero eso no cambia la imagen: la intersección exacta decide.

## Resultados

Píxeles distintos frente a OptiX, solo enlaces, `package_552k`:

| Vista | Antes | Después |
|---|---|---|
| 195 | 8,64 % | 0,73 % |
| última (−1) | 1,40 % | 0,87 % |

Lo que queda no tiene una dirección clara: el HTB es más oscuro en el 43–46 % de esos píxeles y más claro en el resto,
y OpenGL está unas veces más cerca de uno y otras del otro. Es lo que se espera de redondeos distintos en enlaces de
pocos píxeles (interpretación, sin probar). Se descartó que venga de la regla que dibuja los enlaces diminutos como un
solo punto: sin esa regla el resultado es el mismo.

Con átomos y enlaces juntos, el arreglo cambia como máximo el 0,019 % de los píxeles, porque los átomos tapan esos
bordes. Los resultados anteriores de la escena completa siguen siendo válidos.

Costo, mediana de 3 ejecuciones alternadas, 480 cuadros, ms por cuadro:

| Escena | Mediana antes → después | Media | p95 |
|---|---|---|---|
| `package_552k` | 2,115 → 2,159 (+2 %) | 2,134 → 2,167 | 3,039 → 3,054 |
| `loaded_1aga` | 0,637 → 0,654 | 0,689 → 0,703 | 0,957 → 0,955 |

La diferencia es casi del tamaño de la variación entre ejecuciones; en la escena grande las tres ejecuciones nuevas son
algo más lentas que las tres viejas, así que el costo parece real pero pequeño.

## Lección

Si las versiones se comparan solo con la escena completa, unas partes tapan los errores de otras. Conviene comparar
también cada tipo de objeto por separado, y entre versiones que no compartan código.

## Cómo repetirlo

```powershell
& verification/run_one.ps1 -Target cuda_hybrid_binning_pipeline -Config package_552k -OutDir out/cyl `
  -Frames 10 -Warmup 10 -Poses '195,-1' -ExtraArgs '--toggle','spheres'
# Igual con cuda_optix_pipeline (rama feat/optix-baseline) y std_gpu_cull; después se comparan las capturas.
```
