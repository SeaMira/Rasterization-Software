# 14. Estudio para construir un perfilador propio

**Estado:** análisis y propuesta terminados. El perfilador vive en su propio repositorio, `SeaMira/rastersoft-profiler`
(privado), y su avance se registra en la bitácora de allí.

## El problema

La tesis mide con Nsight Graphics. Ese flujo obliga a capturar a mano, copiar tiempos a mano y unir después las dos
cosas en un cuaderno. Además, el rasterizador no mide por sí mismo el tiempo de la GPU: solo mide, en la CPU, el tiempo
entre un cuadro y el siguiente.

## Qué se quería saber

1. Qué existe ya en el proyecto y qué se puede reutilizar.
2. Qué datos de Nsight se pueden obtener desde un programa propio en esta máquina.
3. Qué conviene escribir y qué conviene adoptar.

## Cómo se estudió

Seis investigaciones por separado (código existente, contadores, núcleos, memoria, captura y navegación, arquitectura)
y una serie de pruebas reales en la GPU. Las pruebas se hicieron porque la documentación no bastaba: en varios puntos
decía menos, o algo distinto, de lo que pasa en esta tarjeta. No se usaron permisos de administrador ni se cambió
ningún ajuste.

## Qué se midió

| Pregunta | Resultado (**medido**) |
|---|---|
| ¿Se pueden leer caché, esperas y unidades de rasterizado con CUPTI? | No sin permiso: error 35, `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES` |
| ¿Y con permiso de administrador? | Sí, y **ven OpenGL**: los SM activos pasan de 0,02 % en reposo a cerca de 95 %. Una muestra cada 2 µs |
| ¿Hay otra fuente que vea OpenGL sin permiso? | Sí, NVML GPM. Es gruesa: al menos 100 ms entre muestras |
| ¿Se puede saber qué SM ejecutó cada grupo de trabajo? | Sí, desde el shader. Se vieron los 70 SM. Costo de 0 a 2,8 % en un shader sintético |
| ¿Se pueden juntar los tiempos de OpenGL, CUDA y CPU? | Sí. La GPU y la CPU se separan unos 16 µs por segundo, así que hay que corregir de forma continua |
| ¿Cuánto cuesta medir una pasada de OpenGL? | +1,4 µs de GPU por par de marcas |
| ¿«GPU al 100 %» significa que trabaja toda? | No. Con un solo grupo de trabajo marcó 95 % de actividad con 1,8 % de los SM ocupados |

Las cifras de GPM son aproximadas, porque otro programa usó la GPU durante parte de esa prueba.

## Error encontrado y corregido en datos anteriores

**Qué pasaba.** Los resúmenes `benchmark/nsight_analysis/json_summaries/resultados_cu_hyb_bin_*.json` guardaban tiempos en
ms demasiado bajos para el híbrido. Nsight da el tiempo de cada pasada como fracción del cuadro, y el cuaderno la
multiplica por los ms de ese cuadro. Para saber a qué cuadro pertenece cada entrada suponía 6 entradas por cuadro, pero
en el híbrido hay entre 9 y 22, según las pasadas que se ejecutan en cada vista. Las sobrantes recibían un 0 y bajaban el
promedio.

**Cómo se comprobó.** Con 6 entradas se reprodujeron exactamente los 8 archivos guardados. Con el número real de cada
archivo, los 40 casos coinciden con la media de los cuadros crudos con menos de 1 % de diferencia. Antes valían entre
0,31 y 0,70 veces lo correcto.

| Ejemplo | Guardado antes | Corregido | Media de los cuadros crudos |
|---|---|---|---|
| 1aga, distancia 1 | 1,015 ms | 3,105 ms | 3,106 ms |
| 8wql, distancia 1 | 1,206 ms | 3,781 ms | 3,783 ms |
| grid1, distancia 1 | 1,165 ms | 3,617 ms | 3,620 ms |

**Qué se corrigió.** Los dos cuadernos ahora detectan el número de entradas en cada archivo. Los 8 resúmenes se
recalcularon con `recalcular_resumenes_hibrido.py`, y en ellos solo cambiaron los ms: los porcentajes y contadores son
los mismos. fst, snd y std no tenían el error (5, 7 y 6 entradas, siempre constantes).

El programa escribe solo los ms. Hay un motivo: los resúmenes de las moléculas se generaron con una versión del cuaderno
que reúne más métricas que la guardada en el repositorio. Regenerar los archivos completos con esta última habría
cambiado también esas métricas, sin avisar.

**A qué afecta.** La tesis **no** está afectada: sus tablas usan los tiempos crudos de los cuadros y otro cálculo por
pasada, y sus valores (1AGA 3,11 ms; 8WQL 3,78 ms) coinciden con los corregidos. Sí está afectada una figura del informe
técnico en la web: los tiempos por pasada del híbrido en las grillas (`compact/hybrid/time_per_mark.png`). La forma de
las curvas tampoco es fiable, porque el factor de error cambia con la distancia. Falta volver a generarla.

## Qué se propone y qué se descartó

* **Repositorio aparte, con un núcleo que no sabe de moléculas**, para poder probarlo solo y usarlo en otros proyectos.
* **Visor en otro programa**, porque dibujar gráficas dentro del rasterizador usaría la misma GPU que se mide.
* **Tracy como base: descartado.** No ofrece mapa por SM, costo sobre la imagen ni un protocolo ligado a puntos de control.
* **Contadores de hardware como base: descartado.** Dependen de un permiso. Quedan como módulo opcional.

## Límites

* El costo en los shaders reales del proyecto no se ha medido.
* Que los 6 grupos de SM encontrados sean los GPC del chip es una deducción.

## Dónde está todo

En `rastersoft-profiler`: la propuesta (`docs/propuesta.md`), las notas (`docs/investigacion/`) y los programas de prueba
con sus resultados (`pruebas/`).
