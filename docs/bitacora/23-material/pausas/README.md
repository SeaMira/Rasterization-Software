# Buscar pausas

* `cronometros.patch`: relojes por etapa en el procesador (`diag.txt`) y marcas en la GPU (`diag_gpu.txt`). Solo para medir:
  `git apply`, compilar y deshacer.
* `vigilante.cpp <salida> <segundos>`: se despierta cada milisegundo y apunta cuándo lo despertaron tarde.
* `gpu_por_proceso.cpp <salida> <segundos>`: tiempo de GPU de cada proceso, cada 16 ms.

Los tres usan el mismo reloj, así que sus tiempos se pueden comparar. Los dos últimos se compilan con `cl /EHsc /O2 /std:c++20`.
