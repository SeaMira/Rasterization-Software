"""Recalcula los resumenes JSON del pipeline hibrido.

Los cuadernos benchmark_mol_yaml y benchmark_grid_yaml suponian 6 entradas de Nsight por
cuadro. El hibrido tiene entre 9 y 22, segun las pasadas que se ejecutan en cada vista, y las
entradas sobrantes recibian 0 ms. Ahora los cuadernos detectan el numero en cada archivo.

Este programa usa las funciones de los propios cuadernos, sin abrir Jupyter, y comprueba que
cada cuadro tenga su tiempo y que el resultado concuerde con la media de los cuadros crudos.
Solo escribe los ms: el resto de cada archivo se conserva como estaba.

    python recalcular_resumenes_hibrido.py --verificar   compara y no escribe nada
    python recalcular_resumenes_hibrido.py               corrige los ms de los 8 archivos JSON
"""
import argparse
import contextlib
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import yaml

AQUI = os.path.dirname(os.path.abspath(__file__))
CRUDOS = os.path.join(AQUI, "..", "nsight_gr_results", "CU_HYB_BIN")
SALIDA = os.path.join(AQUI, "json_summaries")
ESCENAS = ["1aga", "1c0o", "2mjq", "8wql", "grid1", "grid2", "grid3", "grid4"]
RAIZ = "Hybrid Binning Frame"


def comprobar_cuadros(contenido, esperados, ruta):
    """Falla si los cuadros no son todos iguales o si no hay un tiempo para cada uno."""
    inicios = [i for i, e in enumerate(contenido) if e.get("Range") == RAIZ]
    saltos = {b - a for a, b in zip(inicios, inicios[1:] + [len(contenido)])}
    if not inicios or inicios[0] != 0 or len(saltos) != 1 or len(inicios) != esperados:
        raise ValueError(f"{ruta}: {len(inicios)} cuadros, {esperados} tiempos, entradas por cuadro {saltos}")


class _Yaml:
    """Lector rapido con la misma interfaz que usan los cuadernos. Lee cada archivo una sola vez.

    Se puede reutilizar lo leido porque el calculo solo anade los ms a cada entrada, y los
    vuelve a escribir en todas las entradas cada vez que se ejecuta."""
    leidos = {}

    @staticmethod
    def safe_load(f):
        if f.name not in _Yaml.leidos:
            _Yaml.leidos[f.name] = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        return _Yaml.leidos[f.name]


def funciones(cuaderno):
    """Carga del cuaderno solo las celdas que definen el calculo."""
    with open(os.path.join(AQUI, cuaderno), encoding="utf-8") as f:
        celdas = json.load(f)["cells"]
    ambiente = {"yaml": _Yaml, "mean": mean, "os": os, "json": json}
    for c in celdas:
        texto = "".join(c["source"])
        if c["cell_type"] == "code" and any(
            d in texto for d in ("def _unir_metricas_regla", "def analizar_con_tiempos_reales", "def cargar_tiempos_frames")
        ):
            exec(texto, ambiente)
    return ambiente


def resumir(escena):
    """Devuelve el resumen de una escena y, por distancia, la media de sus cuadros crudos."""
    grilla = escena.startswith("grid")
    amb = funciones("benchmark_grid_yaml.ipynb" if grilla else "benchmark_mol_yaml.ipynb")
    carpeta = os.path.join(CRUDOS, escena, "YAML")
    salida, crudos = {}, {}
    for r in range(1, 6):
        tiempos_txt = os.path.join(carpeta, f"range{r}_frames.txt")
        rutas = [os.path.join(carpeta, f"range{r}{s}_analysis.yaml") for s in ([""] if grilla else ["_1", "_2", "_3"])]
        with contextlib.redirect_stdout(io.StringIO()) as registro:
            bloques = amb["cargar_tiempos_frames"](tiempos_txt)
            salida[f"range{r}"] = amb["analizar_con_tiempos_reales"](rutas[0] if grilla else rutas, tiempos_txt)
        if "Error" in registro.getvalue():
            raise RuntimeError(registro.getvalue())
        bloques = [bloques] if grilla else bloques
        for ruta, tiempos in zip(rutas, bloques, strict=True):
            comprobar_cuadros(_Yaml.leidos[ruta], len(tiempos), ruta)
        crudos[r] = mean(t for b in bloques for t in b)
    return salida, crudos


def procesar(args):
    escena, escribir = args
    ruta = os.path.join(SALIDA, f"resultados_cu_hyb_bin_{escena}_ranges.json")
    with open(ruta, encoding="utf-8") as f:
        guardado = json.load(f)
    nuevo, crudos = resumir(escena)
    ms = lambda resumen, r: next(x["Real_Duration_ms_Avg"] for x in resumen[f"range{r}"] if x["Range"] == RAIZ)
    filas = [(r, ms(guardado, r), ms(nuevo, r), crudos[r]) for r in range(1, 6)]
    for r, _, n, c in filas:
        if abs(n / c - 1) > 0.02:
            raise ValueError(f"{escena} distancia {r}: {n} ms no concuerda con la media de los cuadros, {c} ms")
    if escribir:
        for rango, entradas in guardado.items():
            calculado = {e["Range"]: e["Real_Duration_ms_Avg"] for e in nuevo[rango]}
            if [e["Range"] for e in entradas] != list(calculado):
                raise ValueError(f"{escena} {rango}: las pasadas no son las del archivo guardado")
            for e in entradas:
                e["Real_Duration_ms_Avg"] = calculado[e["Range"]]
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(guardado, f, ensure_ascii=False, indent=4)
    return escena, filas


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verificar", action="store_true", help="compara y no escribe nada")
    a = p.parse_args()
    with ProcessPoolExecutor(4) as ex:
        for escena, filas in ex.map(procesar, [(e, not a.verificar) for e in ESCENAS]):
            for r, g, n, c in filas:
                print(f"{escena} distancia {r}: guardado {g:.3f}  calculado {n:.3f}  media de cuadros crudos {c:.3f}", flush=True)
