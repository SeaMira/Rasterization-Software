"""Figura de la entrada 22: tiempo de trabajo de cada SM en la pasada de esferas de fst, en el cuadro 0.

Uso: python fst_por_sm.py <carpeta de la sesión de fst grabada con RS_PROFILE_SM> <png de salida>
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rastersoft_profiler.session import load

s = load(sys.argv[1])
d = s.dispatches
dispatch = d[(d["frame"] == 0) & d["pass"].str.endswith("Sphere Shader")].index[0]
g = s.groups[s.groups["dispatch"] == dispatch]
# Tiempo de cada SM con al menos un grupo: lo que corre a la vez cuenta una vez.
g = g.sort_values(["sm", "begin_ns"])
reached = g.groupby("sm")["end_ns"].cummax()
before = reached.groupby(g["sm"]).shift(1)
start = g["begin_ns"].where(before.isna(), g["begin_ns"].clip(lower=before))
per_sm = ((g["end_ns"] - start).clip(lower=0).groupby(g["sm"]).sum() / 1e6).reindex(range(s.sm_count), fill_value=0)

fig, ax = plt.subplots(figsize=(8, 3.2), dpi=120)
ax.bar(per_sm.index, per_sm.values, width=0.8, color="#257de0")
top = per_sm.idxmax()
ax.annotate(f"SM {top}: {per_sm[top]:.1f} ms (un grupo de 256 átomos)".replace(".", ","), (top, per_sm[top]), xytext=(-12, -4),
            textcoords="offset points", ha="right", va="top", fontsize=9, color="#333333")
ax.set_xlabel("SM")
ax.set_ylabel("ms trabajando")
ax.set_title(f"fst, pasada de esferas, cuadro 0: un SM típico trabaja {per_sm.median():.1f} ms".replace(".", ","), fontsize=10, color="#333333")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(sys.argv[2])
