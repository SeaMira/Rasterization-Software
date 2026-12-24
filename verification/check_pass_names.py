"""Checks benchmark/nsight_analysis/pass_names.json, which gives today's name of each pass of the thesis results.

Every pass in benchmark/nsight_gr_results must be in the table, with no names left over, and every
name of today must still be written in the code of its pipeline. Needs neither a build nor the GPU:

    python verification/check_pass_names.py
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "benchmark/nsight_gr_results"
RANGE = re.compile(rb'^- Range: "?(.*?)"?\r?$', re.M)
SHARED = ["include/appSDLGL.h"]
CODE = {"CS_1st": ["executables/fst_parallel/gpu_cull"], "CS_2nd": ["executables/snd_parallel/gpu_cull"],
        "CS_std": ["executables/standard/gpu_cull"],
        "CU_HYB_BIN": ["executables/cuda_hybrid_binning", "kernels/hybrid_binning"],
        "CU_OOC": ["executables/cuda_outofcore"]}


def names_in(folder):
    with ThreadPoolExecutor() as pool:
        found = pool.map(lambda file: set(RANGE.findall(file.read_bytes())), folder.rglob("*.yaml"))
        return {name.decode() for names in found for name in names}


def code_of(pipeline):
    files = [REPO / name for name in SHARED]
    for folder in CODE[pipeline]:
        files += [file for file in (REPO / folder).rglob("*") if file.suffix in (".cpp", ".h", ".cu", ".cuh")]
    return "\n".join(file.read_text(encoding="utf-8") for file in files)


def main():
    table = json.loads((REPO / "benchmark/nsight_analysis/pass_names.json").read_text(encoding="utf-8"))
    problems = [f"{name}: not the same pipelines" for name in {f.name for f in RESULTS.iterdir()} ^ set(table)]
    for pipeline, names in table.items():
        old = names_in(RESULTS / pipeline)
        problems += [f"{pipeline}: {name}: in the results but not in the table" for name in old - set(names)]
        problems += [f"{pipeline}: {name}: in the table but not in the results" for name in set(names) - old]
        code = code_of(pipeline)
        problems += [f"{pipeline}: {name}: no longer in the code" for name in set(names.values()) - {None}
                     if f'"{name}"' not in code]
        print(f"{pipeline}: {len(old)} names, {sum(name is None for name in names.values())} without a pass of today")
    print("\n".join(problems), file=sys.stderr, end="\n" if problems else "")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
