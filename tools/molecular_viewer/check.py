"""Checks the molecular viewer without a person: see docs/molecular_viewer.md.

    python tools/molecular_viewer/check.py <config> <out> [--pose 195] [--only hybrid,std] [--resizes 200]
                                           [--preset ninja-release] [--ref-preset ninja-release]

Takes a picture with every separate program of --ref-preset and then runs the self test of the viewer
against them. <config> is a name of verification/configs. Holds the GPU lock while it runs.
"""
import argparse, csv, statistics, subprocess, time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK = Path(r"D:\Users\Escritorio\.rs-gpu-lock")
PROGRAMS = {"hybrid": "cuda_hybrid_binning/cuda_hybrid_binning_pipeline", "std": "standard/gpu_cull/std_gpu_cull",
            "optix": "cuda_optix/cuda_optix_pipeline", "ooc": "cuda_outofcore/cuda_outofcore_pipeline",
            "fst": "fst_parallel/gpu_cull/fst_gpu_cylinders", "snd": "snd_parallel/gpu_cull/snd_gpu_cylinders",
            "seq": "sequential/cylinder_projection_cpu"}


def launch(build, program, args, log, timeout=3600):
    with open(log, "w") as out:
        return subprocess.run([str(build / "bin" / (program + ".exe")), *args], cwd=build, stdout=out,
                              stderr=subprocess.STDOUT, timeout=timeout).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("out")
    parser.add_argument("--pose", default="195")
    parser.add_argument("--only", default=",".join(PROGRAMS))
    parser.add_argument("--resizes", default="200")
    parser.add_argument("--preset", default="ninja-release")
    parser.add_argument("--ref-preset", default="ninja-release")
    a = parser.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = str(REPO / f"verification/configs/{a.config}.json")
    build, reference = REPO / "out/build" / a.preset, REPO / "out/build" / a.ref_preset

    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            print("waiting for the GPU lock", flush=True)
            time.sleep(10)
    try:
        for version in a.only.split(","):
            warmup = "160" if version == "ooc" else "40"
            code = launch(reference, PROGRAMS[version], ["--config", config, "--screenshot", str(out / f"{version}.bmp"),
                                                         "--poses", a.pose, "--warmup", warmup], out / f"{version}.log")
            if code or not (out / f"{version}.bmp").exists():
                print("no picture from the separate program:", version, "exit", code)
        code = launch(build, "molecular_viewer/molecular_viewer",
                      ["--config", config, "--self-test", str(out), "--ref", str(out), "--pose", a.pose, "--only", a.only,
                       "--resizes", a.resizes, *([] if "1aga" in a.config else ["--other", "1AGA.mmtf"])], out / "viewer.log")
    finally:
        LOCK.rmdir()

    values, bad = defaultdict(list), 0
    for row in csv.DictReader(open(out / "results.csv", encoding="utf8")):
        values[row["check"], row["version"]].append(row)
        bad += row["ok"] != "1"
    for (check, version), rows in values.items():
        try:
            numbers = [float(r["value"]) for r in rows]
            text = f"n {len(numbers):3}  median {statistics.median(numbers):.4f}  min {min(numbers):.4f}  max {max(numbers):.4f}"
        except ValueError:
            text = rows[0]["value"]
        print(f"{'ok ' if all(r['ok'] == '1' for r in rows) else 'BAD'} {check:22} {version:7} {text}")
    print(f"exit {code}, failed checks {bad}")
    raise SystemExit(code or bad > 0)


main()
