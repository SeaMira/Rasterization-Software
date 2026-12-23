# HILOS=n fixes outofcore.io_threads.
# Slow flight over a placed scene, with the missing blocks of every frame:
#   vuelo.sh <preset> <tag> <config of this folder> <frames> [app args]
cd "$(dirname "$0")/../../.."
mkdir -p out/study/$2; cfg=out/study/$2/scale.json; csv=media/csv/cuda_outofcore/study.csv
python - "docs/bitacora/20-material/$3.json" "$cfg" "$csv" $HILOS <<'P'
import json, sys
d = json.load(open(sys.argv[1])); d["outofcore"].update(stats_accumulate_frames=1, stats_csv_path=sys.argv[3])
if len(sys.argv) > 4: d["outofcore"]["io_threads"] = int(sys.argv[4])
json.dump(d, open(sys.argv[2], "w"), indent=2)
P
rm -f out/build/$1/$csv
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ./verification/run_one.ps1 -Target cuda_outofcore_pipeline -Config '$cfg' -Preset $1 -OutDir 'out/study/$2' -Frames $4 -Warmup ${WARMUP:-60} -Poses '${POSES:-}' -TimeoutSec 1800 -ExtraArgs @(${5:-})" </dev/null 2>&1 | grep -E 'FAILED|Waiting|rror'
cp out/build/$1/$csv out/study/$2/stream.csv
