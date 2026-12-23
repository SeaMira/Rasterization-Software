# Flight over 64 capsids (156 million atoms) with the file cache emptied first:
#   hilos_mecanico.sh <preset> <tag> <threads> [app args]          (DATA=folder, FRAMES=12000)
cd "$(dirname "$0")/../../.."; p=$1; t=$2; mkdir -p out/study/$t; csv=media/csv/cuda_outofcore/$t.csv
python - out/study/$t/scale.json $csv "$DATA" $3 <<'P'
import json, sys
d = json.load(open('docs/bitacora/21-material/copias_64_mecanico.json')); o = d['outofcore']
o.update(stats_accumulate_frames=1, stats_csv_path=sys.argv[2], data_dir=sys.argv[3], max_requests_per_frame=1024)
if sys.argv[4] != 'auto': o['io_threads'] = int(sys.argv[4])
json.dump(d, open(sys.argv[1], 'w'))
P
rm -f out/build/$p/$csv
f="$DATA/$(ls "$DATA" 2>/dev/null | grep blocks.bin | head -1)"
[ -f "$f" ] && python docs/bitacora/21-material/sin_cache.py "$f"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ./verification/run_one.ps1 -Target cuda_outofcore_pipeline -Config 'out/study/$t/scale.json' -Preset $p -OutDir 'out/study/$t' -Frames ${FRAMES:-12000} -Warmup 60 -Poses '' -TimeoutSec 1200 -ExtraArgs @($4)" </dev/null 2>&1 | grep -E 'FAILED|rror'
cp out/build/$p/$csv out/study/$t/stream.csv
