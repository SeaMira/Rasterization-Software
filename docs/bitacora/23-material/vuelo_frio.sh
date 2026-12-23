# Flight over the big cell with the file cache emptied first:
#   vuelo_frio.sh <preset> <tag> <app args> [key=value of outofcore ...]     (FRAMES=12000)
# DATA is the folder with parts_blocks.bin. Summary: python vuelo_resumen.py <tag> ...
cd "$(dirname "$0")/../../.."; p=$1; t=$2; a=$3; shift 3
mkdir -p out/study/$t; csv=media/csv/cuda_outofcore/$t.csv
python - out/study/$t/scale.json $csv "$DATA" "$@" <<'P'
import json, sys
d = json.load(open('docs/bitacora/20-material/celula.json')); o = d['outofcore']
o.update(stats_accumulate_frames=1, stats_csv_path=sys.argv[2], data_dir=sys.argv[3])
for kv in sys.argv[4:]:
    k, v = kv.split('='); o[k] = type(o.get(k, 1))(v)
json.dump(d, open(sys.argv[1], 'w'))
P
rm -f out/build/$p/$csv
python docs/bitacora/21-material/sin_cache.py "$DATA/parts_blocks.bin"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ./verification/run_one.ps1 -Target cuda_outofcore_pipeline -Config 'out/study/$t/scale.json' -Preset $p -OutDir 'out/study/$t' -Frames ${FRAMES:-12000} -Warmup 60 -Poses '' -TimeoutSec 900 -ExtraArgs @($a)" </dev/null 2>&1 | grep -E 'FAILED|rror'
cp out/build/$p/$csv out/study/$t/stream.csv
