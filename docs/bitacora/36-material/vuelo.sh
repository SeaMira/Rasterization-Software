# fly3.sh <preset> <tag> <data folder> <key=value>...  as fly.sh, for the cell in another folder; WARM=1 keeps the cache
cd "$(dirname "$0")/../../.."; p=$1; t=$2; dd=$3; shift 3
mkdir -p out/study/$t; csv=media/csv/cuda_outofcore/$t.csv
python - out/study/$t/scale.json $csv data_dir=$dd max_requests_per_frame=1024 "$@" <<'P'
import json,sys
d=json.load(open('docs/bitacora/20-material/celula.json')); o=d['outofcore']; o.update(stats_accumulate_frames=1,stats_csv_path=sys.argv[2])
for kv in sys.argv[3:]:
    k,v=kv.split('='); o[k]=type(o[k])(v) if k in o else (int(v) if v.isdigit() else v)
json.dump(d,open(sys.argv[1],'w'))
P
[ -n "$WARM" ] || python docs/bitacora/21-material/sin_cache.py $dd/parts_blocks.bin
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ./verification/run_one.ps1 -Target cuda_outofcore_pipeline -Config 'out/study/$t/scale.json' -Preset $p -OutDir 'out/study/$t' -Frames 12000 -Warmup 60 -Poses '' -TimeoutSec 900" </dev/null 2>&1 | grep -E 'FAILED|rror'
cp out/build/$p/$csv out/study/$t/stream.csv
