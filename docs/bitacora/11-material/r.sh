# One run:  r.sh <preset> <config> <tag> [extra run_one.ps1 arguments...]
# <preset> is a folder of out/build (one per kept executable); output in out/study/<tag>/<config>/<target>.
# TARGET=cuda_hybrid_binning_pipeline for HTB; FRAMES, WARMUP, POSES and APP ("'--a','b'") as in run_one.ps1.
cd "$(dirname "$0")/../../.."
c="docs/bitacora/11-material/configs/$2.json"; [ -f "$c" ] || c="$2"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ./verification/run_one.ps1 -Target ${TARGET:-cuda_outofcore_pipeline} -Config '$c' -Preset $1 -OutDir 'out/study/$3' -Frames ${FRAMES:-480} -Warmup ${WARMUP:-60} -Poses '${POSES:-}' -ExtraArgs @(${APP:-})" </dev/null 2>&1 | grep -E 'FAILED|Waiting|rror'
true
