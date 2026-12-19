# Missing blocks per frame while moving:  stream.sh <preset> <tag> <pool slots> <from,to> <app args>
cd "$(dirname "$0")/../../.."
mkdir -p out/study/$2; cfg=out/study/$2/stream.json; csv=media/csv/cuda_outofcore/study.csv
sed -e "s/\"max_block_pool_slots\": [0-9]*/\"max_block_pool_slots\": $3/" -e 's/"stats_accumulate_frames": 0/"stats_accumulate_frames": 1/' \
    -e "s#media/csv/cuda_outofcore/ooc_stats_batch.csv#$csv#" docs/bitacora/11-material/configs/hiv_hiz_two_phase.json > $cfg
rm -f out/build/$1/$csv
APP="'--path','$4'${5:+,$5}" FRAMES=${FRAMES:-480} bash docs/bitacora/11-material/r.sh $1 $cfg $2
cp out/build/$1/$csv out/study/$2/stream.csv
