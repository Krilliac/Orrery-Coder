#!/bin/bash
# usage: run.sh NAME STEPS extra-args...
W=C:/Users/Nathan/Desktop/astra_wt; N=$1; S=$2; shift 2
export PYTHONPATH=$W/orrery-profile PYTHONUNBUFFERED=1
PY=C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe
D=$W/profile_runs/$N; rm -rf $D; mkdir -p $D
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader -l 1 > $D/gpu.csv &
SP=$!
cd $W/orrery-profile
TOTAL=$S $PY $W/profile_runs/drv.py --preset 1b-core --data-dir $W/data/shards_v1 --tokenizer-dir $W/data/tok32k_v1 --allow-incomplete-data \
  --steps $S --log-every 10 --eval-every 0 --save-state-every 0 --save-every-minutes 0 --new-run --out $D/out "$@" > $D/log.txt 2>&1
echo exit=$? >> $D/log.txt
kill $SP
