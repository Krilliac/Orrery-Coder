#!/bin/bash
# usage: run_arm3.sh NAME extra-train_lm-args...   (frozen code: $WT, default astra_wt/orrery-exp4 @3d977cdc)
W=C:/Users/Nathan/Desktop/astra_wt; N=$1; shift
WT=${WT:-$W/orrery-exp4}
export PYTHONPATH=$WT PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 TRITON_DEFAULT_FP_FUSION=1
PY=C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe
D=$W/exp_runs/$N
if [ -f $D/DONE ]; then echo "skip $N (done)"; exit 0; fi
rm -rf $D; mkdir -p $D
echo "$@" > $D/args.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader -l 5 > $D/gpu.csv &
SP=$!
cd $WT
$PY -m orrery.train_lm --data-dir $W/data/shards_v1 --tokenizer-dir $W/data/tok32k_v1 --verify-data cached \
  --compile --log-every 25 --save-state-every 0 --save-every-minutes 0 --new-run --skip-samples \
  --metrics-jsonl $D/metrics.jsonl --out $D/out "$@" > $D/log.txt 2>&1
RC=$?
echo "exit=$RC" >> $D/log.txt
kill $SP 2>/dev/null
find $D/out -name '*.safetensors' -size +50M -delete 2>/dev/null
[ $RC -eq 0 ] && touch $D/DONE
exit 0
