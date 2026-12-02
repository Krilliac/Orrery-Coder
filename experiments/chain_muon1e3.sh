#!/bin/bash
# Queued 2026-11-29 (Nathan: "sure on all"): one extra E1 arm, Muon lr 1e-3, because 2e-3 (the lowest
# tried) won E1. Same frozen code, seed, data and schedule as E1. Runs after the E2/E3 queue exits.
W=C:/Users/Nathan/Desktop/astra_wt/exp_runs
L=$W/chain_muon1e3.log
echo "$(date '+%F %T') waiting for e23 queue to exit" >> $L
until grep -q "e23 queue exited" $W/chain_e1_e23.log 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') starting e1_muon_1e-3" >> $L
bash $W/run_arm2.sh e1_muon_1e-3 --preset 1b-core --batch-size 16 --grad-accum 2 --seq-len 1024 \
  --total-tokens 200000000 --warmup 300 --val-tokens 1048576 --eval-every 1000 --attn-backend cudnn \
  --seed 1 --optimizer muon --muon-lr 1e-3
echo "$(date '+%F %T') e1_muon_1e-3 exited; DONE=$([ -f $W/e1_muon_1e-3/DONE ] && echo yes || echo no)" >> $L
