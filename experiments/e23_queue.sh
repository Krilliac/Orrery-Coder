#!/bin/bash
# E2 (depth vs width at matched ~180M trunk params) + E3 (stabilisers), 1b-core base, 200M tok each,
# same seed/data/schedule as E1. Baseline for both = the winning E1 arm (16L d1024 ff2816, scaled init, softcap 30).
# Usage: e23_queue.sh <optimizer args of the E1 winner>, e.g.  --optimizer muon --muon-lr 4e-3
set -u
W=C:/Users/Nathan/Desktop/astra_wt/exp_runs
R=$W/run_arm2.sh
OPT="$*"
[ -n "$OPT" ] || { echo "need optimizer args"; exit 2; }
C="--preset 1b-core --batch-size 16 --grad-accum 2 --seq-len 1024 --total-tokens 200000000 --warmup 300 --val-tokens 1048576 --eval-every 1000 --attn-backend cudnn --seed 1 $OPT"
# E2: trunk params 180.3M / 179.9M vs baseline 180.4M; head_dim 64 in all; embeddings differ (tied, 25.2M / 41.9M vs 33.6M)
$R e2_deep28_d768   $C --trunk-layers 28 --hidden-size 768  --intermediate-size 2112 --num-attention-heads 12 --num-key-value-heads 4
$R e2_wide12_d1280  $C --trunk-layers 12 --hidden-size 1280 --intermediate-size 2880 --num-attention-heads 20 --num-key-value-heads 4
# E3: one change each vs baseline
$R e3_init_uniform  $C --residual-init uniform
$R e3_softcap0      $C --logit-softcap 0
echo E23_QUEUE_DONE
