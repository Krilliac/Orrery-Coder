#!/bin/bash
# E4: Inkling-derived cheap features, single-factor vs the E1 winner (same seed/data/schedule, 200M tokens).
# Frozen code: astra_wt/orrery-exp4 @3d977cdc (flags off == 91a7421f bit-identical, so the E1 winner arm is the baseline).
# Usage: e4_queue.sh <optimizer args of the E1 winner>. Not launched automatically; run a short CUDA/compile/FP8
# check of the flags first (they were only tested on CPU).
set -u
W=C:/Users/Nathan/Desktop/astra_wt/exp_runs
R=$W/run_arm3.sh
OPT="$*"
[ -n "$OPT" ] || { echo "need optimizer args"; exit 2; }
C="--preset 1b-core --batch-size 16 --grad-accum 2 --seq-len 1024 --total-tokens 200000000 --warmup 300 --val-tokens 1048576 --eval-every 1000 --attn-backend cudnn --seed 1 $OPT"
$R e4_gate_headwise $C --attn-output-gate headwise      # +262,400 params (+0.12 %)
$R e4_kvconv4       $C --kv-short-conv 4                 # +32,768
$R e4_embednorm     $C --embed-norm                      # +1,024
# follow-up, parameter/FLOP-matched elementwise gate (FFN 2816 -> 2480 offsets +16.8M):
$R e4_gate_elem_ff2480 $C --attn-output-gate elementwise --intermediate-size 2480
echo E4_QUEUE_DONE
