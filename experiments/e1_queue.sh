#!/bin/bash
# E1: optimizer + LR. 1b-core, 200M tokens each, WSD (decay 15% to 0), cuDNN attention, bf16. Waits for E0.
W=C:/Users/Nathan/Desktop/astra_wt/exp_runs
until grep -q E0_QUEUE_DONE $W/e0_queue.log 2>/dev/null; do sleep 60; done
R=$W/run_arm2.sh
C="--preset 1b-core --batch-size 16 --grad-accum 2 --seq-len 1024 --total-tokens 200000000 --warmup 300 --val-tokens 1048576 --eval-every 1000 --attn-backend cudnn --seed 1"
$R e1_adamw_1.2e-3  $C --optimizer adamw --adam-lr 1.2e-3
$R e1_muon_4e-3     $C --optimizer muon  --muon-lr 4e-3
$R e1_adamw_6e-4    $C --optimizer adamw --adam-lr 6e-4
$R e1_muon_8e-3     $C --optimizer muon  --muon-lr 8e-3
$R e1_adamw_2.4e-3  $C --optimizer adamw --adam-lr 2.4e-3
$R e1_muon_2e-3     $C --optimizer muon  --muon-lr 2e-3
echo E1_QUEUE_DONE
