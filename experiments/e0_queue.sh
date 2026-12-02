#!/bin/bash
# E0: noise floor (seed), cuDNN-attention parity, FP8 parity/speed. 1b-core, 100M tokens each, WSD.
R=C:/Users/Nathan/Desktop/astra_wt/exp_runs/run_arm.sh
C="--preset 1b-core --optimizer adamw --batch-size 16 --grad-accum 2 --seq-len 1024 --total-tokens 100000000 --warmup 150 --val-tokens 1048576 --eval-every 1000"
$R e0_auto_s1        $C --attn-backend auto  --seed 1
$R e0_cudnn_s1       $C --attn-backend cudnn --seed 1
$R e0_cudnn_s2       $C --attn-backend cudnn --seed 2
$R e0_cudnn_fp8_s1   $C --attn-backend cudnn --seed 1 --fp8
echo E0_QUEUE_DONE
