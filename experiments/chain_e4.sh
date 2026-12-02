#!/bin/bash
# Queued 2026-11-29: two follow-ups to settle the 1B gate config before launch.
#  e4_uniform_muon1e-3: do the two best changes (uniform residual init, Muon 1e-3) stack?
#  e1_muon_5e-4: E1 LR trend is still falling at 1e-3; bracket the optimum.
# Same frozen code (orrery-exp2 @91a7421f), seed, data and schedule as E1-E3.
W=C:/Users/Nathan/Desktop/astra_wt/exp_runs
L=$W/chain_e4.log
COMMON="--preset 1b-core --batch-size 16 --grad-accum 2 --seq-len 1024 --total-tokens 200000000 --warmup 300 --val-tokens 1048576 --eval-every 1000 --attn-backend cudnn --seed 1 --optimizer muon"
echo "$(date '+%F %T') waiting for e1_muon_1e-3 chain" >> $L
until grep -q "e1_muon_1e-3 exited" $W/chain_muon1e3.log 2>/dev/null; do sleep 60; done
for spec in "e4_uniform_muon1e-3|--muon-lr 1e-3 --residual-init uniform" "e1_muon_5e-4|--muon-lr 5e-4"; do
  N=${spec%%|*}; A=${spec#*|}
  echo "$(date '+%F %T') starting $N" >> $L
  bash $W/run_arm2.sh $N $COMMON $A
  echo "$(date '+%F %T') $N exited; DONE=$([ -f $W/$N/DONE ] && echo yes || echo no)" >> $L
done
echo "$(date '+%F %T') e4 queue exited" >> $L
