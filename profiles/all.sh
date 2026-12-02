#!/bin/bash
cd C:/Users/Nathan/Desktop/astra_wt/profile_runs
C="--seq-len 1024"
./run.sh base_adamw 300 --compile --optimizer adamw --seq-len 1024 --batch-size 8 --grad-accum 4
./run.sh base_muon 300 --compile --optimizer muon --seq-len 1024 --batch-size 8 --grad-accum 4
PROF=1 PROF_OUT=C:/Users/Nathan/Desktop/astra_wt/profile_runs/prof_adamw PROF_WAIT=50 PROF_ACTIVE=20 ./run.sh prof_adamw 80 --compile --optimizer adamw --seq-len 1024 --batch-size 8 --grad-accum 4
./run.sh s2048_b4a8 150 --compile --optimizer adamw --seq-len 2048 --batch-size 4 --grad-accum 4
./run.sh s1024_b12a3 150 --compile --optimizer adamw --seq-len 1024 --batch-size 12 --grad-accum 3
./run.sh s1024_b16a2 100 --compile --optimizer adamw --seq-len 1024 --batch-size 16 --grad-accum 2
./run.sh s1024_b4a8 150 --compile --optimizer adamw --seq-len 1024 --batch-size 4 --grad-accum 8
./run.sh nocompile 100 --optimizer adamw --seq-len 1024 --batch-size 8 --grad-accum 4
echo ALLDONE > ALLDONE.txt
