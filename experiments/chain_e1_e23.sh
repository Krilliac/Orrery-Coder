#!/bin/bash
# Waits for E1 to finish, picks the winner by a fixed rule, then runs e23_queue.sh with its optimiser args.
# Rule (decided 2026-11-28 before the remaining E1 arms finished): among E1 arms with DONE, lowest final
# val_loss; if the runner-up is within 0.006 (≈ the E0 seed-pair difference) pick the one with the higher
# session tok/s. Started detached (Start-Process), so it survives the agent session (P-14).
W=C:/Users/Nathan/Desktop/astra_wt/exp_runs
PY=C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe
L=$W/chain_e1_e23.log
echo "$(date '+%F %T') waiting for E1_QUEUE_DONE" >> $L
until grep -q E1_QUEUE_DONE $W/e1_queue.log 2>/dev/null; do sleep 60; done
OPT=$("$PY" -I - "$W" <<'EOF' 2>>"$L"
import json, os, sys
W = sys.argv[1]; arms = []
for d in sorted(os.listdir(W)):
    p = os.path.join(W, d)
    if not (d.startswith("e1_") and os.path.isfile(os.path.join(p, "DONE"))):
        continue
    val = tps = None
    for line in open(os.path.join(p, "metrics.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e.get("event") == "eval": val = e["val_loss"]
        if e.get("event") == "run_end": tps = e.get("tokens_per_sec")
    args = open(os.path.join(p, "args.txt"), encoding="utf-8").read().split()
    i = args.index("--optimizer"); opt = " ".join(args[i:i + 4])
    arms.append((val, -(tps or 0), d, opt))
arms.sort()
for a in arms: print("arm", a, file=sys.stderr)
best = arms[0]
if len(arms) > 1 and arms[1][0] - best[0] <= 0.006 and arms[1][1] < best[1]:
    best = arms[1]
print("winner", best, file=sys.stderr)
print(best[3])
EOF
)
echo "$(date '+%F %T') winner opt args: $OPT" >> $L
[ -n "$OPT" ] || { echo "no winner, stopping" >> $L; exit 1; }
bash $W/e23_queue.sh $OPT >> $W/e23_queue.log 2>&1
echo "$(date '+%F %T') e23 queue exited rc=$?" >> $L
