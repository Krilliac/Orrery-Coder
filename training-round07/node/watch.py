"""Bounded local supervision of prespecified checkpoint jobs; no training on Node1."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event(kind, **data):
    record = {"event": kind, "utc": datetime.now(timezone.utc).isoformat(), **data}
    with (HERE / "watch-events.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def call(arguments, timeout):
    start = time.monotonic()
    result = subprocess.run([sys.executable, *map(str, arguments)], capture_output=True, text=True, encoding="utf8", timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:] + result.stdout[-1200:])
    return {"seconds": time.monotonic() - start, "stdout": result.stdout[-2000:]}


def score(label):
    output = HERE / ("scores-" + label)
    grader = ROUND / "eval/score.py"
    if not (output / "selection.json").exists():
        call([grader, "select", "--input", HERE / ("dev-" + label) / "candidates.jsonl", "--label", label, "--out", output], 180)
    if not (output / "metrics.json").exists():
        call([grader, "grade", "--out", output], 180)
    return json.loads((output / "metrics.json").read_text())


def run(label, deadline):
    tag = "dev-" + label
    adapter = ROUND / "run/checkpoints" / label / "repair-adapter.safetensors"
    info = json.loads(adapter.with_name("training.json").read_text())
    if info["parent_sha256"] != "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84" or sha(adapter) != info["adapter_sha256"]:
        raise ValueError("Exported checkpoint hash mismatch")
    arguments = [HERE / "control.py"]
    event("checkpoint-start", label=label, adapter_sha256=sha(adapter))
    transfer = call(arguments + ["stage", "--tag", tag, "--input", ROUND / "eval/dev/prepared-public.json", "--adapter", adapter], 120)
    launch = call(arguments + ["launch", "--tag", tag, "--deadline", datetime.fromtimestamp(deadline, timezone.utc).isoformat()], 750)
    call(arguments + ["fetch", "--tag", tag], 90)
    metrics = score(label)
    event("checkpoint-complete", label=label, transfer_seconds=transfer["seconds"], controller_worker_seconds=launch["seconds"], metrics=metrics)


def main():
    clock = json.loads((ROUND / "run/clock.json").read_text())
    end = clock["deadline_epoch"] + 600
    labels = [("minute-" + str(minute).zfill(3), clock["start_epoch"] + minute * 60) for minute in (30, 60, 90, 120, 150)] + [("last", clock["deadline_epoch"])]
    failures = 0
    event("watch-start", schedule=[label for label, _ in labels], stop_epoch=end)
    for label, earliest in labels:
        while time.time() < end:
            # Poll filesystem only near a scheduled boundary. No remote polling here.
            remaining = earliest - time.time()
            if remaining > 0:
                time.sleep(min(50, remaining))
                continue
            checkpoint = ROUND / "run/checkpoints" / label / "training.json"
            if checkpoint.exists():
                break
            time.sleep(min(50, max(1, end - time.time())))
        else:
            event("watch-deadline", missing_label=label)
            return
        try:
            run(label, end if label == "last" else clock["deadline_epoch"])
            failures = 0
        except Exception as error:
            failures += 1
            event("checkpoint-failure", label=label, failures=failures, error=str(error))
            if failures >= 2:
                event("watch-stopped-two-failures")
                return
    event("watch-complete")


if __name__ == "__main__":
    main()
