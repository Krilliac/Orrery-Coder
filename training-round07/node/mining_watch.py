"""Finite fresh-policy training-only mining after each scheduled dev evaluation."""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
VERIFY_PYTHON = Path("C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe")


def event(kind, **data):
    row = {"event": kind, "epoch": time.time(), **data}
    with (HERE / "mining-watch-events.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def call(parts, timeout, python=sys.executable):
    result = subprocess.run([str(python), *map(str, parts)], capture_output=True, text=True, encoding="utf8", timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-1600:] + result.stdout[-1000:])
    return result.stdout


def main():
    clock = json.loads((ROUND / "run/clock.json").read_text())
    deadline = clock["deadline_epoch"]
    failures, low_yield = 0, 0
    expected_seconds = 300
    event("mining-watch-start", deadline_epoch=deadline, batches=20, batches_per_interval=4, tasks_per_batch=32, evaluation_guard_seconds=240)
    for minute in (30, 60, 90, 120, 150):
        label = "minute-" + str(minute).zfill(3)
        metrics = HERE / ("scores-" + label) / "metrics.json"
        earliest = clock["start_epoch"] + minute * 60
        while time.time() < deadline - 600:
            if time.time() >= earliest and metrics.exists():
                break
            time.sleep(min(50, max(1, deadline - 600 - time.time())))
        else:
            event("mining-watch-deadline", waiting_for=label)
            return
        stop_before = min(deadline, earliest + 1800) - 240
        for slot in range(4):
            number = 3 + ((minute-30)//30)*4 + slot
            tag = "mine" + str(number).zfill(2)
            existing = HERE / tag / "verification.json"
            if existing.exists() and json.loads(existing.read_text())["complete"]:
                failures = 0
                event("mining-resume-complete", tag=tag, checkpoint=label)
                continue
            if time.time() + max(expected_seconds, 360) >= stop_before:
                event("interval-guard", checkpoint=label, next_slot=slot, seconds_left=stop_before-time.time())
                break
            try:
                event("mining-start", tag=tag, checkpoint=label, slot=slot, stop_before_epoch=stop_before)
                if not (HERE / "inputs" / (tag + ".json")).exists():
                    call([HERE / "prepare_fresh.py", "--tag", tag, "--count", 32], 60)
                adapter = ROUND / "run/checkpoints" / label / "repair-adapter.safetensors"
                call([HERE / "control.py", "stage", "--tag", tag, "--adapter", adapter], 120)
                worker_deadline = datetime.fromtimestamp(stop_before-15, timezone.utc).isoformat()
                call([HERE / "control.py", "launch", "--tag", tag, "--deadline", worker_deadline], 750)
                call([HERE / "control.py", "fetch", "--tag", tag], 90)
                call([HERE / "verify_mining.py", "--tag", tag], 180, VERIFY_PYTHON)
                verification = json.loads((HERE / tag / "verification.json").read_text())
                event("mining-complete", tag=tag, checkpoint=label, rows=verification["verified_replay_rows"], recovery_rows=verification["recovery_sft"], oversize=verification["oversize_replay_filtered"], generation_seconds=verification["generation"]["generation_seconds"], replay_sha256=verification["files"]["verified-replay.jsonl"])
                failures = 0
                expected_seconds = max(300, 1.4*(verification["generation"]["worker_seconds"]+verification["seconds"]))
                low_yield = low_yield+1 if verification["verified_replay_rows"] < 8 else 0
                if verification["verified_replay_rows"] == 0 or low_yield >= 2:
                    event("mining-watch-stopped-low-yield", consecutive_low_yield=low_yield)
                    return
            except Exception as error:
                failures += 1
                event("mining-failure", tag=tag, failures=failures, error=str(error))
                if failures >= 2:
                    event("mining-watch-stopped-two-failures")
                    return
    event("mining-watch-complete")


if __name__ == "__main__":
    main()
