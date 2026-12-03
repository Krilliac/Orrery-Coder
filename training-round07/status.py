"""Read the training clock and latest durable progress without touching either worker."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--json",action="store_true");args=p.parse_args()
    out=ROOT/"run"
    clock=read(out/"clock.json")
    status=read(out/"progress.json")
    checks=sorted(x.parent.name for x in (out/"checkpoints").glob("*/training.json"))
    now=datetime.now(timezone.utc)
    age=(now-datetime.fromisoformat(status["time"])).total_seconds() if status else None
    result={"utc":now.isoformat(timespec="seconds"),"step":status.get("step"),"inputs":status.get("input_tokens"),
            "targets":status.get("target_tokens"),"heartbeat_age_s":round(age) if age is not None else None,
            "minutes_left":round((clock.get("deadline_epoch",now.timestamp())-now.timestamp())/60,1),
            "training_complete":bool(read(out/"complete.json").get("complete")),
            "checkpoints":checks,"pools":list(status.get("examples_by_pool",{}))}
    print(json.dumps(result,indent=None if args.json else 2))


if __name__=="__main__":main()
