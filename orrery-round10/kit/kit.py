"""Launch the packaged Orrery models on the local Sonder Inference installation."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    serve = subs.add_parser("serve", help="Run the selected GGUF through local Sonder Inference")
    serve.add_argument("--model", choices=("coding", "memory-experiment"), default="coding")
    serve.add_argument("--minutes", type=int, default=25)
    serve.add_argument("--si-binary", type=Path)
    serve.add_argument("--runtime-dir", type=Path)
    for command in (serve, subs.add_parser("stop"), subs.add_parser("status")):
        command.add_argument("--service-state", type=Path, default=HERE/"service-state")
    ask = subs.add_parser("ask", help="Ask the model that this kit is serving")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=("model", "assisted", "compatible"), default="model")
    ask.add_argument("--service-state", type=Path, default=HERE/"service-state")
    recall = subs.add_parser("recall")
    recall.add_argument("question")
    for command in (ask, subs.add_parser("restore"), recall):
        command.add_argument("--memory", type=Path, default=HERE/"project-memory")
    args = p.parse_args()
    runner = str(HERE/"runner/sonder/service_control.py")
    client = str(HERE/"client/orrery.py")
    python = [sys.executable, "-I", "-B"]
    if args.action == "serve":
        entry = json.loads((HERE/"models.json").read_text(encoding="utf8"))[args.model]
        command = [runner, "run", "--state-dir", str(args.service_state), "--alias", entry["alias"],
                   "--gguf", str(HERE/entry["file"]), "--gguf-sha256", entry["sha256"], "--minutes", str(args.minutes),
                   "--loader", str(HERE/"runner/export/llama_cpu.py")]
        if args.si_binary:
            command.extend(["--si-binary", str(args.si_binary.resolve())])
        if args.runtime_dir:
            command.extend(["--runtime-dir", str(args.runtime_dir.resolve())])
    elif args.action in ("status", "stop"):
        command = [runner,args.action,"--state-dir",str(args.service_state)]
    elif args.action == "restore":
        command = [client,"restore","--bundle",str(HERE/"orrery-project-memory.zip"),"--state",str(args.memory)]
    elif args.action == "recall":
        command = [client,"recall","--state",str(args.memory),args.question]
    else:
        current = json.loads((args.service_state/"current.json").read_text(encoding="utf8"))
        state = json.loads((Path(current["run_dir"])/"state.json").read_text(encoding="utf8"))
        if state["status"] != "ready":
            p.error("Use serve to start this kit's local model first.")
        port = state["si_url"].rsplit(":", 1)[-1]
        command = [client,"ask","--state",str(args.memory),"--port",port, "--model",state["alias"], "--mode",args.mode,
                   "--max-tokens","120",args.question]
    if command[0] == runner:
        module_spec = importlib.util.spec_from_file_location("orrery_service_control", runner)
        service = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(service)
        sys.argv = command
        return service.main() or 0
    return subprocess.run([*python, *command], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
