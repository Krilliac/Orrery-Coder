"""Use the round-eleven dense Orrery GGUF and its local project memory."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def main():
    manifest=json.loads((ROOT/"release.json").read_text(encoding="utf8"))
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest="command",required=True)
    serve=commands.add_parser("serve");serve.add_argument("--minutes",type=int,default=25)
    serve.add_argument("--si-binary",type=Path);serve.add_argument("--runtime-dir",type=Path)
    for command in (serve,commands.add_parser("stop"),commands.add_parser("status")):
        command.add_argument("--service-state",type=Path,default=ROOT/"service-state")
    restore=commands.add_parser("restore")
    recall=commands.add_parser("recall");recall.add_argument("question")
    ask=commands.add_parser("ask");ask.add_argument("question")
    ask.add_argument("--mode",choices=("model","assisted","compatible"),default="model")
    ask.add_argument("--service-state",type=Path,default=ROOT/"service-state")
    for command in (restore,recall,ask):
        command.add_argument("--memory",type=Path,default=ROOT/"project-memory")
    a=p.parse_args()
    if a.command in ("serve","stop","status"):
        path=ROOT/"runner/sonder/service_control.py"
        spec=importlib.util.spec_from_file_location("orrery_release_supervisor",path)
        supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)
        argv=[str(path),"run" if a.command=="serve" else a.command,"--state-dir",str(a.service_state),"--alias",manifest["alias"]]
        if a.command=="serve":
            argv+=["--gguf",str(ROOT/manifest["file"]),"--gguf-sha256",manifest["sha256"],"--minutes",str(a.minutes),
                   "--loader",str(ROOT/"runner/export/llama_cpu.py")]
            if a.si_binary:argv+=["--si-binary",str(a.si_binary.resolve())]
            if a.runtime_dir:argv+=["--runtime-dir",str(a.runtime_dir.resolve())]
        sys.argv=argv
        return supervisor.main() or 0
    argv=[sys.executable,"-I","-B",str(ROOT/"client/orrery.py"),a.command,"--state",str(a.memory)]
    if a.command=="restore":
        argv+=["--bundle",str(ROOT/"project-memory.zip")]
    elif a.command=="recall":
        argv.append(a.question)
    else:
        pointer=json.loads((a.service_state/"current.json").read_text(encoding="utf8"))
        status=json.loads((Path(pointer["run_dir"])/"state.json").read_text(encoding="utf8"))
        if status["status"]!="ready" or status["alias"]!=manifest["alias"]:p.error("Start this kit's serving instance first")
        argv+=["--port",status["si_url"].rsplit(":",1)[-1],"--model",manifest["alias"],"--mode",a.mode,"--max-tokens","120",a.question]
    return subprocess.run(argv,check=False).returncode

if __name__=="__main__":raise SystemExit(main())
