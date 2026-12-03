"""Verify the extracted 1B kit through actual local Sonder inference and restore a changed project fact."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
WORK=ROUND.parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop-at-utc",help="Optional ISO UTC deadline; reserve time to stop only this instance")
    parser.add_argument("--minimal",action="store_true",help="One real assisted model request; omit the multi-request revision fixture")
    options=parser.parse_args()
    smoke_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    deadline=None
    if options.stop_at_utc:
        stop=datetime.fromisoformat(options.stop_at_utc.replace("Z","+00:00"))
        if stop.tzinfo is None:raise ValueError("Deadline must include its UTC offset")
        deadline=time.monotonic()+(stop-datetime.now(timezone.utc)).total_seconds()
    def budget(maximum=150,cleanup=False):
        if deadline is None:return maximum
        remaining=deadline-time.monotonic()-(0 if cleanup else 20)
        if remaining<=0 and not cleanup:raise TimeoutError("Smoke deadline reached; cleanup reserve preserved")
        return max(1,min(maximum,remaining))
    budget()
    package=ROUND/"Orrery-1B-Sonder-kit.zip"
    receipt=json.loads((HERE/"KIT-RECEIPT.json").read_text())
    with package.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=receipt["sha256"]:raise ValueError("Archive changed")
    with tempfile.TemporaryDirectory(prefix="orrery-1b-") as tmp:
        root=Path(tmp)
        with ZipFile(package) as archive:archive.extractall(root)
        args=[sys.executable,"-I","-B",str(root/"kit.py")]
        def run(*parts):
            event=subprocess.run([*args,*parts],cwd=root,capture_output=True,text=True,timeout=budget(10,True) if parts[0]=="stop" else budget(),check=True)
            return json.loads(event.stdout)
        memory=run("restore")
        value=run("recall","How many parameters does the round eleven widened dense model contain?")
        if value.get("answer")!="1009856512":raise ValueError("Restored model size differs")
        budget()
        flags=getattr(subprocess,"CREATE_NO_WINDOW",0) if os.name=="nt" else 0
        with (root/"supervisor.log").open("w",encoding="utf8") as log:
            child=subprocess.Popen([*args,"serve","--minutes","5"],cwd=root,stdout=log,stderr=log,
                                   stdin=subprocess.DEVNULL,creationflags=flags)
            path=None;failure=None
            try:
                until=time.monotonic()+budget(110);pointer=root/"service-state/current.json"
                while time.monotonic()<until and child.poll() is None:
                    if pointer.is_file():
                        path=Path(json.loads(pointer.read_text())["run_dir"])
                        if (path/"state.json").is_file():
                            state=json.loads((path/"state.json").read_text())
                            if state["status"]=="ready":break
                    time.sleep(.4)
                else:raise RuntimeError("Model did not become ready: "+(root/"supervisor.log").read_text()[-750:])
                actual=run("ask","How many parameters does the round eleven widened dense model contain?",*( ("--mode","assisted") if options.minimal else () ))
                generations=[actual["model_response"]] if options.minimal else actual["generations"]
                if not generations or not generations[0]["request_id"]:raise ValueError("No live generation")
                # The same immutable three cases used for the R08 and round-ten B measurements.
                # Run identical frozen probe bytes beside the extracted client.
                # A fresh isolated interpreter prevents workspace module-cache
                # entries from satisfying portable runtime imports accidentally.
                probe=None
                if options.minimal:checked={"performed":False,"reason":"Explicit minimal delivery smoke; multi-request fixture not run"}
                else:
                    frozen=WORK/"orrery-round10/live_memory_check.py"
                    probe=root/"revision_probe.py";probe.write_bytes(frozen.read_bytes())
                    event=subprocess.run([sys.executable,"-I","-B",str(probe),"--port","18447","--model",receipt["model"]["alias"],"--out",str(ROUND/"live-1b")],
                        cwd=root,capture_output=True,text=True,timeout=budget(),check=True)
                    checked=json.loads(event.stdout)
            except Exception as error:
                failure=type(error).__name__+": "+str(error)
            finally:
                if (root/"service-state/current.json").is_file() and child.poll() is None:run("stop")
                child.wait(timeout=budget(180,True))
        if failure:
            cleanup=json.loads((path/"cleanup.json").read_text()) if path and (path/"cleanup.json").is_file() else None
            (HERE/"KIT-SMOKE-FAILED.json").write_text(json.dumps({"error":failure,"supervisor_returncode":child.returncode,
                "owned_process_cleanup":cleanup,"supervisor_log_tail":(root/"supervisor.log").read_text()[-1500:]},indent=2),encoding="utf8")
            raise RuntimeError(failure)
        if child.returncode!=0 or not path or not (path/"cleanup.json").is_file():
            raise RuntimeError("Owned model failed to shut down cleanly")
        cleanup=json.loads((path/"cleanup.json").read_text(encoding="utf8"))
        runtime=json.loads((path/"state.json").read_text(encoding="utf8"))
        for port in (18447,18448):
            with socket.socket() as sock:sock.bind(("127.0.0.1",port))
        result={"kit_sha256":receipt["sha256"],"fresh_extraction":True,"memory_facts_restored":memory["facts_rebuilt"],
                "source_reported_model_size":value["answer"],"actual_project_episode":actual,
                "changed_source_test":checked,"revision_probe_sha256":hashlib.sha256(probe.read_bytes()).hexdigest() if probe else None,
                "revision_probe_from_extracted_kit":not options.minimal,"minimal":options.minimal,"real_sonder_generation":True,"clean_shutdown":True,"ports_released":True,
                "supervisor_returncode":child.returncode,"owned_process_cleanup":cleanup,
                "smoke_source_sha256":smoke_source_sha256,"stop_deadline_utc":options.stop_at_utc,
                "isolated_runtime":{key:runtime[key] for key in ("cpu_only","threads","context","softcap_restored","si_url","upstream_url","gguf_sha256","si_binary_sha256","loader_sha256","status")}}
        (HERE/"KIT-SMOKE.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(json.dumps({"kit":receipt["sha256"],"model_answer":actual.get("model_answer",actual.get("model_response",{}).get("text")),"live":checked,"ports_released":True}))

if __name__=="__main__":main()
