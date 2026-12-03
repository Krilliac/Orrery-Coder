"""Relocate the final kit, perform a local SI request, and verify owned shutdown."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory(prefix="orrery-kit-test-") as directory:
        root = Path(directory)
        with ZipFile(HERE/"Orrery-538M-Sonder-kit.zip") as kit:
            kit.extractall(root)
        def command(*args):
            return [sys.executable,"-I","-B",str(root/"kit.py"),*args]
        def run(*args):
            process = subprocess.run(command(*args),cwd=root,check=True,capture_output=True,
                                     text=True,encoding="utf8",timeout=150)
            return json.loads(process.stdout)

        restored = run("restore")
        fact = run("recall","How many development functions had the correct line ranked first?")
        assert fact["answer"] == "24" and restored["facts_rebuilt"] == 10
        service = root/"service-state"
        flags = getattr(subprocess,"CREATE_NO_WINDOW",0) if os.name=="nt" else 0
        with (root/"service-test.log").open("w",encoding="utf8") as log:
            process = subprocess.Popen(command("serve","--minutes","2"),cwd=root,creationflags=flags,
                                       stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            run_dir = None
            try:
                deadline = time.monotonic()+100
                while time.monotonic() < deadline and process.poll() is None:
                    if (service/"current.json").is_file():
                        pointer=json.loads((service/"current.json").read_text(encoding="utf8"))
                        run_dir=Path(pointer["run_dir"])
                        if (run_dir/"state.json").is_file():
                            status=json.loads((run_dir/"state.json").read_text(encoding="utf8"))
                            if status["status"]=="ready":
                                break
                    time.sleep(.25)
                else:
                    raise RuntimeError("Extracted kit did not reach ready: "+(root/"service-test.log").read_text(encoding="utf8")[-800:])
                response = run("ask","How many development functions had the correct line ranked first?")
                assert response["generations"] and response["generations"][0]["request_id"]
            finally:
                if (service/"current.json").is_file() and process.poll() is None:
                    run("stop")
                # The supervisor owns its two children and also has a two-minute ceiling.
                process.wait(timeout=150)
        assert run_dir and (run_dir/"cleanup.json").is_file()
        assert json.loads((run_dir/"state.json").read_text(encoding="utf8"))["status"]=="stopped"
        failed = subprocess.run(command("serve","--runtime-dir",str(root/"absent-runtime"),"--minutes","1"),
                                cwd=root, capture_output=True, text=True, timeout=90)
        assert failed.returncode != 0 and '"ready": false' in failed.stdout
        for port in (18447,18448):
            with socket.socket() as check:
                check.bind(("127.0.0.1",port))
        result={"kit_sha256":json.loads((HERE/"KIT-RECEIPT.json").read_text())["sha256"],
                "freshly_extracted":True,"project_score":fact["answer"],"discovery_replays":restored["discovery_replays"],
                "served_alias":status["alias"],"model_response_status":response["status"],
                "si_request_id":response["generations"][0]["request_id"],"model_answer":response["model_answer"],
                "subprocess_returncode":process.returncode,"clean_shutdown":True,"both_loopback_ports_released":True,
                "missing_native_runtime_exitcode":failed.returncode}
        (HERE/"KIT-SMOKE.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(json.dumps(result))


if __name__=="__main__":
    main()
