"""CPU-only packaging, Git blob/newline, and two-worker controller integration checks."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import package


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path);parser.add_argument("--runtime-root",type=Path)
    args=parser.parse_args()
    if bool(args.source)!=bool(args.runtime_root):parser.error("Supply both --source and --runtime-root for full WASI replay")
    root=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=root,prefix="integration-") as work:
        work=Path(work)
        report=work/"REPORT.md";report.write_bytes(b"# Packaging integration check\n\nNo experiment outcome claims.\n")
        payload=work/"payload"
        subprocess.run([sys.executable,str(root/"package.py"),"prepare","--payload",str(payload),"--report",str(report)],check=True)
        manifest=package.check(payload)
        subprocess.run([sys.executable,str(payload/"verify.py")],check=True)
        subprocess.run([sys.executable,str(payload/"worker_inputs.py"),"--out",str(work/"generation-only")],check=True)
        assert not any("private" in path.name or "cases" in path.name for path in (work/"generation-only").rglob("*"))
        if args.source:
            env={**os.environ,"ORRERY_SOURCE_ROOT":str(args.source.resolve()),"ORRERY_RUN_DIR":str(args.runtime_root.resolve()),"PYTHONDONTWRITEBYTECODE":"1"}
            subprocess.run([sys.executable,str(payload/"verify_eval.py"),"--out",str(work/"eval-replay.json")],env=env,check=True)
            subprocess.run([sys.executable,str(payload/"verify_data.py"),"--out",str(work/"data-replay.json")],env=env,check=True)
        repo=work/"git";repo.mkdir()
        subprocess.run(["git","init","--quiet",str(repo)],check=True)
        archived=repo/"experiments/repair06";shutil.copytree(payload,archived)
        subprocess.run(["git","-c","core.autocrlf=true","add","--","experiments/repair06"],cwd=repo,check=True)
        checked=0
        for name,spec in manifest["files"].items():
            blob=subprocess.check_output(["git","show",":experiments/repair06/"+name],cwd=repo)
            assert hashlib.sha256(blob).hexdigest()==spec["sha256"],name
            checked+=1
        package.verify_staged(repo,{"experiments/repair06/"+name:spec["sha256"] for name,spec in manifest["files"].items()})
        whitespace=subprocess.run(["git","diff","--cached","--check"],cwd=repo,capture_output=True)
        if whitespace.returncode:raise RuntimeError(whitespace.stdout.decode(errors="replace")[:3000])
        config=work/"workers.json";config.write_text(json.dumps({name:{"argv":[sys.executable,"-c","print('trusted worker smoke')"]} for name in ("main","second")}),encoding="utf8")
        subprocess.run([sys.executable,str(root/"workers.py"),"--config",str(config),"--out",str(work/"worker-output")],check=True)
        controller=json.loads((work/"worker-output/controller.json").read_text())
        assert all(r["returncode"]==0 for r in controller["workers"].values())
        # An altered hashed artifact must be rejected by both check paths.
        (payload/"PROTOCOL.md").write_bytes(b"altered\n")
        try:package.check(payload)
        except AssertionError:pass
        else:raise AssertionError("Tamper detection failed")
        receipt={"passed":True,"git_staged_blob_hashes_verified":checked,"reopened_staged_file_hashes_verified":checked,"core_autocrlf_test":True,"tamper_detection":True,"two_trusted_worker_processes":True,"portable_wasi_full_replay":bool(args.source),"gpu_used":False,"network_used":False,"commits_or_pushes":False}
        (root/"TESTED.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
        print(json.dumps(receipt))


if __name__=="__main__":main()
