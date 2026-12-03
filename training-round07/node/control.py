"""Pinned private SSH controller for the existing Orrery workload area only."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import base64
import hashlib
import json
import subprocess
import time

HERE = Path(__file__).resolve().parent
REMOTE = r"C:\NewBuild\workspaces\orrery-ensemble-r06\training-round07"
BOOT = "& ([ScriptBlock]::Create([Console]::In.ReadToEnd()))"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def remote(script, timeout=90):
    encoded = base64.b64encode(BOOT.encode("utf-16-le")).decode()
    result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=20", "node1", "powershell -NoProfile -NonInteractive -EncodedCommand " + encoded], input="$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'\n" + script, text=True, encoding="utf8", capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-1500:] + result.stdout[-1500:])
    return result.stdout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["stage", "launch", "status", "fetch"])
    p.add_argument("--tag", default="mine01")
    p.add_argument("--input", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--worker", type=Path, default=HERE / "worker.py")
    p.add_argument("--deadline")
    args = p.parse_args()
    if not args.tag.replace("-", "").isalnum():
        raise ValueError("Unsafe job tag")
    root = "$root='" + REMOTE + "'\n"
    if args.mode == "stage":
        inputs = args.input or HERE / "inputs" / (args.tag + ".json")
        if inputs.resolve() == (HERE.parent / "eval/dev/prepared-public.json").resolve():
            seal = json.loads((HERE / "DEV-SEAL.json").read_text(encoding="utf8"))
            if sha(inputs) != seal["prepared_public_sha256"] or sha(HERE.parent / "eval/protocol.json") != seal["protocol_sha256"]:
                raise ValueError("Frozen canonical development seal changed")
        files = [(args.worker, "worker.py"), (inputs, "inputs/" + args.tag + ".json")]
        if args.adapter:
            files.append((args.adapter, "adapters/" + args.tag + ".safetensors"))
        script = root + "New-Item -ItemType Directory -Force -Path $root,\"$root\\inputs\",\"$root\\adapters\"|Out-Null\n"
        remote(script)
        started = time.monotonic()
        script = root
        for path, name in files:
            target = "node1:" + REMOTE.replace("\\", "/") + "/" + name
            result = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", str(path.resolve()), target], capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError(result.stderr[-1000:])
            script += "$p=Join-Path $root '" + name + "';if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() -ne '" + sha(path) + "'){throw 'Stage SHA mismatch'}\n"
        remote(script)
        receipt = {"tag": args.tag, "input_sha256": sha(inputs), "adapter_sha256": sha(args.adapter) if args.adapter else None, "worker_sha256": sha(args.worker), "transfer_seconds": time.monotonic() - started, "remote": REMOTE}
        (HERE / (args.tag + "-staged.json")).write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
    elif args.mode == "launch":
        staged = json.loads((HERE / (args.tag + "-staged.json")).read_text())
        arguments = "--tag " + args.tag + " --input-sha " + staged["input_sha256"] + " --max-seconds 600"
        if staged["adapter_sha256"]:
            arguments += " --adapter-sha " + staged["adapter_sha256"]
        if args.deadline:
            # Restrict the timestamp before embedding it in a remote command string.
            if any(c not in "0123456789-:T+.Z" for c in args.deadline):
                raise ValueError("Invalid UTC deadline")
            arguments += " --deadline " + args.deadline
        script = root + r"""
$cards=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($cards.Count -ne 1 -or $cards[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
$busy=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'generate_node.py|training-round07.*worker.py|rocmbench.*(train|bench|cycle)'})
if($busy.Count){throw 'GPU worker already present'}
if(Test-Path "$root\TAG"){throw 'Duplicate job tag'}
if((Get-FileHash "$root\worker.py" -Algorithm SHA256).Hash.ToLower() -ne 'WORKER'){throw 'Worker SHA mismatch'}
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList '-I','-u',"$root\worker.py",'ARGS' -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\TAG.stdout" -RedirectStandardError "$root\TAG.stderr"
@{pid=$p.Id;tag='TAG';utc=[DateTime]::UtcNow.ToString('o')}|ConvertTo-Json -Compress
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode
Get-Content -Tail 2 "$root\TAG.stdout"
if($rc -ne 0){Get-Content -Tail 6 "$root\TAG.stderr";throw "Worker failed: $rc"}
""".replace("TAG", args.tag).replace("WORKER", staged["worker_sha256"]).replace("ARGS", arguments)
        controller_start = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        result = remote(script, timeout=720)
        lines = [line for line in result.splitlines() if line.strip()]
        controller_receipt = {"complete": True, "tag": args.tag, "controller_start_utc": controller_start, "controller_end_utc": datetime.now(timezone.utc).isoformat(), "controller_ssh_seconds": time.monotonic()-started, "node_launch": json.loads(lines[0]), "stdout_tail": lines[-2:]}
        (HERE / (args.tag + "-launched.json")).write_text(json.dumps(controller_receipt, indent=2) + "\n")
        print(json.dumps(controller_receipt))
    elif args.mode == "status":
        print(remote(root + r"""
@{gpu=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode);workers=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'training-round07.*worker.py'}|Select-Object ProcessId);complete=(Test-Path "$root\TAG\generation.json");tail=@(Get-Content -Tail 2 "$root\TAG.stdout" -ErrorAction SilentlyContinue|ForEach-Object {[string]$_});errors=@(Get-Content -Tail 5 "$root\TAG.stderr" -ErrorAction SilentlyContinue|ForEach-Object {[string]$_})}|ConvertTo-Json -Depth 5 -Compress
""".replace("TAG", args.tag)))
    else:
        output = remote(root + r"""
foreach($name in 'candidates.jsonl','generation.json'){$p="$root\TAG\$name";if(Test-Path $p){@{name=$name;data=[Convert]::ToBase64String([IO.File]::ReadAllBytes($p))}|ConvertTo-Json -Compress}}
""".replace("TAG", args.tag))
        folder = HERE / args.tag
        folder.mkdir(exist_ok=True)
        for line in output.splitlines():
            row = json.loads(line)
            if row["name"] not in ("candidates.jsonl", "generation.json"):
                raise ValueError("Unexpected artifact")
            (folder / row["name"]).write_bytes(base64.b64decode(row["data"], validate=True))
        receipt = json.loads((folder / "generation.json").read_text())
        assert receipt["candidate_sha256"] == sha(folder / "candidates.jsonl")
        print(json.dumps(receipt))


if __name__ == "__main__":
    main()
