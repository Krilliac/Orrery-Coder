"""Bounded private Node1 RX 9060 XT controller via pinned strict-host-key SSH."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
STEP1536 = WORK / "orrery-round11" / "full-training" / "step-1536"
REMOTE = r"C:\NewBuild\workspaces\orrery-ensemble-r06\orrery-round12-node"
REMOTE_PY = r"C:\rocmbench\venv\Scripts\python.exe"
OPTIONS = ["-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes"]
SSH_OPTS = [*OPTIONS, "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=20"]


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_remote(script: str, timeout: int = 120) -> str:
    bootstrap = "& ([ScriptBlock]::Create([Console]::In.ReadToEnd()))"
    encoded = base64.b64encode(bootstrap.encode("utf-16-le")).decode()
    cmd = ["ssh", "-T", *SSH_OPTS, "node1", f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"]
    payload = "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'\n" + script
    proc = subprocess.run(cmd, input=payload, text=True, encoding="utf8", capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"SSH failed ({proc.returncode}): {(proc.stderr + proc.stdout)[-2500:]}")
    return proc.stdout


def check_health(min_free_gb: float = 12.0) -> dict:
    script = rf"""
$cards = @(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'" | Where-Object {{ $_.Present }} | Select-Object Name, ConfigManagerErrorCode)
$rx = @($cards | Where-Object {{ $_.Name -eq 'AMD Radeon RX 9060 XT' }})
if ($rx.Count -ne 1 -or $rx[0].ConfigManagerErrorCode -ne 0) {{ throw "RX 9060 XT unhealthy or missing" }}
$workers = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {{ $_.CommandLine -match 'orrery-round1[12]-node|training-round0[789].*(worker|train|score|bench)\.py|repair-round09-locator.*(train|score)\.py|generate_node\.py' }} | Select-Object ProcessId, CommandLine)
$disk = Get-PSDrive C | Select-Object Free, Used
$env:HIP_VISIBLE_DEVICES = '1'
$vramJson = & '{REMOTE_PY}' -c "import torch,json; free,total=torch.cuda.mem_get_info(); print(json.dumps({{'name':torch.cuda.get_device_name(0),'free':free,'total':total,'torch':torch.__version__,'hip':torch.version.hip}}))"
@{{
  gpu = $cards
  workers = $workers
  disk_free_bytes = $disk.Free
  vram = (ConvertFrom-Json $vramJson)
}} | ConvertTo-Json -Depth 5 -Compress
"""
    raw = run_remote(script, timeout=45).strip()
    info = json.loads(raw.splitlines()[-1])
    free_bytes = info["vram"]["free"]
    if free_bytes < min_free_gb * (1024**3):
        raise RuntimeError(f"RX 9060 XT free VRAM too low: {free_bytes / (1024**3):.2f} GiB < {min_free_gb:.2f} GiB")
    if info["workers"]:
        raise RuntimeError(f"Lingering GPU worker processes detected: {info['workers']}")
    return info


def scp_to_node(files: list[Path], remote_dir: str, timeout: int = 300) -> None:
    target = "node1:" + remote_dir.replace("\\", "/") + "/"
    cmd = ["scp", "-q", *OPTIONS, *[str(f) for f in files], target]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"SCP upload failed ({proc.returncode}): {proc.stderr[-1500:]}")


def scp_from_node(remote_path: str, local_path: Path, timeout: int = 180) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    src = "node1:" + remote_path.replace("\\", "/")
    cmd = ["scp", "-q", *OPTIONS, src, str(local_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"SCP download failed ({proc.returncode}): {proc.stderr[-1500:]}")


def verify_remote_hashes(remote_dir: str, expected: dict[str, str]) -> dict[str, str]:
    files_json = json.dumps(sorted(expected.keys()))
    script = rf"""
$dir = '{remote_dir}'
$names = ConvertFrom-Json '{files_json}'
$out = @{{}}
foreach ($n in $names) {{
  $p = Join-Path $dir $n
  if (-not (Test-Path -LiteralPath $p)) {{ throw "Missing remote file: $p" }}
  $out[$n] = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
}}
$out | ConvertTo-Json -Compress
"""
    raw = run_remote(script, timeout=180).strip()
    actual = json.loads(raw.splitlines()[-1])
    for name, exp in expected.items():
        if actual.get(name) != exp:
            raise RuntimeError(f"Remote SHA-256 mismatch for {name}: got {actual.get(name)}, expected {exp}")
    return actual


def stage_step1536() -> dict:
    if not STEP1536.is_dir():
        raise FileNotFoundError(STEP1536)
    receipt = json.loads((STEP1536 / "continued-training.json").read_text(encoding="utf8"))
    sidecars = [
        "config.json",
        "configuration_orrery.py",
        "modeling_orrery.py",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "continued-training.json",
        "growth.json",
    ]
    expected = dict(receipt["shards"])
    for s in sidecars:
        expected[s] = sha256_file(STEP1536 / s)

    remote_dir = rf"{REMOTE}\step-1536"
    run_remote(f"New-Item -ItemType Directory -Path '{remote_dir}' -Force | Out-Null", timeout=30)

    # Check which files are already staged with matching hashes
    names_json = json.dumps(sorted(expected.keys()))
    probe_script = rf"""
$dir = '{remote_dir}'
$names = ConvertFrom-Json '{names_json}'
$out = @{{}}
foreach ($n in $names) {{
  $p = Join-Path $dir $n
  if (Test-Path -LiteralPath $p) {{
    $out[$n] = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
  }}
}}
$out | ConvertTo-Json -Compress
"""
    existing = json.loads(run_remote(probe_script, timeout=120).strip().splitlines()[-1] or "{}")
    missing = [name for name, h in expected.items() if existing.get(name) != h]
    t0 = time.monotonic()
    if missing:
        # Transfer in batches of up to 8 files to stay fast and avoid command-line length limits
        batch_size = 8
        for i in range(0, len(missing), batch_size):
            batch = [STEP1536 / n for n in missing[i : i + batch_size]]
            scp_to_node(batch, remote_dir, timeout=300)
        verify_remote_hashes(remote_dir, expected)
    elapsed = time.monotonic() - t0
    manifest = {
        "remote_dir": remote_dir,
        "total_files": len(expected),
        "transferred_files": len(missing),
        "seconds": round(elapsed, 3),
        "sha256": expected,
    }
    (HERE / "step1536-staged.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    return manifest


def stage_files(local_paths: list[Path], subdir: str = "") -> dict:
    remote_dir = REMOTE if not subdir else rf"{REMOTE}\{subdir}"
    run_remote(f"New-Item -ItemType Directory -Path '{remote_dir}' -Force | Out-Null", timeout=30)
    expected = {p.name: sha256_file(p) for p in local_paths}
    scp_to_node(local_paths, remote_dir, timeout=180)
    verify_remote_hashes(remote_dir, expected)
    return {"remote_dir": remote_dir, "files": expected}


def launch_remote_job(script_name: str, script_args: list[str], log_prefix: str, timeout: int = 900) -> dict:
    pre = check_health(min_free_gb=12.0)
    args_literal = ",".join("'" + a.replace("'", "''") + "'" for a in ["-I", "-u", rf"{REMOTE}\{script_name}", *script_args])
    ps = rf"""
$root = '{REMOTE}'
$env:HIP_VISIBLE_DEVICES = '1'
$argsList = @({args_literal})
$p = Start-Process '{REMOTE_PY}' -ArgumentList $argsList -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\{log_prefix}.stdout" -RedirectStandardError "$root\{log_prefix}.stderr"
$null = $p.Handle
$p.WaitForExit()
$rc = $p.ExitCode
Write-Output "WORKER_EXIT=$rc"
Write-Output "---STDOUT_TAIL---"
Get-Content -Tail 15 "$root\{log_prefix}.stdout" -ErrorAction SilentlyContinue
if ($rc -ne 0) {{
  Write-Output "---STDERR_TAIL---"
  Get-Content -Tail 25 "$root\{log_prefix}.stderr" -ErrorAction SilentlyContinue
  throw "Remote worker exited with code $rc"
}}
"""
    t0 = time.monotonic()
    stdout = run_remote(ps, timeout=timeout)
    elapsed = time.monotonic() - t0
    post = check_health(min_free_gb=12.0)
    return {"seconds": round(elapsed, 3), "pre_health": pre, "post_health": post, "stdout": stdout}


def fetch_job_outputs(remote_subdir: str, local_dir: Path, files: list[str]) -> dict:
    local_dir.mkdir(parents=True, exist_ok=True)
    fetched = {}
    for name in files:
        dest = local_dir / name
        scp_from_node(rf"{REMOTE}\{remote_subdir}\{name}", dest, timeout=240)
        fetched[name] = sha256_file(dest)
    return fetched


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("stage-step1536")
    sf = sub.add_parser("stage-files")
    sf.add_argument("--subdir", default="")
    sf.add_argument("files", nargs="+", type=Path)
    ja = sub.add_parser("run-job-a")
    ja.add_argument("--tag", default="rx-repair-delta")
    ja.add_argument("--steps", type=int, default=384)
    ja.add_argument("--limit-seconds", type=int, default=660)
    ja.add_argument("--lr", type=float, default=6e-5)
    jb = sub.add_parser("run-job-b")
    jb.add_argument("--tag", default="scale-2b")
    jb.add_argument("--layers", type=int, default=40)
    jb.add_argument("--steps", type=int, default=80)
    jb.add_argument("--lr", type=float, default=4e-5)
    jb.add_argument("--limit-seconds", type=int, default=660)
    jc = sub.add_parser("run-job-c")
    jc.add_argument("--tag", default="ablation-4way")
    jc.add_argument("--scale", choices=("s135m", "s214m"), default="s135m")
    jc.add_argument("--steps", type=int, default=300)
    jc.add_argument("--lr", type=float, default=3e-4)
    jc.add_argument("--arms", nargs="+", default=["arm1_dense", "arm2_moe", "arm3_adaptive", "arm4_delta"])
    jc.add_argument("--out-name", default="ABLATION-4WAY-RESULT.json")
    jc.add_argument("--timeout", type=int, default=1500)
    tl = sub.add_parser("tail-log")
    tl.add_argument("--tag", default="ablation-smoke")
    tl.add_argument("--tail", type=int, default=30)
    sw = sub.add_parser("stop-ablation")
    args = p.parse_args()
    if args.cmd == "status":
        print(json.dumps(check_health(), indent=2))
    elif args.cmd == "stage-step1536":
        res = stage_step1536()
        print(json.dumps({k: v for k, v in res.items() if k != "sha256"}, indent=2))
    elif args.cmd == "stage-files":
        print(json.dumps(stage_files(args.files, args.subdir), indent=2))
    elif args.cmd == "run-job-a":
        if not args.tag.replace("-", "").isalnum():
            raise ValueError("Unsafe tag")
        staged = stage_files([HERE / "job_a_worker.py", HERE / "job_a_data.json"])
        (HERE / f"{args.tag}-staged.json").write_text(json.dumps(staged, indent=2) + "\n", encoding="utf8")
        res = launch_remote_job(
            "job_a_worker.py",
            [
                "--model", rf"{REMOTE}\step-1536",
                "--data", rf"{REMOTE}\job_a_data.json",
                "--out", rf"{REMOTE}\{args.tag}",
                "--steps", str(args.steps),
                "--limit-seconds", str(args.limit_seconds),
                "--lr", str(args.lr),
            ],
            log_prefix=args.tag,
            timeout=args.limit_seconds + 180,
        )
        (HERE / f"{args.tag}-controller.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf8")
        out_dir = HERE / args.tag
        fetched = fetch_job_outputs(
            args.tag,
            out_dir,
            ["receipt.json", "manifest.json", "metrics.json", "heldout_actions.json", "delta.safetensors"],
        )
        receipt = json.loads((out_dir / "receipt.json").read_text(encoding="utf8"))
        if not receipt.get("completed"):
            raise RuntimeError(f"Job A failed remotely: {receipt.get('error')}")
        if fetched["delta.safetensors"] != receipt["delta_sha256"]:
            raise RuntimeError("Fetched delta.safetensors SHA-256 mismatch!")
        (HERE / f"{args.tag}-fetched.json").write_text(json.dumps(fetched, indent=2) + "\n", encoding="utf8")
        print(json.dumps({
            "completed": True,
            "seconds": res["seconds"],
            "selected_step": receipt["selected_step"],
            "actual_steps": receipt["actual_steps"],
            "baseline_heldout": receipt["baseline_heldout"],
            "selected_heldout": receipt["selected_heldout"],
            "baseline_actions": receipt["baseline_actions_summary"],
            "selected_actions": receipt["selected_actions_summary"],
            "delta_sha256": receipt["delta_sha256"],
            "delta_bytes": receipt["delta_bytes"],
        }, indent=2))
    elif args.cmd == "run-job-b":
        if not args.tag.replace("-", "").isalnum():
            raise ValueError("Unsafe tag")
        staged = stage_files([HERE / "grow_stage2.py", HERE / "job_b_data.json"])
        (HERE / f"{args.tag}-staged.json").write_text(json.dumps(staged, indent=2) + "\n", encoding="utf8")
        res = launch_remote_job(
            "grow_stage2.py",
            [
                "--src", rf"{REMOTE}\step-1536",
                "--grown-dir", rf"{REMOTE}\{args.tag}-model",
                "--data", rf"{REMOTE}\job_b_data.json",
                "--receipt", rf"{REMOTE}\{args.tag}-receipt.json",
                "--layers", str(args.layers),
                "--steps", str(args.steps),
                "--lr", str(args.lr),
                "--limit-seconds", str(args.limit_seconds),
            ],
            log_prefix=args.tag,
            timeout=args.limit_seconds + 240,
        )
        (HERE / f"{args.tag}-controller.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf8")
        local_receipt = HERE / "SCALE-2B-RECEIPT.json"
        scp_from_node(rf"{REMOTE}\{args.tag}-receipt.json", local_receipt, timeout=60)
        receipt = json.loads(local_receipt.read_text(encoding="utf8"))
        if not receipt.get("completed"):
            raise RuntimeError(f"Job B failed remotely: {receipt.get('error')}")
        print(json.dumps({
            "completed": True,
            "controller_seconds": res["seconds"],
            "grown_params": receipt["growth"]["grown_params"],
            "parity": {k: v for k, v in receipt["parity"].items() if not k.endswith("_greedy")},
            "training": {k: v for k, v in receipt["training"].items() if k != "records"},
        }, indent=2))
    elif args.cmd == "run-job-c":
        if not args.tag.replace("-", "").isalnum():
            raise ValueError("Unsafe tag")
        ab_local = HERE / "ablation_4way"
        pkg_files = [
            ab_local / "orrery" / "__init__.py",
            ab_local / "orrery" / "configuration_orrery.py",
            ab_local / "orrery" / "delta_core.py",
            ab_local / "orrery" / "modeling_orrery.py",
            ab_local / "orrery" / "tool_protocol.py",
        ]
        staged_pkg = stage_files(pkg_files, subdir=r"ablation_4way\orrery")
        data_summary = json.loads((ab_local / "job_c_data_summary.json").read_text(encoding="utf8"))
        remote_ab = rf"{REMOTE}\ablation_4way"
        # Only re-upload job_c_data.json if remote hash is missing or differs
        try:
            verify_remote_hashes(remote_ab, {"job_c_data.json": data_summary["sha256"]})
            data_uploaded = False
        except Exception:
            stage_files([ab_local / "job_c_data.json"], subdir="ablation_4way")
            data_uploaded = True
        staged_runner = stage_files([ab_local / "run_ablation.py"], subdir="ablation_4way")
        (HERE / f"{args.tag}-staged.json").write_text(
            json.dumps({"pkg": staged_pkg, "runner": staged_runner, "data_uploaded": data_uploaded}, indent=2) + "\n",
            encoding="utf8",
        )
        res = launch_remote_job(
            r"ablation_4way\run_ablation.py",
            [
                "--data", rf"{remote_ab}\job_c_data.json",
                "--tokenizer", rf"{REMOTE}\step-1536",
                "--out", rf"{remote_ab}\{args.out_name}",
                "--scale", args.scale,
                "--steps", str(args.steps),
                "--lr", str(args.lr),
                "--arms", *args.arms,
            ],
            log_prefix=args.tag,
            timeout=args.timeout,
        )
        (HERE / f"{args.tag}-controller.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf8")
        local_result = ab_local / args.out_name
        scp_from_node(rf"{remote_ab}\{args.out_name}", local_result, timeout=60)
        result = json.loads(local_result.read_text(encoding="utf8"))
        if not result.get("completed"):
            raise RuntimeError(f"Job C failed remotely: {result.get('error')}")
        print(json.dumps({
            "completed": True,
            "controller_seconds": res["seconds"],
            "comparison": result["comparison"],
        }, indent=2))
    elif args.cmd == "tail-log":
        if not args.tag.replace("-", "").isalnum():
            raise ValueError("Unsafe tag")
        ps = rf"""
$p1 = '{REMOTE}\{args.tag}.stdout'
$p2 = '{REMOTE}\{args.tag}.stderr'
$procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {{ $_.CommandLine -match 'ablation_4way' }} | Select-Object ProcessId, CommandLine)
Write-Output ("WORKERS=" + ($procs | ConvertTo-Json -Compress))
if (Test-Path -LiteralPath $p1) {{
  $it = Get-Item -LiteralPath $p1
  Write-Output ("STDOUT_MTIME=" + $it.LastWriteTime.ToString("o") + " LEN=" + $it.Length)
  Get-Content -Tail {int(args.tail)} -LiteralPath $p1
}}
if (Test-Path -LiteralPath $p2) {{
  Write-Output "---STDERR---"
  Get-Content -Tail {int(args.tail)} -LiteralPath $p2
}}
"""
        print(run_remote(ps, timeout=30))
    elif args.cmd == "stop-ablation":
        ps = r"""
$procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'ablation_4way\\run_ablation\.py' })
foreach ($pr in $procs) {
  Stop-Process -Id $pr.ProcessId -Force -ErrorAction SilentlyContinue
}
Write-Output ("STOPPED=" + $procs.Count)
"""
        print(run_remote(ps, timeout=30))


if __name__ == "__main__":
    main()
