"""One bounded recovery: two upload slots, verified skips, no retries."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parent
GH = r"C:\Users\Nathan\AppData\Local\Microsoft\WinGet\Packages\GitHub.cli_Microsoft.Winget.Source_8wekyb3d8bbwe\bin\gh.exe"
REPO = "Krilliac/Orrery-Coder"
TAG = "dense-538m-round04-base"
RELEASE = "repos/" + REPO + "/releases/466407863"
DEADLINE = datetime(2026, 12, 2, 15, 10, tzinfo=timezone.utc)
STOP = threading.Event()
LOCK = threading.Lock()
PROGRESS = []
manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
expected = dict(manifest["assets"])
with (ROOT / "manifest.json").open("rb") as stream:
    expected["manifest.json"] = {"size": (ROOT / "manifest.json").stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
old = json.loads((ROOT / "v1" / "confirmed-remote-digests.json").read_text(encoding="utf-8"))


def gh(*args, timeout=45):
    result = subprocess.run([GH, *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError("gh failed: " + result.stderr.strip()[:1000])
    return result.stdout


def receipt():
    data = json.loads(gh("api", RELEASE))
    if data["id"] != 466407863 or data["draft"] is not True or data["target_commitish"] != manifest["target_commit"] or data["tag_name"] != TAG:
        raise ValueError("Draft identity/state changed")
    if not {a["name"] for a in data["assets"]}.issubset(expected):
        raise ValueError("Unexpected remote assets")
    return data


def matches(asset, info):
    return asset["state"] == "uploaded" and asset["size"] == info["size"] and asset["digest"] == "sha256:" + info["sha256"]


def upload(name):
    try:
        if STOP.is_set():
            return
        remaining = (DEADLINE - datetime.now(timezone.utc)).total_seconds()
        if remaining < 330:
            raise TimeoutError("Insufficient remaining bounded upload time")
        local = ROOT / name
        with local.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if local.stat().st_size != expected[name]["size"] or sha != expected[name]["sha256"]:
            raise ValueError("Local input changed: " + name)
        before = {a["name"]: a for a in receipt()["assets"]}
        action = "skipped_verified"
        if name not in before or not matches(before[name], expected[name]):
            args = ["release", "upload", TAG, str(local), "--repo", REPO]
            if name in before:
                if name not in old or before[name]["digest"] != "sha256:" + old[name]:
                    raise ValueError("Refusing unexpected existing asset: " + name)
                args.append("--clobber")  # Only three verified, backed-up generated draft files.
            gh(*args, timeout=300)
            action = "uploaded_verified"
        after = {a["name"]: a for a in receipt()["assets"]}
        if name not in after or not matches(after[name], expected[name]):
            raise ValueError("Remote asset digest/size mismatch: " + name)
        event = {"name": name, "action": action, "size": after[name]["size"], "sha256": expected[name]["sha256"], "asset_id": after[name]["id"], "utc": datetime.now(timezone.utc).isoformat()}
        with LOCK:
            PROGRESS.append(event)
            (ROOT / "v2-upload-progress.json").write_text(json.dumps(PROGRESS, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(event), flush=True)
    except BaseException as error:
        STOP.set()
        with LOCK:
            (ROOT / "v2-upload-error.txt").write_text(str(error) + "\n", encoding="utf-8")
            print("STOP: " + str(error), flush=True)
        raise


repository = json.loads(gh("repo", "view", REPO, "--json", "isPrivate"))
if repository["isPrivate"] is not True:
    raise ValueError("Repository is not private")
receipt()
parts = manifest["model"]["parts"]
if len(parts) != 17 or len(expected) != 28 or manifest["model"]["sha256"] != "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84":
    raise ValueError("Unexpected v2 plan")
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(upload, parts))
if STOP.is_set():
    raise RuntimeError("Recovery stopped after infrastructure failure")
for name in sorted(set(expected) - set(parts)):
    upload(name)
final = receipt()
(ROOT / "github-receipt.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
subprocess.run([sys.executable, str(ROOT / "verify_remote_assets.py")], check=True)
print("ALL ASSETS VERIFIED; DRAFT REMAINS UNPUBLISHED", flush=True)
