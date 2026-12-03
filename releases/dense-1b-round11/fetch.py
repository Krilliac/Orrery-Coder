"""Download and restore a verified Orrery artifact set from the private GitHub release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = "Krilliac/Orrery-Coder"
TAG = "dense-1b-round11"
BASE_TAG = "dense-538m-round04-base"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(tag, name, spec, folder):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("Unsafe asset name")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.exists():
        if target.is_symlink() or target.stat().st_size != spec["bytes"] or digest(target) != spec["sha256"]:
            raise ValueError(f"Existing download differs: {target}")
        return target
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        subprocess.run(["gh", "release", "download", tag, "--repo", REPO, "--pattern", name, "--dir", tmp], check=True)
        candidate = Path(tmp) / name
        if candidate.stat().st_size != spec["bytes"] or digest(candidate) != spec["sha256"]:
            raise ValueError(f"Downloaded asset differs: {name}")
        candidate.rename(target)
    return target


def dependencies(manifest, sets):
    parts, external, visited = set(), set(), set()
    def visit(key):
        if key in visited:
            return
        visited.add(key)
        item = manifest["chunks"][key]
        if item["codec"] == "external":
            external.add(item["external_id"])
        else:
            parts.add(item["asset"])
        if item.get("base"):
            visit(item["base"])
    for group in sets:
        for name in manifest["sets"][group]["files"]:
            file = manifest["files"][name]
            if file.get("external_file"):
                external.add(file["external_file"])
            for chunk in file.get("chunks", []):
                visit(chunk)
    return parts, external


def external_base(entry, cache):
    if entry["release_id"] != 466407863 or not re.fullmatch(r"[a-f0-9]{64}",entry["sha256"]):
        raise ValueError("Unknown external base")
    root = cache / "base"
    root.mkdir(parents=True,exist_ok=True)
    target = root / (entry["sha256"] + ".safetensors")
    if target.exists():
        if target.is_symlink() or target.stat().st_size != entry["bytes"] or digest(target) != entry["sha256"]:
            raise ValueError("Existing external base differs")
        return target
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        rebuilt = Path(tmp)/"base.safetensors"
        with rebuilt.open("xb") as out:
            for name in entry["model_parts"]:
                item = entry["published_assets"][name]
                spec = {"bytes":item.get("size",item.get("bytes")),"sha256":item["sha256"]}
                part = download(BASE_TAG,name,spec,root/"parts")
                with part.open("rb") as src:
                    shutil.copyfileobj(src,out,1024*1024)
        if rebuilt.stat().st_size != entry["bytes"] or digest(rebuilt) != entry["sha256"]:
            raise ValueError("External base reconstruction differs")
        rebuilt.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=HERE/"artifacts.json")
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--set",dest="sets",action="append")
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--verify-only",action="store_true",help="Reconstruct and verify one file at a time, leaving no restored model files.")
    parser.add_argument("--cache",type=Path,default=Path("orrery-download-cache"))
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    if args.list:
        print("\n".join(sorted(manifest["sets"])))
        return
    if not args.out or not (args.all or args.sets):
        parser.error("Specify --out and at least one --set, or --all.")
    sets = list(manifest["sets"]) if args.all else sorted(set(args.sets))
    if any(name not in manifest["sets"] for name in sets):
        parser.error("Unknown artifact set. Use --list to inspect available names.")
    parts, bases = dependencies(manifest,sets)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda n:download(TAG,n,manifest["parts"][n],args.cache/"parts"),sorted(parts)))
    command = [sys.executable,"-I","-B",str(HERE/"restore.py"),"--manifest",str(args.manifest),
               "--parts",str(args.cache/"parts"),"--out",str(args.out)]
    if args.verify_only:
        command.append("--verify-only")
    for identifier in sorted(bases):
        path = external_base(manifest["external_files"][identifier],args.cache)
        command.extend(["--external",identifier+"="+str(path)])
    for name in sets:
        command.extend(["--set",name])
    subprocess.run(command,check=True)


if __name__=="__main__":
    main()
