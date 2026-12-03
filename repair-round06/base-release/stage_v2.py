"""Stream the same byte-exact model into bounded 128 MiB upload units."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
old = json.loads((root / "v1" / "manifest.json").read_text(encoding="utf-8"))
assets = {name: info for name, info in old["assets"].items() if not name.startswith("model.safetensors.part")}
parts = []
full = hashlib.sha256()
sizes = (134217728,) * 16 + (4529960,)
with (root / "model.safetensors").open("rb") as src:
    for index, size in enumerate(sizes, 1):
        name = "model.safetensors.part%03d" % index
        part = hashlib.sha256()
        with (root / name).open("xb") as dst:
            remaining = size
            while remaining:
                block = src.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise ValueError("Unexpected EOF")
                dst.write(block)
                full.update(block)
                part.update(block)
                remaining -= len(block)
        parts.append(name)
        assets[name] = {"size": size, "sha256": part.hexdigest()}
    if src.read(1):
        raise ValueError("Unexpected trailing source data")
if full.hexdigest() != old["model"]["sha256"]:
    raise ValueError("Full source digest mismatch")
for name in ("README.md", "restore_model.py"):
    with (root / name).open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    assets[name] = {"size": (root / name).stat().st_size, "sha256": sha}
manifest = dict(old)
manifest["schema"] = "orrery-base-release-v2"
manifest["assets"] = assets
manifest["model"] = dict(old["model"], parts=parts)
(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
alternate = root / "restore-v2-check"
alternate.mkdir(exist_ok=False)
for name in [*assets, "manifest.json"]:
    shutil.copyfile(root / name, alternate / name)
run = subprocess.run([sys.executable, str(alternate / "restore_model.py")], check=True, capture_output=True, text=True)
with (alternate / "model.safetensors").open("rb") as stream:
    restored_sha = hashlib.file_digest(stream, "sha256").hexdigest()
if restored_sha != old["model"]["sha256"] or (alternate / "model.safetensors").stat().st_size != 2152013608:
    raise ValueError("Alternate-directory restore mismatch")
refusal = subprocess.run([sys.executable, str(alternate / "restore_model.py")], capture_output=True, text=True)
if refusal.returncode == 0 or "FileExistsError" not in refusal.stderr:
    raise ValueError("Exclusive output creation regression")
proof = {"format": "v2", "chunks": len(parts), "asset_count": len(assets) + 1, "full_sha256": full.hexdigest(), "alternate_directory_restored_sha256": restored_sha, "restored_size": (alternate / "model.safetensors").stat().st_size, "existing_output_refused": True}
(root / "v2-restoration-verification.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
print(json.dumps(proof))
