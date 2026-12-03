"""Bounded, streaming release staging; no network or model execution."""
import hashlib
import json
from pathlib import Path
import shutil

SOURCE = Path(r"D:\CodexScratch\orrery-coder-20261201\runs\coding-round-04\sft-new-clean\best")
OUT = Path(__file__).resolve().parent
EXPECTED = "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
sizes = (1342177280, 809836328)
assets = {}

def record(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    assets[path.name] = {"size": path.stat().st_size, "sha256": h.hexdigest()}

model = SOURCE / "model.safetensors"
assert model.stat().st_size == sum(sizes)
full = hashlib.sha256()
parts = []
with model.open("rb") as src:
    for index, size in enumerate(sizes, 1):
        target = OUT / ("model.safetensors.part%02d" % index)
        part = hashlib.sha256()
        with target.open("xb") as dst:
            remaining = size
            while remaining:
                block = src.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise ValueError("Unexpected EOF")
                dst.write(block)
                full.update(block)
                part.update(block)
                remaining -= len(block)
        assets[target.name] = {"size": size, "sha256": part.hexdigest()}
        parts.append(target.name)
    assert src.read(1) == b""
assert full.hexdigest() == EXPECTED, "Source model checksum mismatch"
for name in ("chat_template.jinja", "config.json", "configuration_orrery.py", "generation_config.json", "modeling_orrery.py", "tokenizer_config.json", "tokenizer.json"):
    target = OUT / name
    with (SOURCE / name).open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    record(target)
license_source = Path(r"D:\CodexScratch\orrery-coder-20261201\worktree\LICENSE")
with license_source.open("rb") as src, (OUT / "LICENSE").open("xb") as dst:
    shutil.copyfileobj(src, dst)
for name in ("LICENSE", "README.md", "restore_model.py"):
    record(OUT / name)
manifest = {"schema": "orrery-base-release-v1", "repository": "Krilliac/Orrery-Coder", "release": "dense-538m-round04-base", "target_commit": "e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c", "model": {"name": "model.safetensors", "size": sum(sizes), "sha256": EXPECTED, "parts": parts}, "assets": assets}
with (OUT / "manifest.json").open("x", encoding="utf-8", newline="\n") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(json.dumps({"source_sha256": full.hexdigest(), "assets": assets}, indent=2))
