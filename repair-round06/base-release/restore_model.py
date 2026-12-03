"""Restore the exact round04 model using only the Python standard library."""
import hashlib
import json
from pathlib import Path

MODEL_SHA256 = "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
MODEL_SIZE = 2152013608
PARTS = tuple("model.safetensors.part%03d" % index for index in range(1, 18))
PART_SIZES = (134217728,) * 16 + (4529960,)
FILES = {
    "chat_template.jinja", "config.json", "configuration_orrery.py",
    "generation_config.json", "modeling_orrery.py", "tokenizer_config.json",
    "tokenizer.json", "LICENSE", "README.md", "restore_model.py", *PARTS,
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def restore(directory):
    directory = Path(directory).resolve(strict=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.is_symlink() or manifest_path.stat().st_size > 32768:
        raise ValueError("Invalid manifest file")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "orrery-base-release-v2":
        raise ValueError("Unsupported manifest schema")
    if manifest.get("model") != {"name": "model.safetensors", "size": MODEL_SIZE, "sha256": MODEL_SHA256, "parts": list(PARTS)}:
        raise ValueError("Unexpected model identity")
    assets = manifest.get("assets")
    if not isinstance(assets, dict) or set(assets) != FILES:
        raise ValueError("Unexpected asset list")
    for name in sorted(FILES):
        info = assets[name]
        size, sha = info.get("size"), info.get("sha256")
        if type(size) is not int or size < 0 or not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid asset metadata: " + name)
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size or digest(path) != sha:
            raise ValueError("Asset checksum/size mismatch: " + name)
    if any(assets[name]["size"] != size for name, size in zip(PARTS, PART_SIZES)):
        raise ValueError("Unexpected chunk sizes")
    output = directory / "model.safetensors"
    # Exclusive creation never truncates or replaces an existing model.
    stream = output.open("xb")
    try:
        with stream:
            result = hashlib.sha256()
            written = 0
            for name in PARTS:
                with (directory / name).open("rb") as part:
                    for block in iter(lambda: part.read(8 * 1024 * 1024), b""):
                        written += len(block)
                        if written > MODEL_SIZE:
                            raise ValueError("Restored model exceeds expected size")
                        result.update(block)
                        stream.write(block)
            if written != MODEL_SIZE or result.hexdigest() != MODEL_SHA256:
                raise ValueError("Restored model checksum/size mismatch")
    except BaseException:
        output.unlink()  # Only this invocation's exclusively created output.
        raise
    print("Restored model.safetensors:", MODEL_SIZE, "bytes; SHA256", MODEL_SHA256)


if __name__ == "__main__":
    restore(Path(__file__).resolve().parent)
