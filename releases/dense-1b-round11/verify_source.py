"""Verify the archived experiment source and measurement files after checkout."""
import hashlib
import json
from pathlib import Path


def main():
    folder = Path(__file__).resolve().parent
    root = folder.parents[1]
    manifest = json.loads((folder / "source-manifest.json").read_text(encoding="utf8"))
    for entry in manifest["files"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or path.stat().st_size != entry["bytes"]:
            raise ValueError("Missing file or incorrect length: " + entry["path"])
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError("Digest mismatch: " + entry["path"])
    print(f"Verified {len(manifest['files'])} source and evidence files.")


if __name__ == "__main__":
    main()
