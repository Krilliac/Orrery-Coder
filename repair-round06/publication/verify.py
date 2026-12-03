"""Check the sealed package bytes before using its adapter or scripts."""
from pathlib import Path
import hashlib
import json


def main():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/"PACKAGE.json").read_text(encoding="utf8"))
    for name,spec in manifest["files"].items():
        path=root/name
        assert path.resolve().is_relative_to(root.resolve()) and path.is_file() and not path.is_symlink()
        assert path.stat().st_size==spec["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==spec["sha256"],name
    training=json.loads((root/"adapter/training.json").read_text(encoding="utf8"))
    assert training["parent_sha256"]==manifest["parent_weights_sha256"]
    assert training["adapter_sha256"]==manifest["adapter_sha256"]
    print("VERIFIED",len(manifest["files"]),"exact artifact hashes and parent binding")


if __name__=="__main__":main()
