"""Assemble the relocatable Windows client with the pinned offline WASI evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
CLIENT = HERE / "client"
WHEEL_SHA = "ee0f1c5da515e1b8caaeb755102421a610704777830771d06290fb1e37a9cc49"
GUEST_MANIFEST = "runtime-source.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install_guest(source):
    target = CLIENT / "runtime/eval/wasm"
    description = json.loads((source / GUEST_MANIFEST).read_text(encoding="utf8"))
    wheel = source / "wasmtime-51.0.0-py3-none-win_amd64.whl"
    if digest(wheel) != WHEEL_SHA:
        raise ValueError("Wasmtime wheel digest mismatch")
    with tempfile.TemporaryDirectory(dir=CLIENT) as tmp:
        staged = Path(tmp) / "wasm"
        destination = staged / "runtime-env/Lib/site-packages"
        destination.mkdir(parents=True)
        for name, expected in description["files"].items():
            original = source / "runtime" / name
            if not original.resolve().is_relative_to((source / "runtime").resolve()) or digest(original) != expected:
                raise ValueError("Unverified guest runtime")
            out = staged / "runtime" / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, out)
        for name, expected in description["license_file_sha256"].items():
            if Path(name).name != name or digest(source / name) != expected:
                raise ValueError("Unverified license file")
            shutil.copyfile(source / name, staged / name)
        shutil.copyfile(source / GUEST_MANIFEST, staged / GUEST_MANIFEST)
        with ZipFile(wheel) as archive:
            archive.extractall(destination)
        if target.exists():
            raise FileExistsError("WASI assets already installed")
        target.parent.mkdir(parents=True, exist_ok=True)
        staged.rename(target)


def package():
    output = HERE / "Orrery-memory-client-win-x64.zip"
    files = sorted(p for p in CLIENT.rglob("*") if p.is_file()
                   and "__pycache__" not in p.parts and p.suffix != ".pyc")
    if any(p.suffix in {".sqlite", ".gguf", ".safetensors"} for p in files):
        raise ValueError("A state or weight file entered the client package")
    if not (CLIENT / "runtime/eval/wasm/runtime/bin/python-3.12.0.wasm").is_file():
        raise ValueError("Install the pinned runtime before packaging")
    hashes = {p.relative_to(CLIENT).as_posix(): digest(p) for p in files}
    with tempfile.TemporaryDirectory(dir=HERE) as temporary:
        staging = Path(temporary) / output.name
        with ZipFile(staging, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for file in files:
                archive.write(file, file.relative_to(CLIENT).as_posix())
            archive.writestr("SHA256SUMS.json", json.dumps(hashes, indent=2))
        with ZipFile(staging) as archive:
            if any(hashlib.sha256(archive.read(name)).hexdigest() != expected for name, expected in hashes.items()):
                raise ValueError("Archive verification failed")
        staging.replace(output)
    print(json.dumps({"archive": output.name, "sha256": digest(output), "bytes": output.stat().st_size,
                      "files": len(files), "weights_included": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-guest-from", type=Path)
    args = parser.parse_args()
    if args.install_guest_from:
        install_guest(args.install_guest_from)
    else:
        package()
