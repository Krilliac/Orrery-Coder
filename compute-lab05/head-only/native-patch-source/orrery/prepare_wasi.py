"""Install the pinned CPython WASI guest used by Orrery's Python judges."""
import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from orrery.wasm_python_eval import RUNTIME_FILES

ARCHIVE_URL = (
    "https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/"
    "python/3.12.0%2B20231211-040d5a6/python-3.12.0-wasi-sdk-20.0.tar.gz"
)
ARCHIVE_SHA256 = "6c1cddbb69ae09e87eee2906bdc70539bff5f2969818a6f8457d4e6a6eb67d4d"
ARCHIVE_BYTES = 11_555_555


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(folder):
    paths = list(folder.rglob("*"))
    if any(p.is_symlink() or p.is_junction() for p in [folder, *paths]):
        raise ValueError("Expected local regular WASI files and directories")
    actual = {p.relative_to(folder).as_posix() for p in paths if p.is_file()}
    if actual != RUNTIME_FILES.keys():
        raise ValueError("WASI runtime file set differs from the released guest")
    for name, expected in RUNTIME_FILES.items():
        if digest(folder / name) != expected:
            raise ValueError(f"WASI runtime digest mismatch for {name}")


def install(assets, archive=None):
    parent = assets / "wasm"
    target = parent / "runtime"
    parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify(target)
        return target
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        stage = Path(temporary)
        if archive is None:
            archive = stage / "cpython-wasi.tar.gz"
            with urllib.request.urlopen(ARCHIVE_URL, timeout=120) as source, archive.open("xb") as out:
                received = source.read(ARCHIVE_BYTES + 1)
                if len(received) != ARCHIVE_BYTES:
                    raise ValueError("Unexpected size for the CPython WASI archive")
                out.write(received)
        if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256:
            raise ValueError("Expected the pinned CPython 3.12.0 WASI archive")
        guest = stage / "runtime"
        with tarfile.open(archive, "r:gz") as tar:
            for name in RUNTIME_FILES:
                member = tar.getmember(name)
                if not member.isfile():
                    raise ValueError(f"Expected a regular guest file for {name}")
                output = guest / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, output.open("xb") as out:
                    shutil.copyfileobj(source, out)
        verify(guest)
        try:
            guest.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Use a local copy of the verified release archive")
    args = parser.parse_args()
    print(install(args.assets, args.archive))
