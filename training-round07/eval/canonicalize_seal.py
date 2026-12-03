"""One-time LF receipt repair, preserving the old seal and all fixture contents."""
from pathlib import Path
import shutil
import subprocess
import sys
from common import H, read, sha, write

OLD = "239fb55810dcacbf988b04299d48f6c4e671934865b947dfc3df25bf76575fc9"
if sha(H / "protocol.json") != OLD:
    raise ValueError("Only the original pre-canonical seal may be repaired")
old_protocol = read(H / "protocol.json")
backup = H / "pre-canonical-newlines"
backup.mkdir(exist_ok=False)
files = [H / name for name in ("protocol.json", "verification.json")]
for split in ("dev", "final"):
    (backup / split).mkdir()
    files.extend(H / split / name for name in ("public.json", "private.json", "prepared-public.json"))
for file in files:
    if not file.resolve().is_relative_to(H.resolve()) or file.is_symlink():
        raise ValueError("Unexpected repair path")
    shutil.copyfile(file, backup / file.relative_to(H))
for file in files:
    file.unlink()
for split in ("dev", "final"):
    (H / split).rmdir()
subprocess.run([sys.executable, str(H / "build_suite.py")], check=True)
new_protocol = read(H / "protocol.json")
for split in ("dev", "final"):
    for field in ("public_sha256", "private_sha256"):
        if old_protocol["splits"][split][field] != new_protocol["splits"][split][field]:
            raise ValueError("Canonicalization changed fixtures/assertions")
subprocess.run([sys.executable, str(H / "audit.py")], check=True)
