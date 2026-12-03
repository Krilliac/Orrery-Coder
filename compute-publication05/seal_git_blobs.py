"""Verify archived bytes in Git itself and preserve the checkout newline contract."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

root = Path(__file__).resolve().parent
checkout = root / "checkout"
sub = "experiments/compute05/"
receipt_path = root / "PUBLISHED.json"
receipt = json.loads(receipt_path.read_text())
branch = receipt["branch"]

def git(*args):
    return subprocess.check_output(["git", "-c", "credential.helper=", "-c",
        "credential.https://github.com.helper=!gh auth git-credential", *args], cwd=checkout)

assert json.loads(subprocess.check_output(["gh", "api", "repos/Krilliac/Orrery-Coder",
                                          "--jq", ".private"])) is True
assert git("rev-parse", "HEAD").decode().strip() == receipt["commit"]
assert git("branch", "--show-current").decode().strip() == branch
assert git("ls-remote", "origin", "refs/heads/"+branch).decode().split()[0] == receipt["commit"]
manifest = json.loads((root / "payload/PACKAGE.json").read_text())
files = []
for name, spec in manifest["files"].items():
    original = root / "payload" / name
    assert hashlib.sha256(original.read_bytes()).hexdigest() == spec["sha256"]
    shutil.copyfile(original, checkout / sub / name)
    files.append(sub+name)
git("add", "--", sub+".gitattributes")
git("add", "--renormalize", "--", *files)
for name, spec in manifest["files"].items():
    assert hashlib.sha256(git("show", ":"+sub+name)).hexdigest() == spec["sha256"], name
git("diff", "--cached", "--check")
git("commit", "-m", "Preserve byte-identical experiment fixtures and evidence across Git checkouts")
new = git("rev-parse", "HEAD").decode().strip()
git("push", "origin", new+":refs/heads/"+branch)
assert git("ls-remote", "origin", "refs/heads/"+branch).decode().split()[0] == new
assert git("ls-remote", "origin", "refs/heads/main").decode().split()[0] == receipt["main"]
receipt.update(commit=new, files=receipt["files"]+1, verified_payload_blobs=len(files))
receipt_path.write_text(json.dumps(receipt, indent=2)+"\n")
print(json.dumps(receipt))
