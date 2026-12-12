"""Nonprivileged checks for the QB shell harness's resource ownership."""
from pathlib import Path
import os
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).with_name("test_qb_vm_startup.sh")
TEXT = SCRIPT.read_text(encoding="utf-8")
DEFINITIONS = TEXT.split("# Test-owned resources must be absent", 1)[1].split("\n", 1)[1].split(
    "# Resolve paths only after preflight has accepted ownership.", 1
)[0]
git = shutil.which("git")
candidate = Path(git).resolve().parents[1] / "bin" / "bash.exe" if git and os.name == "nt" else None
BASH = str(candidate) if candidate and candidate.is_file() else shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH, reason="bash is required")


def run(body):
    return subprocess.run([BASH, "--noprofile", "--norc", "-c", DEFINITIONS + "\n" + body],
                          text=True, capture_output=True, timeout=15)


def test_unit_selection_excludes_other_installs():
    result = run("""
systemctl() {
    printf '%s\\n' "$@" >&2
    printf '%s loaded active running\\n' qb-quick-ckA.service qb-quick-ckB.service qb-full-ckA.service \\
        qb-undertrained-ckA.service qb-undertrained-ckB.service orrery-launcher-qbt1.service \\
        orrery-sample-qbt2-ab12.service qb-real.service qb-full-ckB.service \\
        orrery-launcher-qbt10.service orrery-sample-qbt10-ab12.service
}
qb_test_units
""")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "qb-quick-ckA.service", "qb-quick-ckB.service", "qb-full-ckA.service",
        "qb-undertrained-ckA.service", "qb-undertrained-ckB.service",
        "orrery-launcher-qbt1.service", "orrery-sample-qbt2-ab12.service",
    ]
    assert "'qb-*.service'" not in TEXT


@pytest.mark.parametrize("existing", ["none", "path", "account", "group", "unit"])
def test_preflight_refuses_existing_resources_without_mutation(existing):
    body = """
qb_test_require_absent_paths() { [ "$EXISTING" != path ]; }
id() { if [ "$1" = -u ]; then echo 0; else [ "$EXISTING" = account ] && [ "$1" = qbt1s ]; fi; }
getent() { [ "$EXISTING" = group ] && [ "$2" = qbt2 ]; }
systemctl() { if [ "$EXISTING" = unit ]; then echo 'qb-full-ckA.service loaded active running'; fi; }
pkill() { echo MUTATED; }
userdel() { echo MUTATED; }
rm() { echo MUTATED; }
qb_test_preflight
"""
    result = run(f"EXISTING={existing}\n" + body)
    assert (result.returncode == 0) == (existing == "none"), result.stderr
    assert "MUTATED" not in result.stdout
    assert TEXT.index("qb_test_preflight || exit 1") < TEXT.index("unshare --mount")
    assert TEXT.index("qb_test_preflight || exit 1") < TEXT.index("trap cleanup EXIT")


def test_absent_path_guard_preserves_files():
    # Use the shell's temporary directory to avoid Windows/POSIX path translation.
    result = run("""
set -eu
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
qb_test_require_absent_paths "$scratch/absent"
touch "$scratch/existing"
if qb_test_require_absent_paths "$scratch/existing"; then exit 9; fi
[ -f "$scratch/existing" ]
""")
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(os.name == "nt", reason="Git Bash cannot create dangling POSIX links")
def test_absent_path_guard_preserves_dangling_links():
    result = run("""
set -eu
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
ln -s "$scratch/missing-target" "$scratch/dangling"
if qb_test_require_absent_paths "$scratch/dangling"; then exit 10; fi
[ -L "$scratch/dangling" ]
""")
    assert result.returncode == 0, result.stderr
