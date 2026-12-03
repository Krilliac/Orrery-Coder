"""CPU-only shared benchmark helpers; all candidate execution is CPython WASI."""
import hashlib
import json
import os
from pathlib import Path
import sys
import sysconfig

sys.dont_write_bytecode = True
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", RAYON_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
if not os.environ.get("PROCESSOR_ARCHITECTURE") and sysconfig.get_platform() == "win-amd64":
    os.environ["PROCESSOR_ARCHITECTURE"] = "AMD64"
H = Path(__file__).resolve().parent
ROOT = Path(r"D:/CodexScratch/orrery-coder-20261201")
sys.path.insert(0, str(ROOT / "worktree"))
sys.path.append(str(ROOT / "eval/wasm/runtime-env/Lib/site-packages"))
from orrery.tool_protocol import TOOL_SYSTEM, parse_action, wire, observation_content
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def judge_open():
    return WasmPythonJudge(ROOT / "eval/wasm/runtime", seconds=1.5, fuel=3000000000, memory_mib=192, output_bytes=1800)


def runner(case, judge):
    def run(root):
        result = judge.check((root / case["path"]).read_text(encoding="utf-8"), case["tests"])
        return {"returncode": 0 if result["passed"] else 1, "stdout": result.get("output", "")[-800:] or ("PASS public assertion" if result["passed"] else "FAIL public assertion"), "stderr": ""}
    return run
