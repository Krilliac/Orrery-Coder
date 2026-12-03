"""Seal new repair families and independent no-edit controls, with real public-test receipts."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import sysconfig
import tempfile
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",RAYON_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
if not os.environ.get("PROCESSOR_ARCHITECTURE") and sysconfig.get_platform()=="win-amd64":
    os.environ["PROCESSOR_ARCHITECTURE"]="AMD64"
H=Path(__file__).resolve().parent
ROOT=Path(os.environ["ORRERY_RUN_DIR"])
sys.path.insert(0,os.environ["ORRERY_SOURCE_ROOT"])
sys.path.append(str(ROOT/"eval/wasm/runtime-env/Lib/site-packages"))
from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
def judge_open():
    return WasmPythonJudge(ROOT/"eval/wasm/runtime",seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
def runner(case,judge):
    def run(root):
        result=judge.check((root/case["path"]).read_text(encoding="utf8"),case["tests"])
        return {"returncode":0 if result["passed"] else 1,"stdout":result.get("output","")[-800:] or ("PASS public assertion" if result["passed"] else "FAIL public assertion"),"stderr":""}
    return run
