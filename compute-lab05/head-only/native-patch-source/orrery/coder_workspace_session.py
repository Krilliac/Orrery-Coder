"""Use a trained Orrery checkpoint to investigate an explicit local project snapshot.

The model can edit only the copied files. Review changes.patch before applying
changes to the source checkout. Test code runs exclusively in CPython WASI.
"""
import argparse
import difflib
import json
from pathlib import Path
import re
import sys

from orrery.coder_references import ReferenceLibrary
from orrery.tool_calibration import confidence_report, load_calibrator, model_identity
from orrery.tool_agent import make_actor, open_judge, run_episode
from orrery.wasm_python_eval import SOURCE_LIMIT
from orrery.workspace_tools import WorkspaceTools


def make_snapshot(source, target, files):
    if not files or len(files)!=len(set(files)):
        raise ValueError("Choose a nonempty list of distinct files")
    reader=WorkspaceTools(source,allowed_files=files,max_file_bytes=65536,max_output_bytes=65536)
    initial={}
    for rel in files:
        receipt=reader.run({"tool":"read","args":{"path":rel}})
        if not receipt["ok"] or receipt.get("truncated"):
            raise ValueError(f"Cannot copy {rel}: {receipt.get('status')}")
        text=receipt["stdout"]
        path=(target/rel).resolve()
        if not path.is_relative_to(target.resolve()):
            raise ValueError("Unsafe project path")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(text.encode("utf8"))
        initial[rel]=text
    return initial


def workspace_test_runner(entry, tests, files, judge):
    if entry not in files or not entry.endswith(".py"):
        raise ValueError("The Python entry must be one of the supplied files")
    if not isinstance(tests,list) or not 1<=len(tests)<=64 or not all(isinstance(t,str) and 0<len(t)<=2000 for t in tests):
        raise ValueError("Supply one to 64 bounded public Python assertions")
    def run(root):
        modules={}
        for rel in files:
            if not rel.endswith(".py"):
                continue
            path=Path(rel)
            parts=list(path.with_suffix("").parts)
            is_package=bool(parts and parts[-1]=="__init__")
            if is_package:parts.pop()
            if not parts or not all(re.fullmatch("[A-Za-z_][A-Za-z0-9_]*",part) for part in parts):
                raise ValueError("Project modules need ordinary Python identifiers")
            name=".".join(parts)
            modules[name]=((root/rel).read_text(encoding="utf8"),is_package)
        # Selected files may form ordinary implicit namespace packages. Their
        # parents need package specs even when no __init__.py was selected.
        for name in tuple(modules):
            parts=name.split(".")
            for depth in range(1,len(parts)):
                modules.setdefault(".".join(parts[:depth]),("",True))
        # This entire string executes in the pinned guest. No host import of project code.
        guest=("import sys as _sys, importlib.abc as _abc, importlib.util as _util, importlib as _lib\n"
               "_files="+repr(modules)+"\n"
               "class _ProjectModules(_abc.MetaPathFinder, _abc.Loader):\n"
               "    def find_spec(self, fullname, path=None, target=None):\n"
               "        if fullname in _files: return _util.spec_from_loader(fullname,self,is_package=_files[fullname][1])\n"
               "    def create_module(self,spec): return None\n"
               "    def exec_module(self,module): exec(compile(_files[module.__name__][0],module.__name__,'exec'),module.__dict__)\n"
               "_sys.meta_path.insert(0,_ProjectModules())\n")
        ename=".".join(Path(entry).with_suffix("").parts)
        if ename.endswith(".__init__"):ename=ename[:-9]
        guest+="_entry=_lib.import_module("+repr(ename)+")\n"
        guest+="globals().update({k:v for k,v in vars(_entry).items() if not k.startswith('_')})\n"
        if len(guest)>SOURCE_LIMIT:
            return {"returncode":2,"stdout":"","stderr":f"Project exceeded the bounded guest source budget ({SOURCE_LIMIT} characters)"}
        result=judge.check(guest,tests)
        return {"returncode":0 if result.get("passed") else 1,
                "stdout":"CPython WASI public tests: "+result["status"]+"\n"+result.get("output","")[:1400],
                "stderr":str(result.get("detail") or "")[:500]}
    return run


def file_patch(rel, before, after):
    """Emit a unified diff including the standard missing-final-newline marker."""
    lines=[]
    for line in difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),
                                    fromfile="a/"+rel,tofile="b/"+rel):
        lines.append(line)
        if not line.endswith("\n"):
            lines.append("\n\\ No newline at end of file\n")
    return "".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--request",type=Path,required=True,help="JSON with goal, files, python_entry, tests")
    p.add_argument("--assets",type=Path,required=True,help="Local evaluation assets containing the pinned WASI runtime")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--max-actions",type=int,default=12)
    p.add_argument("--max-new-tokens",type=int,default=256)
    p.add_argument("--recover-literal-edits",action="store_true",help="Opt in to one same-model coding proposal after an evidenced malformed edit; report it as assisted")
    p.add_argument("--model-id",help="Identity label; defaults to the directory name or frozen calibrator label")
    p.add_argument("--calibration",type=Path,help="Optional development confidence estimate; user-workspace accuracy remains unvalidated")
    a=p.parse_args()
    harness_mode="recover-literal-edits-v1" if a.recover_literal_edits else "unassisted"
    calibrator=load_calibrator(a.calibration,a.model,a.model_id,harness_mode=harness_mode) if a.calibration else None
    identity=(dict(calibrator["applied_model_identity"]) if calibrator else
              model_identity(a.model,a.model_id or a.model.resolve().name))
    identity["path"]=str(a.model.resolve())
    request=json.loads(a.request.read_text(encoding="utf8"))
    if not isinstance(request.get("goal"),str) or not request["goal"].strip():p.error("Request needs a goal")
    files=request["files"]
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    copy=out/"workspace";copy.mkdir()
    initial=make_snapshot(a.workspace.resolve(),copy,files)
    actor=make_actor(a.model.resolve(),a.device,a.max_new_tokens,**({"recover_literal_edits":True} if a.recover_literal_edits else {}))
    judge=open_judge(a.assets.resolve())
    try:
        runner=workspace_test_runner(request["python_entry"],request["tests"],files,judge)
        tools=WorkspaceTools(copy,allowed_files=files,test_runner=runner)
        episode=run_episode(actor,request["goal"],tools,ReferenceLibrary.for_workspace(copy,files),a.max_actions,
                            **({"recover_literal_edits":True} if a.recover_literal_edits else {}))
        verification=runner(copy)
    finally:
        judge.close()
    patch=[]
    for rel,before in initial.items():
        after=(copy/rel).read_bytes().decode("utf8")
        if before!=after:
            patch.append(file_patch(rel,before,after))
    (out/"changes.patch").write_bytes("".join(patch).encode("utf8"))
    forecast=confidence_report((episode["completion"] or {}).get("confidence"),calibrator)
    report={"split":"private_session","eligible_for_training":False,"model_identity":identity,
            "harness_mode":harness_mode,
            "episode":episode,"verification":verification,"confidence_calibration":forecast}
    if a.recover_literal_edits:
        report.update(literal_edit_recovery_enabled=True,assistance_used=bool(episode.get("assistance_used")),
                      assisted_edits=episode.get("assisted_edits",0),
                      raw_model_success=bool(not episode.get("assistance_used") and verification["returncode"]==0 and
                                             (episode["completion"] or {}).get("status")=="complete"))
    (out/"session.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    display={"stop":episode["stop"],"model_answer":episode["completion"],
                      "public_tests_passed":verification["returncode"]==0,"changed":bool(patch),
                      "confidence_calibration":forecast}
    if a.recover_literal_edits:
        display.update(assistance_used=report["assistance_used"],assisted_edits=report["assisted_edits"],raw_model_success=report["raw_model_success"])
    print(json.dumps(display,ensure_ascii=False))
    return 0 if (episode["completion"] or {}).get("status")=="complete" and verification["returncode"]==0 else 2


if __name__=="__main__":
    raise SystemExit(main())
