"""Validate the confirmation fixtures through existing workspace tools and CPython WASI."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
sys.path[:0]=[str(ROOT/'worktree'),str(ROOT/'eval/wasm/runtime-env/Lib/site-packages')]
from orrery.tool_bench import materialize,public_test_runner,reference_actions,reference_completion,grade,_check
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge
spec=importlib.util.spec_from_file_location('round04_frozen_bench',HERE/'bench.py')
bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)


def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    destination=HERE/'verification.json'
    if destination.exists():raise FileExistsError('Keep the first verifier receipt')
    source=json.loads((HERE/'suite.json').read_text(encoding='utf8'))
    raw={r['id']:r for r in source['tasks']}
    report=[]
    judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=3)
    try:
        for task in bench.rows():
            with tempfile.TemporaryDirectory(dir=HERE,prefix='oracle-')as directory:
                root=Path(directory);materialize(task,root)
                tools=WorkspaceTools(root,allowed_files=task.sandbox_files,test_runner=public_test_runner(task,judge))
                bad=grade(task,root,judge,completion=reference_completion(task))
                before=tools.run({'tool':'tests','args':{}})
                events=[]
                for action in reference_actions(task):
                    observed=tools.run(action);events.append({'action':action,'observation':observed})
                    if action['tool']!='tests' and not observed['ok']:raise AssertionError((task.id,observed))
                fixed=grade(task,root,judge,events=events,completion=reference_completion(task))
                (root/task.candidate_path).write_text(raw[task.id]['brittle_source'],encoding='utf8',newline='')
                visible=_check(task,root,judge,task.public_tests)
                brittle=grade(task,root,judge,completion=reference_completion(task))
                row={'id':task.id,'broken_start_failed':not bad['passed'],'broken_public_failed':before['result']['returncode']!=0 if 'result'in before else not before['ok'],
                     'reference_passed':fixed['passed'],'brittle_public_passed':visible['passed'],'brittle_hidden_rejected':not brittle['passed'],
                     'reference_shell':task.dialect,'reference_actions':len(events),'reference_grade':fixed}
                report.append(row)
                assert row['broken_start_failed'] and row['reference_passed'] and row['brittle_public_passed'] and row['brittle_hidden_rejected'],(task.id,row)
        assert len(report)==10 and len({r['id']for r in report})==10
        receipt={'ready':True,'tasks':10,'suite_sha256':bench.fixture_digest(),'split':'confirmation_only','eligible_for_training':False,
                 'broken_start_rejected':sum(r['broken_start_failed']for r in report),'reference_passed':sum(r['reference_passed']for r in report),
                 'public_passing_brittle_fix_rejected':sum(r['brittle_public_passed']and r['brittle_hidden_rejected']for r in report),
                 'maximum_reference_actions':max(r['reference_actions']for r in report),'actual_wasi':judge.provenance(),'results':report}
        destination.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
        seal={'sealed':True,'fixture_sha256':bench.fixture_digest(),'files':{p.name:sha(p)for p in [HERE/'suite.json',HERE/'bench.py',HERE/'verify.py',destination]},
              'tasks':10,'split':'confirmation_only','eligible_for_training':False}
        (HERE/'SEALED.json').write_text(json.dumps(seal,indent=2)+'\n',encoding='utf8')
        print(json.dumps({k:receipt[k]for k in ['ready','tasks','suite_sha256','broken_start_rejected','reference_passed','public_passing_brittle_fix_rejected','maximum_reference_actions']}))
    finally:judge.close()


if __name__=='__main__':main()
