"""Finalize exact intake provenance after CPU checks; edit only owned new docs."""
import ast,datetime,hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path('D:/CodexScratch/orrery-source-integration-20261201')
ORIGIN=Path('D:/CodexScratch/orrery-coder-20261201/worktree')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def functions(raw):
    tree=ast.parse(raw);out={}
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):out[node.name]=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
        if isinstance(node,ast.ClassDef):
            for item in node.body:
                if isinstance(item,(ast.FunctionDef,ast.AsyncFunctionDef)):out[node.name+'.'+item.name]=hashlib.sha256(ast.dump(item,include_attributes=False).encode()).hexdigest()
    return out
def main():
    path=ROOT/'docs/research/INTAKE.json';m=json.loads(path.read_text())
    for row in m['files']:
        row['destination_sha256']=sha(ROOT/row['destination_path'])
        if row['destination_path']=='orrery/eval_downstream.py':
            row['changes']=['Use current CPU-Engram-preserving place_model_on_device API after dtype cast',
                'Prefer complete run_config.model_config in current states, preserve legacy architecture/config-dir fallback',
                'Clarify supplied-checkpoint-only scoring wording; scoring methodology unchanged']
        if row['destination_path']=='orrery/tests/test_eval_downstream.py':
            row['changes']=['Preserve original scoring tests and hand-computed synthetic expectations',
                'Add2parameterized CPU-only placement regression cases and2state-config loader regression cases',
                'Skip synthetic parquet fixture tests if optional pyarrow dependency is absent']
    src=subprocess.run(['git','--no-optional-locks','show','4702004a80be455225456ff26dfe7fa42cb22825:orrery/eval_downstream.py'],cwd=ORIGIN,capture_output=True,check=True).stdout.decode()
    a=functions(src);b=functions((ROOT/'orrery/eval_downstream.py').read_text(encoding='utf-8'))
    changed=[name for name in a if a[name]!=b.get(name)]
    assert changed==['load_model','evaluate'],changed
    paths=[];missing=[]
    for p in (ROOT/'docs/research').glob('*.md'):
        text=p.read_text(encoding='utf-8')
        if re.search(r'(?<![A-Za-z])[A-Za-z]:[\\/]',text):paths.append(str(p.relative_to(ROOT)))
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if '://' not in target and not target.startswith('#') and not (p.parent/target.split('#',1)[0]).exists():missing.append((p.name,target))
    assert not paths and not missing
    m['pending_adaptation']=None
    m['validation']={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'command':'python -B -m pytest -q -p no:cacheprovider orrery/tests/test_eval_downstream.py',
        'passed':21,'skipped':2,'failed':0,'skip_reason':'Optional external trained-release/state/dataset smoke assets absent',
        'cpu_only':True,'cuda_visible_devices':'','omp_threads':1,'pytest_plugin_autoload':False,
        'module_cli_help_exit':0,'script_cli_help_exit':0,'datasets_downloaded':False,'training_run':False,
        'scoring_function_ast_unchanged':{name:a[name] for name in a if name not in changed},
        'only_changed_production_functions':changed,'portable_research_links_checked':True,
        'machine_absolute_paths_remaining':0,'missing_research_local_links':0}
    path.write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    report=("# Evaluation and research intake\n\n"
        "Imported `orrery/eval_downstream.py` and its matching test from original commit `4702004a80be455225456ff26dfe7fa42cb22825`, plus13 research files from `0c0aaecb52b4fdf936be86d63a8c3ffd851ec58b`. `INTAKE.json` records every source and destination SHA256. Existing source, root documentation, dependency manifests, model, trainer and optimizer files were left untouched.\n\n"
        "Two compatibility adaptations were necessary: evaluation now casts dtype and delegates device placement to the current trainer helper, preserving the CPU Engram table; training-state loading prefers the current full `model_config` record, retaining explicit config-directory and legacy architecture fallbacks. Every other production function, including continuation likelihood, character normalization, BOS-preserving truncation and stable batching, has the same AST fingerprint as its source.\n\n"
        "The source research methodology and numerical results remain historical evidence. Each Markdown file links to the source/status note, machine-specific benchmark paths use role placeholders, all local research links resolve, and the original SVG is unchanged. Existing `build_holdout.py` and `score_docs.py` were already part of the clean baseline and were not reimported.\n\n"
        "Validation:21 CPU tests passed;2 optional real-release/state smoke tests were skipped because external assets were absent. The added placement cases use CPU fakes, not actual CUDA execution. Both `python -m orrery.eval_downstream --help` and the direct script help returned successfully. No benchmark dataset was downloaded, no external model was evaluated, and no training or GPU work ran. These checks establish package/API compatibility, not a new model-quality result.\n")
    notes=ROOT/'docs/research/IMPORT_NOTES.md'
    with notes.open('x',encoding='utf-8') as f:f.write(report)
    print(json.dumps({'intake_files':len(m['files']),'new_provenance_docs':2,
        'changed_production_functions':changed,'tests_passed':21,'tests_skipped':2,
        'intake_sha256':sha(path),'module_sha256':sha(ROOT/'orrery/eval_downstream.py'),
        'tests_sha256':sha(ROOT/'orrery/tests/test_eval_downstream.py')}))

if __name__=='__main__':main()
