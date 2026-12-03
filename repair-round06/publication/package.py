"""Prepare/check a byte-sealed private experiment; publish only by explicit CLI flag."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
REPO = "Krilliac/Orrery-Coder"
BASE = "e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c"
BRANCH = "experiments/repair-preferences-06"
SUB = "experiments/repair06"
PARENT = "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"
SECRET = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{32,}")


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf8", newline="\n")


def git(root, *args):
    return subprocess.check_output(["git", "-c", "credential.helper=", "-c", "credential.https://github.com.helper=!gh auth git-credential", *map(str,args)], cwd=root)


def gh(endpoint):
    return json.loads(subprocess.check_output(["gh", "api", endpoint]))


def clean(value):
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, str):
        if re.match(r"^[A-Za-z]:[/\\]", value) or value.startswith("/home/"):
            return "<external-local-input>/"+re.split(r"[/\\]",value)[-1]
    return value


def portable(text):
    text = text.replace('ROOT=Path(r"D:/CodexScratch/orrery-coder-20261201")', 'ROOT=Path(os.environ["ORRERY_RUN_DIR"])')
    text = text.replace('ROOT = Path(r"D:/CodexScratch/orrery-coder-20261201")', 'ROOT = Path(os.environ["ORRERY_RUN_DIR"])')
    text = text.replace('str(ROOT/"worktree")','os.environ["ORRERY_SOURCE_ROOT"]')
    text = text.replace('REPO = ROOT / "worktree"','REPO = Path(os.environ["ORRERY_SOURCE_ROOT"])')
    return text


def prepare(args):
    out = args.payload.resolve()
    out.mkdir(parents=True, exist_ok=False)
    origins = {}
    def add(source, name, transform=None):
        source = Path(source)
        target = out/name
        target.parent.mkdir(parents=True,exist_ok=True)
        data=source.read_bytes()
        if transform is not None:
            data=transform(data.decode("utf8")).encode("utf8")
        if SECRET.search(data):raise ValueError("Credential marker: "+name)
        target.write_bytes(data)
        origins[name]={"original_sha256":sha(source),"portable_sha256":sha(target),"bytes":len(data)}
    for name in ("experiment.py","PROTOCOL.md"):
        add(ROUND/name,name)
    for name in ("select.py","README.md"):
        add(ROUND/"ensemble"/name,"ensemble/"+name)
    def second_worker(text):
        text=text.replace("HIP_VISIBLE_DEVICES='1',", "")
        text=text.replace("p.add_argument('--limit',type=int,default=0);args=p.parse_args()", "p.add_argument('--limit',type=int,default=0);p.add_argument('--out',type=Path,required=True);args=p.parse_args()")
        text=text.replace("out=HERE/args.tag;out.mkdir(exist_ok=False)", "out=args.out;out.mkdir(parents=True,exist_ok=False)")
        text=text.replace("(HERE/'protocol.json')", "(HERE/'eval/protocol.json')")
        text=text.replace("assert '9060'in torch.cuda.get_device_name(0)", "assert torch.cuda.is_available()")
        text=text.replace("mpath=HERE/'model'", "mpath=Path(os.environ['ORRERY_MODEL'])")
        text=text.replace("p.add_argument('--out',type=Path,required=True);args=p.parse_args()",
                          "p.add_argument('--out',type=Path,required=True);p.add_argument('--samples',type=int,choices=[1,3]);args=p.parse_args()")
        text=text.replace("samples=1 if args.tag=='latency'else 3",
                          "samples=args.samples or (1 if args.tag=='latency'else 3)")
        assert "samples=args.samples or" in text and "p.add_argument('--samples'" in text
        return text
    add(ROUND/"node/generate_node.py","second_worker.py",second_worker)
    add(ROUND/"node/model-manifest.json","model-manifest.json")
    for name in ("train.jsonl","dev.jsonl","fixtures.jsonl","proof.json","audit.json","manifest.json"):
        add(ROUND/"data"/name,"data/"+name)
    add(ROUND/"data/fixtures.jsonl","data/recipe-fixtures.jsonl")
    def build_copy(text):
        text=portable(text)
        begin=text.index("def observed_tasks():")
        end=text.index("def main():",begin)
        text=text[:begin]+text[end:]
        text=text.replace("tasks = authored_tasks() + observed_tasks()",'tasks = [json.loads(line) for line in (HERE / "recipe-fixtures.jsonl").read_text(encoding="utf8").splitlines()]')
        return text
    add(ROUND/"data/build.py","data/build.py",build_copy)
    for name in ("public.json","prepared-public.json","private.json","repair_cases.json","control_cases.json"):
        add(ROUND/"eval"/name,"eval/"+name)
    for name in ("protocol.json","verification.json","AUDIT.json"):
        add(ROUND/"eval"/name,"eval/"+name,lambda text:json.dumps(clean(json.loads(text)),indent=2)+"\n")
    helper=(ROUND/"eval/build_suite.py").read_text(encoding="utf8").split("def main():")[0]
    (out/"eval/runtime_helpers.py").write_text(portable(helper),encoding="utf8",newline="\n")
    def eval_recipe(text):
        return portable(text).replace('source_protocol=json.loads((H.parents[1]/"compute-lab05/search/protocol.json").read_text())','source_protocol={"model":os.environ.get("ORRERY_MODEL","<external exact round04 model>")}')
    add(ROUND/"eval/build_suite.py","eval/build_suite.py",eval_recipe)
    add(ROUND/"eval/score.py","eval/score.py",lambda text:text.replace("from build_suite import judge_open,runner,sha,write","from runtime_helpers import judge_open,runner,sha,write"))
    add(ROUND/"trained/repair-adapter.safetensors","adapter/repair-adapter.safetensors")
    add(ROUND/"trained/training.json","adapter/training.json")
    training=json.loads((out/"adapter/training.json").read_text())
    adapter=out/"adapter/repair-adapter.safetensors"
    assert adapter.stat().st_size<20_000_000 and training["completed"] and training["parent_sha256"]==PARENT and sha(adapter)==training["adapter_sha256"]
    for split in ("train","dev"):
        assert sha(out/"data"/(split+".jsonl"))==training["data_sha256"][split]
    for name in ("README.md","workers.py","worker_inputs.py","verify.py","verify_data.py","verify_eval.py","BASE_AVAILABILITY.json"):
        add(HERE/name,name)
    add(args.report,"REPORT.md")
    (out/".gitattributes").write_text("* -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n",encoding="ascii",newline="\n")
    aggregates=[]
    for index, source in enumerate(args.results):
        value=json.loads(source.read_text(encoding="utf8"))
        # Preserve aggregate metrics; never archive per-task responses or local paths.
        if isinstance(value,dict):
            value={k:v for k,v in value.items() if k not in {"results","rows","candidates","input_paths","path","command","logs"}}
        aggregates.append({"source_name":source.name,"original_sha256":sha(source),"metrics":clean(value)})
    write(out/"RESULTS.json",{"complete":bool(aggregates),"training":training,"evaluations":aggregates})
    for source in out.rglob("*.py"):ast.parse(source.read_text(encoding="utf8"))
    files={p.relative_to(out).as_posix():{"bytes":p.stat().st_size,"sha256":sha(p)} for p in out.rglob("*") if p.is_file()}
    write(out/"PACKAGE.json",{"base_commit":BASE,"branch":BRANCH,"parent_weights_sha256":PARENT,"adapter_sha256":sha(adapter),"files":files,"source_copies":origins,"line_endings":"All artifacts -text; hashes bind exact Git blob bytes", "limitations":"Exact restored base is a local prerequisite; remote draft empty pending user approval. Authored private evaluation fixtures are packaged for post-choice scoring and must stay off workers. Raw generations omitted. Historical receipt hashes refer to executed originals; portable source hashes are separate."})
    check(out)


def check(payload):
    manifest=json.loads((payload/"PACKAGE.json").read_text())
    expected=set(manifest["files"])|{"PACKAGE.json"}
    actual={p.relative_to(payload).as_posix() for p in payload.rglob("*") if p.is_file()}
    assert actual==expected
    for name,spec in manifest["files"].items():
        p=payload/name
        assert p.resolve().is_relative_to(payload.resolve()) and not p.is_symlink()
        assert p.stat().st_size==spec["bytes"] and sha(p)==spec["sha256"],name
        assert not SECRET.search(p.read_bytes()),name
    print(json.dumps({"review_ready":True,"files":len(expected),"package_sha256":sha(payload/"PACKAGE.json")}))
    return manifest


def verify_staged(root, expected):
    for name,value in expected.items():
        assert hashlib.sha256(git(root,"show",":"+name)).hexdigest()==value,"Git changed hashed artifact: "+name
    with tempfile.TemporaryDirectory(dir=root.parent,prefix="reopen-staged-") as staging:
        prefix=Path(staging).resolve().as_posix()+"/"
        git(root,"checkout-index","--prefix="+prefix,"--",*expected)
        for name,value in expected.items():
            assert sha(Path(staging)/name)==value,"Reopened staged bytes differ: "+name


def publish(args):
    payload=args.payload.resolve();manifest=check(payload)
    if not args.commit_and_push:
        print("Dry-run only. Pass --commit-and-push after reviewing final REPORT.md and RESULTS.json.");return
    assert json.loads((payload/"RESULTS.json").read_text())["complete"],"Final aggregate results required"
    metadata=gh("repos/"+REPO)
    assert metadata["private"] and metadata["full_name"]==REPO
    main=gh("repos/"+REPO+"/git/ref/heads/main")["object"]["sha"]
    target=args.checkout.resolve()
    target.mkdir(parents=True,exist_ok=False)
    git(target,"init");git(target,"remote","add","origin","https://github.com/"+REPO+".git")
    assert not git(target,"ls-remote","--heads","origin","refs/heads/"+BRANCH).strip(),"Preserve existing branch"
    git(target,"fetch","--depth","1","origin",BASE)
    assert git(target,"rev-parse","FETCH_HEAD").decode().strip()==BASE
    git(target,"switch","-c",BRANCH,"FETCH_HEAD")
    destination=target/SUB;shutil.copytree(payload,destination)
    paths=[SUB+"/"+name for name in sorted(set(manifest["files"])|{"PACKAGE.json"})]
    expected={name:sha(target/name) for name in paths}
    adapter_path=SUB+"/adapter/repair-adapter.safetensors"
    assert sha(target/adapter_path)==manifest["adapter_sha256"]
    git(target,"add","--",*(p for p in paths if p!=adapter_path))
    git(target,"add","-f","--",adapter_path)
    assert set(git(target,"diff","--cached","--name-only").decode().splitlines())==set(paths)
    verify_staged(target,expected)
    git(target,"diff","--cached","--check")
    git(target,"commit","-m","Record verified repair preference adapter experiment 06")
    commit=git(target,"rev-parse","HEAD").decode().strip()
    assert git(target,"rev-parse","HEAD^").decode().strip()==BASE
    for name,value in expected.items():assert hashlib.sha256(git(target,"show",commit+":"+name)).hexdigest()==value
    git(target,"push","origin",commit+":refs/heads/"+BRANCH)
    assert git(target,"ls-remote","origin","refs/heads/"+BRANCH).decode().split()[0]==commit
    assert gh("repos/"+REPO+"/git/ref/heads/main")["object"]["sha"]==main
    write(HERE/"PUBLISHED.json",{"private":True,"branch":BRANCH,"commit":commit,"parent_commit":BASE,"main_unchanged":main,"verified_blobs":len(expected),"package_sha256":sha(payload/"PACKAGE.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("prepare","check","publish"))
    p.add_argument("--payload",type=Path,default=HERE/"payload");p.add_argument("--report",type=Path)
    p.add_argument("--results",type=Path,action="append",default=[])
    p.add_argument("--checkout",type=Path,default=HERE/"checkout");p.add_argument("--commit-and-push",action="store_true")
    args=p.parse_args()
    if args.mode=="prepare":
        if not args.report:p.error("prepare requires the final --report")
        prepare(args)
    elif args.mode=="check":check(args.payload.resolve())
    else:publish(args)


if __name__=="__main__":main()
