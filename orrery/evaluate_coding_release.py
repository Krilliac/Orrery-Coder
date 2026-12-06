"""Generate and verify candidate answers against the local independent coding suites.

Trust boundary: model completions are judged inside the capability-limited WASI guest (or by the
non-executing C++/C# subset interpreter), never natively. The host does run the assets bundle's own
Python interpreter to drive that guest. ``suites()`` only checks, at argument-building time, that each
interpreter path resolves inside ``--assets``; that is a path sanity check, not a security boundary:
the check runs well before the process is spawned (a swap in between is not detected), and a Windows
venv ``python.exe`` is a launcher that redirects to the interpreter named in ``pyvenv.cfg``, which this
does not inspect. The bundle is operator-owned and is not checksum-verified here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
from transformers import PreTrainedTokenizerFast

from orrery.coder_chat import generate_responses
from orrery.coder_retrieval import ExampleIndex
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import configure_chat_tokenizer
from orrery.train_lm import place_model_on_device


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require_inside(path, root):
    """Return ``path`` resolved, refusing anything that resolves outside ``root`` (symlink/junction escape)."""
    resolved, base = Path(path).resolve(), Path(root).resolve()
    if resolved != base and base not in resolved.parents:
        raise ValueError(f"{path} resolves outside the assets directory {root}")
    return resolved


def suites(assets):
    wasm = assets/"wasm"
    guest_py = wasm/"runtime-env"/"Scripts"/"python.exe"
    if not guest_py.exists():
        guest_py = wasm/"runtime-env"/"bin"/"python"
    dotnet_py = assets/"multilang-checks"/"venv"/"Scripts"/"python.exe"
    if not dotnet_py.exists():
        dotnet_py=assets/"multilang-checks"/"venv"/"bin"/"python"
    require_inside(guest_py, assets)
    require_inside(dotnet_py, assets)
    wasi = [str(guest_py),"-m","orrery.wasm_python_eval","--runtime",str(wasm/"runtime")]
    return {
        "dev":(assets/"dev-prompts.jsonl",[sys.executable,"-m","orrery.eval_coder","--split","dev"]),
        "custom":(assets/"final-prompts.jsonl",[sys.executable,"-m","orrery.eval_coder","--split","final"]),
        "mbpp":(wasm/"prompts60.jsonl",wasi+["--suite",str(wasm/"suite60"/"suite.json")]),
        "repairs":(assets/"repairs"/"prompts12.jsonl",wasi+["--suite",str(assets/"repairs"/"suite.json")]),
        "cpp-csharp":(assets/"multilang-checks"/"prompts.jsonl",[str(dotnet_py),"-m","orrery.eval_dotnet_cpp","score"]),
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--suites",nargs="+",default=["custom","mbpp","repairs","cpp-csharp"])
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--max-new-tokens",type=int,default=320)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--retrieval-index",type=Path)
    args=p.parse_args()
    paths=suites(args.assets.resolve())
    if not args.suites or any(name not in paths for name in args.suites) or len(set(args.suites))!=len(args.suites):
        p.error("Choose distinct suites from "+", ".join(paths))
    if args.batch_size<1 or args.max_new_tokens<1:
        p.error("Batch size and generation budget must be positive")
    model_path=args.model.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_path,local_files_only=True))
    model=OrreryForCausalLM.from_pretrained(model_path,local_files_only=True)
    device=torch.device(args.device)
    place_model_on_device(model,device,"cpu" if model.config.use_engram else "off")
    model.tie_weights()
    model.eval()
    index=ExampleIndex(args.retrieval_index) if args.retrieval_index else None
    metadata={"model":str(model_path),"model_sha256":{f.name:digest(f) for f in sorted(model_path.glob("*.safetensors"))},
              "max_new_tokens":args.max_new_tokens,"batch_size":args.batch_size,"decode":"greedy","device":str(device),
              "retrieval_sha256":digest(args.retrieval_index) if index else None,"suites":{}}
    try:
        for name in args.suites:
            path,_=paths[name]
            rows=[json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
            if not rows or len({r["id"] for r in rows})!=len(rows):raise ValueError("Bad prompt IDs for "+name)
            started=time.monotonic()
            with (out/(name+".jsonl")).open("x",encoding="utf8") as sink:
                for off in range(0,len(rows),args.batch_size):
                    group=rows[off:off+args.batch_size]
                    prompts=[r["messages"] if "messages" in r else r["prompt"] for r in group]
                    if index:
                        prompts=[index.messages(q,token,model.config.max_position_embeddings,args.max_new_tokens) for q in prompts]
                    completions=generate_responses(model,token,prompts,device,max_new_tokens=args.max_new_tokens)
                    for row,text in zip(group,completions,strict=True):
                        sink.write(json.dumps({"id":row["id"],"completion":text},ensure_ascii=False)+"\n")
                    sink.flush()
            metadata["suites"][name]={"tasks":len(rows),"prompts_sha256":digest(path),"seconds":round(time.monotonic()-started,3)}
    finally:
        if index:index.close()
    del model
    if device.type=="cuda":torch.cuda.empty_cache()
    (out/"generation.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf8")
    for name in args.suites:
        _,command=paths[name]
        if name=="cpp-csharp":
            command=command+[str(out/(name+".jsonl")),str(out/(name+"-result.json"))]
        else:
            command=command+["--completions",str(out/(name+".jsonl")),"--out",str(out/name)]
        subprocess.run(command,cwd=Path(__file__).resolve().parents[1],check=True)


if __name__=="__main__":
    main()
