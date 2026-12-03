"""Compare one predeclared device average against the full-training parent on development tasks."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
sys.path.insert(0,str(ROUND.parent/"compute-publication05/checkout"))


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj


def main():
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main",type=Path,required=True);p.add_argument("--average",type=Path)
    p.add_argument("--prepare-main",action="store_true");p.add_argument("--main-cache",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();args.out.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2)
    refine=module("r11_compare_selection",HERE/"refine.py")
    assess=module("r11_compare_free_actor",ROUND/"growth/assess.py")
    paired=module("r11_compare_matched_repairs",HERE/"paired_eval.py")
    def score(path,ordinary=None):
        net=OrreryForCausalLM.from_pretrained(path,dtype=torch.float32,local_files_only=True).to("cuda").eval()
        net.tie_weights();set_attention_backend(net,"cudnn")
        tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True),True)
        return refine.summary(assess.actor_for(net,tok,"cuda"),assess,paired,ordinary=ordinary)
    main_sha=refine.sha(args.main/"continued-training.json")
    if args.prepare_main:
        chosen=json.loads((args.main.parent/"RESULT.json").read_text(encoding="utf8"))
        if Path(chosen["chosen"]).resolve()!=args.main.resolve():raise ValueError("Incorrect primary selection")
        step=json.loads((args.main/"continued-training.json").read_text(encoding="utf8"))["step"]
        ordinary=json.loads((args.main.parent/f"development-{step:04d}.json").read_text(encoding="utf8"))
        first=score(args.main,ordinary)
        refine.save(args.out/"CACHE.json",{"checkpoint_sha256":main_sha,"result":first})
        print(json.dumps(first["metrics"]),flush=True)
        return
    if args.main_cache:
        cache=json.loads(args.main_cache.read_text(encoding="utf8"))
        if cache["checkpoint_sha256"]!=main_sha:raise ValueError("Development cache model mismatch")
        first=cache["result"]
    else:
        first=score(args.main)
    refine.save(args.out/"workstation.json",first)
    gc.collect();torch.cuda.empty_cache()
    other=score(args.average);refine.save(args.out/"averaged.json",other)
    base,new=first["metrics"],other["metrics"]
    improved=all(new[k]>=base[k] for k in base) and any(new[k]>base[k] for k in base)
    selected=args.average if improved else args.main
    result={"workstation":base,"averaged":new,"selected":str(selected.resolve()),
            "selected_receipt_sha256":refine.sha(selected/"continued-training.json"),
            "chosen_dev_file":"averaged.json" if improved else "workstation.json",
            "chosen_dev_sha256":refine.sha(args.out/("averaged.json" if improved else "workstation.json")),
            "shared_initialization":True,"additional_full_node_update_selected":improved,
            "admission":"No loss and at least one gain across all eight development task counts",
            "main_includes_prior_rx_channel_update":True}
    refine.save(args.out/"RESULT.json",result);print(json.dumps(result),flush=True)


if __name__=="__main__":main()
