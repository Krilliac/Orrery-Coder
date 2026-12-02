from pathlib import Path
import gc,json,shutil,sys,tempfile,torch
from runner import REPO,sha,write
sys.path.insert(0,str(REPO))
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.release_hygiene import audit_release_json
if __name__=="__main__":
    src,dst=map(lambda s:Path(s).resolve(),sys.argv[1:3])
    if dst.exists():raise FileExistsError(dst)
    before={p.name:sha(p) for p in src.glob("*.safetensors")}
    model=OrreryForCausalLM.from_pretrained(src,local_files_only=True,dtype=torch.bfloat16)
    model.tie_weights()
    if not all(p.dtype==torch.bfloat16 and torch.isfinite(p).all() for p in model.parameters()):raise ValueError("Bad BF16 conversion")
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        pending=Path(tmp)/"export"
        model.save_pretrained(pending,safe_serialization=True,max_shard_size="256MB")
        for name in ("configuration_orrery.py","modeling_orrery.py","tokenizer_config.json","tokenizer.json","chat_template.jinja","special_tokens_map.json","generation_config.json","README.md","tokenizer_build.json"):
            if (src/name).is_file():shutil.copy2(src/name,pending/name)
        res={"source":str(src),"before":before,"dtype":"bfloat16","parameters":sum(p.numel() for p in model.parameters()),
             "after":{p.name:sha(p) for p in pending.glob("*.safetensors")}}
        assert not audit_release_json(pending)
        write(pending/"conversion.json",res)
        pending.rename(dst)
    print(json.dumps(res))
