"""Benign interruption regressions for immutable best weights and export finalization."""
from __future__ import annotations
import json
import shutil

import pytest
import torch

from orrery import OrreryForCausalLM
from orrery.checkpointing import load_state_file
import orrery.posttrain_code as sft
import orrery.posttrain_preferences as dpo
from orrery.tests.test_posttrain_code import fixture_model


def setup_run(tmp_path, kind):
    torch.set_num_threads(1)
    source,_=fixture_model(tmp_path)
    train,val=tmp_path/"train.jsonl",tmp_path/"val.jsonl"
    rows=[{"prompt":f"Add values {i}","response":"def add(a,b):\n    return a+b"} for i in range(3)]
    dev={"prompt":"Combine fresh inputs","response":"def add(a,b):\n    return a+b"}
    if kind=="dpo":
        rows=[dict(prompt=r["prompt"],chosen=r["response"],rejected="return 0") for r in rows]
        dev=dict(prompt=dev["prompt"],chosen=dev["response"],rejected="return 0")
    train.write_text("\n".join(map(json.dumps,rows)),encoding="utf8")
    val.write_text(json.dumps(dev),encoding="utf8")
    common=["--model",str(source),"--train",str(train),"--validation",str(val),"--steps","2",
            "--device","cpu","--attn-backend","auto","--batch-size","1","--grad-accum","1",
            "--max-length","128","--warmup","0","--eval-every","1","--save-every","1","--lr","0.0003"]
    return (sft if kind=="sft" else dpo),common


@pytest.mark.parametrize("kind",["sft","dpo"])
def test_crash_after_new_best_before_state_keeps_old_reference(tmp_path,monkeypatch,kind):
    module,common=setup_run(tmp_path,kind)
    out=tmp_path/"run"
    original=module._atomic_torch_save
    def interrupt(payload,path):
        if path.name=="state.pt" and payload["step"]==2:
            raise RuntimeError("simulated interruption before state publish")
        return original(payload,path)
    monkeypatch.setattr(module,"_atomic_torch_save",interrupt)
    with pytest.raises(RuntimeError,match="simulated interruption"):
        module.main(common+["--out",str(out)])
    state=load_state_file(out/"state.pt")
    assert state["step"]==1
    previous=sft.best_blob_path(out,state["best_reference"])
    assert previous.exists() and len(list(out.glob("best.step-*.pt")))>=2
    selected=load_state_file(previous,mmap=True)
    monkeypatch.setattr(module,"_atomic_torch_save",original)
    module.main(common+["--out",str(out),"--resume",str(out/"state.pt")])
    assert previous.exists()
    for name,value in selected.items():
        torch.testing.assert_close(load_state_file(previous,mmap=True)[name],value,atol=0,rtol=0)


@pytest.mark.parametrize("kind",["sft","dpo"])
def test_final_resume_adopts_matching_last_and_rejects_tampering(tmp_path,monkeypatch,kind):
    module,common=setup_run(tmp_path,kind)
    out=tmp_path/"run"
    original=module.export_model
    calls=[]
    def interrupt(model,tokenizer,directory,metadata,**kwargs):
        calls.append(directory.name)
        if directory.name=="best":
            raise RuntimeError("simulated interruption before best export")
        return original(model,tokenizer,directory,metadata,**kwargs)
    monkeypatch.setattr(module,"export_model",interrupt)
    with pytest.raises(RuntimeError,match="simulated interruption"):
        module.main(common+["--out",str(out)])
    assert (out/"last"/"export_integrity.json").is_file() and not (out/"best").exists()
    before=sft.file_sha256(out/"last"/"model.safetensors")
    monkeypatch.setattr(module,"export_model",original)
    module.main(common+["--out",str(out),"--resume",str(out/"state.pt")])
    assert sft.file_sha256(out/"last"/"model.safetensors")==before
    assert (out/"best"/"export_integrity.json").is_file()
    # A complete final-state resume is also idempotent.
    module.main(common+["--out",str(out),"--resume",str(out/"state.pt")])
    card=out/"last"/"README.md"
    card.write_text(card.read_text(encoding="utf8")+"unrelated change\n",encoding="utf8")
    with pytest.raises(ValueError,match="integrity"):
        module.main(common+["--out",str(out),"--resume",str(out/"state.pt")])


@pytest.mark.parametrize("kind",["sft","dpo"])
def test_legacy_state_migrates_best_and_source_provenance(tmp_path,kind):
    module,common=setup_run(tmp_path,kind)
    out=tmp_path/"legacy"
    module.main(common+["--out",str(out),"--stop-after-step","1"])
    state=load_state_file(out/"state.pt")
    immutable=sft.best_blob_path(out,state.pop("best_reference"))
    shutil.copyfile(immutable,out/"best_weights.pt")
    if kind=="sft":
        state["run_config"].pop("base_model_weights")
    sft._atomic_torch_save(state,out/"state.pt")
    result=module.main(common+["--out",str(out),"--resume",str(out/"state.pt")])
    if kind=="sft":
        assert result["source_provenance"]["verification"]=="legacy_state_source_unverified"
    assert sft.best_blob_path(out,load_state_file(out/"state.pt")["best_reference"]).exists()
    assert (out/"best_weights.pt").exists()


def test_existing_export_cannot_be_adopted_by_different_weights(tmp_path):
    source,tok=fixture_model(tmp_path)
    sft.configure_chat_tokenizer(tok)
    model=OrreryForCausalLM.from_pretrained(source,local_files_only=True)
    out=tmp_path/"export"
    sft.export_model(model,tok,out,{"step":1})
    before=sft.file_sha256(out/"model.safetensors")
    with torch.no_grad():
        next(model.parameters()).add_(0.01)
    with pytest.raises(ValueError,match="different weights"):
        sft.export_model(model,tok,out,{"step":1})
    assert sft.file_sha256(out/"model.safetensors")==before


def test_new_dense_run_binds_base_weights_and_config(tmp_path):
    module,common=setup_run(tmp_path,"sft")
    out=tmp_path/"new"
    result=module.main(common+["--out",str(out),"--stop-after-step","1"])
    state=load_state_file(out/"state.pt")
    assert "config.json" in state["run_config"]["base_model_weights"]
    assert "model.safetensors" in state["run_config"]["base_model_weights"]
    source=tmp_path/"source"
    cfg=json.loads((source/"config.json").read_text(encoding="utf8"))
    cfg["initializer_range"]=0.021
    (source/"config.json").write_text(json.dumps(cfg),encoding="utf8")
    with pytest.raises(ValueError,match="fingerprints"):
        module.main(common+["--out",str(out),"--resume",str(out/"state.pt")])
