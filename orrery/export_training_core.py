"""Export an Orrery trainer checkpoint for the next training stage."""
import argparse
import json
import shutil
from pathlib import Path
import sys
import tempfile

import torch
from transformers import PreTrainedTokenizerFast

from orrery.checkpointing import load_state_file, load_clean_model_state_dict
from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import compute_tokenizer_sha256
from orrery.document_prompts import resolve_checkpoint_doc_start, shuffled_document_id
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.release_hygiene import scrub_release_files, audit_release_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output directory")
    state = load_state_file(args.state, mmap=True)
    fingerprint = compute_tokenizer_sha256(args.tokenizer)
    if state["tokenizer_sha256"] != fingerprint:
        p.error("Tokenizer hash differs from the training state")
    config = dict(state["extra"]["run_config"]["model_config"])
    if config.pop("__recorded__", None) is not True:
        p.error("Training state is missing the recorded model configuration")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.tokenizer, local_files_only=True)
    doc_start = resolve_checkpoint_doc_start(tokenizer, recorded=state["extra"].get("document_start"),
                                             shuffled_start_id=shuffled_document_id(state))
    if doc_start is not None:
        config["document_start"] = {"id": doc_start[0], "kind": doc_start[1]}
    if len(tokenizer) != config["vocab_size"]:
        p.error("Tokenizer and saved vocabulary sizes differ")
    with torch.device("cpu"):
        model = OrreryForCausalLM(OrreryConfig(**config))
    load_clean_model_state_dict(model, state["model_state_dict"], strict=True)
    if model.config.tie_word_embeddings and model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise RuntimeError("Reloaded model did not retain its tied output head")
    if not all(torch.isfinite(t.detach()).all().item() for t in model.parameters()):
        raise ValueError("Training state contains a nonfinite weight")
    receipt = dict(source_run=state["extra"]["run_id"], step=state["step"], tokens_seen=state["tokens_seen"],
                   tokenizer_sha256=fingerprint, data_manifest_sha256=state["manifest_sha256"],
                   parameters=sum(t.numel() for t in model.parameters()))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        target = Path(scratch) / "export"
        model.save_pretrained(target, safe_serialization=True)
        tokenizer.save_pretrained(target)
        for name in ("configuration_orrery.py", "modeling_orrery.py"):
            shutil.copy2(Path(__file__).with_name(name), target / name)
        scrub_release_files(target)
        problems = audit_release_json(target)
        if problems:
            raise ValueError(problems)
        (target/"training_origin.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
        target.rename(args.out)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
