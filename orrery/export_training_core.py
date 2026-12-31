"""Export an Orrery trainer checkpoint for the next training stage."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
from transformers import PreTrainedTokenizerFast

from orrery.checkpointing import load_state_file, load_clean_model_state_dict
from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import compute_tokenizer_sha256
from orrery.document_prompts import resolve_checkpoint_doc_start, shuffled_document_id
from orrery.export_checkpoint_cpu_gguf import (
    ScopedNoMmapGuard,
    StreamingPtZipStore,
    export_checkpoint_to_cpu_gguf,
)
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.path_confinement import (
    assert_no_symlink_or_reparse_chain,
    reanchor_under_root,
    resolve_root_dir,
)
from orrery.release_hygiene import scrub_release_files, audit_release_json, copy_remote_code
from orrery.serving_contract import persist_chat_serving_contract


def _confine_paths(
    state_path: Path,
    tokenizer_path: Path,
    out_path: Path,
    allowed_root: Path,
) -> tuple[Path, Path, Path]:
    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")
    assert_no_symlink_or_reparse_chain(state_path, label="state", allowed_root=root_real)
    state_s = reanchor_under_root(state_path, root_real, root_pfx, root_nc, root_pfx_nc, label="state")
    if not state_s.startswith(root_pfx):
        raise ValueError("state escapes allowed_root")
    assert_no_symlink_or_reparse_chain(tokenizer_path, label="tokenizer", allowed_root=root_real)
    tok_s = reanchor_under_root(tokenizer_path, root_real, root_pfx, root_nc, root_pfx_nc, label="tokenizer")
    if not tok_s.startswith(root_pfx):
        raise ValueError("tokenizer escapes allowed_root")
    assert_no_symlink_or_reparse_chain(out_path, label="out", allowed_root=root_real)
    out_s = reanchor_under_root(out_path, root_real, root_pfx, root_nc, root_pfx_nc, label="out")
    if not out_s.startswith(root_pfx):
        raise ValueError("out escapes allowed_root")
    out_parent = os.path.dirname(out_s)
    if out_parent != root_real and not out_parent.startswith(root_pfx):
        raise ValueError("out parent escapes allowed_root")
    return Path(state_s), Path(tok_s), Path(out_s)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allowed-root", type=Path, default=None)
    p.add_argument("--stream-no-mmap", action="store_true")
    p.add_argument("--cpu-playground-q4q8", action="store_true")
    p.add_argument("--no-configure-chat", action="store_true")
    p.add_argument("--write-sonder-model-dir", type=Path, default=None)
    p.add_argument("--sonder-model-alias", type=str, default="orrery")
    p.add_argument("--sonder-context-length", type=int, default=16384)
    args = p.parse_args()

    state_path = args.state
    tokenizer_path = args.tokenizer
    out_path = args.out

    if args.write_sonder_model_dir is not None and not args.cpu_playground_q4q8:
        p.error("--write-sonder-model-dir requires --cpu-playground-q4q8")

    if args.cpu_playground_q4q8:
        if args.allowed_root is None:
            p.error("--cpu-playground-q4q8 requires --allowed-root")
        receipt = export_checkpoint_to_cpu_gguf(
            state_path,
            tokenizer_path,
            out_path,
            allowed_root=args.allowed_root,
            configure_chat=not args.no_configure_chat,
            role="chat" if not args.no_configure_chat else "auto",
            sonder_model_dir=args.write_sonder_model_dir,
            sonder_model_alias=args.sonder_model_alias,
            sonder_context_length=args.sonder_context_length,
        )
        print(json.dumps(receipt))
        return

    if args.stream_no_mmap and args.allowed_root is None:
        p.error("--stream-no-mmap requires --allowed-root")

    if args.allowed_root is not None:
        state_path, tokenizer_path, out_path = _confine_paths(
            state_path, tokenizer_path, out_path, args.allowed_root
        )

    if out_path.exists():
        p.error("Choose a fresh output directory")

    if args.stream_no_mmap:
        root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(
            args.allowed_root, label="allowed_root"
        )
        assert_no_symlink_or_reparse_chain(state_path, label="state", allowed_root=root_real)
        state_s = reanchor_under_root(
            state_path, root_real, root_pfx, root_nc, root_pfx_nc, label="state"
        )
        if not state_s.startswith(root_pfx):
            raise ValueError("state escapes allowed_root")
        with ScopedNoMmapGuard():
            fingerprint = compute_tokenizer_sha256(tokenizer_path)
            tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
            with StreamingPtZipStore(state_s, root_pfx=root_pfx) as store:
                if store.tokenizer_sha256 != fingerprint:
                    p.error("Tokenizer hash differs from the training state")
                if store.model_config is None:
                    p.error("Training state is missing the recorded model configuration")
                config = dict(store.model_config)
                if config.pop("__recorded__", None) is not True:
                    p.error("Training state is missing the recorded model configuration")
                doc_start = resolve_checkpoint_doc_start(
                    tokenizer,
                    recorded=store.document_start,
                    shuffled_start_id=store.shuffled_start_id,
                )
                if doc_start is not None:
                    config["document_start"] = {"id": doc_start[0], "kind": doc_start[1]}
                if len(tokenizer) != config["vocab_size"]:
                    p.error("Tokenizer and saved vocabulary sizes differ")
                with torch.device("cpu"):
                    model = OrreryForCausalLM(OrreryConfig(**config))
                model_sd = {k: store.get(k) for k in store.keys()}
                load_clean_model_state_dict(model, model_sd, strict=True)
                source_run = store.run_id
                step = store.step
                tokens_seen = store.tokens_seen
                manifest_sha256 = store.manifest_sha256
    else:
        fingerprint = compute_tokenizer_sha256(tokenizer_path)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
        state = load_state_file(state_path, mmap=True)
        if state["tokenizer_sha256"] != fingerprint:
            p.error("Tokenizer hash differs from the training state")
        config = dict(state["extra"]["run_config"]["model_config"])
        if config.pop("__recorded__", None) is not True:
            p.error("Training state is missing the recorded model configuration")
        doc_start = resolve_checkpoint_doc_start(
            tokenizer,
            recorded=state["extra"].get("document_start"),
            shuffled_start_id=shuffled_document_id(state),
        )
        if doc_start is not None:
            config["document_start"] = {"id": doc_start[0], "kind": doc_start[1]}
        if len(tokenizer) != config["vocab_size"]:
            p.error("Tokenizer and saved vocabulary sizes differ")
        with torch.device("cpu"):
            model = OrreryForCausalLM(OrreryConfig(**config))
        load_clean_model_state_dict(model, state["model_state_dict"], strict=True)
        source_run = state["extra"]["run_id"]
        step = state["step"]
        tokens_seen = state["tokens_seen"]
        manifest_sha256 = state["manifest_sha256"]

    model = model.unwrap_compiled()
    inf_status = model.set_inference_mode("standard", reason="export_training_core")
    if model.config.tie_word_embeddings and model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise RuntimeError("Reloaded model did not retain its tied output head")
    if not all(torch.isfinite(t.detach()).all().item() for t in model.parameters()):
        raise ValueError("Training state contains a nonfinite weight")
    receipt = dict(
        source_run=source_run,
        step=step,
        tokens_seen=tokens_seen,
        tokenizer_sha256=fingerprint,
        data_manifest_sha256=manifest_sha256,
        parameters=sum(t.numel() for t in model.parameters()),
        fast_inference_enabled=bool(inf_status.get("fast_inference_enabled", False)),
    )
    if model.config.has_delta_pillars:
        receipt["pkm_dead_slot_summary"] = model.pkm_dead_slot_summary()
    out_path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as scratch:
        target = Path(scratch) / "export"
        model.save_pretrained(target, safe_serialization=True)
        tokenizer.save_pretrained(target)
        copy_remote_code(target)
        scrub_release_files(target)
        persist_chat_serving_contract(target, chat_template=getattr(tokenizer, "chat_template", None))
        problems = audit_release_json(target)
        if problems:
            raise ValueError(problems)
        (target / "training_origin.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
        target.rename(out_path)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
