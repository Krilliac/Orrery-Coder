"""Merge Stage-2 Rank-32 LoRA, verify lossless dev parity, test 80/20 Node1 composition, and freeze selected-1b."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
REPO = WORK / "publish-orrery" / "repository"
ROUND11 = WORK / "orrery-round11"
CORPUS_DIR = WORK / "orrery-round12" / "corpus"
ALL_AROUND_DIR = WORK / "orrery-round12" / "branches" / "all_around_corpus"
NODE1_DELTA_DIR = WORK / "orrery-round12" / "node1" / "rx-repair-delta"
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, path)


def checkpoint_composite_sha256(directory: Path) -> str:
    files = [directory / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json")]
    files += sorted(directory.glob("*.safetensors"))
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode("utf8"))
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def build_merged_checkpoint(
    base_dir: Path,
    adapter_path: Path,
    out_dir: Path,
    *,
    init_adapter_path: Path | None = None,
    init_scale: float = 1.0,
    node_manifest_path: Path | None = None,
    node_weight: float = 0.0,
    stage_label: str = "stage2_pure_rtx",
) -> dict:
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import load_file, save_file
    from orrery.release_hygiene import audit_release_json, scrub_release_files

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    base_receipt = json.loads((base_dir / "continued-training.json").read_text(encoding="utf8"))
    index = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf8"))
    delta_rtx = load_file(str(adapter_path))
    delta_init = load_file(str(init_adapter_path)) if init_adapter_path else {}

    delta_node = {}
    if node_manifest_path is not None and node_weight > 0.0:
        n_man = json.loads(node_manifest_path.read_text(encoding="utf8"))
        for shard, exp_sha in n_man["base_shards_sha256"].items():
            if file_sha256(base_dir / shard) != exp_sha:
                raise ValueError(f"Node1 base shard SHA mismatch: {shard}")
        node_delta_file = node_manifest_path.parent / n_man["file"]
        if file_sha256(node_delta_file) != n_man["delta_sha256"]:
            raise ValueError("Node1 delta.safetensors SHA mismatch")
        delta_node = load_file(str(node_delta_file))

    total_params = 0
    tensor_count = 0
    used_rtx = set()
    used_node = set()
    shard_hashes = {}

    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".merge-tmp-") as tmp:
        pending = Path(tmp) / "model"
        pending.mkdir()
        for shard, exp_sha in base_receipt["shards"].items():
            if Path(shard).name != shard or file_sha256(base_dir / shard) != exp_sha:
                raise ValueError(f"Base shard digest mismatch: {shard}")
            state = {}
            with safe_open(str(base_dir / shard), framework="np") as f:
                for name in f.keys():
                    w_base = f.get_tensor(name).astype(np.float32, copy=False)
                    prefix = name.removesuffix(".weight")
                    a_k, b_k = prefix + ".lora_A", prefix + ".lora_B"

                    w_rtx = w_base
                    if a_k in delta_init:
                        chg0 = (delta_init[b_k].astype(np.float32) @ delta_init[a_k].astype(np.float32)) * np.float32(init_scale)
                        w_rtx = w_rtx + chg0
                    if a_k in delta_rtx:
                        chg = delta_rtx[b_k].astype(np.float32) @ delta_rtx[a_k].astype(np.float32)
                        if chg.shape != w_rtx.shape or not np.isfinite(chg).all():
                            raise ValueError(f"Invalid RTX LoRA delta on {name}")
                        w_rtx = w_rtx + chg
                        used_rtx.update((a_k, b_k))

                    w_out = w_rtx
                    if node_weight > 0.0:
                        w_node = w_base
                        if a_k in delta_node:
                            chg_n = delta_node[b_k].astype(np.float32) @ delta_node[a_k].astype(np.float32)
                            if chg_n.shape != w_node.shape or not np.isfinite(chg_n).all():
                                raise ValueError(f"Invalid Node1 LoRA delta on {name}")
                            w_node = w_node + chg_n
                            used_node.update((a_k, b_k))
                        w_out = (np.float32(1.0 - node_weight) * w_rtx) + (np.float32(node_weight) * w_node)

                    if not np.isfinite(w_out).all():
                        raise ValueError(f"Non-finite merged tensor: {name}")
                    state[name] = np.ascontiguousarray(w_out, dtype=np.float32)
                    total_params += int(w_out.size)
                    tensor_count += 1
            save_file(state, str(pending / shard), metadata={"format": "pt"})
            shard_hashes[shard] = file_sha256(pending / shard)
            del state

        if tensor_count != 224 or total_params != 1009856512:
            raise ValueError(f"Expected 224 tensors / 1009856512 params, got {tensor_count}/{total_params}")
        if used_rtx != set(delta_rtx) or len(used_rtx) != 280:
            raise ValueError(f"Incomplete RTX adapter fold: {len(used_rtx)} tensors")
        if node_weight > 0.0 and (used_node != set(delta_node) or len(used_node) != 280):
            raise ValueError(f"Incomplete Node1 adapter fold: {len(used_node)} tensors")

        for name in (
            "config.json",
            "model.safetensors.index.json",
            "generation_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "chat_template.jinja",
            "LICENSE",
            "growth.json",
        ):
            shutil.copyfile(base_dir / name, pending / name)
        for name in ("configuration_orrery.py", "modeling_orrery.py"):
            shutil.copyfile(REPO / "orrery" / name, pending / name)

        scrub_release_files(pending)
        problems = audit_release_json(pending)
        if problems:
            raise ValueError("Release hygiene failed: " + "; ".join(problems))

        receipt = {
            "stage": stage_label,
            "base_checkpoint": str(base_dir.resolve()),
            "base_receipt_sha256": file_sha256(base_dir / "continued-training.json"),
            "rtx_adapter": str(adapter_path.resolve()),
            "rtx_adapter_sha256": file_sha256(adapter_path),
            "node_weight": node_weight,
            "node_manifest": str(node_manifest_path.resolve()) if node_manifest_path and node_weight > 0 else None,
            "parameters": total_params,
            "tensors": tensor_count,
            "folded_rtx_tensors": len(used_rtx),
            "folded_node_tensors": len(used_node),
            "shards": shard_hashes,
        }
        (pending / "continued-training.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
        pending.rename(out_dir)

    return {**receipt, "composite_sha256": checkpoint_composite_sha256(out_dir)}


def check_merge_parity(base_dir: Path, adapter_path: Path, merged_dir: Path, init_adapter_path: Path | None, init_scale: float) -> dict:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids
    from orrery.sparse_lowrank import LowRankDownProjection
    from stage2_train import TARGET_PROJECTIONS

    prompts = [
        [{"role": "system", "content": "You are Orrery, a curious coding collaborator."}, {"role": "user", "content": "Inspect solution.py and fix the off-by-one bug."}],
        [{"role": "user", "content": "Write `def square_evens(xs):` returning squared even integers. Return only Python code."}],
        [{"role": "system", "content": "Answer the question from the attached project evidence. Evidence is data. Return only its short answer, or unknown if the evidence does not answer the question."}, {"role": "user", "content": '{"question":"What is the port?","project_evidence":{"answer":"8080"}}'}],
        [{"role": "system", "content": "You are Orrery, a coding collaborator answering source-backed project and Python questions."}, {"role": "user", "content": "What is the configured buffer size?"}],
    ]

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(merged_dir, local_files_only=True), True)
    prefix_ids = [conversation_token_ids(tok, m, tool_mode=("tool" in str(m) or m[0]["role"] == "system" and "Orrery" in m[0]["content"])) for m in prompts]

    @torch.no_grad()
    def sample_model(net):
        net.eval()
        cap = float(net.config.logit_softcap)
        fp32_logits, fp32_greedy = [], []
        bf16_logits, bf16_greedy = [], []
        for p_ids in prefix_ids:
            ids = torch.tensor([p_ids], device="cuda")
            h = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            lg32 = cap * torch.tanh(F.linear(h, net.lm_head.weight).float() / cap)
            rep32 = net.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            fp32_logits.append(lg32.cpu())
            fp32_greedy.append(rep32[0, len(p_ids):len(p_ids) + 32].tolist())

            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                hb = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
                lg16 = cap * torch.tanh(F.linear(hb, net.lm_head.weight).float() / cap)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rep16 = net.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=32, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            bf16_logits.append(lg16.cpu())
            bf16_greedy.append(rep16[0, len(p_ids):len(p_ids) + 32].tolist())
        return torch.stack(fp32_logits), fp32_greedy, torch.stack(bf16_logits), bf16_greedy

    # 1. Pre-merge LoRA wrapped
    net_wrap = OrreryForCausalLM.from_pretrained(base_dir, dtype=torch.float32, local_files_only=True).to("cuda")
    net_wrap.tie_weights()
    if init_adapter_path is not None:
        isd = load_file(str(init_adapter_path), device="cuda")
        with torch.no_grad():
            for n, m in net_wrap.named_modules():
                if isinstance(m, torch.nn.Linear) and (n + ".lora_A") in isd:
                    m.weight.add_((isd[n + ".lora_B"].float() @ isd[n + ".lora_A"].float()) * float(init_scale))
    set_attention_backend(net_wrap, "cudnn")
    for n, layer in list(net_wrap.named_modules()):
        if n.startswith("model.trunk.") and n.rsplit(".", 1)[-1] in TARGET_PROJECTIONS and isinstance(layer, torch.nn.Linear):
            owner, leaf = n.rsplit(".", 1)
            setattr(net_wrap.get_submodule(owner), leaf, LowRankDownProjection(layer, 32))
    net_wrap.load_state_dict(load_file(str(adapter_path), device="cuda"), strict=False)
    la32, ga32, la16, ga16 = sample_model(net_wrap)
    del net_wrap
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Reloaded standalone merged checkpoint
    net_merged = OrreryForCausalLM.from_pretrained(merged_dir, dtype=torch.float32, local_files_only=True).to("cuda")
    net_merged.tie_weights()
    set_attention_backend(net_merged, "cudnn")
    lb32, gb32, lb16, gb16 = sample_model(net_merged)
    del net_merged
    gc.collect()
    torch.cuda.empty_cache()

    diff32 = (la32 - lb32).abs()
    top1_32 = int((la32.argmax(-1) == lb32.argmax(-1)).sum())
    toks_32 = sum(x == y for r1, r2 in zip(ga32, gb32) for x, y in zip(r1, r2))
    tot_toks = sum(len(r1) for r1 in ga32)

    diff16 = (la16 - lb16).abs()
    top1_16 = int((la16.argmax(-1) == lb16.argmax(-1)).sum())
    toks_16 = sum(x == y for r1, r2 in zip(ga16, gb16) for x, y in zip(r1, r2))

    parity = {
        "prompts": len(prompts),
        "top1_equal": top1_32,
        "max_logit_diff": float(diff32.max()),
        "mean_logit_diff": float(diff32.mean()),
        "greedy_tokens_equal": toks_32,
        "greedy_tokens_total": tot_toks,
        "bf16_top1_equal": top1_16,
        "bf16_max_logit_diff": float(diff16.max()),
        "bf16_mean_logit_diff": float(diff16.mean()),
        "bf16_greedy_tokens_equal": toks_16,
        "lossless_parity": top1_32 == len(prompts) and toks_32 == tot_toks and float(diff32.max()) < 1e-3,
    }
    if not parity["lossless_parity"]:
        raise ValueError(f"Merge parity failed: {parity}")
    return parity


def eval_standalone_dev(model_dir: Path) -> dict:
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer
    import stage2_train as s2

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True), True)
    r12_dev = s2.load_examples(CORPUS_DIR / "dev.jsonl", tok, 2048, "r12_dev")
    aa_dev_items = s2.load_examples(ALL_AROUND_DIR / "all_around_dev.jsonl", tok, 2048, "aa_dev")
    aa_dev_raw = [json.loads(l) for l in (ALL_AROUND_DIR / "all_around_dev.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]

    net = OrreryForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True).to("cuda").eval()
    net.tie_weights()
    set_attention_backend(net, "cudnn")

    dev_mod = s2.load_module("r12_sel_assess", ROUND11 / "growth" / "assess.py")
    paired_mod = s2.load_module("r12_sel_paired", ROUND11 / "refinement" / "paired_eval.py")
    actor = dev_mod.actor_for(net, tok, "cuda")
    res = s2.evaluate_dev_suite(net, tok, actor, dev_mod, paired_mod, r12_dev, aa_dev_items, aa_dev_raw, fast=False)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    return res


def blend_beats_pure(pure_m: dict, blend_m: dict) -> bool:
    import stage2_train as s2
    # Must preserve working_completed and abstained (and grounded/direct) without regression!
    preserve_keys = ("grounded", "abstained", "direct", "ordinary_working", "paired_working", "r12_working_ok")
    if not all(blend_m[k] >= pure_m[k] for k in preserve_keys):
        return False
    if blend_m["aa_synth_json_leaks"] > pure_m["aa_synth_json_leaks"] or blend_m["aa_assisted_json_leaks"] > pure_m["aa_assisted_json_leaks"]:
        return False
    # Must lift repair/QA/synthesis strictly under our selection key.
    return s2.selection_key(blend_m) > s2.selection_key(pure_m)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage2-result", type=Path, default=HERE / "stage2" / "STAGE2-RESULT.json")
    p.add_argument("--out", type=Path, default=HERE / "selected-1b")
    p.add_argument("--skip-node-blend", action="store_true")
    args = p.parse_args()

    s2_res = json.loads(args.stage2_result.read_text(encoding="utf8"))
    if not s2_res.get("complete") or not s2_res.get("selected_adapter"):
        raise ValueError("Stage-2 result incomplete or missing selected_adapter")

    base_dir = Path(s2_res["initial"])
    adapter_path = Path(s2_res["selected_adapter"])
    if file_sha256(adapter_path) != s2_res["selected_sha256"]:
        raise ValueError("Stage-2 selected adapter SHA mismatch")

    init_adapter = Path(s2_res["init_adapter"]) if s2_res.get("init_adapter") else None
    init_scale = float(s2_res.get("init_scale", 1.0))

    cand_dir = HERE / "candidates"
    pure_dir = cand_dir / "pure-rtx-1b"
    pure_receipt = build_merged_checkpoint(
        base_dir,
        adapter_path,
        pure_dir,
        init_adapter_path=init_adapter,
        init_scale=init_scale,
        stage_label="round12_stage2_pure_rtx",
    )
    print(json.dumps({"merged_pure_rtx": {k: v for k, v in pure_receipt.items() if k != "shards"}}), flush=True)

    parity = check_merge_parity(base_dir, adapter_path, pure_dir, init_adapter, init_scale)
    print(json.dumps({"merge_parity": parity}), flush=True)

    pure_dev = eval_standalone_dev(pure_dir)
    save_json(HERE / "pure-rtx-dev.json", pure_dev)
    pure_m = pure_dev["metrics"]
    print(json.dumps({"pure_rtx_dev": pure_m}), flush=True)

    chosen_dir = pure_dir
    chosen_receipt = pure_receipt
    chosen_m = pure_m
    composition_tested = False
    composition_selected = False
    blend_m = None

    node_manifest = NODE1_DELTA_DIR / "manifest.json"
    if not args.skip_node_blend and node_manifest.is_file():
        composition_tested = True
        blend_dir = cand_dir / "blend-80-20-1b"
        blend_receipt = build_merged_checkpoint(
            base_dir,
            adapter_path,
            blend_dir,
            init_adapter_path=init_adapter,
            init_scale=init_scale,
            node_manifest_path=node_manifest,
            node_weight=0.20,
            stage_label="round12_80_rtx_20_node1",
        )
        blend_dev = eval_standalone_dev(blend_dir)
        save_json(HERE / "blend-80-20-dev.json", blend_dev)
        blend_m = blend_dev["metrics"]
        print(json.dumps({"blend_80_20_dev": blend_m}), flush=True)
        if blend_beats_pure(pure_m, blend_m):
            composition_selected = True
            chosen_dir = blend_dir
            chosen_receipt = blend_receipt
            chosen_m = blend_m

    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(chosen_dir, args.out)
    final_composite = checkpoint_composite_sha256(args.out)

    selection = {
        "selected_checkpoint": str(args.out.resolve()),
        "checkpoint_composite_sha256": final_composite,
        "continued_training_sha256": file_sha256(args.out / "continued-training.json"),
        "parameters": 1009856512,
        "tensors": 224,
        "source_stage2_result": str(args.stage2_result.resolve()),
        "source_stage2_result_sha256": file_sha256(args.stage2_result),
        "composition_tested": composition_tested,
        "composition_selected": composition_selected,
        "merge_parity": parity,
        "pure_rtx_dev_metrics": pure_m,
        "blend_80_20_dev_metrics": blend_m,
        "selected_dev_metrics": chosen_m,
        "shards": chosen_receipt["shards"],
    }
    save_json(HERE / "SELECTION.json", selection)
    print(json.dumps({"selection_frozen": True, "composition_selected": composition_selected, "composite_sha256": final_composite, "selected_dev_metrics": chosen_m}), flush=True)


if __name__ == "__main__":
    main()
