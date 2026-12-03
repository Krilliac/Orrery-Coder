"""CPU-only Episodic KV Vault + Host-RAM ProductKeyMicroMemory live learning demo."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.modules["fla"] = None

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
STAGED_REPO = WORK / "orrery-round12" / "delta" / "_staged_repo"
WASM_SITE = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")
WASM_RUNTIME = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime")

sys.path.insert(0, str(STAGED_REPO))
if str(WASM_SITE) not in sys.path:
    sys.path.append(str(WASM_SITE))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend  # noqa: E402
from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids  # noqa: E402
from orrery.tool_protocol import observation_content, wire  # noqa: E402
from orrery.wasm_python_eval import WasmPythonJudge  # noqa: E402


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def _run_wasi_verifications() -> list[dict]:
    """Verify two concrete Python facts/behaviors in pinned CPython 3.12 WASI."""
    cases = [
        {
            "id": "ep_01_chunk_sum",
            "question": "What does sum(range(1, 10)) return in Python?",
            "source": "def compute_total():\n    return sum(range(1, 10))\n",
            "tests": ["assert compute_total() == 45"],
            "answer_str": "45",
        },
        {
            "id": "ep_02_bisect_pos",
            "question": "What index does bisect.bisect_left([10, 20, 20, 30], 20) return?",
            "source": "import bisect\ndef find_slot():\n    return bisect.bisect_left([10, 20, 20, 30], 20)\n",
            "tests": ["assert find_slot() == 1"],
            "answer_str": "1",
        },
    ]
    judge = WasmPythonJudge(WASM_RUNTIME, seconds=1.0, fuel=1_500_000_000, memory_mib=192, output_bytes=1000)
    try:
        verified = []
        for item in cases:
            res = judge.check(item["source"], item["tests"])
            if not res.get("passed"):
                raise RuntimeError(f"WASI verification failed for {item['id']}: {res}")
            receipt_payload = {
                "id": item["id"],
                "program_sha256": _sha256_str(item["source"]),
                "tests_sha256": _sha256_str("\n".join(item["tests"])),
                "engine": "pinned CPython3.12 WASI",
                "fuel_used": res.get("fuel_used"),
                "passed": True,
            }
            receipt_sha256 = _sha256_str(json.dumps(receipt_payload, sort_keys=True, separators=(",", ":")))
            verified.append({**item, "wasi": res, "receipt_payload": receipt_payload, "receipt_sha256": receipt_sha256})
        return verified
    finally:
        judge.close()


def _capture_pkm_hidden(model: OrreryForCausalLM, input_ids: torch.Tensor) -> torch.Tensor:
    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod, args):
        captured["h"] = args[0].detach().clone()

    handle = model.model.pkm.register_forward_pre_hook(_hook)
    try:
        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()
    return captured["h"][0, -1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=WORK / "orrery-round12" / "rtx" / "selected-1b")
    p.add_argument("--out", type=Path, default=HERE / "EPISODIC-VAULT-DEMO.json")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    model_dir = args.model.resolve()
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True), True)

    # 1. Run WASI verification first (no torch model in RAM yet)
    episodes = _run_wasi_verifications()

    def _make_prompt_ids(question: str) -> torch.Tensor:
        # Prompt right at the assistant answer value position inside a `final` envelope:
        # `<bos><|im_start|><|system|>\n...<|im_end|>\n<|im_start|><|user|>\nQ<|im_end|>\n<|im_start|><|assistant|>\n{"tool":"final","args":{"answer":"`
        msgs = [
            {"role": "system", "content": "You are Orrery, a coding collaborator answering verified Python questions."},
            {"role": "user", "content": question},
        ]
        prefix_ids = conversation_token_ids(tok, msgs, True)
        partial_ids = tok.encode('{"tool":"final","args":{"answer":"', add_special_tokens=False)
        return torch.tensor([prefix_ids + partial_ids], dtype=torch.long)

    ep1_ids = _make_prompt_ids(episodes[0]["question"])
    ep2_ids = _make_prompt_ids(episodes[1]["question"])
    # Distinct coding completion prompt so its hidden key stays orthogonal to the QA final-answer keys.
    control_raw = "<bos>def merge_sorted_lists(left, right):\n    merged = []\n    i = j = 0\n"
    control_ids = torch.tensor([tok.encode(control_raw, add_special_tokens=False)], dtype=torch.long)

    # Target single tokens for answer values ("45" -> maybe 2 tokens or 1; take first answer token)
    ep1_first_tok = tok.encode(episodes[0]["answer_str"], add_special_tokens=False)[0]
    ep2_first_tok = tok.encode(episodes[1]["answer_str"], add_special_tokens=False)[0]

    # 2. Baseline forward on unmodified dense checkpoint (then free RAM before loading PKM model)
    base_net = OrreryForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True).to("cpu").eval()
    if getattr(base_net.config, "tie_word_embeddings", True):
        base_net.tie_weights()
    set_attention_backend(base_net, "math")
    with torch.no_grad():
        base_ep1_logits = base_net(input_ids=ep1_ids, use_cache=False).logits[0, -1].clone()
        base_ep2_logits = base_net(input_ids=ep2_ids, use_cache=False).logits[0, -1].clone()
        base_ctrl_logits = base_net(input_ids=control_ids, use_cache=False).logits[0, -1].clone()
    del base_net
    gc.collect()

    # 3. Load checkpoint upgraded with Host-RAM ProductKeyMicroMemory (256x256 = 65,536 slots on CPU)
    pkm_cfg = OrreryConfig.from_pretrained(model_dir, local_files_only=True)
    pkm_cfg.use_pkm_memory = True
    pkm_cfg.pkm_subkeys = 256
    pkm_cfg.pkm_top_k = 8
    pkm_cfg.pkm_dim = 128
    pkm_cfg.pkm_device = "cpu"
    pkm_cfg.auto_map = {
        "AutoConfig": "configuration_orrery.OrreryConfig",
        "AutoModel": "modeling_orrery.OrreryModel",
        "AutoModelForCausalLM": "modeling_orrery.OrreryForCausalLM",
    }

    net = OrreryForCausalLM.from_pretrained(
        model_dir, config=pkm_cfg, dtype=torch.float32, local_files_only=True
    ).to("cpu").eval()
    if getattr(net.config, "tie_word_embeddings", True):
        net.tie_weights()
    set_attention_backend(net, "math")

    assert net.model.pkm is not None
    assert net.model.pkm.value_embed.weight.device.type == "cpu"
    assert net.model.pkm.num_slots == 65536

    with torch.no_grad():
        step0_ep1_logits = net(input_ids=ep1_ids, use_cache=False).logits[0, -1].clone()
        step0_ctrl_logits = net(input_ids=control_ids, use_cache=False).logits[0, -1].clone()
    step0_ep1_diff = float((step0_ep1_logits - base_ep1_logits).abs().max().item())
    step0_ctrl_diff = float((step0_ctrl_logits - base_ctrl_logits).abs().max().item())

    # 4. Capture PKM input hidden keys & check fail-closed empty receipt guard
    h_key_1 = _capture_pkm_hidden(net, ep1_ids)
    h_key_2 = _capture_pkm_hidden(net, ep2_ids)
    h_key_ctrl = _capture_pkm_hidden(net, control_ids)
    key_cos_1_ctrl = float(F.cosine_similarity(h_key_1.unsqueeze(0), h_key_ctrl.unsqueeze(0)).item())
    key_cos_1_2 = float(F.cosine_similarity(h_key_1.unsqueeze(0), h_key_2.unsqueeze(0)).item())

    fail_closed_empty_receipt = False
    try:
        net.write_verified_episode(h_key_1, torch.zeros_like(h_key_1), "")
    except ValueError:
        fail_closed_empty_receipt = True
    if not fail_closed_empty_receipt:
        raise RuntimeError("EpisodicVault accepted an empty receipt_sha256")

    # Build verified steering vectors aligned with the verified answer token's output embedding
    with torch.no_grad():
        lm_w = net.lm_head.weight.detach()
        v1_dir = F.normalize(lm_w[ep1_first_tok], p=2, dim=0) * 16.0
        v2_dir = F.normalize(lm_w[ep2_first_tok], p=2, dim=0) * 16.0

        # Snapshot pre-write PKM table rows to verify targeted slot write
        table_before = net.model.pkm.value_embed.weight.detach().clone()

    # Fast-write both WASI-verified episodes with zero gradient steps
    write1 = net.write_verified_episode(
        h_key_1,
        v1_dir,
        episodes[0]["receipt_sha256"],
        blend=0.5,
        meta={"id": episodes[0]["id"], "answer": episodes[0]["answer_str"], "fuel_used": episodes[0]["wasi"]["fuel_used"]},
    )
    write2 = net.write_verified_episode(
        h_key_2,
        v2_dir,
        episodes[1]["receipt_sha256"],
        blend=0.5,
        meta={"id": episodes[1]["id"], "answer": episodes[1]["answer_str"], "fuel_used": episodes[1]["wasi"]["fuel_used"]},
    )
    # Verify idempotent update on identical receipt_sha256
    write1_repeat = net.write_verified_episode(
        h_key_1,
        v1_dir,
        episodes[0]["receipt_sha256"],
        blend=0.5,
        meta={"id": episodes[0]["id"], "answer": episodes[0]["answer_str"], "fuel_used": episodes[0]["wasi"]["fuel_used"]},
    )

    slot1 = int(write1["pkm_slot_id"])
    slot2 = int(write2["pkm_slot_id"])
    table_after = net.model.pkm.value_embed.weight.detach()
    slot1_delta = float((table_after[slot1] - table_before[slot1]).abs().max().item())
    slot2_delta = float((table_after[slot2] - table_before[slot2]).abs().max().item())
    untouched_slot = 0 if 0 not in (slot1, slot2) else (1 if 1 not in (slot1, slot2) else 2)
    untouched_delta = float((table_after[untouched_slot] - table_before[untouched_slot]).abs().max().item())
    del table_before

    hits_1 = net.query_episodic_vault(h_key_1, top_k=2)
    hits_2 = net.query_episodic_vault(h_key_2, top_k=2)

    # 5. Live post-write forward pass (zero gradient updates!)
    with torch.no_grad():
        post_ep1_logits = net(input_ids=ep1_ids, use_cache=False).logits[0, -1].clone()
        post_ep2_logits = net(input_ids=ep2_ids, use_cache=False).logits[0, -1].clone()
        post_ctrl_logits = net(input_ids=control_ids, use_cache=False).logits[0, -1].clone()

    def _prob_and_top(logits: torch.Tensor, target_tid: int) -> dict:
        probs = F.softmax(logits.float(), dim=-1)
        top_tid = int(logits.argmax().item())
        return {
            "top1_token_id": top_tid,
            "top1_text": tok.decode([top_tid]),
            "target_token_id": target_tid,
            "target_text": tok.decode([target_tid]),
            "target_prob": float(probs[target_tid].item()),
            "target_logit": float(logits[target_tid].item()),
            "target_is_top1": top_tid == target_tid,
        }

    ep1_before_stats = _prob_and_top(base_ep1_logits, ep1_first_tok)
    ep1_after_stats = _prob_and_top(post_ep1_logits, ep1_first_tok)
    ep2_before_stats = _prob_and_top(base_ep2_logits, ep2_first_tok)
    ep2_after_stats = _prob_and_top(post_ep2_logits, ep2_first_tok)

    ep1_shift = float((post_ep1_logits - base_ep1_logits).abs().max().item())
    ep2_shift = float((post_ep2_logits - base_ep2_logits).abs().max().item())
    ctrl_shift = float((post_ctrl_logits - base_ctrl_logits).abs().max().item())

    # 6. Save & reload via trust_remote_code=True to prove episodic_vault.pt + CPU PKM persistence
    with tempfile.TemporaryDirectory(prefix="orrery-vault-persist-") as tmp:
        ckpt_dir = Path(tmp) / "pkm-vault-ckpt"
        pre_vault_state = net.model.pkm.episodic_vault.state_dict()
        net.save_pretrained(ckpt_dir, safe_serialization=True, max_shard_size="500MB")
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src_f = model_dir / fname
            if src_f.is_file():
                (ckpt_dir / fname).write_bytes(src_f.read_bytes())
        vault_file = ckpt_dir / "episodic_vault.pt"
        vault_exists = vault_file.is_file()
        vault_bytes = vault_file.stat().st_size if vault_exists else 0

        del net
        gc.collect()

        reloaded = AutoModelForCausalLM.from_pretrained(
            ckpt_dir, dtype=torch.float32, trust_remote_code=True, local_files_only=True
        ).to("cpu").eval()
        if getattr(reloaded.config, "tie_word_embeddings", True):
            reloaded.tie_weights()
        set_attention_backend(reloaded, "math")

        reloaded_pkm_device = reloaded.model.pkm.value_embed.weight.device.type
        reloaded_vault_len = len(reloaded.model.pkm.episodic_vault)
        post_vault_state = reloaded.model.pkm.episodic_vault.state_dict()
        vault_bit_exact = (
            post_vault_state["receipts"] == pre_vault_state["receipts"]
            and all(torch.equal(a, b) for a, b in zip(post_vault_state["keys"], pre_vault_state["keys"]))
            and all(torch.equal(a, b) for a, b in zip(post_vault_state["values"], pre_vault_state["values"]))
        )
        with torch.no_grad():
            reload_ep1_logits = reloaded(input_ids=ep1_ids, use_cache=False).logits[0, -1].clone()
            reload_ctrl_logits = reloaded(input_ids=control_ids, use_cache=False).logits[0, -1].clone()
        reload_ep1_diff = float((reload_ep1_logits - post_ep1_logits).abs().max().item())
        reload_ctrl_diff = float((reload_ctrl_logits - post_ctrl_logits).abs().max().item())
        reload_allclose = bool(
            torch.allclose(reload_ep1_logits, post_ep1_logits, atol=1e-5, rtol=1e-5)
            and torch.allclose(reload_ctrl_logits, post_ctrl_logits, atol=1e-5, rtol=1e-5)
        )
        del reloaded
        gc.collect()

    result = {
        "status": "passed_cpu_episodic_kv_vault_demo",
        "model_dir": str(model_dir),
        "pkm_config": {
            "subkeys": pkm_cfg.pkm_subkeys,
            "num_slots": 256 * 256,
            "top_k": pkm_cfg.pkm_top_k,
            "pkm_dim": pkm_cfg.pkm_dim,
            "pkm_device": "cpu",
            "pkm_layer_idx": 10,
        },
        "step0_lossless_parity": {
            "ep1_max_abs_diff": step0_ep1_diff,
            "control_max_abs_diff": step0_ctrl_diff,
            "exact_zero_diff": step0_ep1_diff == 0.0 and step0_ctrl_diff == 0.0,
        },
        "wasi_verified_episodes": [
            {
                "id": ep["id"],
                "question": ep["question"],
                "answer": ep["answer_str"],
                "receipt_sha256": ep["receipt_sha256"],
                "wasi_passed": ep["wasi"]["passed"],
                "fuel_used": ep["wasi"]["fuel_used"],
            }
            for ep in episodes
        ],
        "vault_writes": {
            "fail_closed_empty_receipt_rejected": fail_closed_empty_receipt,
            "write1": write1,
            "write2": write2,
            "write1_idempotent_repeat": write1_repeat,
            "pkm_slot1_table_delta": slot1_delta,
            "pkm_slot2_table_delta": slot2_delta,
            "untouched_slot_id": untouched_slot,
            "untouched_slot_delta": untouched_delta,
        },
        "vault_queries": {
            "query1_top": [
                {"receipt_sha256": h["receipt_sha256"], "similarity": h["similarity"], "meta": h["meta"]}
                for h in hits_1
            ],
            "query2_top": [
                {"receipt_sha256": h["receipt_sha256"], "similarity": h["similarity"], "meta": h["meta"]}
                for h in hits_2
            ],
            "key_cosine_ep1_vs_control": key_cos_1_ctrl,
            "key_cosine_ep1_vs_ep2": key_cos_1_2,
        },
        "live_forward_effects": {
            "gradient_updates_performed": False,
            "ep1_max_logit_shift": ep1_shift,
            "ep1_before": ep1_before_stats,
            "ep1_after": ep1_after_stats,
            "ep2_max_logit_shift": ep2_shift,
            "ep2_before": ep2_before_stats,
            "ep2_after": ep2_after_stats,
            "control_max_logit_shift": ctrl_shift,
            "control_uncontaminated": ctrl_shift == 0.0,
        },
        "persistence_roundtrip": {
            "episodic_vault_pt_saved": vault_exists,
            "episodic_vault_pt_bytes": vault_bytes,
            "reloaded_pkm_device": reloaded_pkm_device,
            "reloaded_vault_len": reloaded_vault_len,
            "vault_tensors_bit_exact": vault_bit_exact,
            "reload_ep1_max_abs_diff": reload_ep1_diff,
            "reload_control_max_abs_diff": reload_ctrl_diff,
            "reload_allclose_1e5": reload_allclose,
            "exact_persistence": vault_bit_exact and reload_allclose and reloaded_vault_len == 2,
        },
        "seconds": round(time.monotonic() - started, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "step0_exact_zero": result["step0_lossless_parity"]["exact_zero_diff"],
                "vault_size": write1_repeat["vault_size"],
                "ep1_target_prob_before_after": [ep1_before_stats["target_prob"], ep1_after_stats["target_prob"]],
                "ep2_target_prob_before_after": [ep2_before_stats["target_prob"], ep2_after_stats["target_prob"]],
                "control_shift": ctrl_shift,
                "exact_persistence": result["persistence_roundtrip"]["exact_persistence"],
                "seconds": result["seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
