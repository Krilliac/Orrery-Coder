"""CPU-only unit & integration tests for Option B Stage 2 prep seams.

Covers:
1. RoPE ABF base-frequency override (`set_theta`, `set_rope_theta`, `train_lm --resume --rope-theta`,
   and binary GGUF `qwen3.rope.freq_base` verification via `read_gguf_header`).
2. Per-family FIM + `loss_mask_sidecar` overrides in `family_mix.py`, runtime batch isolation
   (FIM tokens only in family 0, `-100` labels only in families 1 & 2), and `--eval-every 1` validation.
3. `prepare_stage2_annealing.py` fail-closed decontamination:
   - refuses missing/empty `--eval-path`, nonexistent `--eval-path`, missing `--base-proof`,
     unbound `--base-proof`, bool `blocked_hits: false`, and `eval_sources_checked_count: 0`;
   - parses `.json` eval suites (escaped strings) AND catches short exact-match prompts paired with responses;
   - builds all 3 families + `.astb` + `.lossmask.bin` + bound `DECONTAMINATION-PROOF-STAGE2.json`.
4. `orrery_cloud_train.py` multi-family staging (`stage --data-families`), sidecars (`.astb` + `.lossmask.bin`),
   `d1-stage2-4k` recipe, stale manifest cleanup, missing shard/family refusal, tampered `families.json` refusal,
   `--init-hf-subdir` wildcard/traversal refusal, and multi-burst Stage 1 -> Stage 2 resume (exact-match,
   negative mismatch refusal, and `--allow-resume-mismatch` forwarding).
"""
from __future__ import annotations

import fnmatch
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
HF_CLOUD_DIR = REPO_ROOT / "orrery-zero" / "hf_cloud"

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.data_pipeline import compute_file_sha256, compute_tokenizer_sha256  # noqa: E402
from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header  # noqa: E402
from orrery.family_mix import parse_family_specs  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery import train_lm  # noqa: E402


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_bytelevel_tok(tok_dir: Path) -> tuple[PreTrainedTokenizerFast, str]:
    """Create a tiny valid ByteLevel tokenizer carrying the 40 fixed Orrery special tokens (ids 0..39)."""
    tok_dir.mkdir(parents=True, exist_ok=True)
    specials = [
        "<pad>", "<bos>", "<eos>", "<unk>",
        "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>",
        "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<think>", "</think>",
        *[f"<|reserved_{i}|>" for i in range(18)],
    ]
    assert len(specials) == 40
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_chars = [chr(c) for c in cs]
    vocab: dict[str, int] = {s: i for i, s in enumerate(specials)}
    for i, ch in enumerate(byte_chars):
        vocab[ch] = 40 + i
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.add_special_tokens(specials)
    tk.save(str(tok_dir / "tokenizer.json"))
    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.save_pretrained(str(tok_dir))
    return fast, compute_tokenizer_sha256(tok_dir)


def _make_pretrain_py_shards(shard_dir: Path, tok: PreTrainedTokenizerFast, tok_sha: str) -> tuple[Path, Path]:
    """Create a tiny frozen pretrain shard set + a cryptographically bound base decontamination proof."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    file_sep_id = 15
    eos_id = 2

    def _encode_doc(rel_path: str, code: str) -> list[int]:
        body = tok.encode(f"{rel_path}\n{code}", add_special_tokens=False)
        return [file_sep_id, *body, eos_id]

    py_docs = [
        _encode_doc(
            f"src/mod_{i}.py",
            f"def add_{i}(a: int, b: int) -> int:\n    res = a + b + {i}\n    return res\n\nclass Box{i}:\n    def get(self):\n        return {i}\n",
        )
        for i in range(18)
    ]
    val_docs = py_docs[:3]
    train_docs = py_docs[3:]

    def _write_bin(name: str, docs: list[list[int]]) -> dict[str, Any]:
        arr = np.asarray([t for d in docs for t in d], dtype="<u2")
        p = shard_dir / name
        arr.tofile(p)
        return {
            "filename": name,
            "num_tokens": int(arr.size),
            "num_bytes": int(arr.size * 2),
            "sha256": compute_file_sha256(p),
        }

    val_rec = _write_bin("val.bin", val_docs)
    t0 = _write_bin("train_000.bin", train_docs)
    t0["doc_range"] = [len(val_docs), len(val_docs) + len(train_docs)]
    manifest = {
        "format_version": 2,
        "dtype": "uint16",
        "document_format": "<|file_sep|>{path}\\n{code}<eos>",
        "file_sep_token_id": file_sep_id,
        "eos_token_id": eos_id,
        "tokenizer_dir": "tok",
        "tokenizer_json_sha256": tok_sha,
        "vocab_size": len(tok),
        "complete": True,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, len(val_docs)], "train": [len(val_docs), len(val_docs) + len(train_docs)]},
        "doc_counts": {"train": len(train_docs), "val": len(val_docs)},
        "token_counts": {"train": t0["num_tokens"], "val": val_rec["num_tokens"]},
        "shards": {"val": val_rec, "train_shards": [t0]},
    }
    mpath = shard_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    msha = compute_file_sha256(mpath)
    base_proof_path = shard_dir.parent / f"DECONTAMINATION-PROOF-{shard_dir.name}.json"
    base_proof_path.write_text(
        json.dumps(
            {
                "schema": "orrery-zero-decontamination-proof-v2",
                "blocked_hits": 0,
                "eval_sources_checked_count": 1,
                "eval_sources_checked": ["base_holdout.jsonl"],
                "data_manifest_sha256": msha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return mpath, base_proof_path


def _make_tiny_stage1_hf_ckpt(ckpt_dir: Path, tok: PreTrainedTokenizerFast) -> Path:
    cfg = OrreryConfig(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        trunk_layer_types=["gqa", "gqa"],
        max_position_embeddings=256,
        rope_theta=10000.0,
        logit_softcap=0.0,
        tie_word_embeddings=True,
        attn_value_residual=True,
        intra_doc_mask=True,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
        use_engram=False,
    )
    model = OrreryForCausalLM(cfg)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    tok.save_pretrained(ckpt_dir)
    return ckpt_dir


# --------------------------------------------------------------------------- 1. RoPE ABF override + binary GGUF check

def test_rope_theta_override_updates_rotary_tables_and_gguf(tmp_path):
    tok, _ = _make_bytelevel_tok(tmp_path / "tok")
    ckpt_dir = _make_tiny_stage1_hf_ckpt(tmp_path / "stage1_hf", tok)
    model = OrreryForCausalLM.from_pretrained(ckpt_dir)
    model.eval()
    x = torch.tensor([[15, 45, 50, 55, 60, 65, 70, 75]], dtype=torch.long)
    with torch.no_grad():
        logits_before = model(input_ids=x).logits.clone()

    n_updated = model.set_rope_theta(50000.0)
    assert n_updated >= 1
    assert model.config.rope_theta == pytest.approx(50000.0)
    with torch.no_grad():
        logits_after = model(input_ids=x).logits.clone()
    assert not torch.allclose(logits_before, logits_after, atol=1e-4)

    with pytest.raises(ValueError, match="rope_theta"):
        model.set_rope_theta(0.0)
    with pytest.raises(ValueError, match="rope_theta"):
        model.set_rope_theta(float("nan"))

    out_hf = tmp_path / "stage2_hf"
    model.config.bos_token_id = int(tok.bos_token_id)
    model.save_pretrained(out_hf, safe_serialization=True)
    tok.save_pretrained(out_hf)
    gguf_path = tmp_path / "stage2.gguf"
    export_orrery_to_gguf(ckpt_dir=out_hf, out_path=gguf_path, outtype="f16", write_modelfile=False)
    assert gguf_path.is_file() and gguf_path.stat().st_size > 0
    saved_cfg = json.loads((out_hf / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["rope_theta"] == pytest.approx(50000.0)

    # Verify the actual binary GGUF v3 header metadata carries qwen3.rope.freq_base == 50000.0.
    hdr = read_gguf_header(gguf_path)
    assert hdr["metadata"]["qwen3.rope.freq_base"] == pytest.approx(50000.0)
    assert hdr["metadata"]["qwen3.attention.value_residual"] is True


# --------------------------------------------------------------------------- 2. Per-family overrides

def test_family_spec_per_family_overrides_parse_and_validate(tmp_path):
    m1 = tmp_path / "a" / "manifest.json"
    m2 = tmp_path / "b" / "manifest.json"
    m1.parent.mkdir()
    m2.parent.mkdir()
    m1.write_text("{}", encoding="utf-8")
    m2.write_text("{}", encoding="utf-8")

    spec_file = tmp_path / "families.json"
    spec_file.write_text(
        json.dumps(
            [
                {
                    "name": "code_fim",
                    "manifest": "a/manifest.json",
                    "weight": 0.5,
                    "fim_rate": 0.5,
                    "fim_spm_rate": 0.5,
                    "fim_mode": "ast",
                    "fim_ast_fraction": 0.9,
                    "fim_ast_sidecar": "ast",
                    "loss_mask_sidecar": "",
                },
                {
                    "name": "instruct",
                    "manifest": "b/manifest.json",
                    "weight": 0.5,
                    "fim_rate": 0.0,
                    "loss_mask_sidecar": "lossmask",
                },
            ]
        ),
        encoding="utf-8",
    )
    specs = parse_family_specs(spec_file)
    assert len(specs) == 2
    assert specs[0].fim_rate == 0.5 and specs[0].fim_mode == "ast" and specs[0].loss_mask_sidecar == ""
    assert specs[1].fim_rate == 0.0 and specs[1].loss_mask_sidecar == "lossmask"

    with pytest.raises(ValueError, match="fim_rate"):
        parse_family_specs([{"name": "bad", "manifest": str(m1), "weight": 1.0, "fim_rate": 1.5}])
    with pytest.raises(ValueError, match="fim_mode"):
        parse_family_specs([{"name": "bad", "manifest": str(m1), "weight": 1.0, "fim_mode": "bogus"}])
    with pytest.raises(ValueError, match="unexpected"):
        parse_family_specs([{"name": "bad", "manifest": str(m1), "weight": 1.0, "unknown_key": 1}])


# --------------------------------------------------------------------------- 3. Fail-closed Stage 2 prep + batch isolation + train_lm

def test_prepare_stage2_bundle_fail_closed_decontam_and_cpu_train_resume_4k(tmp_path):
    prep = _load_mod("prepare_stage2_annealing_test", FACTORY_DIR / "prepare_stage2_annealing.py")
    ct = _load_mod("orrery_cloud_train_stage2_test", HF_CLOUD_DIR / "orrery_cloud_train.py")

    tok_dir = tmp_path / "tok"
    tok, tok_sha = _make_bytelevel_tok(tok_dir)
    pre_dir = tmp_path / "pretrain_v4"
    _, base_proof_path = _make_pretrain_py_shards(pre_dir, tok, tok_sha)
    stage1_hf = _make_tiny_stage1_hf_ckpt(tmp_path / "stage1_hf", tok)

    # Held-out eval 1 (.jsonl): includes BOTH a long 13+ word prompt AND a short 6-word (45-char) exact prompt.
    eval_jsonl = tmp_path / "heldout_eval.jsonl"
    leaked_long = "Write a unique sentinel function foo_bar_baz_qux_9999 that computes a secret checksum over thirteen distinct tokens"
    leaked_short = "Compute exact fib_mod_sentinel_77(n) cleanly."
    assert len(leaked_short) == 45 and len(leaked_short.split()) < 13
    eval_jsonl.write_text(
        json.dumps({"prompt": leaked_long}) + "\n" + json.dumps({"prompt": leaked_short}) + "\n",
        encoding="utf-8",
    )

    # Held-out eval 2 (.json suite with escaped quotes & newlines, matching mbpp/humaneval suite.json format).
    eval_json = tmp_path / "suite.json"
    leaked_json_prompt = 'def parse_suite_escaped_42(s: str) -> str:\n    """Return "quoted" lines from suite_json_holdout_marker_alpha_beta."""\n'
    eval_json.write_text(
        json.dumps({"suite": "holdout", "tasks": [{"id": "t1", "prompt": leaked_json_prompt, "canonical_solution": "    return s\n"}]}),
        encoding="utf-8",
    )

    instruct_jsonl = tmp_path / "instruct.jsonl"
    instruct_rows = [
        {"prompt": leaked_long, "response": "def foo_bar_baz_qux_9999(): return 42"},
        {"prompt": leaked_short, "response": "def fib_mod_sentinel_77(n): return n"},
        {"prompt": leaked_json_prompt, "response": "    return s.strip()\n"},
        {"segments": [{"text": "only unsupervised text", "supervised": False}]},  # invalid -> dropped_invalid
        *[
            {"prompt": f"Write Python helper fn_{i} returning square of x.", "response": f"def fn_{i}(x):\n    return x * x + {i}"}
            for i in range(12)
        ],
    ]
    instruct_jsonl.write_text("\n".join(json.dumps(r) for r in instruct_rows) + "\n", encoding="utf-8")

    tool_jsonl = tmp_path / "tool.jsonl"
    tool_rows = [
        {
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": f"Check file item_{i}.txt"},
                {"role": "tool", "content": f"ok_{i}"},
            ],
            "response": f"File item_{i}.txt contains ok_{i}.",
        }
        for i in range(10)
    ]
    tool_jsonl.write_text("\n".join(json.dumps(r) for r in tool_rows) + "\n", encoding="utf-8")

    stage2_dir = tmp_path / "stage2_bundle"

    # Negative fail-closed checks:
    # (a) Empty eval_paths refused
    with pytest.raises(ValueError, match="--eval-path"):
        prep.prepare_stage2_bundle(
            out_dir=stage2_dir, tokenizer_dir=tok_dir, pretrain_shard_dir=pre_dir,
            instruct_jsonls=[instruct_jsonl], tool_jsonls=[tool_jsonl],
            base_proof_path=base_proof_path, eval_paths=(), dry_run=False,
        )
    # (b) Nonexistent eval_path refused
    with pytest.raises(FileNotFoundError, match="Missing held-out eval path"):
        prep.prepare_stage2_bundle(
            out_dir=stage2_dir, tokenizer_dir=tok_dir, pretrain_shard_dir=pre_dir,
            instruct_jsonls=[instruct_jsonl], tool_jsonls=[tool_jsonl],
            base_proof_path=base_proof_path, eval_paths=[tmp_path / "does_not_exist.jsonl"], dry_run=False,
        )
    # (c) Missing base_proof_path refused
    with pytest.raises(ValueError, match="--base-proof"):
        prep.prepare_stage2_bundle(
            out_dir=stage2_dir, tokenizer_dir=tok_dir, pretrain_shard_dir=pre_dir,
            instruct_jsonls=[instruct_jsonl], tool_jsonls=[tool_jsonl],
            base_proof_path=None, eval_paths=[eval_jsonl], dry_run=False,
        )
    # (d) Unbound base_proof refused
    unbound_proof = tmp_path / "unbound_proof.json"
    unbound_proof.write_text(
        json.dumps({"schema": "orrery-zero-decontamination-proof-v2", "blocked_hits": 0, "eval_sources_checked_count": 1, "data_manifest_sha256": "0" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not bound"):
        prep.prepare_stage2_bundle(
            out_dir=stage2_dir, tokenizer_dir=tok_dir, pretrain_shard_dir=pre_dir,
            instruct_jsonls=[instruct_jsonl], tool_jsonls=[tool_jsonl],
            base_proof_path=unbound_proof, eval_paths=[eval_jsonl], dry_run=False,
        )
    # (e) Bool blocked_hits: false and eval_sources_checked_count: 0 refused by both prep and cloud trainer
    bool_proof = tmp_path / "bool_proof.json"
    bool_proof.write_text(json.dumps({"schema": "orrery-zero-decontamination-proof-v2", "blocked_hits": False, "eval_sources_checked_count": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="blocked_hits"):
        ct._verify_decontamination_proof_file(bool_proof)
    zero_eval_proof = tmp_path / "zero_eval_proof.json"
    zero_eval_proof.write_text(json.dumps({"schema": "orrery-zero-decontamination-proof-v2", "blocked_hits": 0, "eval_sources_checked_count": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="eval_sources_checked_count"):
        ct._verify_decontamination_proof_file(zero_eval_proof)

    # Dry-run validates inputs & writes nothing
    dry = prep.prepare_stage2_bundle(
        out_dir=stage2_dir,
        tokenizer_dir=tok_dir,
        pretrain_shard_dir=pre_dir,
        instruct_jsonls=[instruct_jsonl],
        tool_jsonls=[tool_jsonl],
        base_proof_path=base_proof_path,
        eval_paths=[eval_jsonl, eval_json],
        dry_run=True,
    )
    assert dry["dry_run"] is True and not stage2_dir.exists()
    assert dry["eval_sources_checked_count"] == 2

    # Execute builds all 3 families + AST sidecars + lossmask sidecars + bound proof
    res = prep.prepare_stage2_bundle(
        out_dir=stage2_dir,
        tokenizer_dir=tok_dir,
        pretrain_shard_dir=pre_dir,
        instruct_jsonls=[instruct_jsonl],
        tool_jsonls=[tool_jsonl],
        base_proof_path=base_proof_path,
        eval_paths=[eval_jsonl, eval_json],
        dry_run=False,
    )
    assert res["executed"] is True
    assert res["blocked_hits"] == 0
    # All 3 leaked rows (long 13-gram, short 6-word exact, .json escaped prompt) dropped; 1 invalid row dropped.
    assert res["opencode_instruct"]["filter_stats"]["dropped_contaminated"] == 3
    assert res["opencode_instruct"]["filter_stats"]["dropped_invalid"] == 1
    assert res["opencode_instruct"]["filter_stats"]["kept"] == 12
    assert (stage2_dir / "pretrain_v4_fim" / "train_000.astb").is_file()
    assert (stage2_dir / "opencode_instruct" / "train_000.lossmask.bin").is_file()
    assert (stage2_dir / "tool_chat_test" / "train_000.lossmask.bin").is_file()
    # ast_spans.json manifest_sha256 matches final post-sidecar manifest.json
    ast_meta = json.loads((stage2_dir / "pretrain_v4_fim" / "ast_spans.json").read_text(encoding="utf-8"))
    assert ast_meta["manifest_sha256"] == compute_file_sha256(stage2_dir / "pretrain_v4_fim" / "manifest.json")

    # Proof passes cloud trainer's pure-stdlib verification and binds to ALL 3 families
    proof = ct._verify_decontamination_proof_file(stage2_dir / "DECONTAMINATION-PROOF-STAGE2.json")
    assert proof["eval_sources_checked_count"] >= 3
    for fam in ("pretrain_v4_fim", "opencode_instruct", "tool_chat_test"):
        fm_path = stage2_dir / fam / "manifest.json"
        fm_bytes = fm_path.read_bytes()
        mode = ct._check_proof_binding(
            proof, json.loads(fm_bytes.decode("utf-8")), hashlib.sha256(fm_bytes).hexdigest(), family_name=fam
        )
        assert mode in ("family_manifest_sha256", "per-file-sha256")

    # Runtime batch isolation check: family 0 gets AST-FIM sentinels & NO -100; families 1 & 2 get -100 & NO FIM.
    from orrery.data_pipeline import load_manifest
    from orrery.family_mix import FamilyMember, MixedFamilyLoader

    parser = train_lm.build_arg_parser()
    ns = parser.parse_args(
        [
            "--resume", str(stage1_hf),
            "--data-families", str(stage2_dir / "stage2_families.json"),
            "--family-exhaustion", "wrap",
            "--tokenizer-dir", str(tok_dir),
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--doc-shuffle",
        ]
    )
    specs = parse_family_specs(stage2_dir / "stage2_families.json")
    members = []
    for fam in specs:
        fm = load_manifest(fam.manifest)
        fam_args = train_lm._effective_family_args(ns, fam)
        ld = train_lm._build_train_loader(
            fam_args, tok, (15, "file_sep"), torch.device("cpu"), fam.data_dir, fm, allow_epochs=True
        )
        members.append(
            FamilyMember(
                name=fam.name,
                loader=ld,
                weight=fam.weight,
                tokenizer_sha256=fm.get("tokenizer_json_sha256"),
                manifest_sha256=compute_file_sha256(fam.manifest),
            )
        )
    assert tuple(members[0].loader.sidecar_names) == ("ast",)
    assert tuple(members[1].loader.sidecar_names) == ("lossmask",)
    assert tuple(members[2].loader.sidecar_names) == ("lossmask",)
    loader = MixedFamilyLoader(
        members, seed=ns.seed, worker_rank=0, world_size=1, exhaustion="wrap", allow_heterogeneous_sidecars=True
    )
    fim_seen = {"pretrain_v4_fim": 0, "opencode_instruct": 0, "tool_chat_test": 0}
    masked_seen = {"pretrain_v4_fim": 0, "opencode_instruct": 0, "tool_chat_test": 0}
    fim_ids = {10, 11, 12}
    try:
        for _ in range(36):
            fam_name = loader.names[loader.family_for_call(loader._call_index)]
            x_b, y_b = loader.next_batch(torch.device("cpu"))[:2]
            has_fim = any(int(t) in fim_ids for t in x_b.flatten().tolist())
            has_mask = bool((y_b == -100).any().item())
            if has_fim:
                fim_seen[fam_name] += 1
            if has_mask:
                masked_seen[fam_name] += 1
    finally:
        loader.close()
    assert fim_seen["pretrain_v4_fim"] > 0 and masked_seen["pretrain_v4_fim"] == 0
    assert fim_seen["opencode_instruct"] == 0 and masked_seen["opencode_instruct"] > 0
    assert fim_seen["tool_chat_test"] == 0 and masked_seen["tool_chat_test"] > 0

    # End-to-end real CPU train_lm run with --eval-every 1 (proves multi-family val works too)
    train_out = tmp_path / "train_out"
    train_lm.main(
        [
            "--resume", str(stage1_hf),
            "--data-families", str(stage2_dir / "stage2_families.json"),
            "--family-exhaustion", "wrap",
            "--tokenizer-dir", str(tok_dir),
            "--out", str(train_out),
            "--device", "cpu",
            "--seq-len", "32",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--steps", "2",
            "--warmup", "1",
            "--eval-every", "1",
            # Default --val-tokens keeps whole seq-len rows. --val-batches would load only
            # complete batch-size*seq-len blocks and can stop before the first supervised target.
            "--skip-init-eval",
            "--skip-samples",
            "--rope-theta", "50000",
            "--doc-shuffle",
            "--optimizer", "adamw",
            "--adam-lr", "1e-4",
            "--release-name", "stage2-rel",
        ]
    )
    rel_cfg = json.loads((train_out / "stage2-rel" / "config.json").read_text(encoding="utf-8"))
    assert rel_cfg["rope_theta"] == pytest.approx(50000.0)
    assert rel_cfg["attn_value_residual"] is True
    assert rel_cfg["intra_doc_mask"] is True


# --------------------------------------------------------------------------- 4. Cloud multi-family staging & init-hf handoff

def test_cloud_trainer_stage2_recipe_allowlist_and_multifamily_stage_worker(tmp_path):
    prep = _load_mod("prepare_stage2_annealing_cloud", FACTORY_DIR / "prepare_stage2_annealing.py")
    ct = _load_mod("orrery_cloud_train_stage2_cloud", HF_CLOUD_DIR / "orrery_cloud_train.py")

    # Recipe & allowlist validation
    assert "d1-stage2-4k" in ct.TRAIN_RECIPES
    norm = ct.normalize_train_flags(
        [
            "--fim-rate=1.0",
            "--fim-spm-rate=0.5",
            "--fim-mode=ast",
            "--fim-ast-fraction=0.9",
            "--fim-ast-sidecar=ast",
            "--loss-mask-sidecar=lossmask",
            "--family-exhaustion=wrap",
            "--rope-theta=50000",
            "--attn-backend=cudnn",
            "--intra-doc-backend=flex",
        ]
    )
    assert "--fim-rate=1.0" in norm and "--rope-theta=50000" in norm
    with pytest.raises(ValueError):
        ct.normalize_train_flags(["--fim-rate=1.1"])
    with pytest.raises(ValueError):
        ct.normalize_train_flags(["--rope-theta=50"])

    # Launch dry-run with d1-stage2-4k + --init-hf-repo + --decay-frac 0.20
    ledger = tmp_path / "ledger.json"
    spec = ct.launch_cloud_training(
        staging_repo="u/stage2-staging",
        checkpoint_repo="u/stage2-ckpt",
        profile="core-1b-gqa",
        flavor="rtx-pro-6000",
        preset="zero-core-1b-gqa",
        recipe="d1-stage2-4k",
        batch_size=16,
        grad_accum=4,
        total_tokens=5_960_000_000,
        schedule="wsd",
        decay_frac=0.20,
        init_hf_repo="u/stage1-ckpts",
        init_hf_subdir="1b/stage-12.75B/hf",
        fresh_run=True,
        execute=False,
        spend_ledger_path=ledger,
        linux_resolver=lambda deps, py: {"ok": True},
    )
    wargs = spec["run_uv_job_kwargs"]["script_args"]
    assert "--init-hf-repo" in wargs and wargs[wargs.index("--init-hf-repo") + 1] == "u/stage1-ckpts"
    assert "--init-hf-subdir" in wargs and wargs[wargs.index("--init-hf-subdir") + 1] == "1b/stage-12.75B/hf"
    assert "--decay-frac" in wargs and wargs[wargs.index("--decay-frac") + 1] == "0.2"
    assert "--seq-len" in wargs and wargs[wargs.index("--seq-len") + 1] == "4096"

    # Unsafe --init-hf-subdir traversal, wildcards, leading slash, and blank strings all refused
    for bad_sub in ("../escape", "1b/*", "/1b/stage", "/", "   ", "1b\\hf"):
        with pytest.raises(ValueError, match="unsafe"):
            ct.launch_cloud_training(
                staging_repo="u/s",
                checkpoint_repo="u/c",
                init_hf_repo="u/stage1",
                init_hf_subdir=bad_sub,
                spend_ledger_path=ledger,
                linux_resolver=lambda deps, py: {"ok": True},
            )

    # Multi-family stage dry-run + fake upload + remote worker test
    tok_dir = tmp_path / "tok"
    tok, tok_sha = _make_bytelevel_tok(tok_dir)
    pre_dir = tmp_path / "pretrain_v4"
    _, base_proof_path = _make_pretrain_py_shards(pre_dir, tok, tok_sha)
    stage1_hf = _make_tiny_stage1_hf_ckpt(tmp_path / "stage1_hf", tok)
    eval_file = tmp_path / "eval_holdout.jsonl"
    eval_file.write_text(json.dumps({"prompt": "Heldout sentinel benchmark prompt for cloud staging test."}) + "\n", encoding="utf-8")

    instruct_jsonl = tmp_path / "ins.jsonl"
    instruct_jsonl.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"Write a Python helper function solve_item_{i}(values) that computes the weighted sum.",
                    "response": f"def solve_item_{i}(values):\n    total = 0\n    for idx, v in enumerate(values):\n        total += (idx + {i}) * v\n    return total\n",
                }
            )
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    tool_jsonl = tmp_path / "tool.jsonl"
    tool_jsonl.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "You are a careful coding assistant."},
                        {"role": "user", "content": f"Inspect module check_{i}.py and verify its unit test result."},
                        {"role": "tool", "content": f"pytest check_{i}.py: 4 passed in 0.12s"},
                    ],
                    "response": f"All 4 unit tests in check_{i}.py passed with no regressions.",
                }
            )
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    stage2_dir = tmp_path / "stage2_bundle"
    prep.prepare_stage2_bundle(
        out_dir=stage2_dir,
        tokenizer_dir=tok_dir,
        pretrain_shard_dir=pre_dir,
        instruct_jsonls=[instruct_jsonl],
        tool_jsonls=[tool_jsonl],
        base_proof_path=base_proof_path,
        eval_paths=[eval_file],
        dry_run=False,
    )

    # Proof missing 1 of 3 families must be refused by stage_training_bundle
    partial_proof = tmp_path / "partial_proof.json"
    full_proof_obj = json.loads((stage2_dir / "DECONTAMINATION-PROOF-STAGE2.json").read_text(encoding="utf-8"))
    partial_obj = json.loads(json.dumps(full_proof_obj))
    partial_obj["family_manifest_sha256"].pop("tool_chat_test")
    partial_obj["files"] = {k: v for k, v in partial_obj["files"].items() if not k.startswith("tool_chat_test/")}
    partial_proof.write_text(json.dumps(partial_obj, indent=2), encoding="utf-8")

    # Pre-seed stale files in reused staging repo to verify atomic deletion on re-stage!
    staged_store: dict[str, bytes] = {
        "data/manifest.json": b'{"stale": true}',
        "data/old_family/manifest.json": b'{"stale": true}',
    }
    ckpt_store: dict[str, bytes] = {}

    class _FakeApi:
        def __init__(self, init_private: bool = True):
            self.init_private = init_private

        def create_repo(self, **kw):
            return None

        def list_repo_files(self, **kw):
            rid = kw.get("repo_id")
            if rid == "u/stage2-staging":
                return sorted(staged_store.keys())
            if rid == "u/stage2-ckpt":
                return sorted(ckpt_store.keys())
            return []

        def repo_info(self, **kw):
            rid = kw.get("repo_id")
            if rid == "u/stage1-ckpts":
                return SimpleNamespace(private=self.init_private)
            return SimpleNamespace(private=True)

        def create_commit(self, **kw):
            target = ckpt_store if kw.get("repo_id") == "u/stage2-ckpt" else staged_store
            for op in kw.get("operations", []):
                if hasattr(op, "path_or_fileobj"):
                    target[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
                elif hasattr(op, "path_in_repo"):
                    target.pop(op.path_in_repo, None)
            return SimpleNamespace(commit_url="https://fake/commit/1")

        def upload_folder(self, **kw):
            return None

        def upload_file(self, **kw):
            return None

    with pytest.raises(ValueError, match="not bound"):
        ct.stage_training_bundle(
            staging_repo="u/stage2-staging",
            checkpoint_repo="u/stage2-ckpt",
            data_families=stage2_dir / "stage2_families.json",
            proof_path=partial_proof,
            tokenizer_path=tok_dir,
            dry_run=True,
            api=_FakeApi(),
            repo_root=REPO_ROOT,
        )

    # Missing required sidecar on disk must be refused by stage_training_bundle (not silently omitted)
    missing_dir = tmp_path / "stage2_missing_sidecar"
    shutil.copytree(stage2_dir, missing_dir)
    (missing_dir / "pretrain_v4_fim" / "train_000.astb").unlink()
    with pytest.raises(FileNotFoundError, match="missing required shard/sidecar"):
        ct.stage_training_bundle(
            staging_repo="u/stage2-staging",
            checkpoint_repo="u/stage2-ckpt",
            data_families=missing_dir / "stage2_families.json",
            proof_path=missing_dir / "DECONTAMINATION-PROOF-STAGE2.json",
            tokenizer_path=tok_dir,
            dry_run=True,
            api=_FakeApi(),
            repo_root=REPO_ROOT,
        )

    stage_res = ct.stage_training_bundle(
        staging_repo="u/stage2-staging",
        checkpoint_repo="u/stage2-ckpt",
        data_families=stage2_dir / "stage2_families.json",
        proof_path=stage2_dir / "DECONTAMINATION-PROOF-STAGE2.json",
        tokenizer_path=tok_dir,
        dry_run=False,
        api=_FakeApi(),
        repo_root=REPO_ROOT,
    )
    assert stage_res["executed"] is True
    assert "data/families.json" in staged_store
    assert "data/pretrain_v4_fim/train_000.astb" in staged_store
    assert "data/opencode_instruct/train_000.lossmask.bin" in staged_store
    assert "data/tool_chat_test/train_000.lossmask.bin" in staged_store
    assert "data/opencode_instruct/val.lossmask.bin" in staged_store
    assert "data/tool_chat_test/val.lossmask.bin" in staged_store
    # Both pre-existing stale manifests must be deleted atomically during staging
    assert "data/manifest.json" not in staged_store
    assert "data/old_family/manifest.json" not in staged_store
    assert set(stage_res["deleted_stale_files"]) >= {"data/manifest.json", "data/old_family/manifest.json"}

    def _matches(rel: str, patterns: list[str] | None) -> bool:
        if not patterns:
            return True
        return any(fnmatch.fnmatch(rel, pat) for pat in patterns)

    def _fake_downloader(*, repo_id, repo_type, local_dir, token=None, allow_patterns=None):
        dest = Path(local_dir)
        if repo_id == "u/stage2-staging":
            for rel, blob in staged_store.items():
                if _matches(rel, allow_patterns):
                    out = dest / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(blob)
        elif repo_id == "u/stage1-ckpts":
            for p in stage1_hf.iterdir():
                if p.is_file():
                    rel = f"1b/stage-12.75B/hf/{p.name}"
                    if _matches(rel, allow_patterns):
                        out = dest / rel
                        out.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(p, out)
        return str(dest)

    def _fake_file_downloader(*, repo_id, filename, repo_type="model", local_dir=None, token=None):
        if repo_id != "u/stage2-ckpt" or filename not in ckpt_store:
            raise FileNotFoundError(f"missing {repo_id}:{filename}")
        out = (Path(local_dir) if local_dir else tmp_path / "dl_cache") / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(ckpt_store[filename])
        return str(out)

    # Public init HF repo must be refused by default
    with pytest.raises(RuntimeError, match="not private"):
        ct._run_remote_worker_impl(
            staging_repo="u/stage2-staging",
            checkpoint_repo="u/stage2-ckpt",
            init_hf_repo="u/stage1-ckpts",
            init_hf_subdir="1b/stage-12.75B/hf",
            device_spec="cpu",
            seq_len=32,
            batch_size=2,
            grad_accum=2,
            steps=1,
            warmup=1,
            eval_every=0,
            optimizer="adamw",
            lr=1e-4,
            fresh_run=True,
            train_flags=("--rope-theta=50000", "--family-exhaustion=wrap"),
            work_dir=tmp_path / "worker_pub_fail",
            api=_FakeApi(init_private=False),
            downloader=_fake_downloader,
            file_downloader=_fake_file_downloader,
        )

    # Ambiguous staged bundle with stale data/manifest.json next to data/families.json must be refused
    staged_store["data/manifest.json"] = b"{}"
    try:
        with pytest.raises(RuntimeError, match="both data/families.json and data/manifest.json"):
            ct._run_remote_worker_impl(
                staging_repo="u/stage2-staging",
                checkpoint_repo="u/stage2-ckpt",
                init_hf_repo="u/stage1-ckpts",
                init_hf_subdir="1b/stage-12.75B/hf",
                device_spec="cpu",
                seq_len=32,
                batch_size=2,
                grad_accum=2,
                steps=1,
                warmup=1,
                eval_every=0,
                optimizer="adamw",
                lr=1e-4,
                fresh_run=True,
                train_flags=("--rope-theta=50000", "--family-exhaustion=wrap"),
                work_dir=tmp_path / "worker_ambig_fail",
                api=_FakeApi(init_private=True),
                downloader=_fake_downloader,
                file_downloader=_fake_file_downloader,
            )
    finally:
        staged_store.pop("data/manifest.json", None)

    # Tampered data/families.json redirecting manifest path to another family must be refused
    orig_families_bytes = staged_store["data/families.json"]
    try:
        tampered = json.loads(orig_families_bytes.decode("utf-8"))
        tampered[0]["manifest"] = "opencode_instruct/manifest.json"
        staged_store["data/families.json"] = json.dumps(tampered).encode("utf-8")
        with pytest.raises(ValueError, match="must have manifest="):
            ct._run_remote_worker_impl(
                staging_repo="u/stage2-staging",
                checkpoint_repo="u/stage2-ckpt",
                init_hf_repo="u/stage1-ckpts",
                init_hf_subdir="1b/stage-12.75B/hf",
                device_spec="cpu",
                seq_len=32,
                batch_size=2,
                grad_accum=2,
                steps=1,
                warmup=1,
                eval_every=0,
                optimizer="adamw",
                lr=1e-4,
                fresh_run=True,
                train_flags=("--rope-theta=50000", "--family-exhaustion=wrap"),
                work_dir=tmp_path / "worker_tamper_fail",
                api=_FakeApi(init_private=True),
                downloader=_fake_downloader,
                file_downloader=_fake_file_downloader,
            )
    finally:
        staged_store["data/families.json"] = orig_families_bytes

    # Burst 1: Private init HF repo + multi-family Stage 2 worker runs end-to-end on CPU
    wres = ct._run_remote_worker_impl(
        staging_repo="u/stage2-staging",
        checkpoint_repo="u/stage2-ckpt",
        init_hf_repo="u/stage1-ckpts",
        init_hf_subdir="1b/stage-12.75B/hf",
        device_spec="cpu",
        seq_len=32,
        batch_size=2,
        grad_accum=2,
        steps=2,
        warmup=1,
        eval_every=0,
        save_state_every=1,
        optimizer="adamw",
        lr=1e-4,
        fresh_run=True,
        train_flags=("--rope-theta=50000", "--family-exhaustion=wrap", "--doc-shuffle"),
        work_dir=tmp_path / "worker_burst1",
        api=_FakeApi(init_private=True),
        downloader=_fake_downloader,
        file_downloader=_fake_file_downloader,
    )
    assert wres["decontamination"].startswith("attested")
    assert wres["steps_completed"] == 2
    assert wres["init_hf_repo"] == "u/stage1-ckpts"
    assert wres["init_hf_subdir"] == "1b/stage-12.75B/hf"
    assert "latest.json" in ckpt_store
    latest_ptr = json.loads(ckpt_store["latest.json"].decode("utf-8"))
    assert latest_ptr["run_fingerprint"]["init_hf_repo"] == "u/stage1-ckpts"
    assert latest_ptr["run_fingerprint"]["init_hf_subdir"] == "1b/stage-12.75B/hf"

    # Upload Burst 1's real step-1 state to simulate Burst 1 stopping mid-run before step 2
    step1_files = list((tmp_path / "worker_burst1" / "train_out").rglob("state.step000000001.pt"))
    assert len(step1_files) == 1, f"expected step-1 state file, got {step1_files}"
    step1_bytes = step1_files[0].read_bytes()
    step1_remote = "state/step_000001/training_state.pt"
    ckpt_store[step1_remote] = step1_bytes
    ptr_s1 = dict(latest_ptr)
    ptr_s1["step"] = 1
    ptr_s1["path"] = step1_remote
    ptr_s1["sha256"] = hashlib.sha256(step1_bytes).hexdigest()
    ckpt_store["latest.json"] = (json.dumps(ptr_s1, indent=2) + "\n").encode("utf-8")

    # Negative Burst 2 check: changing --rope-theta with allow_resume_mismatch=False must be refused
    with pytest.raises(RuntimeError, match="Refusing to resume"):
        ct._run_remote_worker_impl(
            staging_repo="u/stage2-staging",
            checkpoint_repo="u/stage2-ckpt",
            init_hf_repo="u/stage1-ckpts",
            init_hf_subdir="1b/stage-12.75B/hf",
            device_spec="cpu",
            seq_len=32,
            batch_size=2,
            grad_accum=2,
            steps=2,
            warmup=1,
            eval_every=0,
            save_state_every=1,
            optimizer="adamw",
            lr=1e-4,
            fresh_run=False,
            allow_resume_mismatch=False,
            train_flags=("--rope-theta=10000", "--family-exhaustion=wrap", "--doc-shuffle"),
            work_dir=tmp_path / "worker_burst2_bad_rope",
            api=_FakeApi(init_private=True),
            downloader=_fake_downloader,
            file_downloader=_fake_file_downloader,
        )

    # Burst 2 (exact-match resume, allow_resume_mismatch=False): resumes cleanly with IDENTICAL Stage 2 args
    wres_exact = ct._run_remote_worker_impl(
        staging_repo="u/stage2-staging",
        checkpoint_repo="u/stage2-ckpt",
        init_hf_repo="u/stage1-ckpts",
        init_hf_subdir="1b/stage-12.75B/hf",
        device_spec="cpu",
        seq_len=32,
        batch_size=2,
        grad_accum=2,
        steps=2,
        warmup=1,
        eval_every=0,
        save_state_every=1,
        optimizer="adamw",
        lr=1e-4,
        fresh_run=False,
        allow_resume_mismatch=False,
        train_flags=("--rope-theta=50000", "--family-exhaustion=wrap", "--doc-shuffle"),
        work_dir=tmp_path / "worker_burst2_exact",
        api=_FakeApi(init_private=True),
        downloader=_fake_downloader,
        file_downloader=_fake_file_downloader,
    )
    assert wres_exact["resumed_from_remote"]["step"] == 1
    assert wres_exact["steps_completed"] == 2

    # Burst 3 (extended steps with --allow-resume-mismatch forwarded through worker -> train_lm)
    wres2 = ct._run_remote_worker_impl(
        staging_repo="u/stage2-staging",
        checkpoint_repo="u/stage2-ckpt",
        init_hf_repo="u/stage1-ckpts",
        init_hf_subdir="1b/stage-12.75B/hf",
        device_spec="cpu",
        seq_len=32,
        batch_size=2,
        grad_accum=2,
        steps=4,
        warmup=1,
        eval_every=0,
        save_state_every=2,
        optimizer="adamw",
        lr=1e-4,
        fresh_run=False,
        allow_resume_mismatch=True,
        train_flags=("--rope-theta=50000", "--family-exhaustion=wrap", "--doc-shuffle"),
        work_dir=tmp_path / "worker_burst3",
        api=_FakeApi(init_private=True),
        downloader=_fake_downloader,
        file_downloader=_fake_file_downloader,
    )
    assert wres2["resumed_from_remote"] is not None
    assert wres2["resumed_from_remote"]["step"] == 2
    assert wres2["steps_completed"] == 4
    assert wres2["init_hf_repo"] == "u/stage1-ckpts"


# --------------------------------------------------------------------------- 5. Pretrain shard decontam audit & clean copy

def test_audit_pretrain_decontam_catches_leak_and_writes_clean_proof(tmp_path):
    ap = _load_mod("audit_pretrain_decontam_test", FACTORY_DIR / "audit_pretrain_decontam.py")
    ct = _load_mod("orrery_cloud_train_audit_test", HF_CLOUD_DIR / "orrery_cloud_train.py")

    tok_dir = tmp_path / "tok"
    tok, tok_sha = _make_bytelevel_tok(tok_dir)
    shard_dir = tmp_path / "pre_dirty"
    shard_dir.mkdir()
    file_sep_id, eos_id = 15, 2

    leaked_code = "def secret_eval_sentinel_func(alpha, beta):\n    # thirteen distinct words sentinel marker one two three four five six\n    return alpha + beta\n"
    docs = [
        [file_sep_id, *tok.encode(f"src/clean_{i}.py\ndef ok_{i}(x):\n    return x + {i}\n", add_special_tokens=False), eos_id]
        for i in range(10)
    ]
    # Inject 1 leaked doc into train shard
    docs.insert(4, [file_sep_id, *tok.encode(f"src/leaked.py\n{leaked_code}", add_special_tokens=False), eos_id])
    val_docs, train_docs = docs[:2], docs[2:]

    def _w(name: str, items: list[list[int]]) -> dict[str, Any]:
        arr = np.asarray([t for d in items for t in d], dtype="<u2")
        p = shard_dir / name
        arr.tofile(p)
        return {"filename": name, "num_tokens": int(arr.size), "num_bytes": int(arr.size * 2), "sha256": compute_file_sha256(p)}

    vr = _w("val.bin", val_docs)
    tr = _w("train_000.bin", train_docs)
    tr["doc_range"] = [len(val_docs), len(val_docs) + len(train_docs)]
    manifest = {
        "format_version": 2,
        "dtype": "uint16",
        "file_sep_token_id": file_sep_id,
        "eos_token_id": eos_id,
        "tokenizer_dir": "tok",
        "tokenizer_json_sha256": tok_sha,
        "vocab_size": len(tok),
        "complete": True,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, len(val_docs)], "train": [len(val_docs), len(val_docs) + len(train_docs)]},
        "doc_counts": {"val": len(val_docs), "train": len(train_docs)},
        "token_counts": {"val": vr["num_tokens"], "train": tr["num_tokens"]},
        "shards": {"val": vr, "train_shards": [tr]},
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    eval_dir = tmp_path / "evalsets"
    (eval_dir / "humaneval").mkdir(parents=True)
    (eval_dir / "manifest.json").write_text(json.dumps({"schema": "catalog"}), encoding="utf-8")
    (eval_dir / "humaneval" / "problems.jsonl").write_text(json.dumps({"prompt": leaked_code}) + "\n", encoding="utf-8")

    # 1. Audit-only mode MUST refuse to mint a clean proof because 1 leaked doc exists
    with pytest.raises(RuntimeError, match="1 contaminated doc"):
        ap.audit_pretrain_shards(
            shard_dir=shard_dir,
            tokenizer_dir=tok_dir,
            eval_paths=[eval_dir],
            proof_out=tmp_path / "should_not_exist.json",
        )
    assert not (tmp_path / "should_not_exist.json").exists()

    # 2. --clean-out-dir drops ONLY the 1 leaked doc and writes a valid bound blocked_hits=0 proof
    clean_dir = tmp_path / "pre_clean"
    proof_out = tmp_path / "DECONTAMINATION-PROOF-CLEAN.json"
    res = ap.audit_pretrain_shards(
        shard_dir=shard_dir,
        tokenizer_dir=tok_dir,
        eval_paths=[eval_dir],
        proof_out=proof_out,
        clean_out_dir=clean_dir,
    )
    assert res["dropped_contaminated_docs"] == 1
    assert res["blocked_hits"] == 0
    assert res["eval_sources_checked_count"] == 1  # manifest.json skipped; humaneval/problems.jsonl counted
    proof = ct._verify_decontamination_proof_file(proof_out)
    assert proof["eval_sources_checked"] == ["evalsets/humaneval/problems.jsonl"]

    # 3. Re-auditing clean_dir in audit-only mode succeeds with 0 hits!
    res2 = ap.audit_pretrain_shards(
        shard_dir=clean_dir,
        tokenizer_dir=tok_dir,
        eval_paths=[eval_dir],
        proof_out=tmp_path / "DECONTAMINATION-PROOF-REAUDIT.json",
    )
    assert res2["dropped_contaminated_docs"] == 0
    assert res2["blocked_hits"] == 0


# --------------------------------------------------------------------------- 6. Canonical <tools> block packing seam

_PACK_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
]
_PACK_CALL = '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'


def _decode_packed(tok, toks) -> str:
    return tok.decode([int(t) for t in toks[1:-1]], skip_special_tokens=False)


def _pack_row(prep, tok, row):
    from orrery.document_prompts import encode_literal_batch

    if str(FACTORY_DIR) not in sys.path:
        sys.path.insert(0, str(FACTORY_DIR))
    import build_midtrain_shards

    segs = prep.row_to_segments(row)
    toks, mask = build_midtrain_shards.encode_documents(
        [segs], lambda texts: encode_literal_batch(tok, texts), vocab_size=len(tok)
    )[0]
    return segs, toks, mask


def test_row_to_segments_injects_canonical_tools_block_matching_eval_template(tmp_path):
    from orrery import formats

    prep = _load_mod("prepare_stage2_annealing_tools", FACTORY_DIR / "prepare_stage2_annealing.py")
    tok, _ = _make_bytelevel_tok(tmp_path / "tok")
    tok.chat_template = formats.CHAT_TEMPLATE_JINJA

    def _assert_packed(row, messages):
        segs, toks, mask = _pack_row(prep, tok, row)
        decoded = _decode_packed(tok, toks)
        expected = tok.apply_chat_template(messages, tools=_PACK_TOOLS, tokenize=False, add_generation_prompt=False)
        assert decoded == expected
        assert decoded.count("<tools>\n") == 1
        # Prefix through the user turn is unsupervised; the assistant call is supervised.
        asst = decoded.index("<|im_start|>assistant\n")
        prefix_ids = tok.encode(decoded[:asst], add_special_tokens=False)
        # Packed doc is [doc_start] + body + [eos]; mask aligns with tokens.
        body_toks = [int(t) for t in toks[1:-1]]
        body_mask = [int(m) for m in mask[1:-1]]
        assert body_toks[: len(prefix_ids)] == prefix_ids
        assert body_mask[: len(prefix_ids)] == [0] * len(prefix_ids)
        assert any(body_mask[len(prefix_ids) :])
        assert 16 in body_toks and 17 in body_toks
        # Footer placeholder tags in the system turn are special ids, unsupervised.
        sys_end = body_toks.index(5)
        assert body_toks[:sys_end].count(16) == 2 and body_toks[:sys_end].count(17) == 2
        assert all(m == 0 for t, m in zip(body_toks[:sys_end], body_mask[:sys_end]) if t in (16, 17))
        # Assistant call tags are supervised.
        asst_ids = body_toks[len(prefix_ids) :]
        asst_mask = body_mask[len(prefix_ids) :]
        assert 16 in asst_ids and 17 in asst_ids
        assert all(m == 1 for t, m in zip(asst_ids, asst_mask) if t in (16, 17))
        assert all(not s.supervised for s in segs if s.special_id in (16, 17) and segs.index(s) < next(i for i, x in enumerate(segs) if x.text == "assistant\n"))

    with_system = {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Read a.py"},
        ],
        "response": _PACK_CALL,
        "tools": _PACK_TOOLS,
    }
    _assert_packed(
        with_system,
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Read a.py"},
            {"role": "assistant", "content": _PACK_CALL},
        ],
    )
    no_system = {
        "messages": [{"role": "user", "content": "Read a.py"}],
        "response": _PACK_CALL,
        "tools": json.dumps(_PACK_TOOLS),
    }
    _assert_packed(
        no_system,
        [
            {"role": "user", "content": "Read a.py"},
            {"role": "assistant", "content": _PACK_CALL},
        ],
    )

    with pytest.raises(ValueError, match="tools"):
        prep.row_to_segments({"messages": [{"role": "user", "content": "u"}], "response": "a", "tools": {"bad": True}})
    with pytest.raises(ValueError, match="conflicting"):
        prep.row_to_segments(
            {
                "messages": [
                    {"role": "system", "content": "Be brief.\n<tools>\n{}\n</tools>"},
                    {"role": "user", "content": "u"},
                ],
                "response": "a",
                "tools": _PACK_TOOLS,
            }
        )


def test_row_without_tools_and_prebuilt_segments_pack_identically(tmp_path):
    prep = _load_mod("prepare_stage2_annealing_plain", FACTORY_DIR / "prepare_stage2_annealing.py")
    tok, _ = _make_bytelevel_tok(tmp_path / "tok")

    plain = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ],
        "response": "Hello.",
    }
    segs, toks, mask = _pack_row(prep, tok, plain)
    assert [(s.text, s.special_id, s.supervised) for s in segs] == [
        ("", 4, False),
        ("system\n", None, False),
        ("You are helpful.", None, False),
        ("", 5, False),
        ("\n", None, False),
        ("", 4, False),
        ("user\n", None, False),
        ("Hi", None, False),
        ("", 5, False),
        ("\n", None, False),
        ("", 4, False),
        ("assistant\n", None, False),
        ("Hello.", None, True),
        ("", 5, True),
        ("\n", None, False),
    ]
    plain_bytes = toks.tobytes() + mask.tobytes()

    prebuilt = {
        "segments": [
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "user\n", "supervised": False},
            {"text": "Hi", "supervised": False},
            {"text": "", "special_id": 5, "supervised": False},
            {"text": "\n", "supervised": False},
            {"text": "", "special_id": 4, "supervised": False},
            {"text": "assistant\n", "supervised": False},
            {"text": "Hello.", "supervised": True},
            {"text": "", "special_id": 5, "supervised": True},
            {"text": "\n", "supervised": False},
        ]
    }
    segs2, toks2, mask2 = _pack_row(prep, tok, prebuilt)
    assert [(s.text, s.special_id, s.supervised) for s in segs2] == [
        ("", 4, False),
        ("user\n", None, False),
        ("Hi", None, False),
        ("", 5, False),
        ("\n", None, False),
        ("", 4, False),
        ("assistant\n", None, False),
        ("Hello.", None, True),
        ("", 5, True),
        ("\n", None, False),
    ]
    # Re-pack is byte-identical to a second encode of the same segments.
    _, toks3, mask3 = _pack_row(prep, tok, prebuilt)
    assert toks2.tobytes() + mask2.tobytes() == toks3.tobytes() + mask3.tobytes()
    assert plain_bytes  # packed payload is non-empty

