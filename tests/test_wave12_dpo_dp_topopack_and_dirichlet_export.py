"""Wave-12 tests: exact monotone-queue DPO DP planner, topological 8K repo packer,
and unlocked Dirichlet backoff CPLM sidecar export.

Zero hardcoded host paths, strictly CPU-only, zero skips.
"""
from __future__ import annotations

import ast
import json
import math
import os
import random
import shutil
import sys
from functools import lru_cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _partition_oracle(
    widths: list[int],
    cap: int,
    bound: int,
    power: int,
    cost: int,
    fewest: bool,
) -> tuple[int, int]:
    """Exhaustive set-partition DP oracle (also considers non-contiguous groups)."""

    @lru_cache(None)
    def solve(mask: int) -> tuple[int, int]:
        if not mask:
            return 0, 0
        anchor = mask & -mask
        group = mask
        best = None
        while group:
            count = group.bit_count()
            if (group & anchor) and count <= bound:
                w = max(x for i, x in enumerate(widths) if (group >> i) & 1)
                if 2 * count * w <= cap:
                    a, b = solve(mask ^ group)
                    value = 2 * count * (w ** power) + cost
                    trial = (a + 1, b + value) if fewest else (a + value, b + 1)
                    if best is None or trial < best:
                        best = trial
            group = (group - 1) & mask
        assert best is not None
        return best

    return solve((1 << len(widths)) - 1)


def _write_tiny_tokenizer(tok_dir: Path, vocab_size: int = 320) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "<bos>": 15}
    for i in range(20):
        if i not in vocab.values():
            vocab[f"<|spec_{i}|>"] = i
    next_id = 20
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    while next_id < vocab_size:
        vocab[f"tok_{next_id}"] = next_id
        next_id += 1
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (tok_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {"bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>", "pad_token": "<pad>"},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _make_cplm_config(
    vocab_size: int = 320,
    *,
    dirichlet_backoff: bool = True,
    novel_lex: bool = True,
    support_tilt: bool = True,
    uncertainty_gate: bool = True,
    induction: bool = True,
    top_k: int = 4,
):
    from orrery.configuration_orrery import OrreryConfig

    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        use_loop_cond=False,
        use_engram=False,
        intra_doc_mask=True,
        attn_value_residual=True,
        tie_word_embeddings=True,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
        logit_softcap=0.0,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=induction,
        cplm_use_pmi_prior=True,
        cplm_use_uncertainty_gate=uncertainty_gate,
        cplm_use_support_tilt=support_tilt,
        cplm_use_novel_lexical_mem=novel_lex,
        cplm_use_dirichlet_backoff=dirichlet_backoff,
        cplm_lexical_top_k=top_k,
    )


def _make_dense_gqa_config(vocab_size: int = 128, max_pos: int = 128):
    from orrery.configuration_orrery import OrreryConfig

    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=1,
        use_loop_cond=False,
        use_engram=False,
        intra_doc_mask=False,
        attn_value_residual=False,
        resid_dropout=0.0,
        embed_dropout=0.0,
        tie_word_embeddings=True,
        max_position_embeddings=max_pos,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
        logit_softcap=0.0,
    )


# ---------------------------------------------------------------------------
# Deliverable 1: Exact Monotone-Queue DPO Pair-Fusion DP Planner
# ---------------------------------------------------------------------------


def test_dpo_planner_matches_exhaustive_oracle_and_validates_inputs() -> None:
    from orrery.dpo_batch_planner import Batch, padded, plan_fused, plan_pairs_for_mode

    rng = random.Random(20261226)
    for _ in range(60):
        n = rng.randint(1, 8)
        lengths = [(rng.randint(1, 40), rng.randint(1, 40)) for _ in range(n)]
        cap = rng.randint(80, 360)
        bound = rng.randint(1, 8)
        widths = [padded(max(p)) for p in lengths]
        for power in (1, 2):
            for cost, fewest in [(0, False), (rng.randint(1, 800), False), (0, True)]:
                plan = plan_fused(
                    lengths, cap, max_pairs=bound, power=power, pass_cost=cost, minimize_passes=fewest
                )
                assert sorted(i for b in plan for i in b.indices) == list(range(n))
                assert all(
                    isinstance(b, Batch)
                    and not b.split_sides
                    and b.tokens <= cap
                    and len(b.indices) <= bound
                    and b.width == max(widths[i] for i in b.indices)
                    for b in plan
                )
                value = sum(2 * len(b.indices) * (b.width ** power) + cost for b in plan)
                measured = (len(plan), value) if fewest else (value, len(plan))
                expected = _partition_oracle(widths, cap, bound, power, cost, fewest)
                assert measured == expected

    # Empty and exact-cap boundary
    assert plan_fused([], 16) == []
    exact = plan_fused([(8192, 1)], 16384)
    assert len(exact) == 1 and exact[0].tokens == 16384 and not exact[0].split_sides

    # Numpy integer scalar support + bool rejection
    np_pairs = [(np.int64(12), np.int32(7)), (np.int64(5), np.int64(15))]
    np_plan = plan_fused(np_pairs, np.int64(64))
    assert sorted(i for b in np_plan for i in b.indices) == [0, 1]

    with pytest.raises(TypeError):
        plan_fused([(True, 4)], 32)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        plan_fused([(4, 4)], True)  # type: ignore[arg-type]

    # Strict invalid input rejection
    for bad_call in (
        lambda: plan_fused([(8192, 1)], 16383),
        lambda: plan_fused([(9, 3)], 30),
        lambda: plan_fused([(0, 1)], 16),
        lambda: plan_fused([(8193, 1)], 65536),
        lambda: plan_fused([(2, 3)], 16, max_pairs=0),
        lambda: plan_fused([(2, 3)], 16, power=3),
        lambda: plan_fused([(2, 3)], 16, pass_cost=-1),
    ):
        with pytest.raises(ValueError):
            bad_call()

    # Oversized single pair fallback when allow_split_fallback=True
    mixed = [(10, 8), (600, 300), (14, 12)]
    with pytest.raises(ValueError, match="cannot fit alone"):
        plan_fused(mixed, token_cap=1024, max_length=1024, allow_split_fallback=False)
    fb = plan_fused(mixed, token_cap=1024, max_length=1024, allow_split_fallback=True)
    assert sorted(i for b in fb for i in b.indices) == [0, 1, 2]
    split_batches = [b for b in fb if b.split_sides]
    assert len(split_batches) == 1 and split_batches[0].indices == (1,)
    assert split_batches[0].tokens <= 1024
    # Even with fallback, a single side exceeding token_cap or max_length must fail closed
    with pytest.raises(ValueError):
        plan_fused([(1100, 100)], token_cap=1024, max_length=2048, allow_split_fallback=True)
    with pytest.raises(ValueError):
        plan_fused([(500, 100)], token_cap=2048, max_length=400, allow_split_fallback=True)

    # Mode dispatch sanity
    sample = [(64, 48), (128, 120), (136, 90), (256, 200), (32, 24)]
    p_passes = plan_pairs_for_mode(sample, "exact_passes", token_cap=1024)
    p_pad = plan_pairs_for_mode(sample, "exact_padding", token_cap=1024)
    p_attn = plan_pairs_for_mode(sample, "exact_attention", token_cap=1024)
    assert len(p_passes) <= len(p_pad)
    attn_cells = lambda bs: sum(2 * len(b.indices) * (b.width ** 2) for b in bs)
    assert attn_cells(p_attn) <= attn_cells(p_passes)


def test_posttrain_preferences_dpo_dp_gradient_equivalence_and_cli() -> None:
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.posttrain_preferences import (
        build_parser,
        plan_update_pair_groups,
        preference_loss,
        score_pairs,
    )

    parser = build_parser()
    defaults = parser.parse_args(
        ["--model", "m", "--train", "t", "--validation", "v", "--out", "o", "--steps", "1"]
    )
    assert defaults.dpo_batch_planner == "legacy"
    assert defaults.dpo_batch_token_cap == 16384

    parsed = parser.parse_args(
        [
            "--model", "m", "--train", "t", "--validation", "v", "--out", "o", "--steps", "1",
            "--dpo-batch-planner", "exact_passes", "--dpo-batch-token-cap", "2048",
        ]
    )
    assert parsed.dpo_batch_planner == "exact_passes"
    assert parsed.dpo_batch_token_cap == 2048

    class _TokStub:
        pad_token_id = 0

    cfg = _make_dense_gqa_config(vocab_size=128, max_pos=128)
    torch.manual_seed(7)
    base_model = OrreryForCausalLM(cfg).float()

    # Build 8 varied-length pairs belonging to one logical optimizer step
    rng = random.Random(101)
    rows = []
    for _ in range(8):
        p_len = rng.randint(4, 10)
        c_len = rng.randint(6, 42)
        r_len = rng.randint(6, 42)
        prompt = [rng.randint(20, 100) for _ in range(p_len)]
        c_ids = prompt + [rng.randint(20, 100) for _ in range(c_len)]
        r_ids = prompt + [rng.randint(20, 100) for _ in range(r_len)]
        rows.append(
            {
                "chosen": {"input_ids": c_ids, "target_tokens": c_len, "answer_start": p_len},
                "rejected": {"input_ids": r_ids, "target_tokens": r_len, "answer_start": p_len},
                "reference": (rng.uniform(-50.0, -5.0), rng.uniform(-50.0, -5.0)),
            }
        )
    count = len(rows)
    legacy_groups = [rows[i : i + 1] for i in range(count)]

    def _run_grads(planner_mode: str, token_cap: int) -> tuple[dict[str, torch.Tensor], int]:
        m = OrreryForCausalLM(cfg).float().train()
        m.load_state_dict(base_model.state_dict())
        m.zero_grad(set_to_none=True)
        planned = plan_update_pair_groups(
            legacy_groups, planner_mode, token_cap, max_pairs=8, max_length=128
        )
        assert sum(len(g) for g, _ in planned) == count
        for selected, split_sides in planned:
            pack_cap = 0 if (planner_mode == "legacy" or split_sides) else token_cap
            ch, rj = score_pairs(m, _TokStub(), selected, torch.device("cpu"), 64, pair_pack_max_tokens=pack_cap)
            refs = torch.tensor([row["reference"] for row in selected], dtype=torch.float32)
            losses, _ = preference_loss(ch, rj, refs[:, 0], refs[:, 1], beta=0.1)
            (losses.sum() / count).backward()
        grads = {
            n: p.grad.detach().clone()
            for n, p in m.named_parameters()
            if p.grad is not None
        }
        return grads, len(planned)

    g_legacy, n_legacy = _run_grads("legacy", 256)
    g_passes, n_passes = _run_grads("exact_passes", 256)
    g_pad, _ = _run_grads("exact_padding", 256)
    g_attn, _ = _run_grads("exact_attention", 256)

    assert n_passes < n_legacy, f"Expected exact_passes ({n_passes}) < legacy ({n_legacy})"
    for label, grads in (("exact_passes", g_passes), ("exact_padding", g_pad), ("exact_attention", g_attn)):
        assert set(grads.keys()) == set(g_legacy.keys())
        max_diff = max(float((grads[k] - g_legacy[k]).abs().max().item()) for k in g_legacy)
        assert max_diff <= 1e-5, f"{label} max_grad_abs_diff={max_diff} > 1e-5"


# ---------------------------------------------------------------------------
# Deliverable 2: Topological 8K Causal Repo-Packer
# ---------------------------------------------------------------------------


def test_repo_topopack_iterative_tarjan_2opt_and_security(tmp_path: Path) -> None:
    from orrery.repo_topopack import (
        Arc,
        causal_order,
        extract_repo_arcs,
        first_fit_decreasing,
        idf,
        order_repo_files,
        pack_repo,
    )
    from orrery.data_pipeline import order_repo_documents_topologically

    # Smoothed IDF bounds
    assert idf(10, 1) > idf(10, 5) >= 1.0
    with pytest.raises(ValueError):
        idf(5, 6)

    # Deep 2,500-node DAG (must NOT hit Python recursion limit!)
    deep_n = 2500
    deep_order = causal_order(list(range(deep_n)), [Arc(i, i + 1, 1.0) for i in range(deep_n - 1)])
    assert deep_order == list(range(deep_n))

    # Random graphs: 2-opt never loses weight, Eades+2opt achieves >= 50% forward weight
    rng = random.Random(505)
    improved = 0
    for _ in range(60):
        n = rng.randint(3, 16)
        verts = list(range(n))
        edges = [
            Arc(a, b, rng.randint(1, 50), (a + b) % 4)
            for a in verts
            for b in verts
            if a != b and rng.random() < 0.25
        ]
        plain = causal_order(verts, edges, passes=0)
        refined = causal_order(verts, edges, passes=2, radius=8)
        score = lambda seq: sum(e.weight for e in edges if seq.index(e.source) < seq.index(e.target))
        assert sorted(refined) == verts
        assert score(refined) >= score(plain)
        assert 2 * score(refined) >= sum(e.weight for e in edges)
        if score(refined) > score(plain):
            improved += 1
        sizes = [rng.randint(1, 30) for _ in range(n)]
        packed = pack_repo(sizes, edges, 32, reserve=1)
        assert sorted(v for w in packed for v in w) == verts
        assert all(sum(sizes[v] for v in w) <= 31 for w in packed)
        assert packed == pack_repo(sizes, edges, 32, reserve=1)
        naive: list[list[int]] = []
        for v in sorted(verts, key=lambda x: -sizes[x]):
            for row in naive:
                if sum(sizes[x] for x in row) + sizes[v] <= 31:
                    row.append(v)
                    break
            else:
                naive.append([v])
        assert first_fit_decreasing(sizes, 31) == naive
    assert improved > 0

    # Multi-language arc extraction (Python + C++ + Rust + TS) + oversize chunking
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "defs.py").write_text(
        "class RareWidgetConfig:\n    pass\n\ndef compute_rare_metric():\n    return 42\n",
        encoding="utf-8",
    )
    (repo / "consumer.py").write_text(
        "from defs import RareWidgetConfig, compute_rare_metric\n"
        "def run_all():\n    return RareWidgetConfig(), compute_rare_metric()\n",
        encoding="utf-8",
    )
    (repo / "core.hpp").write_text("struct RareKernelState { int x; };\n", encoding="utf-8")
    (repo / "core.cpp").write_text('#include "core.hpp"\nvoid launch_rare() { RareKernelState s; }\n', encoding="utf-8")
    (repo / "lib.rs").write_text("pub struct RareRustBuffer { pub len: usize }\n", encoding="utf-8")
    (repo / "main.rs").write_text("use crate::lib::RareRustBuffer;\nfn use_buf() -> usize { let b = RareRustBuffer { len: 1 }; b.len }\n", encoding="utf-8")
    (repo / "types.ts").write_text("export interface RareTsPayload { id: string }\n", encoding="utf-8")
    (repo / "app.ts").write_text('import { RareTsPayload } from "./types";\nconst p: RareTsPayload = { id: "a" };\n', encoding="utf-8")
    # Oversized file must split cleanly before packing
    big_lines = [f"value_{i} = {i}  # padding line for oversize chunk split verification\n" for i in range(400)]
    (repo / "huge.py").write_text("".join(big_lines), encoding="utf-8")

    extracted = extract_repo_arcs(repo, repo_name="mini_repo", capacity=1024, chunk_target=400)
    assert extracted["info"]["files"] == 9
    assert extracted["info"]["oversize_files"] >= 1
    assert extracted["info"]["local_import_edges"] >= 3
    room = 1024 - extracted["info"]["reserved_per_window"]
    assert all(0 < s <= room for s in extracted["sizes"])

    # In-memory ordering helper + data_pipeline integration
    docs = [
        {"repo_name": "r1", "path": "consumer.py", "text": "from defs import UniqueAlphaHelper\nx = UniqueAlphaHelper()\n"},
        {"repo_name": "r1", "path": "defs.py", "text": "class UniqueAlphaHelper:\n    pass\n\ndef compute_unique_beta():\n    return 7\n"},
        {"repo_name": "r1", "path": "other.py", "text": "import math\ny = compute_unique_beta()\n"},
    ]
    # Default preserve leaves exact input order
    preserved = order_repo_documents_topologically(docs, repo_order="preserve")
    assert [d["path"] for d in preserved] == ["consumer.py", "defs.py", "other.py"]

    # Topological IDF orders defs.py BEFORE consumer.py/other.py and preserves <|file_sep|> boundaries
    packed_docs = order_repo_documents_topologically(
        docs, repo_order="topological_idf", capacity=2048, file_sep="<|file_sep|>"
    )
    assert len(packed_docs) == 1
    text_out = packed_docs[0]["text"]
    assert "<|file_sep|>" in text_out
    assert text_out.index("defs.py") < text_out.index("consumer.py")
    assert text_out.index("defs.py") < text_out.index("other.py")
    assert packed_docs[0]["num_files"] == 3

    with pytest.raises(ValueError, match="repo_order"):
        order_repo_documents_topologically(docs, repo_order="bogus_mode")

    # Path traversal rejection in order_repo_files
    with pytest.raises(ValueError, match="unsafe|traversal"):
        order_repo_files([("../escape.py", "x = 1\n")], capacity=1024)


# ---------------------------------------------------------------------------
# Deliverable 3: Unlocked export_gguf.py Dirichlet Backoff Sidecar Export
# ---------------------------------------------------------------------------


def test_export_gguf_dirichlet_backoff_unlocked_csr_and_dense_and_fail_closed(tmp_path: Path) -> None:
    from orrery.cplm_lexical import load_cplm_lexical_sidecar
    from orrery.export_gguf import export_orrery_to_gguf
    from orrery.modeling_orrery import OrreryForCausalLM

    vocab_size = 320
    tok_dir = tmp_path / "tok"
    _write_tiny_tokenizer(tok_dir, vocab_size=vocab_size)

    uni_keys = torch.tensor([20, 30], dtype=torch.int64)
    uni_ids = torch.tensor([[40, 41, 42, 43], [50, 40, vocab_size, vocab_size]], dtype=torch.int32)
    uni_cnts = torch.tensor([[8.0, 4.0, 2.0, 1.0], [5.0, 3.0, 0.0, 0.0]], dtype=torch.float32)
    bi_keys = torch.tensor([(20 << 32) | 30], dtype=torch.int64)
    bi_ids = torch.tensor([[40, 60, vocab_size, vocab_size]], dtype=torch.int32)
    bi_cnts = torch.tensor([[3.0, 2.0, 0.0, 0.0]], dtype=torch.float32)

    cfg_dir = _make_cplm_config(vocab_size=vocab_size, dirichlet_backoff=True)
    torch.manual_seed(2026)
    m_dir = OrreryForCausalLM(cfg_dir).float().eval()
    assert m_dir.cplm_head is not None
    m_dir.cplm_head.set_lexical_memory(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts, bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts
    )
    with torch.no_grad():
        assert m_dir.cplm_head.novel_lex_gate_proj is not None
        assert m_dir.cplm_head.raw_dirichlet_tau is not None
        assert m_dir.cplm_head.raw_count_gamma is not None
        m_dir.cplm_head.novel_lex_gate_proj.weight.normal_(0.0, 0.25)
        m_dir.cplm_head.novel_lex_gate_proj.bias.fill_(1.2)
        m_dir.cplm_head.raw_dirichlet_tau.fill_(4.25)
        m_dir.cplm_head.raw_count_gamma.fill_(1.75)

    ckpt_dir = tmp_path / "ckpt_dir"
    m_dir.save_pretrained(str(ckpt_dir), safe_serialization=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt_dir / fn)

    # Export in BOTH csr_v1 and dense_v1
    for fmt in ("csr_v1", "dense_v1"):
        out_gguf = tmp_path / f"out_dir_{fmt}.gguf"
        export_orrery_to_gguf(ckpt_dir, out_gguf, outtype="f32", write_modelfile=False, cplm_lex_format=fmt)
        sc_path = out_gguf.with_suffix(out_gguf.suffix + ".cplm.safetensors")
        assert sc_path.is_file()
        with safe_open(str(sc_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
        assert meta.get("orrery_cplm_use_dirichlet_backoff") == "1"
        assert meta.get("orrery_cplm_lex_format") == fmt
        tensors, ld_meta, _ = load_cplm_lexical_sidecar(sc_path, expected_vocab_size=vocab_size, expected_top_k=4)
        assert ld_meta.get("orrery_cplm_use_dirichlet_backoff") == "1"
        assert tuple(tensors["cplm_head.novel_lex_gate_proj.weight"].shape) == (1, 16)
        tau_t = tensors["cplm_head.raw_dirichlet_tau"]
        gam_t = tensors["cplm_head.raw_count_gamma"]
        assert tau_t.dtype == torch.float32 and tau_t.shape in ((), (1,))
        assert gam_t.dtype == torch.float32 and gam_t.shape in ((), (1,))
        assert float(tau_t.reshape(-1)[0].item()) == pytest.approx(4.25)
        assert float(gam_t.reshape(-1)[0].item()) == pytest.approx(1.75)
        assert torch.equal(tensors["cplm_head.lex_uni_keys"], uni_keys)
        assert torch.equal(tensors["cplm_head.lex_bi_keys"], bi_keys)

    # Fail-closed 1: Dirichlet=True missing raw_dirichlet_tau
    bad_missing = tmp_path / "ckpt_missing_tau"
    shutil.copytree(ckpt_dir, bad_missing)
    sd = load_file(str(bad_missing / "model.safetensors"))
    sd.pop("cplm_head.raw_dirichlet_tau")
    save_file(sd, str(bad_missing / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="raw_dirichlet_tau"):
        export_orrery_to_gguf(bad_missing, tmp_path / "bad1.gguf", outtype="f32", write_modelfile=False)

    # Fail-closed 2: Dirichlet=True with wrong gate shape (1, 14)
    bad_shape = tmp_path / "ckpt_bad_shape"
    shutil.copytree(ckpt_dir, bad_shape)
    sd2 = load_file(str(bad_shape / "model.safetensors"))
    sd2["cplm_head.novel_lex_gate_proj.weight"] = torch.zeros((1, 14), dtype=torch.float32)
    save_file(sd2, str(bad_shape / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match=r"\(1, 16\)"):
        export_orrery_to_gguf(bad_shape, tmp_path / "bad2.gguf", outtype="f32", write_modelfile=False)

    # Fail-closed 3: Dirichlet=False with stray raw_dirichlet_tau tensor
    cfg_off = _make_cplm_config(vocab_size=vocab_size, dirichlet_backoff=False)
    m_off = OrreryForCausalLM(cfg_off).float().eval()
    assert m_off.cplm_head is not None
    m_off.cplm_head.set_lexical_memory(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts, bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts
    )
    ckpt_off = tmp_path / "ckpt_off"
    m_off.save_pretrained(str(ckpt_off), safe_serialization=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt_off / fn)

    out_off = tmp_path / "out_off.gguf"
    export_orrery_to_gguf(ckpt_off, out_off, outtype="f32", write_modelfile=False, cplm_lex_format="csr_v1")
    with safe_open(str(out_off.with_suffix(out_off.suffix + ".cplm.safetensors")), framework="pt", device="cpu") as sf:
        meta_off = sf.metadata() or {}
    assert meta_off.get("orrery_cplm_use_dirichlet_backoff") == "0"

    bad_stray = tmp_path / "ckpt_stray_dir"
    shutil.copytree(ckpt_off, bad_stray)
    sd3 = load_file(str(bad_stray / "model.safetensors"))
    sd3["cplm_head.raw_dirichlet_tau"] = torch.tensor(1.0, dtype=torch.float32)
    save_file(sd3, str(bad_stray / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="raw_dirichlet_tau"):
        export_orrery_to_gguf(bad_stray, tmp_path / "bad3.gguf", outtype="f32", write_modelfile=False)

    # Fail-closed 4: Dirichlet=True with non-finite raw_count_gamma
    bad_nan = tmp_path / "ckpt_nan_gamma"
    shutil.copytree(ckpt_dir, bad_nan)
    sd4 = load_file(str(bad_nan / "model.safetensors"))
    sd4["cplm_head.raw_count_gamma"] = torch.tensor(float("nan"), dtype=torch.float32)
    save_file(sd4, str(bad_nan / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="non-finite"):
        export_orrery_to_gguf(bad_nan, tmp_path / "bad4.gguf", outtype="f32", write_modelfile=False)

    # Fail-closed 5: Dirichlet=True with non-floating-point raw_dirichlet_tau
    bad_int = tmp_path / "ckpt_int_tau"
    shutil.copytree(ckpt_dir, bad_int)
    sd5 = load_file(str(bad_int / "model.safetensors"))
    sd5["cplm_head.raw_dirichlet_tau"] = torch.tensor(4, dtype=torch.int32)
    save_file(sd5, str(bad_int / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="floating-point"):
        export_orrery_to_gguf(bad_int, tmp_path / "bad5.gguf", outtype="f32", write_modelfile=False)


def test_repo_topopack_redos_48kb_linear_and_edge_guards(tmp_path: Path) -> None:
    import time
    from orrery.repo_topopack import (
        _c_family_facts,
        _python_facts,
        extract_repo_arcs,
    )

    payloads = [
        ("cpp", "constexpr a " * 4000),
        ("cpp", "constexpr " * 4000 + "(="),
        ("cpp", "/*a" * 4000),
        ("cpp", 'R"a(x)' * 4000),
        ("cpp", "a" * 4000 + " " * 4000 + "!"),
        ("rust", "\n" * 4000 + "x"),
    ]
    t0 = time.perf_counter()
    for lang, body in payloads:
        _c_family_facts(
            f"probe.{'rs' if lang == 'rust' else 'cpp'}",
            body,
            lang,
            set(),
            {},
            lambda *_args: None,
            lambda *_args: None,
            lambda *_args: None,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 150.0, f"6-payload adversarial ReDoS probe took {elapsed_ms:.2f} ms >= 150 ms"

    # Malformed relative Python import level (> package depth) must not crash or wrap negatively
    py_includes: list[str | None] = []
    _python_facts(
        "a.py",
        "from .....foo import bar\n",
        "pkg",
        {"pkg.foo": "foo.py"},
        lambda *_args: None,
        lambda *_args: None,
        lambda prov, _ln: py_includes.append(prov),
    )
    assert py_includes == [None]

    # Verify linear constexpr/fn/include extraction correctness
    defs: list[str] = []
    uses: list[tuple[str, bool]] = []
    incs: list[str | None] = []
    _c_family_facts(
        "src/a.cpp",
        '#include "a.hpp"\n'
        "constexpr int kRareConst = 7;\n"
        "constexpr uint32_t kBraceConst{42};\n"
        "/* void fake_comment_fn() {} */\n"
        'const char* s = R"tok(void fake_raw_fn() {})tok";\n'
        "std::vector<double> weights(n, 0.0);\n"
        "void real_fn() { helper_fn(); }\n",
        "cpp",
        {"src/a.hpp"},
        {},
        lambda sym, _ln, _is_fn=False: defs.append(sym),
        lambda sym, _ln, is_call=False: uses.append((sym, is_call)),
        lambda prov, _ln: incs.append(prov),
    )
    assert incs == ["src/a.hpp"]
    assert "kRareConst" in defs and "kBraceConst" in defs and "real_fn" in defs
    assert "fake_comment_fn" not in defs and "fake_raw_fn" not in defs
    assert "weights" not in defs
    assert ("helper_fn", True) in uses

    # max_files limit enforced cleanly
    repo = tmp_path / "many"
    repo.mkdir()
    (repo / "one.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "two.py").write_text("y = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_files"):
        extract_repo_arcs(repo, max_files=1)
