"""Wave-13A tests: opt-in MKN_U16, gapped skip-bigram, zero-byte richgate, and subword morphology stem CPLM."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from transformers import PreTrainedTokenizerFast

from orrery.configuration_orrery import OrreryConfig
from orrery.cplm_lexical import (
    SCORE_ENCODING_MKN_U16,
    SCORE_ENCODING_RAW,
    build_cplm_mkn_and_skip_tables,
    build_subword_morphology_csr,
    cplm_novel_lex_gate_in_features,
    decode_lexical_tables_csr,
    decode_mkn_u16,
    encode_lexical_tables_csr,
    encode_mkn_u16,
    load_cplm_lexical_sidecar,
    pack_lexical_csr_delta_zlib,
    unpack_lexical_csr_delta_zlib,
)
from orrery.export_gguf import export_orrery_to_gguf
from orrery.modeling_orrery import CPLMPointerHead, OrreryForCausalLM
from orrery.muon import HybridMuonAdamW
from orrery.sparse_adapters import configure_cplm_head

SEP_ID = 15
VOCAB_SIZE = 320


def _build_synthetic_vocab(vocab_size: int = VOCAB_SIZE) -> dict[str, int]:
    vocab: dict[str, int] = {f"<tok_{i}>": i for i in range(vocab_size)}
    vocab["<pad>"] = 0
    vocab["<s>"] = 1
    vocab["</s>"] = 2
    vocab["<unk>"] = 3
    vocab["<|file_sep|>"] = SEP_ID
    # Cousin identifier family 1: "config"
    vocab["config"] = 20
    vocab["Config"] = 21
    vocab["\u0120config"] = 22
    vocab["_config"] = 23
    vocab["\u0120CONFIG"] = 24
    # Cousin identifier family 2: "prefix"
    vocab["prefix"] = 30
    vocab["Prefix"] = 31
    vocab["\u0120prefix"] = 32
    vocab["_prefix"] = 33
    # Non-identifier / rejected surfaces (must all map to stem -1)
    vocab[".config"] = 40
    vocab["123abc"] = 41
    vocab["\u0120___"] = 42
    vocab["->"] = 43
    vocab["foo_bar"] = 44  # internal underscore rejected by [A-Za-z][A-Za-z0-9]*
    return vocab


def _write_tiny_tokenizer(tok_dir: Path, vocab: dict[str, int]) -> Path:
    from tokenizers import models, pre_tokenizers

    tok_dir.mkdir(parents=True, exist_ok=True)
    bpe_vocab = dict(vocab)
    # Include the full ByteLevel alphabet (reusing spare IDs >= 50) so export_gguf accepts it as valid BPE.
    used_chars = set(bpe_vocab.keys())
    spare_id = 50
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        if ch not in used_chars:
            old_key = f"<tok_{spare_id}>"
            if old_key in bpe_vocab:
                del bpe_vocab[old_key]
            bpe_vocab[ch] = spare_id
            spare_id += 1
    tk = Tokenizer(models.BPE(vocab=bpe_vocab, merges=[], unk_token="<unk>"))
    tk.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False, use_regex=True)
    tk.decoder = ByteLevelDecoder()
    tk.add_special_tokens(["<pad>", "<s>", "</s>", "<unk>", "<|file_sep|>"])
    tk.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<|file_sep|>",
                "eos_token": "</s>",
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
            {"bos_token": "<|file_sep|>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return tok_dir / "tokenizer.json"


def _make_config(
    *,
    vocab_size: int = VOCAB_SIZE,
    use_pmi_prior: bool = True,
    use_support_tilt: bool = True,
    use_novel_lexical_mem: bool = True,
    use_dirichlet_backoff: bool = False,
    use_mkn_backoff: bool = False,
    use_skip_bigram: bool = False,
    use_rich_lex_gate: bool = False,
    use_subword_morphology: bool = False,
    lexical_top_k: int = 8,
) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        trunk_layer_types=["gqa", "gqa"],
        max_position_embeddings=64,
        bos_token_id=SEP_ID,
        eos_token_id=2,
        pad_token_id=0,
        logit_softcap=0.0,
        use_chunked_ce=True,
        chunked_ce_size=64,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_pmi_prior=use_pmi_prior,
        cplm_use_uncertainty_gate=True,
        cplm_use_support_tilt=use_support_tilt,
        cplm_use_novel_lexical_mem=use_novel_lexical_mem,
        cplm_use_dirichlet_backoff=use_dirichlet_backoff,
        cplm_use_mkn_backoff=use_mkn_backoff,
        cplm_use_skip_bigram=use_skip_bigram,
        cplm_use_rich_lex_gate=use_rich_lex_gate,
        cplm_use_subword_morphology=use_subword_morphology,
        cplm_lexical_top_k=lexical_top_k,
        cplm_query_tile_size=16,
    )


def _synthetic_lex_tables(
    vocab_size: int = VOCAB_SIZE,
    top_k: int = 8,
    *,
    include_skip: bool = True,
    mkn_scores: bool = False,
) -> dict[str, torch.Tensor]:
    # Populate uni, bi, and skip tables cleanly using valid grid-decoded values when mkn_scores=True
    uni_k = torch.tensor([15, 20, 50, 60, 70], dtype=torch.int64)
    uni_i = torch.full((5, top_k), vocab_size, dtype=torch.int32)
    uni_c = torch.zeros((5, top_k), dtype=torch.float32)
    uni_i[0, :3] = torch.tensor([50, 51, 52])
    uni_i[1, :3] = torch.tensor([53, 54, 22])
    uni_i[2, :3] = torch.tensor([60, 61, 62])
    uni_i[3, :3] = torch.tensor([70, 71, 72])
    uni_i[4, :3] = torch.tensor([80, 81, 82])
    raw_u = np.array([[0.35, 0.15, 0.05], [0.40, 0.20, 0.08], [0.50, 0.25, 0.10], [0.30, 0.18, 0.07], [0.45, 0.22, 0.09]], dtype=np.float32)
    if mkn_scores:
        raw_u = decode_mkn_u16(encode_mkn_u16(raw_u, "uni"), "uni")
    else:
        raw_u = np.array([[8, 4, 2], [10, 5, 3], [9, 6, 2], [7, 4, 2], [6, 3, 2]], dtype=np.float32)
    uni_c[:, :3] = torch.from_numpy(raw_u)

    bi_k = torch.tensor([(15 << 32) | 50, (50 << 32) | 60, (60 << 32) | 70], dtype=torch.int64)
    bi_i = torch.full((3, top_k), vocab_size, dtype=torch.int32)
    bi_c = torch.zeros((3, top_k), dtype=torch.float32)
    bi_i[0, :2] = torch.tensor([60, 90])
    bi_i[1, :2] = torch.tensor([70, 91])
    bi_i[2, :2] = torch.tensor([80, 92])
    raw_b = np.array([[2.5, 0.8], [3.2, 1.1], [1.9, 0.5]], dtype=np.float32)
    if mkn_scores:
        raw_b = decode_mkn_u16(encode_mkn_u16(raw_b, "bi"), "bi")
    else:
        raw_b = np.array([[7, 3], [9, 4], [5, 2]], dtype=np.float32)
    bi_c[:, :2] = torch.from_numpy(raw_b)

    out: dict[str, torch.Tensor] = {
        "uni_keys": uni_k,
        "uni_ids": uni_i,
        "uni_cnts": uni_c,
        "bi_keys": bi_k,
        "bi_ids": bi_i,
        "bi_cnts": bi_c,
    }
    if include_skip:
        # Note key (99, *, 50) -> 95 specifically tests cross-doc skip leak if 99 sits before SEP!
        # And key (50, *, 70) -> 96 tests intra-doc skip trigger!
        sk_k = torch.tensor([(50 << 32) | 70, (99 << 32) | 50], dtype=torch.int64)
        sk_i = torch.full((2, top_k), vocab_size, dtype=torch.int32)
        sk_c = torch.zeros((2, top_k), dtype=torch.float32)
        sk_i[0, :2] = torch.tensor([96, 97])
        sk_i[1, :2] = torch.tensor([95, 98])
        raw_s = np.array([[4.0, 1.2], [6.5, 1.5]], dtype=np.float32)
        if mkn_scores:
            raw_s = decode_mkn_u16(encode_mkn_u16(raw_s, "skip"), "skip")
        else:
            raw_s = np.array([[8, 3], [12, 4]], dtype=np.float32)
        sk_c[:, :2] = torch.from_numpy(raw_s)
        out.update({"skip_keys": sk_k, "skip_ids": sk_i, "skip_cnts": sk_c})
    return out


def _attach_test_state(model: OrreryForCausalLM, *, include_lex: bool, include_skip: bool, mkn_scores: bool, include_morph: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab = _build_synthetic_vocab(model.config.vocab_size)
    assert model.cplm_head is not None
    if model.cplm_head.use_pmi_prior:
        g = torch.Generator().manual_seed(77)
        cnts = torch.randint(1, 50, (model.config.vocab_size,), generator=g).float()
        model.cplm_head.set_unigram_counts(cnts, smoothing=1.0)
    if include_lex:
        tbls = _synthetic_lex_tables(model.config.vocab_size, model.config.cplm_lexical_top_k, include_skip=include_skip, mkn_scores=mkn_scores)
        model.cplm_head.set_lexical_memory(**tbls)
    m_stem, m_ptr, m_mem = build_subword_morphology_csr(vocab, vocab_size=model.config.vocab_size, sep_token_id=SEP_ID)
    if include_morph:
        model.cplm_head.set_subword_morphology_csr(m_stem, m_ptr, m_mem)
    return m_stem, m_ptr, m_mem


def test_config_validation_and_mutual_exclusion() -> None:
    # Default-False backward compatibility
    base = OrreryConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_trunk_layers=2, num_attention_heads=4, num_key_value_heads=2)
    assert base.cplm_use_mkn_backoff is False
    assert base.cplm_use_skip_bigram is False
    assert base.cplm_use_rich_lex_gate is False
    assert base.cplm_use_subword_morphology is False

    # Mutual exclusion: MKN + Dirichlet must fail closed
    with pytest.raises(ValueError, match="mutually exclusive"):
        _make_config(use_dirichlet_backoff=True, use_mkn_backoff=True)

    # Dependency checks
    with pytest.raises(ValueError, match="cplm_use_mkn_backoff=True requires"):
        _make_config(use_novel_lexical_mem=False, use_mkn_backoff=True)
    with pytest.raises(ValueError, match="cplm_use_skip_bigram=True requires"):
        _make_config(use_novel_lexical_mem=False, use_skip_bigram=True)
    with pytest.raises(ValueError, match="cplm_use_rich_lex_gate=True requires"):
        _make_config(use_novel_lexical_mem=False, use_rich_lex_gate=True)
    with pytest.raises(ValueError, match="cplm_use_subword_morphology=True requires"):
        OrreryConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_trunk_layers=2, num_attention_heads=4, num_key_value_heads=2, use_cplm_head=True, cplm_use_uncertainty_gate=False, cplm_use_subword_morphology=True)

    # Gate input width formula matches Wave-12 A/B #14 specification
    assert cplm_novel_lex_gate_in_features() == 14
    assert cplm_novel_lex_gate_in_features(use_dirichlet_backoff=True) == 16
    assert cplm_novel_lex_gate_in_features(use_dirichlet_backoff=True, use_skip_bigram=True) == 18
    assert cplm_novel_lex_gate_in_features(use_mkn_backoff=True, use_rich_lex_gate=False) == 14
    assert cplm_novel_lex_gate_in_features(use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=False) == 15
    assert cplm_novel_lex_gate_in_features(use_mkn_backoff=True, use_rich_lex_gate=True) == 18
    assert cplm_novel_lex_gate_in_features(use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=True) == 21


def test_subword_morphology_csr_builder_invariants() -> None:
    vocab = _build_synthetic_vocab()
    stem, indptr, members = build_subword_morphology_csr(vocab, vocab_size=VOCAB_SIZE, sep_token_id=SEP_ID)
    assert stem.dtype == torch.int16 and stem.shape == (VOCAB_SIZE,)
    assert indptr.dtype == torch.uint16 and members.dtype == torch.uint16
    # Specials and rejected surfaces get -1
    for bad_id in (0, 1, 2, 3, SEP_ID, 40, 41, 42, 43, 44):
        assert int(stem[bad_id].item()) == -1
    # Cousin families share identical non-negative stem IDs
    cfg_stems = {int(stem[i].item()) for i in (20, 21, 22, 23, 24)}
    pfx_stems = {int(stem[i].item()) for i in (30, 31, 32, 33)}
    assert len(cfg_stems) == 1 and next(iter(cfg_stems)) >= 0
    assert len(pfx_stems) == 1 and next(iter(pfx_stems)) >= 0
    assert cfg_stems != pfx_stems
    c_id = next(iter(cfg_stems))
    assert members[int(indptr[c_id]) : int(indptr[c_id + 1])].tolist() == [20, 21, 22, 23, 24]


@pytest.mark.parametrize(
    "arm_name,kwargs",
    [
        ("M1_rich", dict(use_mkn_backoff=True, use_rich_lex_gate=True)),
        ("M3_rich", dict(use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=True)),
        ("H3_skip", dict(use_dirichlet_backoff=True, use_skip_bigram=True)),
        ("S1_morph", dict(use_novel_lexical_mem=False, use_subword_morphology=True)),
        ("SM3_rich_full", dict(use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=True, use_subword_morphology=True)),
    ],
)
def test_simplex_fast_vs_full_and_logit_spikes(arm_name: str, kwargs: dict[str, Any]) -> None:
    torch.manual_seed(123)
    cfg = _make_config(**kwargs)
    model = OrreryForCausalLM(cfg).float().eval()
    assert model.cplm_head is not None
    include_lex = bool(cfg.cplm_use_novel_lexical_mem)
    include_skip = bool(cfg.cplm_use_skip_bigram)
    include_morph = bool(cfg.cplm_use_subword_morphology)
    _attach_test_state(model, include_lex=include_lex, include_skip=include_skip, mkn_scores=bool(cfg.cplm_use_mkn_backoff), include_morph=include_morph)

    # Non-zero gates so every branch actively shifts mass
    with torch.no_grad():
        if model.cplm_head.support_tilt_proj is not None:
            model.cplm_head.support_tilt_proj.weight.fill_(0.05)
            model.cplm_head.support_tilt_proj.bias.fill_(0.35)
        if model.cplm_head.novel_lex_gate_proj is not None:
            model.cplm_head.novel_lex_gate_proj.weight.fill_(0.08)
            model.cplm_head.novel_lex_gate_proj.bias.fill_(2.2)
        if model.cplm_head.morph_gate_proj is not None:
            model.cplm_head.morph_gate_proj.weight.fill_(0.12)
            model.cplm_head.morph_gate_proj.bias.fill_(2.0)

    ids = torch.tensor(
        [
            [SEP_ID, 20, 30, 50, 60, 70, 22, 31, SEP_ID, 50, 60, 21, 70, 80, 33, 96],
            [SEP_ID, 50, 60, 20, 70, 96, 23, 51, 30, 50, 60, 70, 32, 95, 24, 81],
        ],
        dtype=torch.long,
    )
    h = torch.randn((2, ids.shape[1], cfg.hidden_size))
    w = model.lm_head.weight

    lp_full, _ = model.cplm_head.forward_log_probs(h, ids, w)
    mass_err = float((lp_full.double().exp().sum(dim=-1) - 1.0).abs().max().item())
    assert mass_err < 1e-5, f"{arm_name}: simplex error {mass_err}"

    nll_fast, _, _ = model.cplm_head.forward_nll(h, ids, ids[:, 1:], w, use_chunked=False)
    nll_full = -lp_full[:, :-1, :].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    eq_err = float((nll_fast - nll_full).abs().max().item())
    assert eq_err < 1e-5, f"{arm_name}: fast vs full NLL error {eq_err}"

    # Extreme +/-150 logit spikes simplex stress test
    with torch.no_grad():
        w_spike = w.clone()
        w_spike[20] = 150.0
        w_spike[22] = -150.0
        h_spike = torch.ones_like(h)
        lp_sp, _ = model.cplm_head.forward_log_probs(h_spike, ids, w_spike)
        spike_err = float((lp_sp.double().exp().sum(dim=-1) - 1.0).abs().max().item())
        assert math.isfinite(spike_err) and spike_err < 1e-5, f"{arm_name}: spike simplex error {spike_err}"


def test_cross_doc_isolation_causality_and_repeat_invariance() -> None:
    torch.manual_seed(321)
    cfg_full = _make_config(
        use_mkn_backoff=True,
        use_skip_bigram=True,
        use_rich_lex_gate=True,
        use_subword_morphology=True,
    )
    cfg_nomorph = _make_config(
        use_mkn_backoff=True,
        use_skip_bigram=True,
        use_rich_lex_gate=True,
        use_subword_morphology=False,
    )
    m_full = OrreryForCausalLM(cfg_full).float().eval()
    m_nomorph = OrreryForCausalLM(cfg_nomorph).float().eval()
    m_nomorph.load_state_dict(
        {k: v for k, v in m_full.state_dict().items() if not k.startswith("cplm_head.morph_")},
        strict=True,
    )
    assert m_full.cplm_head is not None and m_nomorph.cplm_head is not None
    _attach_test_state(m_full, include_lex=True, include_skip=True, mkn_scores=True, include_morph=True)
    _attach_test_state(m_nomorph, include_lex=True, include_skip=True, mkn_scores=True, include_morph=False)
    with torch.no_grad():
        assert m_full.cplm_head.novel_lex_gate_proj is not None and m_full.cplm_head.morph_gate_proj is not None
        assert m_nomorph.cplm_head.novel_lex_gate_proj is not None
        m_full.cplm_head.novel_lex_gate_proj.bias.fill_(2.5)
        m_nomorph.cplm_head.novel_lex_gate_proj.bias.fill_(2.5)
        m_full.cplm_head.morph_gate_proj.bias.fill_(3.0)

    # Doc A ends with (20 ["config"], 99 [skip trigger for (99, *, 50)->95]) right before SEP_ID!
    ids_a = torch.tensor([[SEP_ID, 30, 50, 20, 99, SEP_ID, 50, 60, 70, 22, 95, 96]], dtype=torch.long)
    ids_b = torch.tensor([[SEP_ID, 100, 101, 102, 103, SEP_ID, 50, 60, 70, 22, 95, 96]], dtype=torch.long)
    h = torch.randn((1, ids_a.shape[1], cfg_full.hidden_size))
    w = m_full.lm_head.weight

    # 1. Exact <|file_sep|> cross-doc isolation (fixed hidden state -> head sees exact Doc B only)
    nll_a, _, _ = m_full.cplm_head.forward_nll(h, ids_a, ids_a[:, 1:], w, use_chunked=False)
    nll_b, _, _ = m_full.cplm_head.forward_nll(h, ids_b, ids_b[:, 1:], w, use_chunked=False)
    doc_b_diff = float((nll_a[:, 5:] - nll_b[:, 5:]).abs().max().item())
    assert doc_b_diff < 1e-6, f"Cross-doc leak into Doc B: {doc_b_diff}"

    # RED control: removing SEP_ID doc boundary causes massive leak from Doc A's (99, *, 50)->95 & stem "config"
    ids_unmasked = ids_a.clone()
    ids_unmasked[0, 5] = 104  # erase <|file_sep|> boundary
    nll_unmasked, _, _ = m_full.cplm_head.forward_nll(h, ids_unmasked, ids_unmasked[:, 1:], w, use_chunked=False)
    red_leak = float((nll_unmasked[:, 6:] - nll_b[:, 6:]).abs().max().item())
    assert red_leak > 0.5, f"RED control expected strong leak when SEP erased, got {red_leak}"

    # 2. Exact 1-step future causality (mutating suffix > q changes prefix <= q by 0.0)
    lp_orig, _ = m_full.cplm_head.forward_log_probs(h, ids_a, w)
    for cut in range(1, ids_a.shape[1]):
        ids_fut = ids_a.clone()
        ids_fut[:, cut:] = (ids_fut[:, cut:] + 13) % (VOCAB_SIZE - 1)
        lp_fut, _ = m_full.cplm_head.forward_log_probs(h, ids_fut, w)
        caus_err = float((lp_orig[:, :cut, :] - lp_fut[:, :cut, :]).abs().max().item())
        assert caus_err == 0.0, f"Future leak at cut={cut}: {caus_err}"

    # 3. Exact 0.0 repeat-token probability perturbation under subword morphology
    lp_m, _ = m_full.cplm_head.forward_log_probs(h, ids_a, w)
    lp_nm, _ = m_nomorph.cplm_head.forward_log_probs(h, ids_a, w)
    # Verify every already-seen token inside the active doc has EXACT 0.0 diff!
    max_repeat_diff = 0.0
    max_novel_cousin_diff = 0.0
    seen_set: set[int] = set()
    for t in range(ids_a.shape[1]):
        tok = int(ids_a[0, t].item())
        if tok == SEP_ID:
            seen_set.clear()
        seen_set.add(tok)
        for v in seen_set:
            d = abs(float(lp_m[0, t, v].item() - lp_nm[0, t, v].item()))
            if d > max_repeat_diff:
                max_repeat_diff = d
        if t == 8:  # Doc B has seen 50,60,70, now cousin 22 after 20 is NOT seen yet (only in Doc A)
            pass
    # In Doc A, at t=3 tok=20 ("config") is seen, so novel cousin 22 ("Ġconfig") gets shifted!
    max_novel_cousin_diff = abs(float(lp_m[0, 3, 22].item() - lp_nm[0, 3, 22].item()))
    assert max_repeat_diff == 0.0, f"Repeat token perturbation must be 0.0, got {max_repeat_diff}"
    assert max_novel_cousin_diff > 1e-4, f"Expected morphology to move novel cousin 22, got {max_novel_cousin_diff}"


def test_two_step_cplm_head_tuning_reduces_loss_with_frozen_trunk() -> None:
    torch.manual_seed(99)
    cfg = _make_config(
        use_mkn_backoff=True,
        use_skip_bigram=True,
        use_rich_lex_gate=True,
        use_subword_morphology=True,
    )
    model = OrreryForCausalLM(cfg).float().train()
    _attach_test_state(model, include_lex=True, include_skip=True, mkn_scores=True, include_morph=True)
    counts = configure_cplm_head(model)
    assert counts["trainable"] > 0

    trunk_before = {
        k: v.detach().clone()
        for k, v in model.named_parameters()
        if not k.startswith("cplm_head.")
    }
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = HybridMuonAdamW(trainable_params, lr=0.05, muon_lr=0.05, weight_decay=0.0)

    # Synthetic cousin-identifier + skip-bigram batch: 20 ("config") -> 22 ("Ġconfig"), 50, 60, 70 -> 96
    batch = torch.tensor(
        [
            [SEP_ID, 20, 22, 50, 60, 70, 96, 30, 32, 20, 23, 50, 60, 70, 96, 31],
            [SEP_ID, 30, 33, 50, 60, 70, 96, 20, 24, 30, 31, 50, 60, 70, 96, 21],
        ],
        dtype=torch.long,
    )
    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=batch, labels=batch)
        loss = out.loss
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0], f"Expected CPLM head tuning to reduce loss, got {losses}"
    max_trunk_diff = max(
        float((v.detach() - trunk_before[k]).abs().max().item())
        for k, v in model.named_parameters()
        if k in trunk_before
    )
    assert max_trunk_diff == 0.0, f"Frozen trunk changed under --tune cplm-head: {max_trunk_diff}"


def test_export_gguf_sidecar_roundtrip_and_fail_closed_guards(tmp_path: Path) -> None:
    vocab = _build_synthetic_vocab()
    tok_dir = tmp_path / "tok"
    _write_tiny_tokenizer(tok_dir, vocab)

    def _save_ckpt(name: str, cfg: OrreryConfig, *, include_lex: bool, include_skip: bool, mkn_scores: bool, include_morph: bool) -> tuple[Path, OrreryForCausalLM]:
        torch.manual_seed(7)
        m = OrreryForCausalLM(cfg).float().eval()
        _attach_test_state(m, include_lex=include_lex, include_skip=include_skip, mkn_scores=mkn_scores, include_morph=include_morph)
        assert m.cplm_head is not None
        with torch.no_grad():
            if m.cplm_head.novel_lex_gate_proj is not None:
                m.cplm_head.novel_lex_gate_proj.weight.normal_(0.0, 0.1)
            if m.cplm_head.morph_gate_proj is not None:
                m.cplm_head.morph_gate_proj.weight.normal_(0.0, 0.1)
                m.cplm_head.morph_gate_proj.bias.fill_(0.5)
        d = tmp_path / name
        m.save_pretrained(str(d), safe_serialization=True)
        for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src_f = tok_dir / fn
            if src_f.is_file():
                shutil.copy2(src_f, d / fn)
        return d, m

    # 1. SM3_rich_full round-trip in csr_v1 (mkn_u16_v1); dense_v1 rejected per Wave-14 lane08 Ranks 2 & 3
    cfg_sm3 = _make_config(use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=True, use_subword_morphology=True)
    ckpt_sm3, m_sm3 = _save_ckpt("ckpt_sm3", cfg_sm3, include_lex=True, include_skip=True, mkn_scores=True, include_morph=True)
    out_g = tmp_path / "sm3_csr_v1.gguf"
    export_orrery_to_gguf(ckpt_sm3, out_g, outtype="f32", write_modelfile=False, cplm_lex_format="csr_v1")
    sc = out_g.with_suffix(out_g.suffix + ".cplm.safetensors")
    tensors, meta, lex_info = load_cplm_lexical_sidecar(sc, expected_vocab_size=VOCAB_SIZE, expected_top_k=8)
    assert meta["orrery_cplm_use_mkn_backoff"] == "1"
    assert meta["orrery_cplm_use_skip_bigram"] == "1"
    assert meta["orrery_cplm_use_rich_lex_gate"] == "1"
    assert meta["orrery_cplm_use_subword_morphology"] == "1"
    assert meta["orrery_cplm_lex_score_encoding"] == SCORE_ENCODING_MKN_U16
    assert tuple(tensors["cplm_head.novel_lex_gate_proj.weight"].shape) == (1, 21)
    assert tuple(tensors["cplm_head.morph_gate_proj.weight"].shape) == (1, 14)
    assert tensors["cplm_head.raw_beta_skip"].dtype == torch.float32
    assert m_sm3.cplm_head is not None
    assert torch.equal(tensors["cplm_head.lex_skip_keys"], m_sm3.cplm_head.lex_skip_keys)
    assert torch.equal(tensors["cplm_head.lex_skip_cnts"], m_sm3.cplm_head.lex_skip_cnts)
    assert torch.equal(tensors["cplm_head.morph_stem_of_tok"], m_sm3.cplm_head.morph_stem_of_tok)
    assert lex_info["uni_cnts_dtype"] == "U16"
    assert lex_info["bi_cnts_dtype"] == "U16"
    assert lex_info["skip_cnts_dtype"] == "U16"
    with pytest.raises(ValueError, match="dense_v1"):
        export_orrery_to_gguf(ckpt_sm3, tmp_path / "sm3_dense_v1.gguf", outtype="f32", write_modelfile=False, cplm_lex_format="dense_v1")

    # Reject csr_u32 under mkn_u16_v1
    with pytest.raises(ValueError, match="mkn_u16_v1"):
        export_orrery_to_gguf(ckpt_sm3, tmp_path / "bad_u32.gguf", outtype="f32", write_modelfile=False, cplm_lex_format="csr_u32")

    # 2. H3_skip round-trip
    cfg_h3 = _make_config(use_dirichlet_backoff=True, use_skip_bigram=True)
    ckpt_h3, _ = _save_ckpt("ckpt_h3", cfg_h3, include_lex=True, include_skip=True, mkn_scores=False, include_morph=False)
    out_h3 = tmp_path / "h3.gguf"
    export_orrery_to_gguf(ckpt_h3, out_h3, outtype="f32", write_modelfile=False, cplm_lex_format="csr_v1")
    t_h3, m_h3, _ = load_cplm_lexical_sidecar(out_h3.with_suffix(out_h3.suffix + ".cplm.safetensors"), expected_vocab_size=VOCAB_SIZE, expected_top_k=8)
    assert m_h3["orrery_cplm_use_dirichlet_backoff"] == "1"
    assert m_h3["orrery_cplm_use_skip_bigram"] == "1"
    assert m_h3["orrery_cplm_lex_score_encoding"] == SCORE_ENCODING_RAW
    assert tuple(t_h3["cplm_head.novel_lex_gate_proj.weight"].shape) == (1, 18)
    assert "cplm_head.raw_skip_tau" in t_h3

    # 3. S1_morph (no lexical table) round-trip
    cfg_s1 = _make_config(use_novel_lexical_mem=False, use_subword_morphology=True)
    ckpt_s1, _ = _save_ckpt("ckpt_s1", cfg_s1, include_lex=False, include_skip=False, mkn_scores=False, include_morph=True)
    out_s1 = tmp_path / "s1.gguf"
    export_orrery_to_gguf(ckpt_s1, out_s1, outtype="f32", write_modelfile=False)
    t_s1, m_s1, _ = load_cplm_lexical_sidecar(out_s1.with_suffix(out_s1.suffix + ".cplm.safetensors"), expected_vocab_size=VOCAB_SIZE)
    assert m_s1["orrery_cplm_use_subword_morphology"] == "1"
    assert "cplm_head.morph_members" in t_s1

    # 4. Fail-closed guards
    for label, pop_key, bad_patch, match in (
        ("missing_skip_keys", "cplm_head.lex_skip_keys", None, "lex_skip_keys"),
        ("missing_beta_skip", "cplm_head.raw_beta_skip", None, "raw_beta_skip"),
        ("missing_morph_members", "cplm_head.morph_members", None, "morph_members"),
        ("bad_gate_width", None, ("cplm_head.novel_lex_gate_proj.weight", torch.zeros((1, 16))), r"\(1, 21\)"),
        ("bad_morph_gate_width", None, ("cplm_head.morph_gate_proj.weight", torch.zeros((1, 12))), r"\(1, 14\)"),
    ):
        bad_d = tmp_path / f"bad_{label}"
        shutil.copytree(ckpt_sm3, bad_d)
        sd = load_file(str(bad_d / "model.safetensors"))
        if pop_key is not None:
            sd.pop(pop_key)
        if bad_patch is not None:
            sd[bad_patch[0]] = bad_patch[1]
        save_file(sd, str(bad_d / "model.safetensors"), metadata={"format": "pt"})
        with pytest.raises(ValueError, match=match):
            export_orrery_to_gguf(bad_d, tmp_path / f"{label}.gguf", outtype="f32", write_modelfile=False)

    # 5. BF16 from_pretrained zero-mmap reload keeps master scalars in FP32
    m_reloaded = OrreryForCausalLM.from_pretrained(str(ckpt_sm3), local_files_only=True, dtype=torch.bfloat16)
    assert m_reloaded.cplm_head is not None
    assert m_reloaded.cplm_head.raw_beta_skip is not None and m_reloaded.cplm_head.raw_beta_skip.dtype == torch.float32
    assert m_reloaded.cplm_head.novel_lex_gate_proj is not None and m_reloaded.cplm_head.novel_lex_gate_proj.weight.dtype == torch.float32
    assert m_reloaded.cplm_head.morph_gate_proj is not None and m_reloaded.cplm_head.morph_gate_proj.weight.dtype == torch.float32
    assert m_reloaded.cplm_head.morph_stem_of_tok.dtype == torch.int16


def test_streaming_mkn_skip_builder_and_3table_delta_zlib_roundtrip() -> None:
    # Build synthetic corpus with valid counts-of-counts n1..n4 > 0
    doc1 = [SEP_ID, 20, 21, 22, 23, 24, 25, 26, 27]
    doc2 = [SEP_ID, 20, 21, 22, 23, 24, 28, 29, 30]
    doc3 = [SEP_ID, 20, 21, 22, 23, 31, 32, 33, 34]
    doc4 = [SEP_ID, 20, 21, 22, 35, 36, 37, 38, 39]
    stream = torch.tensor(doc1 + doc2 + doc3 + doc4, dtype=torch.long)

    bufs, stats = build_cplm_mkn_and_skip_tables(
        iter([stream]),
        vocab_size=VOCAB_SIZE,
        bos_token_id=SEP_ID,
        min_count=2,
        top_k=8,
        use_mkn_backoff=True,
        use_skip_bigram=True,
        mkn_discounts=(0.75, 1.15, 1.35),
    )
    assert stats["score_encoding"] == SCORE_ENCODING_MKN_U16
    assert stats["uni_contexts"] > 0 and stats["bi_contexts"] > 0 and stats["skip_contexts"] > 0

    csr_t, csr_m = encode_lexical_tables_csr(
        uni_keys=bufs["uni_keys"],
        uni_ids=bufs["uni_ids"],
        uni_cnts=bufs["uni_cnts"],
        bi_keys=bufs["bi_keys"],
        bi_ids=bufs["bi_ids"],
        bi_cnts=bufs["bi_cnts"],
        skip_keys=bufs["skip_keys"],
        skip_ids=bufs["skip_ids"],
        skip_cnts=bufs["skip_cnts"],
        vocab_size=VOCAB_SIZE,
        top_k=8,
        score_encoding=SCORE_ENCODING_MKN_U16,
    )
    blob = pack_lexical_csr_delta_zlib(csr_t, csr_m)
    unp_t, unp_m = unpack_lexical_csr_delta_zlib(blob)
    dense_back, info = decode_lexical_tables_csr(unp_t, unp_m, expected_vocab_size=VOCAB_SIZE, expected_top_k=8)
    assert info["score_encoding"] == SCORE_ENCODING_MKN_U16
    assert torch.equal(dense_back["cplm_head.lex_skip_keys"], bufs["skip_keys"])
    assert torch.equal(dense_back["cplm_head.lex_skip_cnts"], bufs["skip_cnts"])


def test_train_lm_build_config_and_validate_fresh_wave13a_flags(tmp_path: Path) -> None:
    from orrery import train_lm

    lex_dir = tmp_path / "lex"
    lex_dir.mkdir()
    tok_dir = tmp_path / "tok"
    _write_tiny_tokenizer(tok_dir, _build_synthetic_vocab())
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    parser = train_lm.build_arg_parser()

    def _base_args(*extra_cli: str) -> Any:
        return parser.parse_args(list(extra_cli))

    # Fresh run wiring all 4 Wave-13A flags
    args_ok = _base_args(
        "--use-cplm-head",
        "--use-cplm-novel-lexical-mem",
        "--cplm-lexical-data-dir", str(lex_dir),
        "--use-cplm-mkn-backoff",
        "--use-cplm-skip-bigram",
        "--use-cplm-rich-lex-gate",
        "--use-cplm-subword-morphology",
        "--cplm-lexical-top-k", "8",
        "--tune", "cplm-head",
    )
    train_lm._validate_run_args(args_ok)
    cfg = train_lm._build_config_from_args(args_ok, tok, "off")
    assert cfg.use_cplm_head is True
    assert cfg.cplm_use_uncertainty_gate is True
    assert cfg.cplm_use_mkn_backoff is True
    assert cfg.cplm_use_skip_bigram is True
    assert cfg.cplm_use_rich_lex_gate is True
    assert cfg.cplm_use_subword_morphology is True

    # Morphology-only fresh run implies use_cplm_head=True and cplm_use_uncertainty_gate=True
    args_morph_only = _base_args("--use-cplm-head", "--use-cplm-subword-morphology", "--tune", "cplm-head")
    train_lm._validate_run_args(args_morph_only)
    cfg_m = train_lm._build_config_from_args(args_morph_only, tok, "off")
    assert cfg_m.use_cplm_head is True and cfg_m.cplm_use_uncertainty_gate is True and cfg_m.cplm_use_subword_morphology is True

    # Mutual exclusion + --no-cplm-induction + missing --use-cplm-novel-lexical-mem checks
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_lm._validate_run_args(_base_args("--use-cplm-novel-lexical-mem", "--cplm-lexical-data-dir", str(lex_dir), "--use-cplm-mkn-backoff", "--use-cplm-dirichlet-backoff"))
    with pytest.raises(ValueError, match="--no-cplm-induction"):
        train_lm._validate_run_args(_base_args("--use-cplm-subword-morphology", "--no-cplm-induction"))
    with pytest.raises(ValueError, match="requires --use-cplm-novel-lexical-mem"):
        train_lm._validate_run_args(_base_args("--use-cplm-mkn-backoff"))
    with pytest.raises(ValueError, match="requires --use-cplm-novel-lexical-mem"):
        train_lm._validate_run_args(_base_args("--use-cplm-skip-bigram"))
    with pytest.raises(ValueError, match="requires --use-cplm-novel-lexical-mem"):
        train_lm._validate_run_args(_base_args("--use-cplm-rich-lex-gate"))


def test_fp32_master_exact_preservation_across_bf16_load_and_enable(tmp_path: Path) -> None:
    non_dyadic_w = 0.123456791
    non_dyadic_b = 0.012345679
    non_dyadic_s = 0.345678912

    cfg = _make_config(use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=True, use_subword_morphology=True)
    torch.manual_seed(17)
    m = OrreryForCausalLM(cfg).float().eval()
    _attach_test_state(m, include_lex=True, include_skip=True, mkn_scores=True, include_morph=True)
    assert m.cplm_head is not None
    with torch.no_grad():
        assert m.cplm_head.support_tilt_proj is not None
        assert m.cplm_head.novel_lex_gate_proj is not None
        assert m.cplm_head.morph_gate_proj is not None
        assert m.cplm_head.raw_beta_skip is not None
        m.cplm_head.support_tilt_proj.weight.fill_(non_dyadic_w)
        m.cplm_head.support_tilt_proj.bias.fill_(non_dyadic_b)
        m.cplm_head.novel_lex_gate_proj.weight.fill_(non_dyadic_w)
        m.cplm_head.novel_lex_gate_proj.bias.fill_(non_dyadic_b)
        m.cplm_head.morph_gate_proj.weight.fill_(non_dyadic_w)
        m.cplm_head.morph_gate_proj.bias.fill_(non_dyadic_b)
        m.cplm_head.raw_beta_skip.fill_(non_dyadic_s)

    orig_w = m.cplm_head.morph_gate_proj.weight.detach().clone()
    orig_b = m.cplm_head.morph_gate_proj.bias.detach().clone()
    orig_s = m.cplm_head.raw_beta_skip.detach().clone()

    ckpt = tmp_path / "ckpt_fp32_master"
    m.save_pretrained(str(ckpt), safe_serialization=True)

    # 1. from_pretrained(..., dtype=torch.bfloat16) must preserve exact 0.0 FP32 values!
    reloaded = OrreryForCausalLM.from_pretrained(str(ckpt), local_files_only=True, dtype=torch.bfloat16)
    rh = reloaded.cplm_head
    assert rh is not None and rh.morph_gate_proj is not None and rh.novel_lex_gate_proj is not None and rh.support_tilt_proj is not None
    assert rh.raw_beta_skip is not None
    assert torch.equal(rh.morph_gate_proj.weight, orig_w)
    assert torch.equal(rh.morph_gate_proj.bias, orig_b)
    assert torch.equal(rh.novel_lex_gate_proj.bias, orig_b)
    assert torch.equal(rh.support_tilt_proj.weight, torch.full_like(rh.support_tilt_proj.weight, non_dyadic_w))
    assert torch.equal(rh.raw_beta_skip, orig_s)

    # 2. enable_cplm_head rebuild on a BF16-trunk model must preserve exact 0.0 FP32 values!
    cfg_nomorph = _make_config(use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=True, use_subword_morphology=False)
    m2 = OrreryForCausalLM(cfg_nomorph).to(dtype=torch.bfloat16).eval()
    _attach_test_state(m2, include_lex=True, include_skip=True, mkn_scores=True, include_morph=False)
    assert m2.cplm_head is not None and m2.cplm_head.novel_lex_gate_proj is not None and m2.cplm_head.raw_beta_skip is not None
    m2.cplm_head.novel_lex_gate_proj.float()
    m2.cplm_head.raw_beta_skip = torch.nn.Parameter(torch.tensor(non_dyadic_s, dtype=torch.float32))
    with torch.no_grad():
        m2.cplm_head.novel_lex_gate_proj.weight.fill_(non_dyadic_w)
        m2.cplm_head.novel_lex_gate_proj.bias.fill_(non_dyadic_b)
    old_lex_w = m2.cplm_head.novel_lex_gate_proj.weight.detach().clone()
    old_beta = m2.cplm_head.raw_beta_skip.detach().clone()
    upgraded = m2.enable_cplm_head(use_subword_morphology=True)
    assert upgraded.novel_lex_gate_proj is not None and upgraded.raw_beta_skip is not None
    assert upgraded.novel_lex_gate_proj.weight.dtype == torch.float32
    assert upgraded.raw_beta_skip.dtype == torch.float32
    assert torch.equal(upgraded.novel_lex_gate_proj.weight, old_lex_w)
    assert torch.equal(upgraded.raw_beta_skip, old_beta)


def test_bounded_json_reader_and_sidecar_export_hardening(tmp_path: Path) -> None:
    from orrery.cplm_lexical import read_json_file_bounded

    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    ok_f = allowed / "ok.json"
    ok_f.write_text('{"a": 1}', encoding="utf-8")
    out_f = outside / "esc.json"
    out_f.write_text('{"b": 2}', encoding="utf-8")
    bad_f = allowed / "bad.json"
    bad_f.write_text('["not", "a", "dict"]', encoding="utf-8")

    assert read_json_file_bounded(ok_f, max_bytes=1024, allowed_root=allowed) == {"a": 1}
    with pytest.raises(ValueError, match=r"outside allowed root|resolves outside"):
        read_json_file_bounded(out_f, max_bytes=1024, allowed_root=allowed)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        read_json_file_bounded(ok_f, max_bytes=2, allowed_root=allowed)
    with pytest.raises(ValueError, match="missing dict 'model'"):
        build_subword_morphology_csr(bad_f, vocab_size=VOCAB_SIZE)

    # Sidecar hardening: omitted morphology flag with stray morph_* tensor must fail closed
    vocab = _build_synthetic_vocab()
    tok_dir = tmp_path / "tok"
    _write_tiny_tokenizer(tok_dir, vocab)
    cfg_s1 = _make_config(use_novel_lexical_mem=False, use_subword_morphology=True)
    m_s1 = OrreryForCausalLM(cfg_s1).float().eval()
    _attach_test_state(m_s1, include_lex=False, include_skip=False, mkn_scores=False, include_morph=True)
    sc_omitted = tmp_path / "omitted.cplm.safetensors"
    sd_s1 = {k: v for k, v in m_s1.state_dict().items() if k.startswith("cplm_head.")}
    save_file(sd_s1, str(sc_omitted), metadata={"format": "pt", "orrery_cplm_use_novel_lexical_mem": "0"})
    with pytest.raises(ValueError, match="unexpected morphology tensors"):
        load_cplm_lexical_sidecar(sc_omitted, expected_vocab_size=VOCAB_SIZE)

    # CSR sidecar with mismatched score_encoding must fail closed (and dense_v1 rejects MKN/skip)
    cfg_d = _make_config(use_novel_lexical_mem=True, use_mkn_backoff=True, use_skip_bigram=True, use_rich_lex_gate=True)
    m_d = OrreryForCausalLM(cfg_d).float().eval()
    _attach_test_state(m_d, include_lex=True, include_skip=True, mkn_scores=True, include_morph=False)
    ckpt_d = tmp_path / "ckpt_d"
    m_d.save_pretrained(str(ckpt_d), safe_serialization=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt_d / fn)
    with pytest.raises(ValueError, match="dense_v1"):
        export_orrery_to_gguf(ckpt_d, tmp_path / "out_d_dense.gguf", outtype="f32", write_modelfile=False, cplm_lex_format="dense_v1")
    out_d = tmp_path / "out_d.gguf"
    export_orrery_to_gguf(ckpt_d, out_d, outtype="f32", write_modelfile=False, cplm_lex_format="csr_v1")
    sc_d = out_d.with_suffix(out_d.suffix + ".cplm.safetensors")
    with safe_open(str(sc_d), framework="pt", device="cpu") as sf:
        bad_meta = dict(sf.metadata() or {})
        bad_sd = {k: sf.get_tensor(k) for k in sf.keys()}
    bad_meta["orrery_cplm_lex_score_encoding"] = SCORE_ENCODING_RAW
    bad_sc_d = tmp_path / "bad_csr_enc.cplm.safetensors"
    save_file(bad_sd, str(bad_sc_d), metadata=bad_meta)
    with pytest.raises(ValueError, match="score_encoding"):
        load_cplm_lexical_sidecar(bad_sc_d, expected_vocab_size=VOCAB_SIZE, expected_top_k=8)

    # export_gguf: stray lex_skip_* rejected even when use_novel_lexical_mem=False; bos_token_id=None succeeds
    cfg_nolex = _make_config(use_novel_lexical_mem=False, use_subword_morphology=True)
    cfg_nolex.bos_token_id = None
    m_nl = OrreryForCausalLM(cfg_nolex).float().eval()
    _attach_test_state(m_nl, include_lex=False, include_skip=False, mkn_scores=False, include_morph=True)
    ckpt_nl = tmp_path / "ckpt_nl"
    m_nl.save_pretrained(str(ckpt_nl), safe_serialization=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt_nl / fn)
    # Valid bos_token_id=None export falls back cleanly to tokenizer bos_token_id
    out_nl = tmp_path / "out_nl.gguf"
    export_orrery_to_gguf(ckpt_nl, out_nl, outtype="f32", write_modelfile=False)
    # Stray lex_skip_keys fails closed even though use_novel_lexical_mem=False
    bad_nl = tmp_path / "ckpt_nl_stray_skip"
    shutil.copytree(ckpt_nl, bad_nl)
    sd_nl = load_file(str(bad_nl / "model.safetensors"))
    sd_nl["cplm_head.lex_skip_keys"] = torch.tensor([1], dtype=torch.int64)
    save_file(sd_nl, str(bad_nl / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="unexpected skip buffer"):
        export_orrery_to_gguf(bad_nl, tmp_path / "bad_nl.gguf", outtype="f32", write_modelfile=False)
    # Non-finite morph_gate_proj.bias fails closed
    bad_mb = tmp_path / "ckpt_nl_nan_mb"
    shutil.copytree(ckpt_nl, bad_mb)
    sd_mb = load_file(str(bad_mb / "model.safetensors"))
    sd_mb["cplm_head.morph_gate_proj.bias"] = torch.tensor([float("nan")], dtype=torch.float32)
    save_file(sd_mb, str(bad_mb / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="non-finite"):
        export_orrery_to_gguf(bad_mb, tmp_path / "bad_mb.gguf", outtype="f32", write_modelfile=False)


def test_extreme_unigram_log_prior_underflow_simplex_guard() -> None:
    torch.manual_seed(55)
    cfg = _make_config(use_novel_lexical_mem=False, use_subword_morphology=True)
    model = OrreryForCausalLM(cfg).float().eval()
    _attach_test_state(model, include_lex=False, include_skip=False, mkn_scores=False, include_morph=True)
    assert model.cplm_head is not None and model.cplm_head.morph_gate_proj is not None
    with torch.no_grad():
        model.cplm_head.morph_gate_proj.bias.fill_(4.0)

    ids = torch.tensor([[SEP_ID, 20, 30, 50, 22, 31, 60]], dtype=torch.long)
    h = torch.randn((1, ids.shape[1], cfg.hidden_size))
    w = model.lm_head.weight

    # Case A: uniform -2000.0 (shifted per-stem -> exact non-underflow transfer)
    with torch.no_grad():
        model.cplm_head.unigram_log_prior.fill_(-2000.0)
    lp_a, _ = model.cplm_head.forward_log_probs(h, ids, w)
    err_a = float((lp_a.double().exp().sum(-1) - 1.0).abs().max().item())
    assert err_a < 1e-5, f"Uniform -2000 log-prior simplex error: {err_a}"

    # Case B: seen token 20 has 0.0, all unseen cousins 21..24 have -2000.0 -> FP64 underflows unseen to 0 -> must conserve mass!
    with torch.no_grad():
        lp_mix = torch.full((VOCAB_SIZE,), -2000.0, dtype=torch.float32)
        lp_mix[20] = 0.0
        model.cplm_head.unigram_log_prior.copy_(lp_mix)
    lp_b, _ = model.cplm_head.forward_log_probs(h, ids, w)
    err_b = float((lp_b.double().exp().sum(-1) - 1.0).abs().max().item())
    assert err_b < 1e-5, f"Mixed 0/-2000 log-prior simplex error: {err_b}"


def test_tile_512_256_consec_sep_and_no_sep_row_equivalence() -> None:
    torch.manual_seed(707)
    cfg_256 = _make_config(
        use_mkn_backoff=True,
        use_skip_bigram=True,
        use_rich_lex_gate=True,
        use_subword_morphology=True,
    )
    cfg_256.max_position_embeddings = 512
    cfg_256.cplm_query_tile_size = 256
    m_256 = OrreryForCausalLM(cfg_256).float().eval()
    _attach_test_state(m_256, include_lex=True, include_skip=True, mkn_scores=True, include_morph=True)
    assert m_256.cplm_head is not None
    with torch.no_grad():
        assert m_256.cplm_head.novel_lex_gate_proj is not None and m_256.cplm_head.morph_gate_proj is not None
        m_256.cplm_head.novel_lex_gate_proj.bias.fill_(1.5)
        m_256.cplm_head.morph_gate_proj.bias.fill_(2.0)

    # Row 0: consecutive SEPs + mixed docs of length 512; Row 1: zero SEPs across entire 512 tokens
    g = torch.Generator().manual_seed(808)
    row_sep = torch.randint(20, 120, (512,), generator=g)
    row_sep[0:4] = SEP_ID
    row_sep[254:258] = SEP_ID
    row_nosep = torch.randint(20, 120, (512,), generator=g)
    ids = torch.stack([row_sep, row_nosep], dim=0)
    h = torch.randn((2, 512, cfg_256.hidden_size))
    w = m_256.lm_head.weight

    lp_t256, _ = m_256.cplm_head.forward_log_probs(h, ids, w)
    m_256.cplm_head.query_tile_size = 512
    lp_t512, _ = m_256.cplm_head.forward_log_probs(h, ids, w)
    tile_diff = float((lp_t256 - lp_t512).abs().max().item())
    assert tile_diff < 1e-6, f"Tile 256 vs 512 mismatch at T=512: {tile_diff}"
    simplex_err = float((lp_t256.double().exp().sum(-1) - 1.0).abs().max().item())
    assert simplex_err < 1e-5, f"T=512 simplex error: {simplex_err}"
    nll_fast, _, _ = m_256.cplm_head.forward_nll(h, ids, ids[:, 1:], w, use_chunked=False)
    nll_full = -lp_t256[:, :-1, :].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert float((nll_fast - nll_full).abs().max().item()) < 1e-5
