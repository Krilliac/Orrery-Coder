"""Wave-13B CPU-only tests: C3 solo-safe MoE, Lane 03 orphan seams, and pre-realpath lstat hardening."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from orrery import data_pipeline, export_gguf, posttrain_code, posttrain_preferences, train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.cplm_lexical import read_json_file_bounded
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryForCausalLM
from orrery.sparse_adapters import configure_solo_safe_c3


def _tiny_moe_config(**overrides) -> OrreryConfig:
    kw = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        shared_expert_intermediate_size=48,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        trunk_layer_types=["gqa", "gqa"],
        num_experts=3,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.0,
        use_aux_loss_free_router=False,
        logit_softcap=0.0,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    kw.update(overrides)
    return OrreryConfig(**kw)


def _ffn_weight_sha256(model: OrreryForCausalLM) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if ".experts." in name or (".shared_expert." in name and name.endswith(".weight")):
            h.update(name.encode("utf-8"))
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _forced_solo_logits(model: OrreryForCausalLM, input_ids: torch.Tensor, expert_idx: int) -> torch.Tensor:
    blocks = [m for m in model.modules() if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1]
    prev = [(m._active_branch_expert, m._force_active_branch_weight) for m in blocks]
    try:
        for m in blocks:
            m._active_branch_expert = expert_idx
            m._force_active_branch_weight = 0.5
        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits.detach().clone()
    finally:
        for m, (e_idx, f_w) in zip(blocks, prev, strict=True):
            m._active_branch_expert = e_idx
            m._force_active_branch_weight = f_w


def _write_bytelevel_bpe_tokenizer(
    out_dir: Path, *, vocab_size: int = 64, bos_id: int = 1, add_chat_tokens: bool = False
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<pad>": 0, "<bos>": bos_id, "<eos>": 2, "<unk>": 3}
    added: list[dict] = []
    if add_chat_tokens:
        for sp_tok in ("<|im_start|>", "<|im_end|>"):
            tid = len(vocab)
            vocab[sp_tok] = tid
            added.append({"id": tid, "content": sp_tok, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True})
    for ch in pre_tokenizers.ByteLevel.alphabet():
        if ch not in vocab:
            vocab[ch] = len(vocab)
    while len(vocab) < vocab_size:
        idx = len(vocab)
        vocab[f"tok{idx}"] = idx
    # Ensure exact vocab_size if bos_id shifted indices
    if len(vocab) > vocab_size:
        keep_special = {"<pad>": 0, "<bos>": bos_id, "<eos>": 2, "<unk>": 3}
        rebuilt: dict[str, int] = dict(keep_special)
        used = set(keep_special.values())
        nxt = 0
        for ch in pre_tokenizers.ByteLevel.alphabet():
            if ch in rebuilt:
                continue
            while nxt in used:
                nxt += 1
            if nxt >= vocab_size:
                break
            rebuilt[ch] = nxt
            used.add(nxt)
        vocab = rebuilt
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    if added:
        tok.add_special_tokens([entry["content"] for entry in added])
    tok.save(str(out_dir / "tokenizer.json"))
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )


def _find_ops_scripts_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "scripts"
        if (cand / "calibrate_3x1_p4_b3_lex.py").is_file():
            return cand
    return None


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_c3_step0_parity_training_and_exact_forced_solo_invariance():
    torch.manual_seed(7)
    base = OrreryForCausalLM(_tiny_moe_config()).eval()
    c3_cfg = _tiny_moe_config(
        moe_use_domain_posterior_router=True,
        moe_num_domains=3,
        moe_ordinary_shared_adapter_rank=8,
    )
    c3 = OrreryForCausalLM(c3_cfg).eval()
    missing, unexpected = c3.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert all(
        any(
            s in k
            for s in (
                "domain_posterior_proj",
                "router_domain_bias",
                "router_logit_bias",
                "router_log_temp",
                "ordinary_adapter_v",
                "ordinary_adapter_u",
            )
        )
        for k in missing
    )

    ids = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        base_logits = base(input_ids=ids, use_cache=False).logits
        c3_step0_logits = c3(input_ids=ids, use_cache=False).logits
    assert float((c3_step0_logits - base_logits).abs().max().item()) == 0.0

    ffn_sha_before = _ffn_weight_sha256(c3)
    solo_before = {e: _forced_solo_logits(c3, ids, e) for e in (0, 1, 2)}

    counts = configure_solo_safe_c3(c3)
    assert counts["trainable"] > 0
    assert counts["posterior_router"] > 0
    assert counts["ordinary_adapter"] > 0
    trainable_names = {n for n, p in c3.named_parameters() if p.requires_grad}
    assert any(n.endswith(".router.weight") for n in trainable_names)
    assert any("router_domain_bias" in n for n in trainable_names)
    assert any("router_logit_bias" in n for n in trainable_names)
    assert any("router_log_temp" in n for n in trainable_names)
    assert any("ordinary_adapter_v" in n for n in trainable_names)
    assert any("ordinary_adapter_u" in n for n in trainable_names)
    assert not any("domain_posterior_proj" in n for n in trainable_names)
    assert not any(".experts." in n for n in trainable_names)
    assert not any(".shared_expert." in n for n in trainable_names)
    assert not any("embed_tokens" in n for n in trainable_names)

    # Train only C3 params on ordinary dispatch and verify loss drops.
    c3.train()
    opt = torch.optim.AdamW([p for p in c3.parameters() if p.requires_grad], lr=2e-2)
    targets = torch.roll(ids, shifts=-1, dims=1)
    first_loss = None
    last_loss = None
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        out = c3(input_ids=ids, labels=targets, use_cache=False)
        loss = out.loss
        loss.backward()
        opt.step()
        val = float(loss.detach().item())
        if first_loss is None:
            first_loss = val
        last_loss = val
    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss

    c3.eval()
    with torch.no_grad():
        c3_after_logits = c3(input_ids=ids, use_cache=False).logits
    assert float((c3_after_logits - base_logits).abs().max().item()) > 1e-4

    # Exact forced-solo invariance and unchanged FFN weights.
    assert _ffn_weight_sha256(c3) == ffn_sha_before
    for e in (0, 1, 2):
        solo_after = _forced_solo_logits(c3, ids, e)
        assert float((solo_after - solo_before[e]).abs().max().item()) == 0.0


def test_c3_config_validation_and_export_refusal():
    with pytest.raises(ValueError, match="num_experts > 1"):
        _tiny_moe_config(num_experts=1, num_experts_per_tok=1, moe_use_domain_posterior_router=True)
    with pytest.raises(ValueError, match="moe_num_domains >= 2"):
        _tiny_moe_config(moe_use_domain_posterior_router=True, moe_num_domains=1)
    with pytest.raises(ValueError, match=r"\[0, 256\]"):
        _tiny_moe_config(moe_ordinary_shared_adapter_rank=257)
    with pytest.raises(ValueError, match="num_experts > 1"):
        _tiny_moe_config(num_experts=1, num_experts_per_tok=1, moe_ordinary_shared_adapter_rank=8)

    with pytest.raises(ValueError, match="moe_use_domain_posterior_router"):
        export_gguf.check_exportable_config(_tiny_moe_config(moe_use_domain_posterior_router=True))
    with pytest.raises(ValueError, match="moe_ordinary_shared_adapter_rank"):
        export_gguf.check_exportable_config(_tiny_moe_config(moe_ordinary_shared_adapter_rank=8))


def test_c3_bf16_from_pretrained_preserves_fp32_masters(tmp_path: Path):
    torch.manual_seed(11)
    cfg = _tiny_moe_config(
        moe_use_domain_posterior_router=True,
        moe_num_domains=3,
        moe_ordinary_shared_adapter_rank=8,
    )
    model = OrreryForCausalLM(cfg).eval()
    expected: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(
                s in name
                for s in (
                    "domain_posterior_proj",
                    "router_domain_bias",
                    "router_logit_bias",
                    "router_log_temp",
                    "ordinary_adapter_v",
                    "ordinary_adapter_u",
                )
            ):
                param.fill_(1.0001234)
                expected[name] = param.detach().clone().to(dtype=torch.float32)

    ckpt_dir = tmp_path / "c3_ckpt"
    model.save_pretrained(str(ckpt_dir))

    reloaded = OrreryForCausalLM.from_pretrained(str(ckpt_dir), local_files_only=True, dtype=torch.bfloat16)
    named = dict(reloaded.named_parameters())
    assert expected
    for name, exp_val in expected.items():
        got = named[name]
        assert got.dtype == torch.float32, f"{name} lost FP32 master dtype: {got.dtype}"
        assert torch.equal(got.cpu(), exp_val.cpu()), f"{name} was truncated through BF16"


def test_posttrain_preferences_forwards_planner_mode_across_all_modes(monkeypatch: pytest.MonkeyPatch):
    seen_modes: list[str] = []
    real_fn = posttrain_preferences._score_pairs_no_grad_sorted

    def _spy(*args, **kwargs):
        seen_modes.append(str(kwargs.get("planner_mode")))
        return real_fn(*args, **kwargs)

    monkeypatch.setattr(posttrain_preferences, "_score_pairs_no_grad_sorted", _spy)

    tok = SimpleNamespace(pad_token_id=0)
    rows = [
        {
            "chosen": {"input_ids": [1, 4, 5, 2], "labels": [-100, 4, 5, 2]},
            "rejected": {"input_ids": [1, 4, 6, 7, 2], "labels": [-100, 4, 6, 7, 2]},
            "reference": [-8.0, -9.0],
        },
        {
            "chosen": {"input_ids": [1, 8, 9, 10, 2], "labels": [-100, 8, 9, 10, 2]},
            "rejected": {"input_ids": [1, 8, 11, 2], "labels": [-100, 8, 11, 2]},
            "reference": [-9.0, -8.0],
        },
    ]
    model = OrreryForCausalLM(_tiny_moe_config(vocab_size=32, max_position_embeddings=64)).eval()
    for mode in ("legacy", "exact_passes", "exact_padding", "exact_attention"):
        res = posttrain_preferences.evaluate_preferences(
            model,
            tok,
            rows,
            torch.device("cpu"),
            batch_size=2,
            beta=0.1,
            chunk_size=16,
            planner_mode=mode,
        )
        assert "loss" in res
    assert seen_modes == ["legacy", "exact_passes", "exact_padding", "exact_attention"]


def test_data_pipeline_repo_topopack_preserve_vs_dependency(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    _write_bytelevel_bpe_tokenizer(tok_dir, vocab_size=320, bos_id=1, add_chat_tokens=True)

    docs = [
        {"repo_name": "r", "path": "val_a.py", "text": "def val_fn():\n    return 1\n"},
        {"repo_name": "r", "path": "z_consumer.py", "text": "from a_defs import unique_symbol_alpha\nprint(unique_symbol_alpha())\n"},
        {"repo_name": "r", "path": "a_defs.py", "text": "def unique_symbol_alpha():\n    return 42\n"},
    ]
    out_p1 = tmp_path / "p1"
    out_p2 = tmp_path / "p2"
    out_dep = tmp_path / "dep"

    m1 = data_pipeline.prepare_shards(
        out_p1, tok_dir, skip_tokenizer_docs=0, val_docs=1, train_tokens=80,
        dataset_iter=iter(docs), shuffle_seed=None, repo_topopack="preserve",
    )
    m2 = data_pipeline.prepare_shards(
        out_p2, tok_dir, skip_tokenizer_docs=0, val_docs=1, train_tokens=80,
        dataset_iter=iter(docs), shuffle_seed=None, repo_topopack="preserve",
    )
    assert m1["shards"]["train"]["sha256"] == m2["shards"]["train"]["sha256"]
    assert m1["shards"]["val"]["sha256"] == m2["shards"]["val"]["sha256"]
    assert "repo_topopack" not in m1

    m_dep = data_pipeline.prepare_shards(
        out_dep, tok_dir, skip_tokenizer_docs=0, val_docs=1, train_tokens=80,
        dataset_iter=iter(docs), shuffle_seed=None, repo_topopack="dependency", repo_topopack_max_tokens=512,
    )
    # Split isolation: val.bin must stay bit-identical when train uses dependency ordering.
    assert m_dep["shards"]["val"]["sha256"] == m1["shards"]["val"]["sha256"]
    assert m_dep["repo_topopack"]["mode"] == "dependency"
    assert m_dep["repo_topopack"]["repo_order"] == "topological_idf"
    # Dependency packing reorders a_defs.py before z_consumer.py (and inserts <|file_sep|> headers).
    assert m_dep["shards"]["train"]["sha256"] != m1["shards"]["train"]["sha256"]


def test_cplm_lex_top_k_bounds_and_conflicting_bos_export_refusal(tmp_path: Path):
    for bad_k in (0, 257):
        with pytest.raises(ValueError, match=r"\[1, 256\]"):
            _tiny_moe_config(cplm_lexical_top_k=bad_k)
        args = train_lm.build_arg_parser().parse_args(
            [
                "--preset", "tiny",
                "--use-cplm-head",
                "--use-cplm-uncertainty-gate",
                "--use-cplm-novel-lexical-mem",
                "--cplm-lexical-data-dir", str(tmp_path),
                "--cplm-lexical-top-k", str(bad_k),
            ]
        )
        with pytest.raises(ValueError, match=r"256"):
            train_lm._validate_run_args(args)
        class _DummyTok:
            bos_token_id = 1
            eos_token_id = 2
            pad_token_id = 0

            def __len__(self) -> int:
                return 320

        with pytest.raises(ValueError, match=r"\[1, 256\]"):
            train_lm._build_config_from_args(args, _DummyTok(), "off")

    tok_dir = tmp_path / "tok_bos"
    _write_bytelevel_bpe_tokenizer(tok_dir, vocab_size=320, bos_id=1)
    with pytest.raises(ValueError, match="disagrees with config.bos_token_id"):
        export_gguf._load_tokenizer_payload(
            tok_dir,
            vocab_size=320,
            cfg={"use_cplm_head": True, "bos_token_id": 2},
            role="base",
        )


def test_posttrain_code_unified_cplm_attachment_and_solo_safe_c3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tok_dir = tmp_path / "tok"
    _write_bytelevel_bpe_tokenizer(tok_dir, vocab_size=320, bos_id=1, add_chat_tokens=True)
    # Minimal train/val JSONL for posttrain_code.main CLI validation.
    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val.jsonl"
    train_p.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}) + "\n",
        encoding="utf-8",
    )
    val_p.write_text(
        json.dumps({"messages": [{"role": "user", "content": "bye"}, {"role": "assistant", "content": "done"}]}) + "\n",
        encoding="utf-8",
    )

    # Save a tiny base checkpoint (no CPLM) and a CPLM checkpoint with non-default width=32.
    base_dir = tmp_path / "base_ckpt"
    base_cfg = _tiny_moe_config(vocab_size=320, max_position_embeddings=64)
    OrreryForCausalLM(base_cfg).save_pretrained(str(base_dir))
    _write_bytelevel_bpe_tokenizer(base_dir, vocab_size=320, bos_id=1, add_chat_tokens=True)

    cplm32_dir = tmp_path / "cplm32_ckpt"
    cplm32_cfg = _tiny_moe_config(
        vocab_size=320,
        max_position_embeddings=64,
        use_cplm_head=True,
        cplm_dim=32,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        cplm_use_novel_lexical_mem=True,
    )
    OrreryForCausalLM(cplm32_cfg).save_pretrained(str(cplm32_dir))
    _write_bytelevel_bpe_tokenizer(cplm32_dir, vocab_size=320, bos_id=1, add_chat_tokens=True)

    # Intercept right after CPLM attachment (before lexical build / training loop) via sentinel error.
    captured: list[OrreryForCausalLM] = []
    real_from_pretrained = posttrain_code.OrreryForCausalLM.from_pretrained

    class _StopAfterAttach(RuntimeError):
        pass

    def _spy_from_pretrained(*a, **kw):
        m = real_from_pretrained(*a, **kw)
        captured.append(m)
        return m

    def _stop_after_lex(*a, **kw):
        raise _StopAfterAttach()

    monkeypatch.setattr(posttrain_code.OrreryForCausalLM, "from_pretrained", _spy_from_pretrained)
    monkeypatch.setattr(posttrain_code, "set_attention_backend", lambda *a, **kw: (_stop_after_lex()))
    monkeypatch.setattr(
        posttrain_code,
        "read_examples",
        lambda path, tok, *a, **kw: (
            [{"input_ids": [1, 4, 5, 2], "labels": [-100, 4, 5, 2]}],
            {str(path)},
            "0" * 64,
            {"kept": 1},
        ),
    )

    # 1) PMI-only activation on non-CPLM base model attaches CPLM with use_pmi_prior=True.
    captured.clear()
    with pytest.raises(_StopAfterAttach):
        posttrain_code.main(
            [
                "--model", str(base_dir),
                "--tokenizer", str(tok_dir),
                "--train", str(train_p),
                "--validation", str(val_p),
                "--out", str(tmp_path / "out_pmi"),
                "--max-length", "64",
                "--steps", "1",
                "--device", "cpu",
                "--use-cplm-pmi-prior",
            ]
        )
    assert len(captured) == 1
    assert captured[0].cplm_head is not None
    assert captured[0].cplm_head.use_pmi_prior is True

    # 2) Existing head width (cplm_dim=32) preserved when attaching Wave-13A flags without --cplm-dim.
    captured.clear()
    lex_dir = tmp_path / "lex_stub"
    lex_dir.mkdir()
    with pytest.raises(ValueError, match="no \\*\\.bin|does not contain|No uint16|no readable"):
        posttrain_code.main(
            [
                "--model", str(cplm32_dir),
                "--tokenizer", str(tok_dir),
                "--train", str(train_p),
                "--validation", str(val_p),
                "--out", str(tmp_path / "out_w13a"),
                "--max-length", "64",
                "--steps", "1",
                "--device", "cpu",
                "--use-cplm-novel-lexical-mem",
                "--use-cplm-mkn-backoff",
                "--use-cplm-skip-bigram",
                "--use-cplm-rich-lex-gate",
                "--use-cplm-subword-morphology",
                "--cplm-morphology-tokenizer-json", str(tok_dir / "tokenizer.json"),
                "--cplm-lexical-data-dir", str(lex_dir),
            ]
        )
    assert len(captured) == 1
    head = captured[0].cplm_head
    assert head is not None
    assert head.copy_dim == 32
    assert head.use_mkn_backoff is True
    assert head.use_skip_bigram is True
    assert head.use_rich_lex_gate is True
    assert head.use_subword_morphology is True

    # 3) --use-cplm-mkn-backoff and --use-cplm-dirichlet-backoff are mutually exclusive.
    with pytest.raises(ValueError, match="mutually exclusive"):
        posttrain_code.main(
            [
                "--model", str(cplm32_dir),
                "--tokenizer", str(tok_dir),
                "--train", str(train_p),
                "--validation", str(val_p),
                "--out", str(tmp_path / "out_mutex"),
                "--max-length", "64",
                "--steps", "1",
                "--device", "cpu",
                "--use-cplm-mkn-backoff",
                "--use-cplm-dirichlet-backoff",
            ]
        )

    # 4) --tune solo-safe-c3 accepted by CLI parser.
    parsed = posttrain_code.build_parser().parse_args(
        [
            "--model", str(base_dir),
            "--train", str(train_p),
            "--validation", str(val_p),
            "--out", str(tmp_path / "out_c3"),
            "--steps", "1",
            "--tune", "solo-safe-c3",
        ]
    )
    assert parsed.tune == "solo-safe-c3"


def test_calibrate_script_ckpt_resolution_and_dry_run_export_guard(tmp_path: Path):
    scripts_dir = _find_ops_scripts_dir()
    if scripts_dir is None:
        pytest.skip("Ops scripts directory not present adjacent to worktree")
    cal = _load_module_from_path("_cal_w13b", scripts_dir / "calibrate_3x1_p4_b3_lex.py")

    run_dir = tmp_path / "dpo_run"
    (run_dir / "last").mkdir(parents=True)
    (run_dir / "last" / "config.json").write_text("{}", encoding="utf-8")
    assert cal._resolve_checkpoint_dir(run_dir / "final") == (run_dir / "last").resolve()

    (run_dir / "best").mkdir(parents=True)
    (run_dir / "best" / "config.json").write_text("{}", encoding="utf-8")
    assert cal._resolve_checkpoint_dir(run_dir / "final") == (run_dir / "best").resolve()

    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="--export-gguf requires --save-checkpoint"):
        cal.main(
            [
                "--repo-root", str(repo_root),
                "--ckpt", str(run_dir / "best"),
                "--out", str(tmp_path / "out"),
                "--dry-run",
                "--export-gguf", str(tmp_path / "model.gguf"),
            ]
        )
    for bad_k in (0, 257):
        with pytest.raises(ValueError, match=r"\[1, 256\]"):
            cal.main(
                [
                    "--repo-root", str(repo_root),
                    "--ckpt", str(run_dir / "best"),
                    "--out", str(tmp_path / "out"),
                    "--dry-run",
                    "--lexical-top-k", str(bad_k),
                ]
            )


def test_read_json_file_bounded_rejects_reparse_before_realpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    target = real_dir / "data.json"
    target.write_text('{"ok": true}', encoding="utf-8")

    # Happy path works on normal files.
    assert read_json_file_bounded(target, label="test json") == {"ok": True}

    real_lstat = os.lstat
    realpath_called = {"n": 0}
    real_realpath = os.path.realpath

    def _spy_realpath(p):
        realpath_called["n"] += 1
        return real_realpath(p)

    def _fake_lstat(p):
        st = real_lstat(p)
        if Path(p) == real_dir:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_file_attributes=0x400,  # FILE_ATTRIBUTE_REPARSE_POINT
            )
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    monkeypatch.setattr(os.path, "realpath", _spy_realpath)
    with pytest.raises(ValueError, match="reparse point|symlink"):
        read_json_file_bounded(target, label="test json")
    # Must refuse ancestor reparse point BEFORE calling os.path.realpath!
    assert realpath_called["n"] == 0

    # Also verify S_ISLNK ancestor refusal before realpath.
    def _fake_lstat_sym(p):
        st = real_lstat(p)
        if Path(p) == real_dir:
            return SimpleNamespace(
                st_mode=stat.S_IFLNK | 0o777,
                st_file_attributes=0,
            )
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat_sym)
    with pytest.raises(ValueError, match="symlink"):
        read_json_file_bounded(target, label="test json")
    assert realpath_called["n"] == 0


def test_c3_lowprec_sr_bf16_and_ocp_fp8_guards_rank256():
    from orrery.lowprec_training import (
        OrreryFP8Linear,
        apply_sr_bf16_weights,
        convert_to_ocp_fp8_linear,
        is_ocp_fp8_eligible_linear,
        verify_fp32_guards,
    )

    torch.manual_seed(13)
    cfg = _tiny_moe_config(
        hidden_size=256,
        intermediate_size=256,
        shared_expert_intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_trunk_layers=1,
        trunk_layer_types=["gqa"],
        moe_use_domain_posterior_router=True,
        moe_num_domains=3,
        moe_ordinary_shared_adapter_rank=256,
    )
    model = OrreryForCausalLM(cfg).float()
    c3_tags = (
        "domain_posterior_proj",
        "router_domain_bias",
        "router_logit_bias",
        "router_log_temp",
        "ordinary_adapter_v",
        "ordinary_adapter_u",
    )
    for fqn, mod in model.named_modules():
        if any(tag in fqn for tag in ("domain_posterior_proj", "router_domain_bias", "ordinary_adapter")):
            assert not is_ocp_fp8_eligible_linear(mod, fqn, min_dim=256), f"{fqn} must be excluded from FP8"

    report = apply_sr_bf16_weights(model)
    assert report["fp32_guards_ok"] is True
    assert report["converted_modules"] > 0

    for name, param in model.named_parameters():
        if any(tag in name for tag in c3_tags):
            assert param.dtype == torch.float32, f"{name} was downcast to {param.dtype}"

    conv = convert_to_ocp_fp8_linear(model, min_dim=256)
    assert conv > 0
    for fqn, mod in model.named_modules():
        if any(tag in fqn for tag in ("domain_posterior_proj", "router_domain_bias", "ordinary_adapter")):
            assert not isinstance(mod, OrreryFP8Linear), f"{fqn} must not be wrapped in OrreryFP8Linear"

    verify_fp32_guards(model)

    # Sabotage guard: manually downcast ordinary_adapter_u.weight -> verify_fp32_guards MUST raise.
    for name, param in model.named_parameters():
        if name.endswith("ordinary_adapter_u.weight"):
            param.data = param.data.to(dtype=torch.bfloat16)
            break
    with pytest.raises(RuntimeError, match="ordinary_adapter_u"):
        verify_fp32_guards(model)


def test_c3_hybrid_muon_adamw_two_cpu_steps():
    from orrery.muon import HybridMuonAdamW

    torch.manual_seed(17)
    cfg = _tiny_moe_config(
        moe_use_domain_posterior_router=True,
        moe_num_domains=3,
        moe_ordinary_shared_adapter_rank=8,
    )
    model = OrreryForCausalLM(cfg).float()
    ids = torch.randint(0, 64, (2, 16))
    targets = torch.roll(ids, shifts=-1, dims=1)
    ffn_sha_before = _ffn_weight_sha256(model)
    solo_before = {e: _forced_solo_logits(model, ids, e) for e in (0, 1, 2)}

    configure_solo_safe_c3(model)
    opt = HybridMuonAdamW.from_model(model, muon_lr=1e-2, adam_lr=1e-2)
    model.train()
    losses: list[float] = []
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=targets, use_cache=False).loss
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    assert all(torch.isfinite(torch.tensor(losses)).tolist())
    assert _ffn_weight_sha256(model) == ffn_sha_before
    model.eval()
    for e in (0, 1, 2):
        assert float((_forced_solo_logits(model, ids, e) - solo_before[e]).abs().max().item()) == 0.0


def test_cplm_plus_c3_bf16_reload_and_symlink_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(23)
    cfg = _tiny_moe_config(
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        cplm_use_support_tilt=True,
        cplm_use_novel_lexical_mem=True,
        cplm_use_mkn_backoff=True,
        cplm_lexical_top_k=4,
        moe_use_domain_posterior_router=True,
        moe_num_domains=3,
        moe_ordinary_shared_adapter_rank=8,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    assert model.cplm_head is not None
    model.cplm_head.set_lexical_memory(
        uni_keys=torch.tensor([5], dtype=torch.int64),
        uni_ids=torch.tensor([[6, 0, 0, 0]], dtype=torch.int64),
        uni_cnts=torch.tensor([[100, 0, 0, 0]], dtype=torch.int64),
        bi_keys=torch.tensor([10], dtype=torch.int64),
        bi_ids=torch.tensor([[7, 0, 0, 0]], dtype=torch.int64),
        bi_cnts=torch.tensor([[200, 0, 0, 0]], dtype=torch.int64),
    )
    expected: dict[str, torch.Tensor] = {}
    master_tags = (
        "support_tilt_proj",
        "novel_lex_gate_proj",
        "raw_count_gamma",
        "domain_posterior_proj",
        "router_domain_bias",
        "router_logit_bias",
        "router_log_temp",
        "ordinary_adapter_v",
        "ordinary_adapter_u",
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(t in name for t in master_tags):
                param.fill_(1.0001234)
                expected[name] = param.detach().clone().to(dtype=torch.float32)

    ckpt_combo = tmp_path / "cplm_c3_combo"
    model.save_pretrained(str(ckpt_combo))
    reloaded = OrreryForCausalLM.from_pretrained(str(ckpt_combo), local_files_only=True, dtype=torch.bfloat16)
    named = dict(reloaded.named_parameters())
    assert expected
    for name, exp_val in expected.items():
        got = named[name]
        assert got.dtype == torch.float32, f"{name} lost FP32 master dtype: {got.dtype}"
        assert torch.equal(got.cpu(), exp_val.cpu()), f"{name} truncated through BF16"

    # Symlink rejection on standalone C3 checkpoint model.safetensors & model.safetensors.index.json.
    c3_only_dir = tmp_path / "c3_only"
    OrreryForCausalLM(
        _tiny_moe_config(moe_use_domain_posterior_router=True, moe_num_domains=3, moe_ordinary_shared_adapter_rank=8)
    ).save_pretrained(str(c3_only_dir))
    real_lstat = os.lstat

    def _fake_lstat_st(p):
        st = real_lstat(p)
        if Path(p).name == "model.safetensors":
            return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat_st)
    with pytest.raises(ValueError, match="symlink"):
        OrreryForCausalLM.from_pretrained(str(c3_only_dir), local_files_only=True, dtype=torch.bfloat16)

    idx_path = c3_only_dir / "model.safetensors.index.json"
    idx_path.write_text('{"weight_map": {}}', encoding="utf-8")

    def _fake_lstat_idx(p):
        st = real_lstat(p)
        if Path(p).name == "model.safetensors.index.json":
            return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat_idx)
    with pytest.raises(ValueError, match="symlink"):
        OrreryForCausalLM.from_pretrained(str(c3_only_dir), local_files_only=True, dtype=torch.bfloat16)


def test_data_pipeline_topopack_bounded_window_stops_early_and_train_lm_c3_flags(tmp_path: Path):
    tok_dir = tmp_path / "tok"
    _write_bytelevel_bpe_tokenizer(tok_dir, vocab_size=320, bos_id=1)

    with pytest.raises(ValueError, match=">= 64"):
        data_pipeline.prepare_shards(
            tmp_path / "bad_cap", tok_dir, skip_tokenizer_docs=0, val_docs=1, train_tokens=40,
            dataset_iter=iter([]), repo_topopack="dependency", repo_topopack_max_tokens=32,
        )

    consumed = {"n": 0}

    def _gen():
        for i in range(200):
            consumed["n"] += 1
            yield {
                "repo_name": "r",
                "path": f"mod_{i}.py",
                "text": f"def fn_{i}(x):\n    return x + {i}\n" * 3,
            }

    man = data_pipeline.prepare_shards(
        tmp_path / "win_dep",
        tok_dir,
        skip_tokenizer_docs=0,
        val_docs=1,
        train_tokens=120,
        dataset_iter=_gen(),
        shuffle_seed=None,
        repo_topopack="dependency",
        repo_topopack_max_tokens=512,
        repo_topopack_window_docs=4,
    )
    assert man["repo_topopack"]["window_docs"] == 4
    # Must stop cleanly after enough tokens without draining all 200 docs!
    assert consumed["n"] < 50

    # train_lm C3 CLI flags: validate + forward in _build_config_from_args.
    args_ok = train_lm.build_arg_parser().parse_args(
        [
            "--preset", "1b-gguf",
            "--moe-use-domain-posterior-router",
            "--moe-num-domains", "4",
            "--moe-ordinary-shared-adapter-rank", "16",
        ]
    )

    class _DummyTok:
        bos_token_id = 1
        eos_token_id = 2
        pad_token_id = 0

        def __len__(self) -> int:
            return 320

    cfg_ok = train_lm._build_config_from_args(args_ok, _DummyTok(), "off")
    assert cfg_ok.moe_use_domain_posterior_router is True
    assert cfg_ok.moe_num_domains == 4
    assert cfg_ok.moe_ordinary_shared_adapter_rank == 16

    # Dense preset rejects C3 flags cleanly.
    args_dense = train_lm.build_arg_parser().parse_args(
        ["--preset", "tiny", "--moe-use-domain-posterior-router"]
    )
    with pytest.raises(ValueError, match="num_experts > 1"):
        train_lm._build_config_from_args(args_dense, _DummyTok(), "off")

    args_bad_dom = train_lm.build_arg_parser().parse_args(
        ["--preset", "tiny", "--moe-use-domain-posterior-router", "--moe-num-domains", "1"]
    )
    with pytest.raises(ValueError, match="moe-num-domains"):
        train_lm._validate_run_args(args_bad_dom)

    args_bad_rank = train_lm.build_arg_parser().parse_args(
        ["--preset", "tiny", "--moe-ordinary-shared-adapter-rank", "257"]
    )
    with pytest.raises(ValueError, match="moe-ordinary-shared-adapter-rank"):
        train_lm._validate_run_args(args_bad_rank)
