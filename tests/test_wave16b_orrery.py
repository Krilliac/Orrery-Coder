"""Wave-16B tests: StreamingPtZipStore root_pfx confinement, generate_v3_tree_search left-pad seq_mask, and 4 wired Wave-24 orphans."""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import pickle
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from orrery import coder_chat, export_training_core, formats, quality_baseline, update_aware_consolidation, v3_core
from orrery import export_checkpoint_cpu_gguf as cpu_export
from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import compute_tokenizer_sha256
from orrery.export_checkpoint_cpu_gguf import (
    ScopedNoMmapGuard,
    StreamingPtZipStore,
    export_checkpoint_to_cpu_gguf,
    find_latest_checkpoint_metadata,
)
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.muon import HybridMuonAdamW
from orrery.path_confinement import resolve_root_dir

REPO_ROOT = Path(__file__).resolve().parent.parent

_MMAP_EVENTS: list[tuple[Any, ...]] = []
_LIVE_PT_OPENS: list[str] = []
_AUDIT_HOOK_INSTALLED = False


def _ensure_audit_hook() -> None:
    global _AUDIT_HOOK_INSTALLED
    if _AUDIT_HOOK_INSTALLED:
        return

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "mmap.__new__":
            _MMAP_EVENTS.append(args)
        elif event == "open" and args:
            target = str(args[0])
            norm = os.path.normcase(target)
            if "\\orreryruns\\moe\\runs\\" in norm or "/orreryruns/moe/runs/" in norm:
                _LIVE_PT_OPENS.append(target)

    sys.addaudithook(_hook)
    _AUDIT_HOOK_INSTALLED = True


@pytest.fixture(autouse=True)
def _restore_no_mmap_process_wide_flag():
    prev = cpu_export._NO_MMAP_PROCESS_WIDE
    try:
        yield
    finally:
        cpu_export._NO_MMAP_PROCESS_WIDE = prev


@contextmanager
def _zero_mmap_zero_live_guard():
    _ensure_audit_hook()
    m0 = len(_MMAP_EVENTS)
    p0 = len(_LIVE_PT_OPENS)
    with ScopedNoMmapGuard():
        yield
    assert len(_MMAP_EVENTS) == m0, f"Unexpected mmap events: {_MMAP_EVENTS[m0:]}"
    assert len(_LIVE_PT_OPENS) == p0, f"Unexpected live checkpoint opens: {_LIVE_PT_OPENS[p0:]}"


def _write_custom_pt_zip(pt_path: Path, *, step: int = 1, run_id: str = "wave16b_synth") -> Path:
    from torch._utils import _rebuild_tensor_v2  # noqa: PLC0415

    pt_path.parent.mkdir(parents=True, exist_ok=True)

    class _SentinelTensor:
        def __init__(self, sk: str, loc: str, n: int, shape: tuple[int, ...], stride: tuple[int, ...]):
            self.sk = sk
            self.loc = loc
            self.n = n
            self.shape = shape
            self.stride = stride

    class _SentinelStorage:
        def __init__(self, sk: str, loc: str, n: int):
            self.sk = sk
            self.loc = loc
            self.n = n

    class _MetaPickler(pickle.Pickler):
        def persistent_id(self, obj: Any) -> Any:
            if isinstance(obj, _SentinelStorage):
                return ("storage", torch.FloatStorage, obj.sk, obj.loc, obj.n)
            return None

        def reducer_override(self, obj: Any) -> Any:
            if isinstance(obj, _SentinelTensor):
                return (
                    _rebuild_tensor_v2,
                    (_SentinelStorage(obj.sk, obj.loc, obj.n), 0, obj.shape, obj.stride, False, {}),
                )
            return NotImplemented

    payload: dict[str, Any] = {
        "step": step,
        "tokens_seen": 10,
        "tokenizer_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "extra": {"run_id": run_id, "run_config": {}},
        "model_state_dict": {"model.embed_tokens.weight": _SentinelTensor("0", "cpu", 4, (2, 2), (2, 1))},
    }
    buf = io.BytesIO()
    _MetaPickler(buf, protocol=4).dump(payload)
    with zipfile.ZipFile(pt_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
        zf.writestr("archive/data/0", b"\x00" * 16)
    return pt_path


def _write_chat_bytelevel_tokenizer(tok_dir: Path, *, vocab_size: int = 128) -> Path:
    tok_dir.mkdir(parents=True, exist_ok=True)
    special_map: dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>"}
    for tid, tok in (
        (formats.IM_START_ID, formats.IM_START),
        (formats.IM_END_ID, formats.IM_END),
        (15, formats.FILE_SEP),
        (formats.SPECIAL_TOKEN_IDS[formats.TOOL_CALL_OPEN], formats.TOOL_CALL_OPEN),
        (formats.SPECIAL_TOKEN_IDS[formats.TOOL_CALL_CLOSE], formats.TOOL_CALL_CLOSE),
        (formats.SPECIAL_TOKEN_IDS[formats.TOOL_RESPONSE_OPEN], formats.TOOL_RESPONSE_OPEN),
        (formats.SPECIAL_TOKEN_IDS[formats.TOOL_RESPONSE_CLOSE], formats.TOOL_RESPONSE_CLOSE),
    ):
        special_map[tid] = tok
    vocab: dict[str, int] = {}
    added: list[dict[str, Any]] = []
    for tid in range(vocab_size):
        if tid in special_map:
            tok = special_map[tid]
            vocab[tok] = tid
            added.append(
                {
                    "id": tid,
                    "content": tok,
                    "special": True,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                }
            )
        else:
            vocab[f"tok{tid}"] = tid
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>"}),
        encoding="utf-8",
    )
    return tok_dir


def _save_tiny_full_ckpt(root: Path, *, step: int = 5) -> tuple[Path, Path]:
    tok_dir = _write_chat_bytelevel_tokenizer(root / "tokenizer", vocab_size=128)
    tok_sha = compute_tokenizer_sha256(tok_dir)
    cfg = OrreryConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=3,
        num_experts_per_tok=2,
        use_shared_expert=True,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        logit_softcap=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(1602)
    with torch.device("cpu"):
        model = OrreryForCausalLM(cfg)
    raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model_cfg_dict = cfg.to_dict()
    model_cfg_dict["__recorded__"] = True
    payload = {
        "step": step,
        "tokens_seen": 1280,
        "tokenizer_sha256": tok_sha,
        "manifest_sha256": "c" * 64,
        "extra": {
            "run_id": "wave16b_e2e",
            "document_start": {"id": 1, "kind": "bos"},
            "run_config": {"model_config": model_cfg_dict},
        },
        "model_state_dict": raw_sd,
    }
    pt_path = root / "state.step5.pt"
    torch.save(payload, pt_path)
    return pt_path, tok_dir


def _tiny_v3_model(
    *,
    use_span_delta: bool = True,
    use_mental_compiler: bool = True,
) -> OrreryForCausalLM:
    cfg = OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["full_attention", "full_attention"],
        tie_word_embeddings=True,
        use_delta_head=use_span_delta,
        use_span_delta=use_span_delta,
        delta_rank=8,
        span_max_len=8,
        use_mental_compiler=use_mental_compiler,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    return OrreryForCausalLM(cfg).float().eval()


# --------------------------------------------------------------------------------------
# 1. StreamingPtZipStore root_pfx confinement (direct guard + all 3 callers)
# --------------------------------------------------------------------------------------


def test_streaming_pt_zip_store_root_pfx_rejects_before_lstat_and_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "root_dir"
    allowed.mkdir()
    sibling = tmp_path / "root_dir_evil"
    sibling.mkdir()
    inside_pt = _write_custom_pt_zip(allowed / "state.step1.pt", step=1)
    sibling_pt = _write_custom_pt_zip(sibling / "state.step2.pt", step=2)

    root_real, root_pfx, _rn, _rpn = resolve_root_dir(allowed)

    calls = {"lstat": 0, "open": 0, "abspath": 0}
    orig_lstat = os.lstat
    orig_open = os.open
    orig_abspath = os.path.abspath

    def _spy_abspath(path: Any) -> str:
        calls["abspath"] += 1
        return orig_abspath(path)

    def _spy_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        calls["lstat"] += 1
        return orig_lstat(path, *args, **kwargs)

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        calls["open"] += 1
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(cpu_export.os.path, "abspath", _spy_abspath)
    monkeypatch.setattr(cpu_export.os, "lstat", _spy_lstat)
    monkeypatch.setattr(cpu_export.os, "open", _spy_open)

    # Empty and non-str root_pfx
    for bad_pfx in ("", 123, None):
        if bad_pfx is None:
            continue
        with pytest.raises(ValueError, match="Invalid root_pfx"):
            StreamingPtZipStore(inside_pt, root_pfx=bad_pfx)  # type: ignore[arg-type]

    # Escaping path and prefix-sibling bypass (with root_pfx lacking trailing separator)
    traversal_pt = allowed / ".." / "root_dir_evil" / "state.step2.pt"
    for bad_path, pfx in (
        (sibling_pt, root_pfx),
        (sibling_pt, root_real),  # prefix-sibling bypass without trailing sep
        (traversal_pt, root_pfx),
    ):
        with pytest.raises(ValueError, match="escapes allowed_root") as exc_info:
            StreamingPtZipStore(bad_path, root_pfx=pfx)
        msg = str(exc_info.value)
        assert bad_path.name in msg
        assert str(tmp_path) not in msg

    assert calls["lstat"] == 0
    assert calls["open"] == 0
    assert calls["abspath"] >= 2

    # Valid path under both sep-terminated and non-sep-terminated root_pfx succeeds
    with _zero_mmap_zero_live_guard():
        with StreamingPtZipStore(inside_pt, root_pfx=root_pfx) as st1:
            assert st1.step == 1
        with StreamingPtZipStore(inside_pt, root_pfx=root_real) as st2:
            assert st2.step == 1
    assert calls["lstat"] == 2
    assert calls["open"] == 2


def test_all_three_streaming_pt_zip_store_callers_pass_root_pfx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "export_root"
    run_dir = root / "run1"
    run_dir.mkdir(parents=True)
    pt_path, tok_dir = _save_tiny_full_ckpt(run_dir, step=5)
    root_real, root_pfx, _rn, _rpn = resolve_root_dir(root)

    seen_root_pfxs: list[tuple[str, str | None]] = []
    orig_init = StreamingPtZipStore.__init__

    def _spy_init(self: StreamingPtZipStore, pt: Path | str, *, expected_stat: Any = None, root_pfx: str | None = None):
        seen_root_pfxs.append((os.fspath(pt), root_pfx))
        return orig_init(self, pt, expected_stat=expected_stat, root_pfx=root_pfx)

    monkeypatch.setattr(StreamingPtZipStore, "__init__", _spy_init)

    with _zero_mmap_zero_live_guard():
        # Caller 1: find_latest_checkpoint_metadata
        meta = find_latest_checkpoint_metadata(run_dir, allowed_root=root)
        assert meta["step"] == 5

        # Caller 2: export_checkpoint_to_cpu_gguf
        out_gguf = root / "out" / "tiny.gguf"
        receipt = export_checkpoint_to_cpu_gguf(
            pt_path,
            tok_dir,
            out_gguf,
            allowed_root=root,
        )
        assert receipt["step"] == 5
        assert out_gguf.is_file()

        # Caller 3: export_training_core.main (--stream-no-mmap)
        out_hf = root / "hf_export"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "export_training_core",
                "--state", str(pt_path),
                "--tokenizer", str(tok_dir),
                "--out", str(out_hf),
                "--allowed-root", str(root),
                "--stream-no-mmap",
            ],
        )
        export_training_core.main()
        stdout = capsys.readouterr().out
        assert json.loads(stdout)["step"] == 5
        assert (out_hf / "model.safetensors").is_file()

    assert len(seen_root_pfxs) == 3
    for pt_arg, pfx in seen_root_pfxs:
        assert pfx == root_pfx
        assert pt_arg.startswith(root_pfx)
        assert os.path.normcase(pfx).startswith(os.path.normcase(root_real))


# --------------------------------------------------------------------------------------
# 2. generate_v3_tree_search k > 1 branch propagates left-padded attention_mask into seq_mask
# --------------------------------------------------------------------------------------


def test_generate_v3_tree_search_k2_propagates_left_pad_attention_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_v3_model(use_span_delta=True, use_mental_compiler=True)
    ids = torch.tensor([[0, 0, 5, 6], [1, 5, 6, 7]], dtype=torch.long)
    left_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)

    captured: list[tuple[torch.Tensor, torch.Tensor]] = []
    orig_eval = model.delta_head.evaluate_proposals

    def _spy_eval(
        q_hidden: torch.Tensor,
        kv_hidden: torch.Tensor,
        kv_mask: torch.Tensor,
        q_positions: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        captured.append((kv_mask.detach().clone(), q_positions.detach().clone()))
        return orig_eval(q_hidden, kv_hidden, kv_mask, q_positions, **kwargs)

    monkeypatch.setattr(model.delta_head, "evaluate_proposals", _spy_eval)

    with _zero_mmap_zero_live_guard():
        out_batch, det = v3_core.generate_v3_tree_search(
            model,
            ids,
            attention_mask=left_mask,
            k=2,
            max_new_tokens=2,
            branch_horizon=4,
            return_details=True,
            enable_span_proposals=True,
        )

    assert out_batch.shape[0] == 2
    assert out_batch.shape[1] >= ids.shape[1]
    assert det["span_proposals"]["enabled"] is True
    assert len(captured) == 1
    kv_mask_seen, q_pos_seen = captured[0]
    assert kv_mask_seen.shape == out_batch.shape
    # Left-pad positions on row 0 MUST be False; valid prompt + generated MUST be True
    assert not kv_mask_seen[0, 0].item()
    assert not kv_mask_seen[0, 1].item()
    assert bool(kv_mask_seen[0, 2:4].all().item())
    row0_gen = det["rows"][0]["generated"]
    row1_gen = det["rows"][1]["generated"]
    assert bool(kv_mask_seen[0, 4 : 4 + row0_gen].all().item())
    assert not bool(kv_mask_seen[0, 4 + row0_gen :].any().item())
    assert bool(kv_mask_seen[1, : 4 + row1_gen].all().item())
    assert not bool(kv_mask_seen[1, 4 + row1_gen :].any().item())
    # Left-pad query positions 0 and 1 must never be evaluated
    assert int(q_pos_seen.min().item()) == 2
    assert int(q_pos_seen.max().item()) == out_batch.shape[1] - 1


def test_generate_v3_tree_search_k2_heterogeneous_lengths_mask_both_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_v3_model(use_span_delta=True, use_mental_compiler=True)
    ids = torch.tensor([[0, 0, 5, 6], [1, 5, 6, 7]], dtype=torch.long)
    left_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)

    gen_calls = {"n": 0}

    def _fake_generate(*_args: Any, input_ids: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        gen_calls["n"] += 1
        # Row 0 generates 1 token + EOS (2 total); Row 1 generates 1 token and stops at EOS immediately (1 total)
        if int(input_ids[0, 0].item()) == 0:
            return torch.cat([input_ids, torch.tensor([[9, 2]], dtype=torch.long)], dim=1)
        return torch.cat([input_ids, torch.tensor([[2]], dtype=torch.long)], dim=1)

    monkeypatch.setattr(model, "generate", _fake_generate)

    captured_mask: list[torch.Tensor] = []
    orig_eval = model.delta_head.evaluate_proposals

    def _spy_eval(
        q_hidden: torch.Tensor,
        kv_hidden: torch.Tensor,
        kv_mask: torch.Tensor,
        q_positions: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        captured_mask.append(kv_mask.detach().clone())
        return orig_eval(q_hidden, kv_hidden, kv_mask, q_positions, **kwargs)

    monkeypatch.setattr(model.delta_head, "evaluate_proposals", _spy_eval)

    with _zero_mmap_zero_live_guard():
        out_batch, _det = v3_core.generate_v3_tree_search(
            model,
            ids,
            attention_mask=left_mask,
            k=2,
            max_new_tokens=3,
            eos_token_id=2,
            pad_token_id=0,
            return_details=True,
            enable_span_proposals=True,
        )

    assert gen_calls["n"] >= 2
    assert out_batch.shape == (2, 6)
    expected_mask = torch.tensor(
        [
            [False, False, True, True, True, True],
            [True, True, True, True, True, False],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(captured_mask[0], expected_mask)


# --------------------------------------------------------------------------------------
# 3. Four newly wired Wave-24 zero-prod-caller orrery/*.py orphans
# --------------------------------------------------------------------------------------


def test_wave24_orphan_1_split_generation_dir_wired_in_quality_baseline(tmp_path: Path) -> None:
    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    # Legacy manifest (no generation_dir) still builds anchor cleanly
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    heldout_py = legacy_dir / "heldout_python.jsonl"
    heldout_py.write_text(json.dumps({"text": "def f(): return 1\n", "path": "a.py", "repo": "r1"}) + "\n", encoding="utf-8")
    legacy_manifest = {
        "document_format": f"{formats.FILE_SEP}path\ntext",
        "languages": ["python"],
        "heldout_files": {"heldout_python.jsonl": "heldout_python.jsonl"},
        "heldout_files_sha256": {"heldout_python.jsonl": _sha256(heldout_py)},
    }
    (legacy_dir / "manifest.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")
    with _zero_mmap_zero_live_guard():
        res_legacy = quality_baseline.build_anchor(legacy_dir / "manifest.json", tmp_path / "out_legacy", chars_per_language=10)
    assert res_legacy["n_docs"] == 1

    # Immutable generation snapshot manifest resolves through split_generation_dir
    gen_name = "gen-" + "a" * 32
    snap_root = tmp_path / "snap"
    gen_dir = snap_root / gen_name
    (gen_dir / "train").mkdir(parents=True)
    (gen_dir / "heldout").mkdir(parents=True)
    (gen_dir / "train" / "python.jsonl").write_text("", encoding="utf-8")
    (gen_dir / "heldout" / "python.jsonl").write_text("", encoding="utf-8")
    clean_file = gen_dir / "heldout" / "heldout_clean.jsonl"
    clean_file.write_text("", encoding="utf-8")
    snap_heldout = gen_dir / "heldout_python.jsonl"
    snap_heldout.write_text(json.dumps({"text": "def g(): return 2\n", "path": "b.py", "repo": "r2"}) + "\n", encoding="utf-8")
    snap_manifest = {
        "generation_dir": gen_name,
        "document_format": f"{formats.FILE_SEP}path\ntext",
        "languages": ["python"],
        "heldout_files": {"heldout_python.jsonl": "heldout_python.jsonl"},
        "heldout_files_sha256": {"heldout_python.jsonl": _sha256(snap_heldout)},
    }
    (gen_dir / "split_manifest.json").write_text(json.dumps(snap_manifest), encoding="utf-8")
    top_manifest = snap_root / "manifest.json"
    top_manifest.write_text(json.dumps(snap_manifest), encoding="utf-8")
    with _zero_mmap_zero_live_guard():
        res_snap = quality_baseline.build_anchor(top_manifest, tmp_path / "out_snap", chars_per_language=10)
    assert res_snap["n_docs"] == 1

    # Invalid generation_dir name fails closed
    bad_manifest = snap_root / "bad_manifest.json"
    bad_manifest.write_text(json.dumps({**snap_manifest, "generation_dir": "../escape"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid split generation name"):
        quality_baseline.build_anchor(bad_manifest, tmp_path / "out_bad", chars_per_language=10)

    # Unsafe split generation entry error contains only basename (no raw host path)
    clean_file.unlink()
    clean_file.mkdir()
    with pytest.raises(ValueError, match="unsafe split generation entry: heldout_clean.jsonl") as exc_entry:
        quality_baseline.build_anchor(top_manifest, tmp_path / "out_bad_entry", chars_per_language=10)
    assert str(tmp_path) not in str(exc_entry.value)
    clean_file.rmdir()
    clean_file.write_text("", encoding="utf-8")

    # Held-out file escaping shard root fails closed
    esc_manifest = legacy_dir / "esc_manifest.json"
    esc_manifest.write_text(
        json.dumps(
            {
                **legacy_manifest,
                "heldout_files": {"heldout_python.jsonl": "heldout_python.jsonl"},
            }
        ),
        encoding="utf-8",
    )
    orig_hfp = quality_baseline.heldout_file_path
    try:
        quality_baseline.heldout_file_path = lambda _sd, _m, _ln: tmp_path / "outside.jsonl"  # type: ignore[assignment]
        with pytest.raises(ValueError, match="held-out file escapes shard root"):
            quality_baseline.build_anchor(esc_manifest, tmp_path / "out_esc", chars_per_language=10)
    finally:
        quality_baseline.heldout_file_path = orig_hfp

    # Symlink/reparse held-out file fails closed via os.lstat before hashing/opening
    import stat as _stat

    real_st = os.lstat(heldout_py)

    class _SymlinkStat:
        def __getattr__(self, name: str) -> Any:
            if name == "st_mode":
                return _stat.S_IFLNK | 0o777
            return getattr(real_st, name)

    orig_lstat = quality_baseline.os.lstat
    try:
        quality_baseline.os.lstat = lambda p: _SymlinkStat() if Path(p) == heldout_py else orig_lstat(p)  # type: ignore[assignment]
        with pytest.raises(ValueError, match="unsafe held-out file entry"):
            quality_baseline.build_anchor(legacy_dir / "manifest.json", tmp_path / "out_lnk", chars_per_language=10)
    finally:
        quality_baseline.os.lstat = orig_lstat


def test_wave24_orphan_2_generate_v3_wired_in_coder_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import PreTrainedTokenizerFast

    tok_dir = _write_chat_bytelevel_tokenizer(tmp_path / "tok", vocab_size=128)
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True)
    model = _tiny_v3_model(use_span_delta=False, use_mental_compiler=True)
    model.config.vocab_size = 128
    model.resize_token_embeddings(128, mean_resizing=False)

    called: list[dict[str, Any]] = []
    orig_v3 = model.generate_v3

    def _spy_v3(input_ids: torch.LongTensor, attention_mask: torch.Tensor | None = None, *, k: int = 4, **kw: Any):
        called.append({"k": k, "shape": tuple(input_ids.shape), "has_mask": attention_mask is not None})
        return orig_v3(input_ids, attention_mask=attention_mask, k=k, **kw)

    monkeypatch.setattr(model, "generate_v3", _spy_v3)

    with _zero_mmap_zero_live_guard():
        answers = coder_chat.generate_responses(
            model,
            tok,
            ["hi"],
            device="cpu",
            max_new_tokens=2,
            v3_tree_search=True,
            v3_k=2,
        )
    assert len(answers) == 1
    assert called == [{"k": 2, "shape": called[0]["shape"], "has_mask": True}]

    with pytest.raises(ValueError, match="at most one"):
        coder_chat.generate_responses(
            model, tok, ["hi"], device="cpu", max_new_tokens=2, mtp_speculative=True, v3_tree_search=True
        )
    with pytest.raises(ValueError, match="--v3-k must be >= 1"):
        coder_chat.generate_responses(
            model, tok, ["hi"], device="cpu", max_new_tokens=2, v3_tree_search=True, v3_k=0
        )


def test_wave24_orphan_3_sr_weight_update_wired_in_muon(monkeypatch: pytest.MonkeyPatch) -> None:
    import orrery.lowprec_training as lpt

    calls: list[dict[str, Any]] = []
    orig_sr = lpt.sr_weight_update_

    def _spy_sr(param: torch.Tensor, delta_fp32: torch.Tensor, **kwargs: Any) -> None:
        calls.append({"dtype": param.dtype, "cautious_wd": kwargs.get("cautious_wd"), "lr": kwargs.get("lr")})
        return orig_sr(param, delta_fp32, **kwargs)

    monkeypatch.setattr(lpt, "sr_weight_update_", _spy_sr)

    torch.manual_seed(7)
    p = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    p_ref = p.detach().float().clone()
    orth = torch.randn(8, 8, dtype=torch.float32)

    opt = HybridMuonAdamW([p], lr=0.1, weight_decay=0.01, cautious_wd=False)
    with _zero_mmap_zero_live_guard():
        opt._sr_apply_muon_update_(p, orth, lr=0.1, scale=1.0, wd=0.01)

    expected = p_ref * (1.0 - 0.1 * 0.01) - 0.1 * orth
    assert len(calls) == 1
    assert calls[0]["dtype"] == torch.bfloat16
    assert calls[0]["cautious_wd"] is False
    # Unbiased BF16 stochastic rounding should land close to exact FP32 update
    assert torch.allclose(p.detach().float(), expected, atol=0.05, rtol=0.05)


def test_wave24_orphan_4_consolidate_episodes_wired_in_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "cons_root"
    root.mkdir()
    src_code = "def add(a, b):\n    return a + b\n"
    test_src = "def test_add():\n    assert add(1, 2) == 3\n"
    test_sha = hashlib.sha256(test_src.encode("utf-8")).hexdigest()
    ep_obj = {
        "episode_id": "ep-16b",
        "failure_class": "test_failure",
        "prompt": "Fix add()",
        "failed_attempt": "def add(a, b):\n    return a - b\n",
        "error_signal": "AssertionError: -1 != 3",
        "delta_diagnosis": "wrong operator",
        "repaired_attempt": src_code,
        "task_test_command": "pytest -q test_add.py",
        "task_test_files": {"test_add.py": test_sha},
        "task_test_sources": {"test_add.py": test_src},
        "task_editable_paths": ["add.py"],
        "repaired_files_after": {"add.py": src_code},
        "verification": {
            "command": "pytest -q test_add.py",
            "exit_code": 0,
            "tests_executed": 1,
            "tests_failed": 0,
            "stdout_summary": "1 passed",
            "test_files_after": {"test_add.py": test_sha},
        },
    }
    ep_file = root / "episodes.jsonl"
    ep_file.write_text(json.dumps(ep_obj) + "\n", encoding="utf-8")
    out_jsonl = root / "out" / "consolidated.jsonl"
    ledger = root / "out" / "ledger.jsonl"

    with _zero_mmap_zero_live_guard():
        rc = update_aware_consolidation.main(
            [
                "--audit-episodes", str(ep_file),
                "--allowed-root", str(root),
                "--consolidate-out", str(out_jsonl),
                "--ledger-path", str(ledger),
            ]
        )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["accepted"] == 1
    assert summary["rejected"] == 0
    assert summary["out_jsonl"] == "out/consolidated.jsonl"
    assert summary["ledger_path"] == "out/ledger.jsonl"
    assert str(root) not in summary["out_jsonl"]
    assert out_jsonl.is_file() and ledger.is_file()

    # Escaping --consolidate-out is refused
    rc_esc = update_aware_consolidation.main(
        [
            "--audit-episodes", str(ep_file),
            "--allowed-root", str(root),
            "--consolidate-out", str(tmp_path / "outside.jsonl"),
            "--ledger-path", str(ledger),
        ]
    )
    assert rc_esc == 2
    err = capsys.readouterr().err
    assert "escapes allowed_root" in err
    assert str(tmp_path) not in err

    # Providing only one of the pair exits with argparse error
    with pytest.raises(SystemExit):
        update_aware_consolidation.main(
            [
                "--audit-episodes", str(ep_file),
                "--allowed-root", str(root),
                "--consolidate-out", str(out_jsonl),
            ]
        )

    # Identical --consolidate-out and --ledger-path refused in both CLI and direct call
    rc_same = update_aware_consolidation.main(
        [
            "--audit-episodes", str(ep_file),
            "--allowed-root", str(root),
            "--consolidate-out", str(out_jsonl),
            "--ledger-path", str(out_jsonl),
        ]
    )
    assert rc_same == 2
    assert "must be distinct files" in capsys.readouterr().err

    with pytest.raises(ValueError, match="must be distinct files"):
        update_aware_consolidation.consolidate_episodes(
            [], out_jsonl=out_jsonl, ledger_path=out_jsonl
        )

    # Direct consolidate_episodes root_pfx rejects escaping & prefix-sibling paths
    root_real, root_pfx, _rn, _rpn = resolve_root_dir(root)
    sibling_dir = tmp_path / "cons_root_evil"
    with pytest.raises(ValueError, match="escapes allowed_root"):
        update_aware_consolidation.consolidate_episodes(
            [], out_jsonl=sibling_dir / "o.jsonl", ledger_path=ledger, root_pfx=root_pfx
        )
    with pytest.raises(ValueError, match="escapes allowed_root"):
        update_aware_consolidation.consolidate_episodes(
            [], out_jsonl=sibling_dir / "o.jsonl", ledger_path=ledger, root_pfx=root_real
        )

    # Leak redaction: validate_episode & ledger never echo matched secret/token characters
    fake_tok = "ghp_" + "Z" * 24
    leak_ep = {
        **ep_obj,
        "episode_id": "ep-leak",
        "error_signal": f"auth failed with {fake_tok}",
    }
    leak_file = root / "leak_episodes.jsonl"
    leak_file.write_text(json.dumps(leak_ep) + "\n", encoding="utf-8")
    leak_out = root / "out" / "leak_out.jsonl"
    leak_led = root / "out" / "leak_led.jsonl"
    rc_leak = update_aware_consolidation.main(
        [
            "--audit-episodes", str(leak_file),
            "--allowed-root", str(root),
            "--consolidate-out", str(leak_out),
            "--ledger-path", str(leak_led),
        ]
    )
    assert rc_leak == 0
    leak_summary_txt = capsys.readouterr().out
    leak_summary = json.loads(leak_summary_txt)
    assert leak_summary["rejected"] == 1
    assert leak_summary["rejection_reasons"] == {"secret_or_personal_path_detected": 1}
    assert "ghp_" not in leak_summary_txt
    assert "ghp_" not in leak_led.read_text(encoding="utf-8")

    # Symlink/reparse existing target refused by consolidate_episodes before opening
    import stat as _stat

    real_out_st = os.lstat(out_jsonl)

    class _LnkStat:
        def __getattr__(self, name: str) -> Any:
            if name == "st_mode":
                return _stat.S_IFLNK | 0o777
            return getattr(real_out_st, name)

    orig_uac_lstat = update_aware_consolidation.os.lstat
    try:
        update_aware_consolidation.os.lstat = lambda p: _LnkStat() if Path(p) == out_jsonl else orig_uac_lstat(p)  # type: ignore[assignment]
        with pytest.raises(ValueError, match="symlink/reparse"):
            update_aware_consolidation.consolidate_episodes(
                [], out_jsonl=out_jsonl, ledger_path=ledger, root_pfx=root_pfx
            )
    finally:
        update_aware_consolidation.os.lstat = orig_uac_lstat


def test_wave24_orphans_have_production_callers_in_ast() -> None:
    targets = {
        ("orrery/quality_baseline.py", "split_generation_dir"),
        ("orrery/coder_chat.py", "generate_v3"),
        ("orrery/muon.py", "sr_weight_update_"),
        ("orrery/update_aware_consolidation.py", "consolidate_episodes"),
    }
    for rel, sym in targets:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        call_count = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if (isinstance(fn, ast.Name) and fn.id == sym) or (
                    isinstance(fn, ast.Attribute) and fn.attr == sym
                ):
                    call_count += 1
        assert call_count >= 1, f"{rel}:{sym} has no AST call site in production code"
