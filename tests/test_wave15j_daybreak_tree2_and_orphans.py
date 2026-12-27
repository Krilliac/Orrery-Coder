"""Wave-15J tests: Daybreak O1/O2/O3, D2_routed 128B TREE2 draft gate & CLI, and Orphans #1/#4/#5/#10."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import math
import os
import struct
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from orrery import cplm_lexical, export_gguf, stream_grow_coder, v3_core
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import (
    OrreryForCausalLM,
    _checkpoint_dir_has_fused_keys,
    _load_local_checkpoint_state_dict,
)

_MMAP_CALLS: list[tuple[Any, ...]] = []
_AUDIT_INSTALLED = False
_AUDIT_ACTIVE = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_CALLS.append(args)
        raise RuntimeError(f"mmap.__new__ forbidden in Wave-15J tests: {args!r}")


def _ensure_mmap_audit() -> None:
    global _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_mmap_audit_hook)
        _AUDIT_INSTALLED = True


@pytest.fixture(autouse=True)
def _cpu_only_no_mmap(monkeypatch: pytest.MonkeyPatch):
    global _AUDIT_ACTIVE
    _ensure_mmap_audit()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert not torch.cuda.is_available()
    _MMAP_CALLS.clear()
    _AUDIT_ACTIVE = True
    try:
        yield
        assert len(_MMAP_CALLS) == 0, f"Unexpected mmap.__new__ calls: {_MMAP_CALLS}"
    finally:
        _AUDIT_ACTIVE = False


def _load_module(name: str, rel_path: str) -> Any:
    path = Path(__file__).resolve().parent.parent / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_safetensors_meta(path: Path) -> dict[str, str]:
    raw = path.read_bytes()
    (hdr_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    return dict(header.get("__metadata__", {}))


def _write_minimal_tokenizer(ckpt_dir: Path, vocab_size: int) -> None:
    tokens = {f"t{i}": i for i in range(vocab_size)}
    tokens["<|endoftext|>"] = 0
    tokens["<|bos|>"] = 1
    tok = {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": tokens, "merges": []},
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": True},
            {"id": 1, "content": "<|bos|>", "special": True},
        ],
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")


def _can_symlink_file(tmp_path: Path) -> bool:
    target = tmp_path / "_sym_probe_target"
    link = tmp_path / "_sym_probe_link"
    target.write_bytes(b"x")
    try:
        os.symlink(target, link)
    except OSError:
        return False
    finally:
        if link.is_symlink() or link.exists():
            link.unlink()
        if target.exists():
            target.unlink()
    return True


def _tiny_dense_ckpt(root: Path, *, seed: int = 13) -> Path:
    cfg = OrreryConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_prelude_layers=0,
        num_trunk_layers=1,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        use_loop_cond=False,
        loop_lora_rank=0,
        use_prelude_injection=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        use_value_residual=False,
        embed_norm=False,
        kv_short_conv=0,
        attn_output_gate=False,
        logit_softcap=0.0,
        mtp_steps=0,
        tie_word_embeddings=True,
        num_attention_heads=2,
        num_key_value_heads=1,
        trunk_layer_types=["gqa"],
        max_position_embeddings=32,
    )
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).float().eval()
    src = root / "src_dense"
    model.save_pretrained(src, safe_serialization=True)
    return src


# ---------------------------------------------------------------------------
# O1: stream_grow_coder private snapshot & byte-digest binding
# ---------------------------------------------------------------------------


def test_o1_same_size_restored_mtime_mutation_cannot_poison_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _tiny_dense_ckpt(tmp_path)
    dst = tmp_path / "grown_moe"
    shard = src / "model.safetensors"
    orig_bytes = shard.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    orig_stat = shard.stat()

    orig_source_tensors = stream_grow_coder._source_tensors
    mutated = {"done": False}
    seen_roots: list[Path] = []

    def _mutating_source_tensors(snap_root: Path, stack: Any):
        seen_roots.append(snap_root.resolve())
        assert snap_root.resolve() != src.resolve()
        if not mutated["done"]:
            # Same-size mutation on the live source dir + restored mtime AFTER snapshot capture.
            poisoned = bytearray(orig_bytes)
            poisoned[-1] ^= 0xFF
            assert len(poisoned) == len(orig_bytes)
            shard.write_bytes(bytes(poisoned))
            os.utime(shard, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
            mutated["done"] = True
        return orig_source_tensors(snap_root, stack)

    monkeypatch.setattr(stream_grow_coder, "_source_tensors", _mutating_source_tensors)
    receipt = stream_grow_coder.stream_grow(
        src,
        dst,
        num_experts=2,
        top_k=1,
        enable_engram=False,
        seed=7,
    )
    assert mutated["done"] is True
    assert seen_roots and seen_roots[0] != src.resolve()
    # Snapshot was cleaned up after completion.
    assert list(tmp_path.glob(".orrery-src-snap-*")) == []
    # Recorded SHA-256 MUST equal the snapshot bytes that produced the output, NOT the mutated live file.
    growth = json.loads((dst / "growth.json").read_text(encoding="utf-8"))
    assert growth["source_snapshot_isolated"] is True
    assert growth["source_sha256"]["model.safetensors"] == orig_sha
    assert receipt["source_sha256"]["model.safetensors"] == orig_sha
    mutated_sha = hashlib.sha256(shard.read_bytes()).hexdigest()
    assert mutated_sha != orig_sha


def test_o1_symlink_source_shard_and_cleanup_on_error(tmp_path: Path) -> None:
    if not _can_symlink_file(tmp_path):
        pytest.skip("File symlinks require elevated privilege or Developer Mode on this host")
    src = tmp_path / "sym_src"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"OUTSIDE")
    os.symlink(outside, src / "model.safetensors")
    snap = tmp_path / "snap"
    snap.mkdir()
    with pytest.raises(ValueError, match="symlink/reparse"):
        stream_grow_coder._copy_source_snapshot(src, snap, 1024)


def test_o1_snapshot_rejects_mid_copy_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "race_src"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    shard = src / "model.safetensors"
    shard.write_bytes(b"AAAA")
    snap = tmp_path / "snap"
    snap.mkdir()

    real_fstat = os.fstat
    calls = {"n": 0}

    def _fake_fstat(fd: int):
        st = real_fstat(fd)
        calls["n"] += 1
        # Flip mtime_ns on the second fstat of the shard copy.
        if st.st_size == 4:
            if calls["n"] % 2 == 0:
                return types.SimpleNamespace(
                    st_mode=st.st_mode,
                    st_dev=st.st_dev,
                    st_ino=st.st_ino,
                    st_size=st.st_size,
                    st_mtime_ns=st.st_mtime_ns + 1000,
                    st_ctime_ns=st.st_ctime_ns,
                    st_nlink=st.st_nlink,
                )
        return st

    monkeypatch.setattr(stream_grow_coder.os, "fstat", _fake_fstat)
    with pytest.raises(ValueError, match="changed during snapshot copy"):
        stream_grow_coder._copy_source_snapshot(src, snap, 16)


# ---------------------------------------------------------------------------
# O2: modeling_orrery indexed checkpoint shard confinement
# ---------------------------------------------------------------------------


def test_o2_indexed_symlink_and_traversal_rejected_before_any_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened_paths: list[Path] = []

    class _ForbidSafeOpen:
        def __init__(self, path: str, **kwargs: Any):
            opened_paths.append(Path(path))

        def __enter__(self):
            raise AssertionError(f"safe_open must not be entered for rejected shard: {self.path}")

        def __exit__(self, *exc: Any):
            return False

    fake_st = types.ModuleType("safetensors")
    fake_st.safe_open = _ForbidSafeOpen
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)

    # 1. Traversal ../ shard name rejected in both classifier and loader.
    d_trav = tmp_path / "ckpt_trav"
    d_trav.mkdir()
    (d_trav / "config.json").write_text("{}", encoding="utf-8")
    (d_trav / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.gate_up_proj.weight": "../outside.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe"):
        _checkpoint_dir_has_fused_keys(d_trav)
    with pytest.raises(ValueError, match="Unsafe"):
        _load_local_checkpoint_state_dict(d_trav)
    assert opened_paths == []

    # 2. Intra-checkpoint symlink to outside file rejected in both classifier and loader.
    if not _can_symlink_file(tmp_path):
        pytest.skip("File symlinks require elevated privilege or Developer Mode on this host")
    d_sym = tmp_path / "ckpt_sym"
    d_sym.mkdir()
    (d_sym / "config.json").write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"SECRET_OUTSIDE")
    shard_name = "model-00001.safetensors"
    os.symlink(outside, d_sym / shard_name)
    (d_sym / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.gate_up_proj.weight": shard_name}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink/reparse"):
        _checkpoint_dir_has_fused_keys(d_sym)
    with pytest.raises(ValueError, match="symlink/reparse"):
        _load_local_checkpoint_state_dict(d_sym)
    assert opened_paths == []


def test_o2_valid_local_indexed_shard_loads_cleanly(tmp_path: Path) -> None:
    d_ok = tmp_path / "ckpt_ok"
    d_ok.mkdir()
    (d_ok / "config.json").write_text("{}", encoding="utf-8")
    save_file({"model.layers.0.weight": torch.zeros(2, 2)}, str(d_ok / "model-00001.safetensors"))
    (d_ok / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    assert _checkpoint_dir_has_fused_keys(d_ok) is False
    loaded = _load_local_checkpoint_state_dict(d_ok)
    assert "model.layers.0.weight" in loaded
    assert loaded["model.layers.0.weight"].shape == (2, 2)


# ---------------------------------------------------------------------------
# O3: cplm_lexical strict NPZ/NPY zero-trailing-bytes canonicality
# ---------------------------------------------------------------------------


def _make_richgate_fields(*, fortran: bool = False) -> dict[str, np.ndarray]:
    feat = np.array([[1.0, 0.2, 0.3, 0.0, 1.0, 0.4]], dtype=np.float64)
    if fortran:
        feat = np.asfortranarray(feat)
    return {
        "features": feat,
        "base_p": np.array([0.5], dtype=np.float64),
        "base_outside": np.array([0.2], dtype=np.float64),
        "lex_p_y": np.array([0.4], dtype=np.float64),
        "lex_active_mass": np.array([0.3], dtype=np.float64),
    }


def _pack_npy_with_version(arr: np.ndarray, version: tuple[int, int]) -> bytes:
    bio = io.BytesIO()
    if version == (1, 0):
        np.lib.format.write_array(bio, arr, version=(1, 0), allow_pickle=False)
    elif version == (2, 0):
        np.lib.format.write_array(bio, arr, version=(2, 0), allow_pickle=False)
    elif version == (3, 0):
        hdr = {"descr": np.lib.format.dtype_to_descr(arr.dtype), "fortran_order": bool(arr.flags.f_contiguous and not arr.flags.c_contiguous), "shape": arr.shape}
        hdr_bytes = (repr(hdr) + "\n").encode("utf-8")
        pad = 64 - ((12 + len(hdr_bytes)) % 64)
        if pad < 64:
            hdr_bytes = hdr_bytes[:-1] + (b" " * pad) + b"\n"
        bio.write(b"\x93NUMPY\x03\x00" + struct.pack("<I", len(hdr_bytes)) + hdr_bytes)
        bio.write(arr.tobytes(order="F" if hdr["fortran_order"] else "C"))
    else:
        raise AssertionError(version)
    return bio.getvalue()


def test_o3_rejects_trailing_npy_trailing_zip_prepended_and_comment() -> None:
    fields = _make_richgate_fields()
    clean_buf = io.BytesIO()
    np.savez(clean_buf, **fields)
    clean_zip = clean_buf.getvalue()

    # Baseline clean passes.
    ok = cplm_lexical._parse_richgate_features_bytes(clean_zip, suffix=".npz", label="clean")
    assert ok["features"].shape == (1, 6)

    # 1. Trailing byte after EOCD rejected.
    with pytest.raises(ValueError, match="trailing bytes after EOCD"):
        cplm_lexical._parse_richgate_features_bytes(clean_zip + b"X", suffix=".npz", label="tail_zip")

    # 2. Prepended bytes before first local file header rejected.
    with pytest.raises(ValueError, match="prepended bytes|non-canonical"):
        cplm_lexical._parse_richgate_features_bytes(b"PREPEND" + clean_zip, suffix=".npz", label="prepend_zip")

    # 3. Non-empty ZIP archive comment rejected.
    comment_buf = io.BytesIO()
    with zipfile.ZipFile(comment_buf, "w") as zf:
        zf.comment = b"note"
        for k, v in fields.items():
            m = io.BytesIO()
            np.save(m, v, allow_pickle=False)
            zf.writestr(f"{k}.npy", m.getvalue())
    with pytest.raises(ValueError, match="non-empty comment"):
        cplm_lexical._parse_richgate_features_bytes(comment_buf.getvalue(), suffix=".npz", label="comment_zip")

    # 4. Single trailing byte inside an .npy member rejected.
    member_buf = io.BytesIO()
    with zipfile.ZipFile(member_buf, "w") as zf:
        for k, v in fields.items():
            m = io.BytesIO()
            np.save(m, v, allow_pickle=False)
            payload = m.getvalue() + (b"\x00" if k == "base_p" else b"")
            zf.writestr(f"{k}.npy", payload)
    with pytest.raises(ValueError, match="trailing bytes after NPY payload"):
        cplm_lexical._parse_richgate_features_bytes(member_buf.getvalue(), suffix=".npz", label="tail_npy")


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
@pytest.mark.parametrize("fortran", [False, True])
def test_o3_valid_npy_versions_and_fortran_order_pass(version: tuple[int, int], fortran: bool) -> None:
    fields = _make_richgate_fields(fortran=fortran)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k, v in fields.items():
            zf.writestr(f"{k}.npy", _pack_npy_with_version(v, version))
    parsed = cplm_lexical._parse_richgate_features_bytes(buf.getvalue(), suffix=".npz", label=f"v{version}_{fortran}")
    np.testing.assert_allclose(parsed["features"], fields["features"])
    np.testing.assert_allclose(parsed["base_p"], fields["base_p"])


# ---------------------------------------------------------------------------
# D2_routed 128-byte 2-head TREE2 draft gate & export_gguf integration
# ---------------------------------------------------------------------------


def _synthetic_tree2_dataset(seed: int = 42, n: int = 256) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 16), dtype=np.float64)
    x[:, 0] = 1.0
    x[:, 1] = rng.uniform(0.1, 1.0, size=n)
    x[:, 2] = rng.uniform(0.05, 0.9, size=n)
    x[:, 3] = rng.integers(0, 2, size=n)
    x[:, 4] = x[:, 3] * rng.uniform(0.1, 0.8, size=n)
    x[:, 5] = rng.uniform(0.0, 0.3, size=n)
    x[:, 6] = rng.uniform(0.0, 0.1, size=n)
    x[:, 7] = rng.integers(0, 2, size=n)
    x[:, 8] = x[:, 7] * rng.uniform(0.1, 0.9, size=n)
    x[:, 9] = x[:, 7] * rng.uniform(0.0, 0.3, size=n)
    x[:, 10] = x[:, 7] * rng.integers(0, 2, size=n)
    x[:, 11] = x[:, 7] * rng.integers(0, 2, size=n)
    x[:, 12] = x[:, 10] * rng.uniform(0.0, 1.2, size=n)
    x[:, 13] = x[:, 11] * rng.uniform(0.0, 0.8, size=n)
    x[:, 14] = np.log(0.001 + x[:, 5])
    x[:, 15] = np.log(0.001 + x[:, 8])
    z_ptr = -0.5 + 3.0 * x[:, 4] + 2.0 * x[:, 5] - 1.5 * x[:, 8]
    z_lex = -0.5 + 3.5 * x[:, 8] + 1.5 * x[:, 10] - 2.0 * x[:, 4]
    y_ptr = (rng.random(n) < 1.0 / (1.0 + np.exp(-z_ptr))).astype(np.float64)
    y_lex = (rng.random(n) < 1.0 / (1.0 + np.exp(-z_lex))).astype(np.float64)
    return x, np.column_stack([y_ptr, y_lex])


def test_tree2_extract_fit_validate_and_routed_selection() -> None:
    prefix = [10, 20, 30, 10, 20]
    # uni/bi/skip tables using packed key = (prev << 15) | last; token 30 already seen -> masked out!
    uni = {20: [(30, 5.0), (50, 3.0), (60, 1.0)]}
    bi = {(10 << 15) | 20: [(50, 2.0), (70, 1.0)]}
    skip = {(30 << 15) | 20: [(70, 4.0)]}
    state = cplm_lexical.extract_tree2_draft_16f(
        prefix, uni_successors=uni, bi_successors=bi, skip_successors=skip
    )
    f = state["features"]
    assert f.shape == (16,)
    assert f[0] == 1.0
    assert math.isclose(f[1], 5.0 / 32.0)
    assert f[3] == 1.0  # induction hit (10->20 seen before)
    assert f[7] == 1.0  # lexical hit
    assert f[10] == 1.0  # bigram hit
    assert f[11] == 1.0  # skip hit
    assert math.isclose(f[12], math.log1p(3.0))
    assert math.isclose(f[13], math.log1p(2.0))  # skip mass halved: 4.0 * 0.5 = 2.0
    assert math.isclose(f[14], math.log(0.001 + f[5]))
    assert math.isclose(f[15], math.log(0.001 + f[8]))
    assert state["ptr_ids"][0] == 30  # induction successor after 10 is 30
    assert 30 not in state["lex_ids"]  # seen token masked from lexical
    assert state["lex_ids"][0] == 50  # 3.0 + 2.0 = 5.0 beats 70 (1.0 + 2.0 = 3.0)

    # Fit 128-byte 2-head draft gate.
    x, y = _synthetic_tree2_dataset()
    receipt = cplm_lexical.fit_tree2_draft_gate(
        x, y, target_schema="contextual_richgate_10f_noc3_v1", l2=1e-3
    )
    assert receipt["schema_version"] == "cplm_tree2_draft_gate_2x16_v1"
    assert receipt["expert_order"] == ["pointer", "lexical"]
    assert receipt["param_bytes"] == 128
    assert receipt["stochastic_enabled_default"] is False
    blob = base64.b64decode(receipt["payload_b64"].encode("ascii"), validate=True)
    assert len(blob) == 128
    assert hashlib.sha256(blob).hexdigest() == receipt["payload_sha256"]
    assert cplm_lexical.validate_tree2_draft_gate_receipt(receipt) == receipt

    # Validation rejections.
    for mutate_fn, match in (
        (lambda d: d.update(schema_version="wrong"), "schema_version"),
        (lambda d: d.update(expert_order=["lexical", "pointer"]), "expert_order"),
        (lambda d: d.update(param_bytes=64), "param_bytes"),
        (lambda d: d.update(stochastic_enabled_default=True), "stochastic_enabled_default"),
        (lambda d: d.update(payload_sha256="0" * 64), "payload_sha256 mismatch"),
    ):
        bad = json.loads(json.dumps(receipt))
        mutate_fn(bad)
        with pytest.raises(ValueError, match=match):
            cplm_lexical.validate_tree2_draft_gate_receipt(bad)

    # Construct deterministic routing test gate: lexical head bias=+5, pointer head bias=-5.
    w_lex = np.zeros((2, 16), dtype="<f4")
    w_lex[0, 0] = -5.0
    w_lex[1, 0] = 5.0
    b_lex = w_lex.tobytes()
    g_lex = {
        "schema_version": cplm_lexical.TREE2_DRAFT_GATE_SCHEMA,
        "feature_names": list(cplm_lexical.TREE2_DRAFT_GATE_FEATURES),
        "expert_order": list(cplm_lexical.TREE2_DRAFT_EXPERT_ORDER),
        "target_schema": "contextual_richgate_10f_noc3_v1",
        "param_bytes": 128,
        "payload_b64": base64.b64encode(b_lex).decode("ascii"),
        "payload_sha256": hashlib.sha256(b_lex).hexdigest(),
        "stochastic_enabled_default": False,
    }
    routed_lex = cplm_lexical.score_tree2_routed_draft(
        g_lex, prefix, uni_successors=uni, bi_successors=bi, skip_successors=skip, routed=True
    )
    fixed_ptr = cplm_lexical.score_tree2_routed_draft(
        g_lex, prefix, uni_successors=uni, bi_successors=bi, skip_successors=skip, routed=False
    )
    assert routed_lex["primary_expert"] == "lexical"
    assert routed_lex["root_ids"] == (50, 30)
    assert fixed_ptr["primary_expert"] == "pointer"
    assert fixed_ptr["root_ids"] == (30, 50)

    # Tie-breaking prefers pointer.
    w_tie = np.zeros((2, 16), dtype="<f4")
    b_tie = w_tie.tobytes()
    g_tie = dict(g_lex, payload_b64=base64.b64encode(b_tie).decode("ascii"), payload_sha256=hashlib.sha256(b_tie).hexdigest())
    routed_tie = cplm_lexical.score_tree2_routed_draft(
        g_tie, prefix, uni_successors=uni, bi_successors=bi, skip_successors=skip, routed=True
    )
    assert routed_tie["primary_expert"] == "pointer"
    assert routed_tie["root_ids"] == (30, 50)

    # Stop token suppresses continuation child.
    stop_res = cplm_lexical.score_tree2_routed_draft(
        g_lex, [10, 20, 10], uni_successors={10: [(2, 5.0)]}, routed=True
    )
    assert stop_res["root_ids"][0] == 2
    assert stop_res["child_ids"][0] == -1


def test_tree2_cli_and_export_gguf_envelope(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    x, y = _synthetic_tree2_dataset(seed=7, n=128)
    ds_npz = tmp_path / "tree2_ds.npz"
    np.savez(ds_npz, features=x, labels=y)
    t2_out = tmp_path / "tree2_gate.json"

    rc_fit = cplm_lexical.main([
        "--fit-tree2-draft-gate", str(ds_npz),
        "--tree2-out", str(t2_out),
        "--target-schema", "contextual_richgate_10f_noc3_v1",
        "--root", str(tmp_path),
    ])
    assert rc_fit == 0
    fit_stdout = json.loads(capsys.readouterr().out)
    assert fit_stdout["kind"] == "fit_tree2_draft_gate"
    assert fit_stdout["tree2_draft_gate"]["param_bytes"] == 128

    rc_eval = cplm_lexical.main([
        "--eval-tree2-draft-gate", str(ds_npz),
        "--tree2-in", str(t2_out),
        "--root", str(tmp_path),
    ])
    assert rc_eval == 0
    eval_stdout = json.loads(capsys.readouterr().out)
    assert eval_stdout["kind"] == "eval_tree2_draft_gate"
    assert eval_stdout["param_bytes"] == 128
    assert 0.0 <= eval_stdout["metrics"]["brier_pointer"] <= 1.0
    assert 0.0 <= eval_stdout["metrics"]["brier_lexical"] <= 1.0

    # Envelope omits keys when None, attaches + hashes cleanly when present, stays <= 8192 B.
    t2_doc = json.loads(t2_out.read_text(encoding="utf-8"))
    env_none = json.loads(cplm_lexical.build_cplm_lex_activation_envelope(None))
    assert "tree2_draft_gate" not in env_none
    assert "tree2_draft_sha256" not in env_none

    rg_10f = cplm_lexical.ContextualRichgate10FNoc3(
        weights=(0.1,) * 10, feature_mean=(0.0,) * 9, feature_std=(1.0,) * 9
    ).to_receipt_dict()
    env_both_raw = cplm_lexical.build_cplm_lex_activation_envelope(
        "a" * 64, richgate_10f_noc3_doc=rg_10f, tree2_draft_doc=t2_doc
    )
    assert len(env_both_raw.encode("utf-8")) <= 8192
    env_both = json.loads(env_both_raw)
    canonical_t2 = json.dumps(t2_doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert env_both["tree2_draft_sha256"] == hashlib.sha256(canonical_t2).hexdigest()
    assert env_both["contextual_richgate_10f_noc3"]["schema_version"] == "contextual_richgate_10f_noc3_v1"

    # export_gguf bundles tree2_draft_receipt alongside 10f_noc3 richgate metadata.
    vocab = 32
    cfg = OrreryConfig(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=32,
        num_prelude_layers=0,
        num_trunk_layers=1,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        use_loop_cond=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=0.0,
        mtp_steps=0,
        tie_word_embeddings=True,
        num_attention_heads=2,
        num_key_value_heads=1,
        trunk_layer_types=["gqa"],
        max_position_embeddings=32,
        use_cplm_head=True,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        cplm_use_novel_lexical_mem=True,
        cplm_use_mkn_backoff=True,
        cplm_use_skip_bigram=True,
        cplm_use_rich_lex_gate=True,
        cplm_lexical_top_k=4,
    )
    torch.manual_seed(5)
    model = OrreryForCausalLM(cfg).float().eval()
    # Populate tiny non-empty lexical tables so export_gguf accepts the CPLM sidecar.
    with torch.no_grad():
        head = model.cplm_head
        head.lex_uni_keys = torch.tensor([5], dtype=torch.int32)
        head.lex_uni_ids = torch.tensor([[6, 7, 0, 0]], dtype=torch.int32)
        head.lex_uni_cnts = torch.tensor([[1e-3, 5e-4, 0.0, 0.0]], dtype=torch.float32)
        head.lex_bi_keys = torch.tensor([(4 << 32) | 5], dtype=torch.int64)
        head.lex_bi_ids = torch.tensor([[6, 0, 0, 0]], dtype=torch.int32)
        head.lex_bi_cnts = torch.tensor([[2e-3, 0.0, 0.0, 0.0]], dtype=torch.float32)
        head.lex_skip_keys = torch.tensor([(3 << 32) | 5], dtype=torch.int64)
        head.lex_skip_ids = torch.tensor([[7, 0, 0, 0]], dtype=torch.int32)
        head.lex_skip_cnts = torch.tensor([[8e-4, 0.0, 0.0, 0.0]], dtype=torch.float32)

    ckpt = tmp_path / "cplm_ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)
    _write_minimal_tokenizer(ckpt, vocab)
    rg_path = tmp_path / "rg_10f.json"
    rg_path.write_text(json.dumps(rg_10f), encoding="utf-8")
    out_gguf = tmp_path / "out.gguf"

    res = export_gguf.export_orrery_to_gguf(
        ckpt,
        out_gguf,
        outtype="f32",
        write_modelfile=False,
        cplm_lex_format="csr_v1",
        richgate_receipt=rg_path,
        tree2_draft_receipt=t2_out,
        allowed_root=tmp_path,
    )
    sidecar = Path(res["cplm_sidecar_path"])
    meta = _read_safetensors_meta(sidecar)
    embedded = json.loads(meta["orrery_cplm_lex_receipt_json"])
    assert embedded["tree2_draft_sha256"] == meta["orrery_cplm_tree2_draft_sha256"]
    assert embedded["tree2_draft_gate"]["param_bytes"] == 128
    assert embedded["contextual_richgate_10f_noc3"]["schema_version"] == "contextual_richgate_10f_noc3_v1"
    assert res["cplm_lex_meta"]["tree2_draft_schema"] == "cplm_tree2_draft_gate_2x16_v1"


def test_export_gguf_refuses_tree2_receipt_without_cplm_head(tmp_path: Path) -> None:
    src = _tiny_dense_ckpt(tmp_path)
    _write_minimal_tokenizer(src, 32)
    dummy = tmp_path / "t2.json"
    dummy.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="use_cplm_head=False"):
        export_gguf.export_orrery_to_gguf(
            src,
            tmp_path / "dense.gguf",
            outtype="f32",
            write_modelfile=False,
            tree2_draft_receipt=dummy,
            allowed_root=tmp_path,
        )


# ---------------------------------------------------------------------------
# Orphans #1 & #4: shard_writer.py CLI (publish_generation & find_documents)
# ---------------------------------------------------------------------------


class _MiniTok:
    bos_token_id = None
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = None
    vocab_size = 256
    all_special_ids = [2, 15]
    added_tokens_decoder = {15: types.SimpleNamespace(special=True), 2: types.SimpleNamespace(special=True)}

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return {"<|file_sep|>": 15, "<eos>": 2}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<|file_sep|>": 15, "<eos>": 2}[tok]


def _build_disposable_generation(sw: Any, fam_dir: Path, tok_dir: Path, *, gen_name: str, docs: list[tuple[str, str, str]]) -> str:
    sources = [{
        "name": "src_a",
        "dataset_id": "ds/a",
        "revision": "0" * 40,
        "family": "wiki",
        "licence_url": "https://example.invalid/lic",
        "attribution_text": "test",
    }]
    with sw.FamilyShardWriter(
        fam_dir,
        _MiniTok(),
        tok_dir,
        "wiki",
        sources=sources,
        gate_config_sha256="1" * 64,
        shard_tokens=64,
        val_frac=0.35,
        generation=gen_name,
        min_free_bytes=0,
    ) as w:
        for i, (doc_id, lic, text) in enumerate(docs):
            w.add_document(
                [50 + (i % 50), 51 + (i % 50), 52 + (i % 50), 53 + (i % 50)],
                {"doc_id": doc_id, "source_id": "src_a", "licence": lic, "family": "wiki", "text": text, "pii_redactions": 0},
            )
        m = w.close()
    return str(m["_generation"])


def _install_fake_pyarrow_if_missing(monkeypatch: pytest.MonkeyPatch) -> bool:
    """Install a minimal JSON-backed pyarrow stub when pyarrow is absent in the CPU-only Python312 env."""
    try:
        import pyarrow  # noqa: F401
        return False
    except ModuleNotFoundError:
        pass

    class _FakeTable:
        def __init__(self, columns: dict[str, list[Any]]):
            self._cols = {k: list(v) for k, v in columns.items()}
            self.num_rows = len(next(iter(self._cols.values()), ()))

        def __getitem__(self, key: str) -> list[Any]:
            return self._cols[key]

        def column(self, key: str) -> list[Any]:
            return self._cols[key]

        def slice(self, offset: int = 0, length: int | None = None) -> "_FakeTable":
            end = self.num_rows if length is None else offset + length
            return _FakeTable({k: vals[offset:end] for k, vals in self._cols.items()})

        def filter(self, mask: list[bool]) -> "_FakeTable":
            return _FakeTable({k: [v for v, keep in zip(vals, mask) if keep] for k, vals in self._cols.items()})

        def to_pylist(self) -> list[dict[str, Any]]:
            keys = list(self._cols.keys())
            return [{k: self._cols[k][i] for k in keys} for i in range(self.num_rows)]

    class _FakeWriter:
        def __init__(self, path: str, _schema: Any):
            self._path = Path(path)
            self._cols: dict[str, list[Any]] = {}

        def write_table(self, table: _FakeTable) -> None:
            for k, vals in table._cols.items():
                self._cols.setdefault(k, []).extend(vals)

        def close(self) -> None:
            self._path.write_text(json.dumps(self._cols), encoding="utf-8")

        def __enter__(self) -> "_FakeWriter":
            return self

        def __exit__(self, *exc: Any) -> bool:
            self.close()
            return False

    class _FakeParquetFile:
        def __init__(self, path: str):
            self._cols = json.loads(Path(path).read_text(encoding="utf-8"))
            n = len(next(iter(self._cols.values()), ()))
            self.metadata = types.SimpleNamespace(num_rows=n, num_row_groups=1 if n else 0)

        def iter_batches(self, batch_size: int = 65536) -> Any:
            n = self.metadata.num_rows
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                yield _FakeTable({k: vals[start:end] for k, vals in self._cols.items()})

    pa_mod = types.ModuleType("pyarrow")
    pa_mod.string = lambda: "string"
    pa_mod.int64 = lambda: "int64"
    pa_mod.schema = lambda fields: list(fields)
    pa_mod.table = lambda data, schema=None: _FakeTable(data)
    pa_mod.array = lambda values, type=None: list(values)

    pc_mod = types.ModuleType("pyarrow.compute")
    pc_mod.is_in = lambda col, value_set: [v in value_set for v in col]
    pc_mod.or_ = lambda a, b: [x or y for x, y in zip(a, b)]

    pq_mod = types.ModuleType("pyarrow.parquet")
    pq_mod.ParquetWriter = _FakeWriter
    pq_mod.ParquetFile = _FakeParquetFile
    pq_mod.read_table = lambda path, schema=None: _FakeTable(json.loads(Path(path).read_text(encoding="utf-8")))

    pa_mod.compute = pc_mod
    pa_mod.parquet = pq_mod
    monkeypatch.setitem(sys.modules, "pyarrow", pa_mod)
    monkeypatch.setitem(sys.modules, "pyarrow.compute", pc_mod)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq_mod)
    return True


def test_orphans_1_and_4_shard_writer_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_pyarrow_if_missing(monkeypatch)
    sw = _load_module("shard_writer_w15j", "orrery-zero/factory/v5/shard_writer.py")
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    _write_minimal_tokenizer(tok_dir, 256)
    fam_dir = tmp_path / "wiki"
    fam_dir.mkdir()

    docs_g1 = [(f"doc-{i:03d}", "MIT" if i % 2 == 0 else "Apache-2.0", f"text-{i}") for i in range(20)]
    g1 = _build_disposable_generation(sw, fam_dir, tok_dir, gen_name="gen-001", docs=docs_g1)
    docs_g2 = [(f"doc-{i:03d}", "BSD-3-Clause" if i % 3 == 0 else "MIT", f"text2-{i}") for i in range(20)]
    g2 = _build_disposable_generation(sw, fam_dir, tok_dir, gen_name="gen-002", docs=docs_g2)
    assert sw.current_generation(fam_dir).name == g2

    # Orphan #1: missing --confirm-publish refused.
    with pytest.raises(sw.ShardWriterError, match="confirm-publish"):
        sw.main([
            "--publish-generation", g1,
            "--family-dir", str(fam_dir),
            "--family", "wiki",
            "--expected-current", g2,
            "--allowed-root", str(tmp_path),
        ])

    # Orphan #1: stale --expected-current refused.
    with pytest.raises(sw.ShardWriterError, match="stale CURRENT.json"):
        sw.main([
            "--publish-generation", g1,
            "--family-dir", str(fam_dir),
            "--family", "wiki",
            "--expected-current", "gen-stale",
            "--confirm-publish",
            "--allowed-root", str(tmp_path),
        ])

    # Orphan #1: wrong family refused.
    with pytest.raises(sw.ShardWriterError, match="manifest family"):
        sw.main([
            "--publish-generation", g1,
            "--family-dir", str(fam_dir),
            "--family", "code",
            "--expected-current", g2,
            "--confirm-publish",
            "--allowed-root", str(tmp_path),
        ])

    # Orphan #1: clean rollback to g1 retains g2.
    pub_rc = sw.main([
        "--publish-generation", g1,
        "--family-dir", str(fam_dir),
        "--family", "wiki",
        "--expected-current", g2,
        "--confirm-publish",
        "--allowed-root", str(tmp_path),
    ])
    assert pub_rc == 0
    pub_doc = json.loads(capsys.readouterr().out)
    assert pub_doc["published_generation"] == g1
    assert pub_doc["previous_generation"] == g2
    assert g2 in pub_doc["retained_prior_generations"]
    assert sw.current_generation(fam_dir).name == g1

    # Orphan #4: zero criteria -> empty match, redacted default.
    assert sw.main(["--find-documents", "--family-dir", str(fam_dir), "--family", "wiki", "--allowed-root", str(tmp_path)]) == 0
    zero_doc = json.loads(capsys.readouterr().out)
    assert zero_doc["match_count"] == 0
    assert zero_doc["doc_meta_included"] is False
    assert "documents" not in zero_doc

    # Orphan #4: union of --doc-id and --license, default redacts per-row metadata.
    assert sw.main([
        "--find-documents",
        "--family-dir", str(fam_dir),
        "--family", "wiki",
        "--doc-id", "doc-001",
        "--license", "MIT",
        "--allowed-root", str(tmp_path),
    ]) == 0
    union_doc = json.loads(capsys.readouterr().out)
    assert union_doc["match_count"] == 11  # 10 MIT + doc-001 (Apache-2.0)
    assert union_doc["truncated"] is False
    assert "documents" not in union_doc
    assert union_doc["owning_shards"]

    # Orphan #4: --max-results cap & --include-doc-meta opt-in.
    assert sw.main([
        "--find-documents",
        "--family-dir", str(fam_dir),
        "--family", "wiki",
        "--license", "MIT",
        "--max-results", "3",
        "--include-doc-meta",
        "--allowed-root", str(tmp_path),
    ]) == 0
    capped_doc = json.loads(capsys.readouterr().out)
    assert capped_doc["match_count"] == 3
    assert capped_doc["truncated"] is True
    assert capped_doc["doc_meta_included"] is True
    assert len(capped_doc["documents"]) == 3

    # Orphan #1 & #4: tampered doc_meta sidecar refused.
    g2_val_meta = fam_dir / "generations" / g2 / "val.doc_meta.parquet"
    g2_val_meta.write_bytes(g2_val_meta.read_bytes() + b"TAMPER")
    with pytest.raises(sw.ShardWriterError, match="sha256"):
        sw.main([
            "--publish-generation", g2,
            "--family-dir", str(fam_dir),
            "--family", "wiki",
            "--expected-current", g1,
            "--confirm-publish",
            "--allowed-root", str(tmp_path),
        ])
    with pytest.raises(sw.ShardWriterError, match="sha256"):
        sw.main([
            "--find-documents",
            "--family-dir", str(fam_dir),
            "--family", "wiki",
            "--generation", g2,
            "--license", "MIT",
            "--allowed-root", str(tmp_path),
        ])


# ---------------------------------------------------------------------------
# Orphan #5: plan_dual_node_presets.py --verify-growth-preservation CLI
# ---------------------------------------------------------------------------


def test_orphan_5_plan_dual_node_verify_growth_preservation_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = _load_module("plan_dual_node_presets_w15j", "orrery-zero/sizing/plan_dual_node_presets.py")
    receipt_out = tmp_path / "growth_receipt.json"
    res = planner.main(
        argv=[
            "--verify-growth-preservation",
            "--seed", "91",
            "--allowed-root", str(tmp_path),
            "--tmp-dir", str(tmp_path / "fixtures"),
            "--verification-receipt-out", str(receipt_out),
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads(receipt_out.read_text(encoding="utf-8"))
    assert res == printed == saved
    assert res["passed"] is True
    assert res["preserved_within_1e4"] is True
    assert res["hybrid_refused_by_grow_dense_core"] is True
    assert res["tolerance_limit"] == 1e-4
    assert res["src_dims"]["hidden_size"] == 128
    assert res["dst_dims"]["hidden_size"] == 256
    assert res["seed"] == 91

    # Deliberate continuity regression causes nonzero exit.
    monkeypatch.setattr(
        planner,
        "verify_dense_gqa_growth_preservation",
        lambda **_kw: {
            "max_abs_logit_diff": 0.5,
            "tolerance_limit": 1e-4,
            "preserved_within_1e4": False,
            "passed": False,
            "hybrid_refused_by_grow_dense_core": True,
        },
    )
    with pytest.raises(SystemExit) as exc:
        planner.main(argv=["--verify-growth-preservation"])
    assert exc.value.code == 1


# ---------------------------------------------------------------------------
# Orphan #10: SpanDeltaHead.predict_span & evaluate_span_delta_proposals
# ---------------------------------------------------------------------------


def test_orphan_10_evaluate_span_delta_proposals(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    head = v3_core.SpanDeltaHead(hidden_size=16, delta_rank=8, span_max_len=4).eval()
    h_q = torch.randn(2, 3, 16)
    h_ctx = torch.randn(2, 6, 16)
    kv_mask = torch.tensor([[True, True, True, True, False, False], [True, True, True, True, True, True]])
    q_pos = torch.tensor([1, 3, 3], dtype=torch.long)

    # Disabled mode must NOT invoke predict_span.
    orig_predict = head.predict_span
    called = {"n": 0}

    def _spy(*args: Any, **kwargs: Any):
        called["n"] += 1
        return orig_predict(*args, **kwargs)

    monkeypatch.setattr(head, "predict_span", _spy)
    disabled = v3_core.evaluate_span_delta_proposals(
        head, h_q, h_ctx, kv_mask, q_pos, enable_span_proposals=False
    )
    assert disabled == {"enabled": False, "proposals_evaluated": 0}
    assert called["n"] == 0

    # Enabled mode validates shapes, executes predict_span, and honors causal mask bounds.
    enabled = v3_core.evaluate_span_delta_proposals(
        head,
        h_q,
        h_ctx,
        kv_mask,
        q_pos,
        enable_span_proposals=True,
        target_start_idx=torch.zeros(2, 3, dtype=torch.long),
        target_end_idx=torch.zeros(2, 3, dtype=torch.long),
        target_gate=torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
    )
    assert called["n"] == 1
    assert enabled["enabled"] is True
    assert enabled["proposals_evaluated"] == 6
    assert 0.0 <= enabled["start_match_rate"] <= 1.0
    assert 0.0 <= enabled["end_match_rate"] <= 1.0
    assert 0.0 <= enabled["exact_span_match_rate"] <= 1.0
    assert 0.0 <= enabled["gate_brier"] <= 1.0
    assert 0.0 <= enabled["gate_accuracy"] <= 1.0

    # Empty key buffer rejected.
    with pytest.raises(ValueError, match="Empty batch/query/context"):
        v3_core.evaluate_span_delta_proposals(
            head,
            h_q,
            torch.empty(2, 0, 16),
            torch.empty(2, 0, dtype=torch.bool),
            q_pos,
            enable_span_proposals=True,
        )

    # Query with zero valid causal keys rejected.
    empty_causal_mask = torch.tensor([[False, False, True, True, True, True], [True, True, True, True, True, True]])
    with pytest.raises(ValueError, match="zero valid causal keys"):
        v3_core.evaluate_span_delta_proposals(
            head,
            h_q,
            h_ctx,
            empty_causal_mask,
            torch.tensor([1, 2, 3], dtype=torch.long),
            enable_span_proposals=True,
        )

    # Out-of-bounds q_abs_positions rejected.
    with pytest.raises(ValueError, match="out of bounds"):
        v3_core.evaluate_span_delta_proposals(
            head,
            h_q,
            h_ctx,
            kv_mask,
            torch.tensor([0, 1, 6], dtype=torch.long),
            enable_span_proposals=True,
        )


# ---------------------------------------------------------------------------
# Wave-15J Round-2 Remediation Regression Tests
# ---------------------------------------------------------------------------


def test_r2_stream_grow_rejects_symlink_or_reparse_src_and_cleans_snap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _tiny_dense_ckpt(tmp_path)
    dst = tmp_path / "grown_r2"

    # 1. Always verify reparse-point src rejection before .resolve(strict=True).
    real_lstat = os.lstat

    def _reparse_src_lstat(path: Any):
        st = real_lstat(path)
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(src))):
            return types.SimpleNamespace(
                st_mode=st.st_mode,
                st_dev=st.st_dev,
                st_ino=st.st_ino,
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns,
                st_ctime_ns=st.st_ctime_ns,
                st_nlink=st.st_nlink,
                st_file_attributes=0x0400,
            )
        return st

    monkeypatch.setattr(stream_grow_coder.os, "lstat", _reparse_src_lstat)
    with pytest.raises(ValueError, match="symlink/reparse"):
        stream_grow_coder.stream_grow(src, dst, num_experts=2, top_k=1, enable_engram=False)
    monkeypatch.setattr(stream_grow_coder.os, "lstat", real_lstat)

    # 2. Real symlink src root when OS permits.
    if _can_symlink_file(tmp_path):
        sym_src = tmp_path / "sym_src_root"
        os.symlink(src, sym_src, target_is_directory=True)
        with pytest.raises(ValueError, match="symlink/reparse"):
            stream_grow_coder.stream_grow(sym_src, tmp_path / "grown_sym", num_experts=2, top_k=1, enable_engram=False)

    # 3. Private snapshot dir is cleaned up on error inside _execute_stream_write.
    def _boom_plan(*_a: Any, **_kw: Any):
        raise RuntimeError("injected plan failure")

    monkeypatch.setattr(stream_grow_coder, "_plan", _boom_plan)
    with pytest.raises(RuntimeError, match="injected plan failure"):
        stream_grow_coder.stream_grow(src, tmp_path / "grown_fail", num_experts=2, top_k=1, enable_engram=False)
    assert list(tmp_path.glob(".orrery-src-snap-*")) == []


def test_r2_find_documents_rejects_symlink_or_reparse_current_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_pyarrow_if_missing(monkeypatch)
    sw = _load_module("shard_writer_w15j_r2", "orrery-zero/factory/v5/shard_writer.py")
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    _write_minimal_tokenizer(tok_dir, 256)
    fam_dir = tmp_path / "wiki"
    fam_dir.mkdir()
    docs = [(f"doc-{i:03d}", "MIT", f"t-{i}") for i in range(10)]
    _build_disposable_generation(sw, fam_dir, tok_dir, gen_name="gen-r2", docs=docs)

    ptr_path = fam_dir / sw.POINTER_NAME
    orig_lstat = os.lstat
    orig_open = os.open
    opened_ptr = {"count": 0}

    def _spy_open(path: Any, flags: int, *args: Any):
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(ptr_path))):
            opened_ptr["count"] += 1
        return orig_open(path, flags, *args)

    def _reparse_ptr_lstat(path: Any):
        st = orig_lstat(path)
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(ptr_path))):
            return types.SimpleNamespace(
                st_mode=st.st_mode,
                st_dev=st.st_dev,
                st_ino=st.st_ino,
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns,
                st_ctime_ns=st.st_ctime_ns,
                st_nlink=st.st_nlink,
                st_file_attributes=0x0400,
            )
        return st

    monkeypatch.setattr(sw.os, "open", _spy_open)
    monkeypatch.setattr(sw.os, "lstat", _reparse_ptr_lstat)
    with pytest.raises(sw.ShardWriterError, match="symlink/reparse"):
        sw.main([
            "--find-documents",
            "--family-dir", str(fam_dir),
            "--family", "wiki",
            "--allowed-root", str(tmp_path),
        ])
    assert opened_ptr["count"] == 0
    monkeypatch.setattr(sw.os, "lstat", orig_lstat)

    if _can_symlink_file(tmp_path):
        outside_ptr = tmp_path / "outside_current.json"
        outside_ptr.write_bytes(ptr_path.read_bytes())
        ptr_path.unlink()
        os.symlink(outside_ptr, ptr_path)
        with pytest.raises(sw.ShardWriterError, match="symlink/reparse"):
            sw.main([
                "--find-documents",
                "--family-dir", str(fam_dir),
                "--family", "wiki",
                "--allowed-root", str(tmp_path),
            ])
        assert opened_ptr["count"] == 0


def test_r2_npz_polyglot_gap_and_npy_v3_recursion_error() -> None:
    fields = _make_richgate_fields()
    clean_buf = io.BytesIO()
    with zipfile.ZipFile(clean_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for k, v in fields.items():
            m = io.BytesIO()
            np.save(m, v, allow_pickle=False)
            zf.writestr(f"{k}.npy", m.getvalue())
    clean = clean_buf.getvalue()
    # Inject 8-byte polyglot gap right before central directory and adjust EOCD cd_offset accordingly.
    cd_size, cd_offset = struct.unpack_from("<II", clean, len(clean) - 10)
    gap = b"POLYGLOT"
    gapped = bytearray(clean[:cd_offset] + gap + clean[cd_offset:])
    struct.pack_into("<I", gapped, len(gapped) - 6, cd_offset + len(gap))
    with pytest.raises(ValueError, match="polyglot gap"):
        cplm_lexical._parse_richgate_features_bytes(bytes(gapped), suffix=".npz", label="gap_zip")

    # Deeply nested NPY v3.0 header triggers RecursionError inside ast.literal_eval -> must raise ValueError.
    nested = b"(" * 1500 + b"1" + b")" * 1500
    bad_npy = b"\x93NUMPY\x03\x00" + struct.pack("<I", len(nested)) + nested
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("features.npy", bad_npy)
    with pytest.raises(ValueError, match="malformed NPY v3.0 header"):
        cplm_lexical._parse_richgate_features_bytes(bad_buf.getvalue(), suffix=".npz", label="deep_v3")


def test_r2_plan_dual_node_rejects_escaped_receipt_and_nan_tolerance(tmp_path: Path) -> None:
    planner = _load_module("plan_dual_node_presets_w15j_r2", "orrery-zero/sizing/plan_dual_node_presets.py")
    confined = tmp_path / "allowed"
    confined.mkdir()
    outside_receipt = tmp_path / "outside_receipt.json"
    with pytest.raises(ValueError, match="escapes allowed_root"):
        planner.main(
            argv=[
                "--verify-growth-preservation",
                "--allowed-root", str(confined),
                "--verification-receipt-out", str(outside_receipt),
            ]
        )
    assert not outside_receipt.exists()

    with pytest.raises(ValueError, match="finite and > 0"):
        planner.main(
            argv=[
                "--verify-growth-preservation",
                "--allowed-root", str(confined),
                "--tolerance", "nan",
            ]
        )


def test_p1c_mixed_case_windows_checkpoint_dir_loads_cleanly(tmp_path: Path) -> None:
    d_ok = tmp_path / "ckpt_case"
    d_ok.mkdir()
    (d_ok / "config.json").write_text("{}", encoding="utf-8")
    save_file({"model.layers.0.weight": torch.ones(2, 2)}, str(d_ok / "model-00001.safetensors"))
    (d_ok / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    upper_dir = Path(str(d_ok).upper()) if os.name == "nt" else d_ok
    assert _checkpoint_dir_has_fused_keys(upper_dir) is False
    loaded = _load_local_checkpoint_state_dict(upper_dir)
    assert "model.layers.0.weight" in loaded
    assert torch.equal(loaded["model.layers.0.weight"], torch.ones(2, 2))


def test_p2b_npz_lfh_vs_cd_flag_bits_mismatch_rejected() -> None:
    fields = _make_richgate_fields()
    clean_buf = io.BytesIO()
    with zipfile.ZipFile(clean_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for k, v in fields.items():
            m = io.BytesIO()
            np.save(m, v, allow_pickle=False)
            zf.writestr(f"{k}.npy", m.getvalue())
    tampered = bytearray(clean_buf.getvalue())
    # Flip bit 3 (0x0008) in the 30-byte Local File Header flags field (offset 6) while CD stays 0.
    (orig_flags,) = struct.unpack_from("<H", tampered, 6)
    struct.pack_into("<H", tampered, 6, orig_flags | 0x0008)
    with pytest.raises(ValueError, match="flag_bits mismatch"):
        cplm_lexical._parse_richgate_features_bytes(bytes(tampered), suffix=".npz", label="lfh_mismatch")
