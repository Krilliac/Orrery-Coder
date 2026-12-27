"""Wave-15L verification suite for Krilliac/Orrery-Coder.

Covers:
- Part A: All 5 Wave-24 lane01 Daybreak fixes
  (O-CPLM-GUARD-COVERAGE, O-FIND-DOCS-BOUND, O-GROWTH-TEMP-ROOT, O-ZIP-LFH-PARITY, O-PREFIX-BOUND)
- Part B: 96 B cplm_tree2_budget_controller_v1 & multi-file <|file_sep|> (ID 15) L7_decl_12f repo carry
- Part C: orrery/cplm_turnkey.py zero-mmap .cplm.safetensors companion pipeline
- Part D: All 4 Wave-24 lane07 Wave-8 AST orphans
  (document_languages, disable_fast_inference, GhArchiveRepoCreatedProvider, iter_line_rule_removals)

CPU-only, zero-mmap enforced via fixture-scoped sys.addaudithook("mmap.__new__").
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import math
import os
import stat
import struct
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

_MMAP_ATTEMPTS = 0
_AUDIT_ACTIVE = False


def _block_mmap(event: str, _args: tuple[Any, ...]) -> None:
    global _MMAP_ATTEMPTS
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_ATTEMPTS += 1
        raise RuntimeError("mmap is strictly forbidden in test_wave15l")


sys.addaudithook(_block_mmap)


@pytest.fixture(autouse=True)
def _scoped_mmap_guard() -> Any:
    global _AUDIT_ACTIVE
    before = _MMAP_ATTEMPTS
    prev = _AUDIT_ACTIVE
    _AUDIT_ACTIVE = True
    try:
        yield
        assert _MMAP_ATTEMPTS == before, f"mmap attempted during test: {_MMAP_ATTEMPTS - before}"
    finally:
        _AUDIT_ACTIVE = prev


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery import cplm_lexical, cplm_turnkey, eval_val_by_lang, export_gguf  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    OrreryConfig,
    OrreryForCausalLM,
    _open_confined_regular_fd,
    _read_confined_bounded_bytes,
)


def _load_mod(name: str, rel_path: str) -> Any:
    full = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(full))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_strict_npz(arrays: dict[str, np.ndarray], *, compression: int = zipfile.ZIP_STORED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=compression) as zf:
        for key, arr in sorted(arrays.items()):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.asarray(arr), allow_pickle=False)
            zf.writestr(f"{key}.npy", member.getvalue())
    return buf.getvalue()


def _synthetic_budget_dataset(n: int = 128, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    p9 = np.column_stack([np.ones(n), rng.uniform(0.0, 1.0, size=(n, 8))])
    s3 = np.column_stack([np.ones(n), rng.uniform(0.0, 1.0, size=(n, 2))])
    c9 = np.column_stack([np.ones(n), rng.uniform(0.0, 1.0, size=(n, 8))])
    g_a = (p9[:, 1] + 0.5 * p9[:, 3] > 0.7).astype(np.float64)
    g_b = ((1.0 - g_a) * (rng.uniform(0.0, 1.0, size=n) > 0.5)).astype(np.float64)
    g_c = (g_a * (c9[:, 1] > 0.45)).astype(np.float64)
    s_a = np.clip(0.15 + 0.7 * p9[:, 1], 0.01, 0.99)
    s_b = (1.0 - s_a) * np.clip(0.2 + 0.5 * s3[:, 1], 0.01, 0.99)
    s_c = s_a * np.clip(0.1 + 0.6 * c9[:, 1], 0.01, 0.99)
    return {
        "primary_9f": p9,
        "sibling_3f": s3,
        "child_primary_9f": c9,
        "greedy_hits": np.column_stack([g_a, g_b, g_c]),
        "stochastic_hits": np.column_stack([s_a, s_b, s_c]),
        "present_mask": np.ones((n, 3), dtype=np.float64),
    }


def _synthetic_richgate_10f_data(n: int = 96, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    feats = np.column_stack([np.ones(n), rng.uniform(0.0, 1.0, size=(n, 9))])
    base_p = rng.uniform(0.05, 0.6, size=n)
    base_out = rng.uniform(0.1, 0.4, size=n)
    lex_p = rng.uniform(0.05, 0.9, size=n)
    active = np.ones(n, dtype=np.float64)
    novel = np.ones(n, dtype=np.float64)
    nbytes = np.full(n, 3.0, dtype=np.float64)
    return {
        "features": feats,
        "base_p": base_p,
        "base_outside": base_out,
        "lex_p_y": lex_p,
        "lex_active_mass": active,
        "base_novel": novel,
        "token_bytes": nbytes,
    }


def _synthetic_tree2_data(n: int = 96, seed: int = 19) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n), rng.uniform(0.0, 1.0, size=(n, 15))])
    y = np.column_stack([
        (x[:, 5] + 0.3 * x[:, 3] > 0.6).astype(np.float64),
        (x[:, 8] + 0.3 * x[:, 10] > 0.6).astype(np.float64),
    ])
    return x, y


# ---------------------------------------------------------------------------
# Part A: Wave-24 lane01 Daybreak fixes
# ---------------------------------------------------------------------------

def test_a1_cplm_guard_coverage_rejects_links_and_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    cfg = ckpt / "config.json"
    cfg.write_text(json.dumps({"cplm_use_novel_lexical_mem": True}), encoding="utf-8")

    # Happy path reads cleanly through confined fd
    raw = _read_confined_bounded_bytes(ckpt, "config.json", label="test config", max_bytes=1024)
    assert json.loads(raw)["cplm_use_novel_lexical_mem"] is True

    # Byte cap enforcement
    with pytest.raises(ValueError, match="exceeds cap"):
        _read_confined_bounded_bytes(ckpt, "config.json", label="test config", max_bytes=8)

    # Traversal rejection
    with pytest.raises(ValueError):
        _open_confined_regular_fd(ckpt, "../outside.json", label="test config")

    # Simulated symlink/reparse point even when target stays inside root_real
    in_root_target = ckpt / "real_shard.safetensors"
    in_root_target.write_bytes(b"abcdefgh")
    orig_lstat = os.lstat

    def _fake_lstat(p: Any, *args: Any, **kwargs: Any) -> Any:
        st = orig_lstat(p, *args, **kwargs)
        if os.path.normcase(os.path.abspath(os.fspath(p))) == os.path.normcase(str(cfg)):
            class _FakeStat:
                st_mode = stat.S_IFLNK | 0o777
                st_dev = st.st_dev
                st_ino = st.st_ino
                st_size = st.st_size
                st_file_attributes = 0x0400
            return _FakeStat()
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(ValueError, match="symlink|reparse"):
        _read_confined_bounded_bytes(ckpt, "config.json", label="test config", max_bytes=1024)

    # Subclass loader must also propagate link refusal on config.json instead of swallowing it
    with pytest.raises(ValueError, match="symlink|reparse"):
        OrreryForCausalLM.from_pretrained(ckpt, local_files_only=True)


def test_a1_cplm_guard_coverage_detects_in_root_fd_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    shard = ckpt / "model.safetensors"
    shard.write_bytes(b"0123456789")
    orig_fstat = os.fstat

    def _fake_fstat(fd: int) -> Any:
        st = orig_fstat(fd)
        class _BadStat:
            st_mode = st.st_mode
            st_dev = st.st_dev
            st_ino = st.st_ino + 99
            st_size = st.st_size
        return _BadStat()

    monkeypatch.setattr(os, "fstat", _fake_fstat)
    with pytest.raises(ValueError, match="changed during confined open"):
        _open_confined_regular_fd(ckpt, "model.safetensors", label="shard")


def test_a2_find_documents_bounded_iter_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    sw = _load_mod("wave15l_shard_writer", "orrery-zero/factory/v5/shard_writer.py")
    gen = tmp_path / "gen-0001"
    gen.mkdir()
    n_rows = 2048
    meta_path = gen / "train.doc_meta.parquet"
    meta_path.write_bytes(b"fake-parquet-stub")
    sha = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    manifest = {
        "shards": {
            "val": {
                "filename": "val.bin",
                "raw_docs": n_rows,
                "doc_meta": {"filename": "train.doc_meta.parquet", "sha256": sha, "rows": n_rows},
            },
            "train_shards": [],
        }
    }
    (gen / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Lightweight stub verifying exact iter_batches -> filter -> slice -> to_pylist contract
    converted_rows = 0
    batches_read = 0
    all_rows = [{"id": f"doc-{i}", "licence": "mit", "source": "unit"} for i in range(n_rows)]

    class _FakeBatch:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        @property
        def num_rows(self) -> int:
            return len(self._rows)

        def column(self, name: str) -> list[Any]:
            return [r[name] for r in self._rows]

        def filter(self, mask: list[bool]) -> "_FakeBatch":
            return _FakeBatch([r for r, keep in zip(self._rows, mask) if keep])

        def slice(self, offset: int, length: int) -> "_FakeBatch":
            return _FakeBatch(self._rows[offset : offset + length])

        def to_pylist(self) -> list[dict[str, Any]]:
            nonlocal converted_rows
            converted_rows += len(self._rows)
            return list(self._rows)

    class _FakeMeta:
        num_rows = n_rows
        num_row_groups = 16

    class _FakeParquetFile:
        def __init__(self, _path: str) -> None:
            self.metadata = _FakeMeta()

        def iter_batches(self, batch_size: int = 65536) -> Any:
            nonlocal batches_read
            for start in range(0, len(all_rows), batch_size):
                batches_read += 1
                yield _FakeBatch(all_rows[start : start + batch_size])

    def _forbid_read_table(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("pq.read_table must not be called by find_documents")

    fake_pa = types.ModuleType("pyarrow")
    fake_pa.string = lambda: "string"
    fake_pa.array = lambda vals, type=None: list(vals)  # noqa: A002
    fake_pc = types.ModuleType("pyarrow.compute")
    fake_pc.is_in = lambda col, value_set=(): [v in set(value_set) for v in col]
    fake_pc.or_ = lambda a, b: [x or y for x, y in zip(a, b)]
    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.ParquetFile = _FakeParquetFile
    fake_pq.read_table = _forbid_read_table

    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.compute", fake_pc)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)

    rows = sw.find_documents(tmp_path, licences=["mit"], generation=gen, max_results=1)
    assert len(rows) == 1
    assert rows[0]["id"] == "doc-0"
    assert converted_rows == 1
    assert batches_read == 1

    # Multi-result bounded check
    converted_rows = 0
    batches_read = 0
    rows5 = sw.find_documents(tmp_path, licences=["mit"], generation=gen, max_results=5, batch_size=64)
    assert len(rows5) == 5
    assert converted_rows == 5
    assert batches_read == 1


def test_a3_growth_temp_root_confined_when_tmp_omitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdn = _load_mod("wave15l_plan_dual_node_presets", "orrery-zero/sizing/plan_dual_node_presets.py")
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    captured_dirs: list[str | None] = []
    real_tmpdir = tempfile.TemporaryDirectory

    class _SpyTmpDir:
        def __init__(self, *args: Any, dir: Any = None, **kwargs: Any) -> None:  # noqa: A002
            captured_dirs.append(None if dir is None else str(dir))
            self._inner = real_tmpdir(*args, dir=dir, **kwargs)

        def __enter__(self) -> str:
            return self._inner.__enter__()

        def __exit__(self, *exc: Any) -> Any:
            return self._inner.__exit__(*exc)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _SpyTmpDir)
    res = pdn.verify_dense_gqa_growth_preservation(
        src_hidden=32,
        src_intermediate=64,
        src_layers=2,
        dst_hidden=32,
        dst_intermediate=128,
        dst_layers=2,
        allowed_root=allowed,
        tmp_base_dir=None,
    )
    assert res["passed"] is True
    assert res["max_abs_logit_diff"] < 1e-4
    allowed_real = os.path.realpath(str(allowed))
    allowed_pfx = allowed_real + os.sep
    assert len(captured_dirs) >= 1
    assert captured_dirs[0] == allowed_real
    assert all(d is not None and (d == allowed_real or d.startswith(allowed_pfx)) for d in captured_dirs)

    # Reject escaping explicit tmp_base_dir
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root|outside allowed_root"):
        pdn.verify_dense_gqa_growth_preservation(
            src_hidden=32,
            src_intermediate=64,
            src_layers=2,
            dst_hidden=32,
            dst_intermediate=128,
            dst_layers=2,
            allowed_root=allowed,
            tmp_base_dir=outside,
        )

    # Reject non-existent allowed_root directory
    with pytest.raises(ValueError, match="existing directory"):
        pdn.verify_dense_gqa_growth_preservation(allowed_root=tmp_path / "does_not_exist")


def test_a4_zip_lfh_parity_rejects_version_time_date_mutations() -> None:
    clean = _make_strict_npz({"a": np.arange(8, dtype=np.float32)})
    loaded = cplm_lexical._load_npz_strict_no_mmap(clean, label="clean", allow_bool_keys=frozenset())
    assert np.array_equal(loaded["a"], np.arange(8, dtype=np.float32))

    # Verify version_needed mutation rejected
    mut_ver = bytearray(clean)
    ver_val = struct.unpack_from("<H", mut_ver, 4)[0]
    struct.pack_into("<H", mut_ver, 4, ver_val + 1)
    with pytest.raises(ValueError, match="version_needed mismatch"):
        cplm_lexical._load_npz_strict_no_mmap(bytes(mut_ver), label="mut_ver", allow_bool_keys=frozenset())

    # Verify DOS mod_time mutation rejected
    mut_time = bytearray(clean)
    t_val = struct.unpack_from("<H", mut_time, 10)[0]
    struct.pack_into("<H", mut_time, 10, t_val ^ 0x0001)
    with pytest.raises(ValueError, match="DOS timestamp mismatch"):
        cplm_lexical._load_npz_strict_no_mmap(bytes(mut_time), label="mut_time", allow_bool_keys=frozenset())

    # Verify DOS mod_date mutation rejected
    mut_date = bytearray(clean)
    d_val = struct.unpack_from("<H", mut_date, 12)[0]
    struct.pack_into("<H", mut_date, 12, d_val ^ 0x0001)
    with pytest.raises(ValueError, match="DOS timestamp mismatch"):
        cplm_lexical._load_npz_strict_no_mmap(bytes(mut_date), label="mut_date", allow_bool_keys=frozenset())

    # Verify valid ZIP64 extra-field semantics preserved (genuine force_zip64=True entry like np.savez)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        mb = io.BytesIO()
        np.lib.format.write_array(mb, np.arange(4, dtype=np.float32), allow_pickle=False)
        with zf.open("a.npy", "w", force_zip64=True) as dst:
            dst.write(mb.getvalue())
    loaded2 = cplm_lexical._load_npz_strict_no_mmap(zbuf.getvalue(), label="z2", allow_bool_keys=frozenset())
    assert loaded2["a"].shape == (4,)


def test_a5_prefix_bound_does_not_convert_full_prefix_to_list() -> None:
    from collections.abc import Sequence as _Seq

    class _TrackedPrefix(_Seq):
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.slice_lens: list[int] = []
            self.elem_accesses = 0

        def __len__(self) -> int:
            return len(self._data)

        def __getitem__(self, idx: Any) -> Any:
            if isinstance(idx, slice):
                s = self._data[idx]
                self.slice_lens.append(len(s))
                return s
            self.elem_accesses += 1
            return int(self._data[idx])

    big_arr = np.arange(4096, dtype=np.int32)
    tail = cplm_lexical._tail_nonneg_int_list(big_arr, context_window=4)
    assert tail == [4092, 4093, 4094, 4095]

    # Non-Sequence iterable path keeps bounded tail
    assert cplm_lexical._tail_nonneg_int_list((int(x) for x in big_arr), context_window=4) == [4092, 4093, 4094, 4095]

    # Negative value early in prefix must still be rejected by bounded chunk scan
    bad_arr = big_arr.copy()
    bad_arr[10] = -1
    with pytest.raises(ValueError, match="non-negative"):
        cplm_lexical.extract_tree2_draft_16f(bad_arr, context_window=4)

    # Verify extract_tree2_draft_16f & score_tree2_routed_draft match suffix-only control
    seq = _TrackedPrefix(big_arr)
    st_full = cplm_lexical.extract_tree2_draft_16f(seq, context_window=4)
    st_tail = cplm_lexical.extract_tree2_draft_16f(big_arr[-4:], context_window=4)
    assert np.array_equal(st_full["features"], st_tail["features"])
    assert all(ln <= 4 for ln in seq.slice_lens)

    seq2 = _TrackedPrefix(big_arr)
    x_t2, y_t2 = _synthetic_tree2_data(48)
    gate = cplm_lexical.fit_tree2_draft_gate(x_t2, y_t2)
    routed_full = cplm_lexical.score_tree2_routed_draft(gate, seq2, context_window=4)
    routed_tail = cplm_lexical.score_tree2_routed_draft(gate, big_arr[-4:], context_window=4)
    assert routed_full["root_ids"] == routed_tail["root_ids"]
    assert routed_full["child_ids"] == routed_tail["child_ids"]
    assert all(ln <= 4 for ln in seq2.slice_lens)


# ---------------------------------------------------------------------------
# Part B: 96 B cplm_tree2_budget_controller_v1 & <|file_sep|> L7_decl_12f
# ---------------------------------------------------------------------------

def test_b1_tree2_budget_controller_96b_and_envelope_validation(tmp_path: Path) -> None:
    ds = _synthetic_budget_dataset(128)
    ctrl = cplm_lexical.fit_tree2_budget_controller(
        ds["primary_9f"],
        ds["sibling_3f"],
        ds["child_primary_9f"],
        greedy_hits=ds["greedy_hits"],
        stochastic_hits=ds["stochastic_hits"],
        present_mask=ds["present_mask"],
    )
    assert ctrl["schema_version"] == "cplm_tree2_budget_controller_v1"
    assert ctrl["param_bytes"] == 96
    raw_bytes = base64.b64decode(ctrl["payload_b64"].encode("ascii"), validate=True)
    assert len(raw_bytes) == 96
    assert hashlib.sha256(raw_bytes).hexdigest() == ctrl["payload_sha256"]

    # Empirical default: greedy T=0 uses fixed B=2; stochastic T=0.8 selects dynamically in {1..4}
    g_sel = cplm_lexical.select_tree2_budget(
        ctrl, ds["primary_9f"][0], ds["sibling_3f"][0], ds["child_primary_9f"][0], temperature=0.0
    )
    assert g_sel["budget"] == 2
    assert g_sel["policy"] == "fixed_greedy_b2"

    g_dyn = cplm_lexical.select_tree2_budget(
        ctrl, ds["primary_9f"][0], ds["sibling_3f"][0], ds["child_primary_9f"][0],
        temperature=0.0, allow_dynamic_greedy=True,
    )
    assert g_dyn["budget"] in (1, 2, 3, 4)
    assert g_dyn["policy"] == "dynamic_greedy_opt_in"

    s_sel = cplm_lexical.select_tree2_budget(
        ctrl, ds["primary_9f"][0], ds["sibling_3f"][0], ds["child_primary_9f"][0], temperature=0.8
    )
    assert s_sel["budget"] in (1, 2, 3, 4)
    assert s_sel["policy"] == "dynamic_stochastic"

    # Adversarial receipt rejections
    for bad_key, bad_val in (
        ("param_bytes", 128),
        ("payload_sha256", "0" * 64),
        ("payload_sha256", ctrl["payload_sha256"].upper()),
        ("price_profile", [1.0, 0.0, 2.0, 3.0]),
        ("payload_b64", ctrl["payload_b64"] + " "),
    ):
        corrupted = dict(ctrl)
        corrupted[bad_key] = bad_val
        with pytest.raises(ValueError):
            cplm_lexical.validate_tree2_budget_controller_receipt(corrupted)

    # Activation envelope round-trip & <= 8192 B bound
    x_t2, y_t2 = _synthetic_tree2_data(48)
    draft = cplm_lexical.fit_tree2_draft_gate(x_t2, y_t2)
    env_str = cplm_lexical.build_cplm_lex_activation_envelope(
        "a" * 64,
        tree2_draft_doc=draft,
        tree2_budget_doc=ctrl,
    )
    assert len(env_str.encode("utf-8")) <= 8192
    env = json.loads(env_str)
    canon_ctrl = json.dumps(env["cplm_tree2_budget_controller"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert env["tree2_budget_sha256"] == hashlib.sha256(canon_ctrl).hexdigest()

    # Cross-repo wire harmony: validator accepts both "cplm_tree2_budget_controller" and "tree2_budget_controller",
    # and rejects when both are populated simultaneously.
    assert cplm_lexical.validate_tree2_budget_controller_receipt({"cplm_tree2_budget_controller": ctrl}) == ctrl
    assert cplm_lexical.validate_tree2_budget_controller_receipt({"tree2_budget_controller": ctrl}) == ctrl
    with pytest.raises(ValueError, match="both"):
        cplm_lexical.validate_tree2_budget_controller_receipt({
            "cplm_tree2_budget_controller": ctrl,
            "tree2_budget_controller": ctrl,
        })

    # CLI round-trip for --fit-tree2-budget-controller and --eval-tree2-budget-controller
    ds_path = tmp_path / "budget_ds.npz"
    ds_path.write_bytes(_make_strict_npz(ds))
    rc_path = tmp_path / "budget_receipt.json"
    assert cplm_lexical.main([
        "--fit-tree2-budget-controller", str(ds_path),
        "--tree2-budget-receipt", str(rc_path),
        "--allowed-root", str(tmp_path),
    ]) == 0
    assert rc_path.is_file()
    assert cplm_lexical.main([
        "--eval-tree2-budget-controller", str(ds_path),
        "--tree2-budget-receipt", str(rc_path),
        "--tree2-budget-temperature", "0.8",
        "--allowed-root", str(tmp_path),
    ]) == 0


def test_b2_multifile_repopack_l7_decl_12f_carry() -> None:
    single = [10, 11, 12, 13]
    rec_single = cplm_lexical.recommend_richgate_mode_for_stream(single)
    assert rec_single["richgate_mode"] == "L6a_noC3"
    assert rec_single["draft_mode"] == "D2_routed"
    assert rec_single["is_multifile_repo_pack"] is False

    multi = [10, 11, 15, 12, 13]
    rec_multi = cplm_lexical.recommend_richgate_mode_for_stream(multi)
    assert rec_multi["richgate_mode"] == "L7_decl_12f"
    assert rec_multi["declaration_carry"] == "carry_repo_pack"
    assert rec_multi["is_multifile_repo_pack"] is True

    pieces = [
        "<pad>", "<bos>", "<eos>", "def", " ", "UniqueHelper", "(", ")", ":", "\n",
        "return", "1", "import", "provider", "repo", "<|file_sep|>", "from",
    ]
    tok_map = {p: i for i, p in enumerate(pieces)}

    def _tok(text: str) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            for p in sorted(tok_map, key=len, reverse=True):
                if p and text.startswith(p, i):
                    out.append(tok_map[p])
                    i += len(p)
                    break
            else:
                i += 1
        return out

    files = [
        ("consumer.py", "from provider import UniqueHelper\nUniqueHelper()\n"),
        ("provider.py", "def UniqueHelper():\n return 1\n"),
    ]
    carry = cplm_lexical.eval_repopack_decl_carry(files, _tok, ring_pieces=pieces, mode="carry_repo_pack")
    reset = cplm_lexical.eval_repopack_decl_carry(files, _tok, ring_pieces=pieces, mode="reset_at_file")
    cold = cplm_lexical.eval_repopack_decl_carry(files, _tok, ring_pieces=pieces, mode="cold")

    assert carry["file_order"][0] == "provider.py"
    assert carry["recommended"]["richgate_mode"] == "L7_decl_12f"
    assert carry["prior_file_hits"] > 0
    assert reset["prior_file_hits"] == 0
    assert cold["prior_file_hits"] == 0
    assert carry["consumer_decl_hits"] >= reset["consumer_decl_hits"]


# ---------------------------------------------------------------------------
# Part C: orrery/cplm_turnkey.py zero-mmap .cplm.safetensors companion pipeline
# ---------------------------------------------------------------------------

def test_c_turnkey_companion_roundtrip_and_ocz1(tmp_path: Path) -> None:
    vocab = {"a": 3, "b": 4, "c": 5, "d": 6, "e": 7, "f": 8, "run": 9, "running": 10, "play": 11, "playing": 12}
    tok_sha = hashlib.sha256(b"fake-tok").hexdigest()
    train_toks = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12] * 25
    rg_data = _synthetic_richgate_10f_data(96)
    t2_x, t2_y = _synthetic_tree2_data(96)
    b_ds = _synthetic_budget_dataset(96)
    budget = cplm_lexical.fit_tree2_budget_controller(
        b_ds["primary_9f"], b_ds["sibling_3f"], b_ds["child_primary_9f"],
        greedy_hits=b_ds["greedy_hits"], stochastic_hits=b_ds["stochastic_hits"],
    )
    out_st = tmp_path / "model.gguf.cplm.safetensors"
    out_ocz1 = tmp_path / "model.ocz1"
    result = cplm_turnkey.build_turnkey_cplm_companion(
        output_path=out_st,
        tokenizer_vocab=vocab,
        tokenizer_sha256=tok_sha,
        train_tokens=train_toks,
        features_10f=rg_data["features"],
        base_p=rg_data["base_p"],
        base_outside=rg_data["base_outside"],
        lex_p_y=rg_data["lex_p_y"],
        lex_active_mass=rg_data["lex_active_mass"],
        base_novel=rg_data["base_novel"],
        token_bytes=rg_data["token_bytes"],
        tree2_features_16f=t2_x,
        tree2_labels=t2_y,
        tree2_budget_doc=budget,
        write_ocz1_path=out_ocz1,
        allowed_root=tmp_path,
        vocab_size=64,
        sep_token_id=15,
        top_k=16,
    )
    assert out_st.is_file()
    assert out_ocz1.is_file()
    assert result["ocsr14_bytes"] > 0
    assert result["ocz1_bytes"] > 0
    assert result["richgate_10f_f32_bytes"] == 112
    assert result["tree2_draft_f32_bytes"] == 128
    assert result["tree2_budget_f32_bytes"] == 96
    assert result["activation_envelope_bytes"] <= 8192

    # Round-trip readback with zero mmap
    rd_t, rd_m, rd_sha, _rd_sz = cplm_turnkey.read_safetensors_no_mmap(
        out_st, expected_sha256=result["companion_sha256"], allowed_root=tmp_path
    )
    assert rd_sha == result["companion_sha256"]
    assert cplm_turnkey.ARCHIVE_TENSOR_NAME in rd_t
    env = json.loads(rd_m[cplm_turnkey.ACTIVATION_META_KEY])
    assert env["contextual_richgate_10f_noc3"]["param_bytes"] == 112
    assert env["tree2_draft_gate"]["param_bytes"] == 128
    assert env["cplm_tree2_budget_controller"]["param_bytes"] == 96
    # Outer metadata digests MUST match canonical JSON digests from env_obj (not binary payload digests)
    assert rd_m["orrery_cplm_tree2_draft_sha256"] == env["tree2_draft_sha256"]
    assert rd_m["orrery_cplm_tree2_budget_sha256"] == env["tree2_budget_sha256"]
    assert rd_m["orrery_cplm_tree2_draft_payload_sha256"] == result["tree2_draft_payload_sha256"]
    assert rd_m["orrery_cplm_tree2_budget_payload_sha256"] == result["tree2_budget_payload_sha256"]
    assert rd_m["orrery_cplm_tree2_draft_sha256"] != rd_m["orrery_cplm_tree2_draft_payload_sha256"]
    assert rd_m["orrery_cplm_tree2_budget_sha256"] != rd_m["orrery_cplm_tree2_budget_payload_sha256"]

    # Reject cfg["allowed_root"] escaping caller allowed_root
    esc_cfg = tmp_path / "escape_cfg.json"
    esc_cfg.write_text(json.dumps({"allowed_root": str(tmp_path.parent)}), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes caller allowed_root"):
        cplm_turnkey.build_turnkey_from_config(esc_cfg, allowed_root=tmp_path)

    # Reject negative token slice bounds in _read_u16_token_slice
    shard = tmp_path / "tok.bin"
    shard.write_bytes(b"\x01\x00\x02\x00")
    shard_sha = hashlib.sha256(shard.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Invalid slice bounds"):
        cplm_turnkey._read_u16_token_slice(
            shard, shard_sha, -1, 1, 64, allowed_root=tmp_path, label="tok"
        )

    # Reject escaping output path
    with pytest.raises(ValueError, match="escapes allowed_root|resolves outside"):
        cplm_turnkey.build_turnkey_cplm_companion(
            output_path=tmp_path.parent / "escape.cplm.safetensors",
            tokenizer_vocab=vocab,
            tokenizer_sha256=tok_sha,
            train_tokens=train_toks,
            features_10f=rg_data["features"],
            base_p=rg_data["base_p"],
            base_outside=rg_data["base_outside"],
            lex_p_y=rg_data["lex_p_y"],
            lex_active_mass=rg_data["lex_active_mass"],
            tree2_features_16f=t2_x,
            tree2_labels=t2_y,
            allowed_root=tmp_path,
            vocab_size=64,
            sep_token_id=15,
            top_k=16,
        )


def test_c_turnkey_deflate_npz_summary_reader(tmp_path: Path) -> None:
    vocab_size = 64
    tokens = [10, 11, 12, 13, 14, 15, 16, 17]
    # Pos 1..3 with top_k=2
    arrays = {
        "row_token_index": np.array([1, 2, 3], dtype=np.int64),
        "log_z": np.array([2.0, 2.0, 2.0], dtype=np.float64),
        "target_logit": np.array([1.0, 0.5, 1.0], dtype=np.float64),
        "novel_entropy": np.array([0.4, 0.5, 0.6], dtype=np.float64),
        "unseen_mass": np.array([0.2, 0.3, 0.1], dtype=np.float64),
        "top_ids": np.array([[11, 20], [20, 21], [13, 20]], dtype=np.int32),
        "top_logits": np.array([[1.0, 0.5], [1.2, 0.8], [1.0, 0.4]], dtype=np.float64),
    }
    raw_npz = _make_strict_npz(arrays, compression=zipfile.ZIP_DEFLATED)
    npz_path = tmp_path / "summary.npz"
    npz_path.write_bytes(raw_npz)
    sha = hashlib.sha256(raw_npz).hexdigest()
    rows = list(
        cplm_turnkey.iter_base_summary_rows(
            npz_path, sha, start=0, tokens=tokens, vocab_size=vocab_size, allowed_root=tmp_path
        )
    )
    assert len(rows) == 3
    assert [r[0] for r in rows] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Part D: All 4 Wave-24 lane07 Wave-8 AST orphans
# ---------------------------------------------------------------------------

def test_d1_document_languages_preflight_boundary_carry() -> None:
    sep = 999
    # Simple byte-level fake codec: ASCII ord + 1, sep -> special
    def _enc(text: str) -> list[int]:
        return [ord(ch) + 1 for ch in text]

    def _dec(ids: list[int]) -> str:
        return "".join(chr(i - 1) for i in ids if i != sep and i > 0)

    # Split "src/app.py\n" right across segment 0 / segment 1!
    doc1 = [sep] + _enc("src/app.py\nprint(1)")
    doc2 = [sep] + _enc("lib/mod.rs\nfn x(){}")
    doc3 = [sep] + _enc("misc/file.unknownext\n?")
    doc4 = [sep] + _enc("truncated_no_newline")
    stream = doc1 + doc2 + doc3 + doc4
    split_at = 5  # inside "src/app.py\n"
    res = eval_val_by_lang.preflight_language_coverage(
        [stream[:split_at], stream[split_at:]], sep, _dec
    )
    assert res["documents_scanned"] == 4
    assert res["language_counts"]["python"] == 1
    assert res["language_counts"]["rust"] == 1
    assert res["other_docs"] == 1
    assert res["unattributed_docs"] == 1
    assert "src/app.py" not in json.dumps(res)
    assert "print(1)" not in json.dumps(res)

    # Token cap respected
    capped = eval_val_by_lang.preflight_language_coverage([stream], sep, _dec, max_tokens=15)
    assert capped["truncated_tokens"] is True
    assert capped["tokens_scanned"] == 15


def test_d2_request_standard_inference_drains_and_reports_quant() -> None:
    cfg = OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        trunk_layer_types=["gqa", "gqa"],
        use_loop_cond=False,
        use_mor_gating=False,
        use_engram=False,
        num_experts=1,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    model = OrreryForCausalLM(cfg).float().eval()

    class _FakeEngine:
        max_seq_len = 32

        def generate_tokens(self, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("CPU test should not call CUDA engine")

    model._fast_inference_engine = _FakeEngine()
    model._fast_inference_quant_info = {"dtype": "fp8_tw"}

    # Simulate an in-flight fast generation draining before detach
    _, cond = model._get_fast_inference_sync()
    with cond:
        model._fast_inference_inflight = 1

    def _finish_inflight() -> None:
        time.sleep(0.05)
        with cond:
            model._fast_inference_inflight = 0
            cond.notify_all()

    t = threading.Thread(target=_finish_inflight)
    t.start()
    status = model.request_standard_inference(reason="oom_pressure", timeout=2.0)
    t.join(timeout=2.0)

    assert status["fast_inference_enabled"] is False
    assert status["was_enabled"] is True
    assert status["weight_representation"] == "quantized"
    assert status["quant_dtype"] == "fp8_tw"
    assert status["fallback_reason"] == "oom_pressure"
    assert status["drained_inflight"] == 1
    assert model._fast_inference_engine is None

    # Idempotent second call
    status2 = model.request_standard_inference(reason="repeat_check", timeout=1.0)
    assert status2["fast_inference_enabled"] is False
    assert status2["was_enabled"] is False


def test_d3_gharchive_repo_created_provider_wired_without_weakening_admission(tmp_path: Path) -> None:
    import datetime as dt

    factory_dir = str(REPO_ROOT / "orrery-zero" / "factory")
    if factory_dir not in sys.path:
        sys.path.insert(0, factory_dir)
    from import_external import dates as dates_mod
    from import_external import framework as fw_mod

    idx_path = tmp_path / "gharchive.json"
    idx_path.write_text(json.dumps({
        "version": 1,
        "dataset_id": "gharchive-test-v1",
        "repos": {
            "org/repo-a": "2020-01-15T00:00:00Z",
            "org/bad-ts": "not-a-timestamp",
        },
    }), encoding="utf-8")

    # String/int version normalization allowed ("1" matches 1); escaping allowed_root rejected
    _r_norm, _m_norm = dates_mod.build_default_date_resolver(
        gharchive_index_path=idx_path,
        gharchive_allowed_root=tmp_path,
        gharchive_expected_version="1",
    )
    sub_root = tmp_path / "sub"
    sub_root.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root|outside allowed_root"):
        dates_mod.build_default_date_resolver(
            gharchive_index_path=idx_path,
            gharchive_allowed_root=sub_root,
        )

    # Wrong version rejected
    with pytest.raises(ValueError, match="version mismatch"):
        dates_mod.build_default_date_resolver(
            gharchive_index_path=idx_path,
            gharchive_expected_version=2,
        )

    resolver, meta = dates_mod.build_default_date_resolver(
        [dates_mod.GitCommitDateProvider()],
        gharchive_index_path=idx_path,
        gharchive_expected_version=1,
        gharchive_expected_dataset_id="gharchive-test-v1",
    )
    assert meta["gharchive_enabled"] is True

    # Row with ONLY gharchive lower-bound must remain "undated" for bucket_window!
    row_lower_only = fw_mod.Row(source="unit", row_id="r1", text="x", repo="org/repo-a")
    ev = resolver.collect(row_lower_only)
    assert len(ev) == 1
    assert ev[0].provable_upper_bound is False
    assert ev[0].origin == "gharchive.repo_created"
    bucket, deciding = resolver.bucket_window(row_lower_only, dt.date(2020, 1, 1), dt.date(2025, 1, 1))
    assert bucket == "undated"
    assert deciding is None
    assert meta["gharchive_hits"] >= 1

    # Row with provable commit date coexists with lower-bound evidence
    row_both = fw_mod.Row(
        source="unit", row_id="r2", text="y", repo="org/repo-a",
        upstream={"commit_date": "2022-06-01T00:00:00Z"},
    )
    bucket2, deciding2 = resolver.bucket_window(row_both, dt.date(2020, 1, 1), dt.date(2025, 1, 1))
    assert bucket2 == "in_window"
    assert deciding2 is not None and deciding2.origin == "git.commit_date"

    # Unparseable timestamp counted cleanly
    row_bad = fw_mod.Row(source="unit", row_id="r3", text="z", repo="org/bad-ts")
    assert resolver.collect(row_bad) == []
    assert meta["gharchive_unparseable"] == 1


def test_d4_removal_counts_only_matches_replay_partner_stats(tmp_path: Path) -> None:
    audit_mod = _load_mod("wave15l_audit_v4", "orrery-zero/factory/audit_v4_corpus_gates.py")
    raw_file = tmp_path / "python.jsonl"
    dup_body = "def alpha():\n    x = 1234567890\n    y = 9876543210\n    return x + y\n"
    unicode_body = "# café résumé 🚀\n" + dup_body
    rows = [
        {"text": dup_body},
        {"text": dup_body},  # exact dup -> removed
        {"text": unicode_body},  # high line overlap -> removed
        {"text": "def unique_fn():\n    return 'completely distinct content here 42'\n"},
    ]
    raw_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    hasher = audit_mod.MinHasher()
    full_stats = audit_mod.replay_partner_stats(raw_file, hasher)
    cnt_stats = audit_mod.count_line_rule_removals(raw_file)
    assert cnt_stats["removed_docs"] == full_stats["removed_docs"]
    assert cnt_stats["removed_bytes"] == full_stats["removed_bytes"]
    assert cnt_stats["removed_docs"] == 2

    # CLI --removal-counts-only with manifest
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "line_rule_threshold": audit_mod.LINE_RULE_THRESHOLD,
        "max_files": 4,
        "max_bytes": 1024 * 1024,
        "files": [{"lang": "python", "path": "python.jsonl"}],
    }), encoding="utf-8")
    out_dir = tmp_path / "audit_out"
    rc = audit_mod.main([
        "--removal-counts-only",
        "--manifest", str(manifest),
        "--out", str(out_dir),
    ])
    assert rc == 0
    rep = json.loads((out_dir / "report-removal-counts.json").read_text(encoding="utf-8"))
    assert rep["mode"] == "removal_counts_only"
    assert rep["per_language"]["python"]["removed_docs"] == full_stats["removed_docs"]
    assert rep["per_language"]["python"]["removed_bytes"] == full_stats["removed_bytes"]

    # Multi-entry same-language accumulation (must sum, not overwrite)
    raw_file2 = tmp_path / "python2.jsonl"
    raw_file2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:2]) + "\n", encoding="utf-8")
    manifest2 = tmp_path / "manifest2.json"
    manifest2.write_text(json.dumps({
        "line_rule_threshold": audit_mod.LINE_RULE_THRESHOLD,
        "max_files": 4,
        "max_bytes": 1024 * 1024,
        "files": [
            {"lang": "python", "path": "python.jsonl"},
            {"lang": "python", "path": "python2.jsonl"},
        ],
    }), encoding="utf-8")
    assert audit_mod.main([
        "--removal-counts-only",
        "--manifest", str(manifest2),
        "--out", str(out_dir),
        "--tag", "report-multi",
    ]) == 0
    rep2 = json.loads((out_dir / "report-multi.json").read_text(encoding="utf-8"))
    assert rep2["per_language"]["python"]["file_count"] == 2
    assert rep2["per_language"]["python"]["removed_docs"] == full_stats["removed_docs"] + 1

    # Unsafe --tag traversal rejected
    with pytest.raises(audit_mod.AuditError, match="Unsafe --tag"):
        audit_mod.main([
            "--removal-counts-only",
            "--manifest", str(manifest),
            "--out", str(out_dir),
            "--tag", "../escape",
        ])
