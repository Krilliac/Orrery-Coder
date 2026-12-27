"""Wave-16A tests: export_checkpoint_cpu_gguf R2 hardening and 4 wired Wave-23 orphans."""
from __future__ import annotations

import ast
import io
import json
import math
import os
import pickle
import stat
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from orrery import cplm_turnkey, exec_isolation, posttrain_preferences, v3_core
from orrery import export_checkpoint_cpu_gguf as cpu_export
from orrery.configuration_orrery import OrreryConfig
from orrery.exec_isolation.guest import seccomp
from orrery.export_checkpoint_cpu_gguf import (
    ScopedNoMmapGuard,
    StreamingPtZipStore,
    _MAX_HASH_STR_CHARS,
    _MAX_METADATA_STR_CHARS,
    _write_json_atomic_confined,
    export_checkpoint_to_cpu_gguf,
    find_latest_checkpoint_metadata,
)
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.path_confinement import REPARSE_FLAG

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


def _write_custom_pt_zip(
    pt_path: Path,
    *,
    step: int = 1,
    tokens_seen: int = 10,
    run_id: Any = "wave16a_synth",
    tokenizer_sha256: Any = "a" * 64,
    manifest_sha256: Any = "b" * 64,
    model_config: dict[str, Any] | None = None,
) -> Path:
    """Create a tiny synthetic `.pt` ZIP archive with customizable metadata fields."""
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
        "tokens_seen": tokens_seen,
        "tokenizer_sha256": tokenizer_sha256,
        "manifest_sha256": manifest_sha256,
        "extra": {
            "run_id": run_id,
            "run_config": ({"model_config": model_config} if model_config is not None else {}),
        },
        "model_state_dict": {"model.embed_tokens.weight": _SentinelTensor("0", "cpu", 4, (2, 2), (2, 1))},
    }
    buf = io.BytesIO()
    _MetaPickler(buf, protocol=4).dump(payload)
    pkl_bytes = buf.getvalue()

    with zipfile.ZipFile(pt_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", pkl_bytes)
        zf.writestr("archive/data/0", b"\x00" * 16)
    return pt_path


def _tiny_v3_model(
    *,
    use_span_delta: bool = True,
    tie_word_embeddings: bool = True,
    use_mental_compiler: bool = False,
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
        tie_word_embeddings=tie_word_embeddings,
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
    model = OrreryForCausalLM(cfg).float().eval()
    return model


# --------------------------------------------------------------------------------------
# 1. StreamingPtZipStore O_NOFOLLOW + (st_dev, st_ino) FD-verified stream handoff
# --------------------------------------------------------------------------------------


def test_streaming_pt_zip_store_fd_handoff_and_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_path = _write_custom_pt_zip(tmp_path / "state.step12.pt", step=12)
    expected_st = os.lstat(pt_path)
    seen_flags: list[int] = []
    seen_zip_args: list[Any] = []
    opened_fds: list[int] = []
    closed_fds: list[int] = []
    orig_open = os.open
    orig_close = os.close
    orig_zipfile = zipfile.ZipFile

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        seen_flags.append(flags)
        fd = orig_open(path, flags, *args, **kwargs)
        opened_fds.append(fd)
        return fd

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    def _spy_zipfile(file: Any, *args: Any, **kwargs: Any) -> zipfile.ZipFile:
        seen_zip_args.append(file)
        return orig_zipfile(file, *args, **kwargs)

    monkeypatch.setattr(cpu_export.os, "open", _spy_open)
    monkeypatch.setattr(cpu_export.os, "close", _spy_close)
    monkeypatch.setattr(cpu_export.zipfile, "ZipFile", _spy_zipfile)

    with _zero_mmap_zero_live_guard(), StreamingPtZipStore(pt_path, expected_stat=expected_st) as store:
        assert store.step == 12
        assert store.file_size_bytes == int(expected_st.st_size)
        assert len(seen_zip_args) == 1
        assert hasattr(seen_zip_args[0], "read") and not isinstance(seen_zip_args[0], (str, os.PathLike))
        if hasattr(os, "O_NOFOLLOW"):
            assert seen_flags[0] & os.O_NOFOLLOW
        if hasattr(os, "O_BINARY"):
            assert seen_flags[0] & os.O_BINARY
    assert len(opened_fds) == 1
    assert store._fh is None
    assert store._zf is None


def test_streaming_pt_zip_store_rejects_symlink_and_reparse_and_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_path = _write_custom_pt_zip(tmp_path / "state.step1.pt")
    real_st = os.lstat(pt_path)

    class _FakeStat:
        def __init__(self, base: os.stat_result, *, mode: int | None = None, attrs: int | None = None):
            self._base = base
            self._mode = mode
            self._attrs = attrs

        def __getattr__(self, name: str) -> Any:
            if name == "st_mode" and self._mode is not None:
                return self._mode
            if name == "st_file_attributes" and self._attrs is not None:
                return self._attrs
            return getattr(self._base, name)

    # Symlink rejected via expected_stat
    with pytest.raises(ValueError, match="symlink/reparse"):
        StreamingPtZipStore(pt_path, expected_stat=_FakeStat(real_st, mode=stat.S_IFLNK | 0o777))  # type: ignore[arg-type]

    # Reparse flag rejected via expected_stat
    reparse_attrs = int(getattr(real_st, "st_file_attributes", 0) or 0) | REPARSE_FLAG
    with pytest.raises(ValueError, match="symlink/reparse"):
        StreamingPtZipStore(pt_path, expected_stat=_FakeStat(real_st, attrs=reparse_attrs))  # type: ignore[arg-type]

    # Directory rejected
    sub = tmp_path / "not_a_file"
    sub.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        StreamingPtZipStore(sub)

    # Missing file raises FileNotFoundError cleanly
    with pytest.raises(FileNotFoundError):
        StreamingPtZipStore(tmp_path / "missing.pt")

    # Symlink rejected via os.lstat when expected_stat is omitted
    monkeypatch.setattr(cpu_export.os, "lstat", lambda _p: _FakeStat(real_st, mode=stat.S_IFLNK | 0o777))
    with pytest.raises(ValueError, match="symlink/reparse"):
        StreamingPtZipStore(pt_path)


def test_streaming_pt_zip_store_toctou_mismatch_and_fd_leak_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_a = _write_custom_pt_zip(tmp_path / "state.a.pt", step=1)
    pt_b = _write_custom_pt_zip(tmp_path / "state.b.pt", step=2)
    st_a = os.lstat(pt_a)
    st_b = os.lstat(pt_b)

    # Simulated mid-flight file replacement: pass st_a while opening pt_b (inode/size mismatch)
    opened_fds: list[int] = []
    closed_fds: list[int] = []
    orig_open = os.open
    orig_close = os.close

    def _track_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = orig_open(path, flags, *args, **kwargs)
        opened_fds.append(fd)
        return fd

    def _track_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    class _SwappedStat:
        def __init__(self, base: os.stat_result):
            self._base = base

        def __getattr__(self, name: str) -> Any:
            if name == "st_ino":
                return int(self._base.st_ino) + 12345 if self._base.st_ino else 999
            if name == "st_dev":
                return int(self._base.st_dev) + 1
            return getattr(self._base, name)

    monkeypatch.setattr(cpu_export.os, "open", _track_open)
    monkeypatch.setattr(cpu_export.os, "close", _track_close)

    with pytest.raises(ValueError, match="TOCTOU detected"):
        StreamingPtZipStore(pt_b, expected_stat=_SwappedStat(st_b))  # type: ignore[arg-type]
    assert len(opened_fds) == 1
    assert closed_fds == opened_fds

    # Also test pure size mismatch on same inode
    class _SizedStat:
        def __init__(self, base: os.stat_result):
            self._base = base

        def __getattr__(self, name: str) -> Any:
            if name == "st_size":
                return int(self._base.st_size) + 7
            return getattr(self._base, name)

    with pytest.raises(ValueError, match="TOCTOU detected"):
        StreamingPtZipStore(pt_a, expected_stat=_SizedStat(st_a))  # type: ignore[arg-type]
    assert len(opened_fds) == 2
    assert closed_fds == opened_fds

    # Also test mismatched zero vs non-zero inode visibility
    class _ZeroInoStat:
        def __init__(self, base: os.stat_result):
            self._base = base

        def __getattr__(self, name: str) -> Any:
            if name == "st_ino":
                return 0
            return getattr(self._base, name)

    if st_a.st_ino != 0:
        with pytest.raises(ValueError, match="TOCTOU detected"):
            StreamingPtZipStore(pt_a, expected_stat=_ZeroInoStat(st_a))  # type: ignore[arg-type]
        assert len(opened_fds) == 3
        assert closed_fds == opened_fds

    # Corrupt archive closes _fh without leaking an FD
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a zip file")
    captured_fhs: list[Any] = []
    orig_fdopen = os.fdopen

    def _track_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        fh = orig_fdopen(fd, *args, **kwargs)
        captured_fhs.append(fh)
        return fh

    monkeypatch.setattr(cpu_export.os, "fdopen", _track_fdopen)
    with pytest.raises(zipfile.BadZipFile):
        StreamingPtZipStore(corrupt)
    assert len(captured_fhs) == 1
    assert captured_fhs[0].closed is True

    # close() still closes _fh if zf.close() raises
    store = StreamingPtZipStore(pt_a)
    fh_ref = store._fh
    assert fh_ref is not None and not fh_ref.closed

    class _ExplodingZip:
        def close(self) -> None:
            raise RuntimeError("boom during zf.close")

    store._zf = _ExplodingZip()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="boom during zf.close"):
        store.close()
    assert fh_ref.closed is True
    assert store._fh is None
    assert store._zf is None


def test_export_checkpoint_state_path_symlink_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    tok_dir = root / "tok"
    tok_dir.mkdir()
    out_gguf = root / "out.gguf"

    # Missing state_path preserves exact FileNotFoundError message
    with pytest.raises(FileNotFoundError, match=r"Checkpoint state file not found: missing\.pt"):
        export_checkpoint_to_cpu_gguf(
            root / "missing.pt", tok_dir, out_gguf, allowed_root=root
        )

    # Symlink/reparse state_path rejected via _lstat_confined_regular_file
    state_pt = _write_custom_pt_zip(root / "state.step5.pt", step=5)
    orig_lstat = os.lstat
    state_nc = os.path.normcase(os.path.realpath(str(state_pt)))

    def _fake_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = orig_lstat(path, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(path))) == state_nc:
            class _ReparseStat:
                def __getattr__(self, name: str) -> Any:
                    if name == "st_file_attributes":
                        return int(getattr(st, "st_file_attributes", 0) or 0) | REPARSE_FLAG
                    return getattr(st, name)

            return _ReparseStat()  # type: ignore[return-value]
        return st

    monkeypatch.setattr(cpu_export.os, "lstat", _fake_lstat)
    with pytest.raises(ValueError, match="symlink/reparse"):
        export_checkpoint_to_cpu_gguf(state_pt, tok_dir, out_gguf, allowed_root=root)


# --------------------------------------------------------------------------------------
# 2. allow_nan=False in JSON serialization + sanitized export CLI errors
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_write_json_atomic_confined_rejects_nan_and_inf(tmp_path: Path, bad_val: float) -> None:
    root_real = os.path.realpath(str(tmp_path))
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    target = os.path.join(root_real, "receipt.json")
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        _write_json_atomic_confined(target, {"score": bad_val}, root_pfx=root_pfx)
    assert not Path(target).exists()


def test_cli_branches_reject_nan_and_sanitize_export_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cpu_export, "_NO_MMAP_PROCESS_WIDE", cpu_export._NO_MMAP_PROCESS_WIDE)
    # --verify-sonder-model-dir branch rejects NaN
    monkeypatch.setattr(
        cpu_export,
        "verify_sonder_model_dir_bundle",
        lambda *_a, **_kw: {"ok": True, "bad": float("nan")},
    )
    rc_v = cpu_export.main(
        ["--verify-sonder-model-dir", str(tmp_path / "m"), "--allowed-root", str(tmp_path)]
    )
    err_v = capsys.readouterr().err
    assert rc_v == 2
    assert "Bundle verification failed (ValueError):" in err_v

    # --find-latest-checkpoint branch rejects Inf
    monkeypatch.setattr(
        cpu_export,
        "find_latest_checkpoint_metadata",
        lambda *_a, **_kw: {"ok": True, "bad": float("inf")},
    )
    rc_f = cpu_export.main(
        ["--find-latest-checkpoint", str(tmp_path / "r"), "--allowed-root", str(tmp_path)]
    )
    err_f = capsys.readouterr().err
    assert rc_f == 2
    assert "Checkpoint inspection failed (ValueError):" in err_f

    # Export CLI branch rejects NaN and sanitizes raw host paths on failure
    monkeypatch.setattr(
        cpu_export,
        "export_checkpoint_to_cpu_gguf",
        lambda *_a, **_kw: {"ok": True, "bad": float("nan")},
    )
    rc_e1 = cpu_export.main(
        [
            "--state", str(tmp_path / "s.pt"),
            "--tokenizer", str(tmp_path / "tok"),
            "--out", str(tmp_path / "o.gguf"),
            "--allowed-root", str(tmp_path),
        ]
    )
    err_e1 = capsys.readouterr().err
    assert rc_e1 == 2
    assert "Export failed (ValueError):" in err_e1

    canary_path = str(tmp_path / "canary_dir" / "model.pt")
    monkeypatch.setattr(
        cpu_export,
        "export_checkpoint_to_cpu_gguf",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError(f"boom at {canary_path}")),
    )
    rc_e2 = cpu_export.main(
        [
            "--state", str(tmp_path / "s.pt"),
            "--tokenizer", str(tmp_path / "tok"),
            "--out", str(tmp_path / "o.gguf"),
            "--allowed-root", str(tmp_path),
        ]
    )
    err_e2 = capsys.readouterr().err
    assert rc_e2 == 2
    assert "Export failed (ValueError):" in err_e2
    assert "canary_dir" not in err_e2
    assert "<path>" in err_e2


# --------------------------------------------------------------------------------------
# 3. Metadata string length / type / control-character bounds
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("run_id", "r" * (_MAX_METADATA_STR_CHARS + 1), "exceeds cap"),
        ("run_id", "bad\x00id", "control characters"),
        ("run_id", "bad\nid", "control characters"),
        ("run_id", 12345, "must be a string"),
        ("run_id", ["x"], "must be a string"),
        ("tokenizer_sha256", "a" * (_MAX_HASH_STR_CHARS + 1), "exceeds cap"),
        ("tokenizer_sha256", "a\x00b", "control characters"),
        ("tokenizer_sha256", 999, "must be a string"),
        ("manifest_sha256", "b" * (_MAX_HASH_STR_CHARS + 1), "exceeds cap"),
        ("manifest_sha256", "b\rc", "control characters"),
        ("manifest_sha256", {"k": "v"}, "must be a string"),
    ],
)
def test_metadata_string_validation_in_store_and_inspector(
    tmp_path: Path, field: str, value: Any, match: str
) -> None:
    run_dir = tmp_path / "run_meta"
    kwargs: dict[str, Any] = {field: value}
    pt_path = _write_custom_pt_zip(run_dir / "state.step7.pt", step=7, **kwargs)
    with pytest.raises(ValueError, match=match):
        StreamingPtZipStore(pt_path)
    with pytest.raises(ValueError, match=match):
        find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)


def test_metadata_string_validation_accepts_none_and_max_length(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_ok_meta"
    pt_path = _write_custom_pt_zip(
        run_dir / "state.step8.pt",
        step=8,
        run_id=None,
        tokenizer_sha256=None,
        manifest_sha256="f" * _MAX_HASH_STR_CHARS,
    )
    with StreamingPtZipStore(pt_path) as store:
        assert store.run_id == ""
        assert store.tokenizer_sha256 == ""
        assert store.manifest_sha256 == "f" * _MAX_HASH_STR_CHARS

    report = find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)
    assert report["run_id"] == ""
    assert report["tokenizer_sha256"] == ""
    assert report["manifest_sha256"] == "f" * _MAX_HASH_STR_CHARS
    assert report["file_size_bytes"] == pt_path.stat().st_size


# --------------------------------------------------------------------------------------
# 4. Single-pass os.scandir entry counting on flat run_dir
# --------------------------------------------------------------------------------------


def test_find_latest_checkpoint_single_pass_scandir_3000_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "flat_3000"
    run_dir.mkdir()
    # 2,999 noise files + 1 checkpoint = 3,000 entries (> 2048, <= 4096)
    for i in range(2999):
        (run_dir / f"log_{i:04d}.txt").write_bytes(b"")
    pt_path = _write_custom_pt_zip(run_dir / "state.step42.pt", step=42, run_id="flat3k")

    scandir_counts: dict[str, int] = {}
    orig_scandir = os.scandir

    def _spy_scandir(path: Any = ".") -> Any:
        key = os.path.normcase(os.path.realpath(os.fspath(path)))
        scandir_counts[key] = scandir_counts.get(key, 0) + 1
        return orig_scandir(path)

    monkeypatch.setattr(cpu_export.os, "scandir", _spy_scandir)
    with _zero_mmap_zero_live_guard():
        report = find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)

    assert report["step"] == 42
    assert report["run_id"] == "flat3k"
    assert report["candidate_count"] == 1
    assert report["file_size_bytes"] == pt_path.stat().st_size
    run_key = os.path.normcase(os.path.realpath(str(run_dir)))
    assert scandir_counts.get(run_key) == 1


def test_find_latest_checkpoint_still_rejects_over_4096_entries(tmp_path: Path) -> None:
    run_dir = tmp_path / "flat_4097"
    run_dir.mkdir()
    for i in range(4097):
        (run_dir / f"n_{i:04d}.tmp").write_bytes(b"")
    with pytest.raises(ValueError, match="entry cap"):
        find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)


def test_find_latest_checkpoint_runs_subdir_single_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "with_runs"
    runs_sub = run_dir / "runs"
    pt_path = _write_custom_pt_zip(runs_sub / "state.step9.pt", step=9, run_id="nested1pass")

    scandir_counts: dict[str, int] = {}
    orig_scandir = os.scandir

    def _spy_scandir(path: Any = ".") -> Any:
        key = os.path.normcase(os.path.realpath(os.fspath(path)))
        scandir_counts[key] = scandir_counts.get(key, 0) + 1
        return orig_scandir(path)

    monkeypatch.setattr(cpu_export.os, "scandir", _spy_scandir)
    report = find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)
    assert report["step"] == 9
    assert report["file_size_bytes"] == pt_path.stat().st_size
    assert scandir_counts.get(os.path.normcase(os.path.realpath(str(run_dir)))) == 1
    assert scandir_counts.get(os.path.normcase(os.path.realpath(str(runs_sub)))) == 1


# --------------------------------------------------------------------------------------
# 5. Behavioral CPU-only tests & AST check for 4 wired Wave-23 orrery/*.py orphans
# --------------------------------------------------------------------------------------


def test_wave23_orphan_1_denied_actions_wired_into_runtime_protocol(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    with _zero_mmap_zero_live_guard():
        x86_summary = exec_isolation.seccomp_policy_summary("amd64")
        arm_summary = exec_isolation.seccomp_policy_summary("aarch64")
        proto = cplm_turnkey.inspect_runtime_execution_protocol()
        rc = cplm_turnkey.main(["--inspect-runtime-protocol"])
    out = capsys.readouterr().out
    assert rc == 0
    assert x86_summary["arch"] == "x86_64"
    assert x86_summary["denied_syscall_count"] == len(seccomp.denied_actions("x86_64"))
    assert "clone3" in x86_summary["enosys_syscalls"]
    assert arm_summary["arch"] == "aarch64"
    assert arm_summary["denied_syscall_count"] == len(seccomp.denied_actions("aarch64"))
    assert proto["seccomp_policy"]["denied_syscall_count"] == len(
        seccomp.denied_actions(proto["seccomp_policy"]["arch"])
    )
    assert json.loads(out)["seccomp_policy"] == proto["seccomp_policy"]

    with pytest.raises(ValueError, match="Unsupported seccomp architecture"):
        exec_isolation.seccomp_policy_summary("mips64")


def test_wave23_orphan_2_simpo_loss_delegated_from_preference_loss() -> None:
    chosen = torch.tensor([-6.0, -12.0], dtype=torch.float32, requires_grad=True)
    rejected = torch.tensor([-9.0, -8.0], dtype=torch.float32, requires_grad=True)
    len_c = torch.tensor([3.0, 6.0], dtype=torch.float32)
    len_r = torch.tensor([3.0, 2.0], dtype=torch.float32)

    with _zero_mmap_zero_live_guard():
        l_pref, m_pref = posttrain_preferences.preference_loss(
            chosen,
            rejected,
            beta=2.0,
            loss_type="simpo",
            chosen_lengths=len_c,
            rejected_lengths=len_r,
            simpo_gamma=0.5,
        )
        l_direct, m_direct = posttrain_preferences.simpo_loss(
            chosen.detach(), rejected.detach(), len_c, len_r, beta=2.0, gamma=0.5
        )
        expected_m = 2.0 * ((chosen.detach() / len_c) - (rejected.detach() / len_r)) - 0.5
        torch.testing.assert_close(m_pref, expected_m, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(l_pref, -F.logsigmoid(expected_m), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(m_pref, m_direct, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(l_pref, l_direct, atol=1e-6, rtol=1e-6)
        l_pref.mean().backward()
        assert chosen.grad is not None and rejected.grad is not None
        assert torch.isfinite(chosen.grad).all() and torch.isfinite(rejected.grad).all()

    with pytest.raises(ValueError, match="SimPO requires chosen_lengths and rejected_lengths"):
        posttrain_preferences.preference_loss(chosen.detach(), rejected.detach(), loss_type="simpo")


def test_wave23_orphan_3_replace_token_embeddings_wired_in_resize() -> None:
    with _zero_mmap_zero_live_guard():
        # Tied embeddings case
        model_tied = _tiny_v3_model(use_span_delta=False, tie_word_embeddings=True)
        # Early no-op path returns current embeddings unchanged
        same = model_tied.resize_token_embeddings(None)
        assert same is model_tied.get_input_embeddings()
        resized = model_tied.resize_token_embeddings(80, mean_resizing=False)
        assert resized is model_tied.get_input_embeddings()
        assert resized.weight.shape == (80, 32)
        assert model_tied.get_output_embeddings().weight.shape == (80, 32)
        assert model_tied.get_output_embeddings().weight.data_ptr() == resized.weight.data_ptr()

        # Untied embeddings case stays untied
        model_untied = _tiny_v3_model(use_span_delta=False, tie_word_embeddings=False)
        resized_u = model_untied.resize_token_embeddings(72, mean_resizing=False)
        assert resized_u.weight.shape == (72, 32)
        assert model_untied.get_output_embeddings().weight.shape == (72, 32)
        assert model_untied.get_output_embeddings().weight.data_ptr() != resized_u.weight.data_ptr()


def test_wave23_orphan_4_evaluate_proposals_wired_in_generate_v3_tree_search() -> None:
    with _zero_mmap_zero_live_guard():
        model = _tiny_v3_model(use_span_delta=True)
        ids = torch.tensor([[1, 5, 6, 7]], dtype=torch.long)

        # Disabled default preserves exact shape/no span_proposals key
        out_off, det_off = v3_core.generate_v3_tree_search(
            model, ids, max_new_tokens=0, return_details=True
        )
        assert torch.equal(out_off, ids)
        assert "span_proposals" not in det_off

        # Enabled evaluates via SpanDeltaHead.evaluate_proposals
        out_on, det_on = v3_core.generate_v3_tree_search(
            model,
            ids,
            max_new_tokens=0,
            return_details=True,
            enable_span_proposals=True,
            span_gate_threshold=0.5,
        )
        assert torch.equal(out_on, ids)
        sp = det_on["span_proposals"]
        assert sp["enabled"] is True
        assert sp["proposals_evaluated"] == ids.numel()
        assert 0.0 <= sp["mean_gate_prob"] <= 1.0

        # Left-padded attention_mask skips leading pad query positions cleanly
        left_mask = torch.tensor([[0, 1, 1, 1]], dtype=torch.long)
        out_lp, det_lp = v3_core.generate_v3_tree_search(
            model,
            ids,
            attention_mask=left_mask,
            max_new_tokens=0,
            return_details=True,
            enable_span_proposals=True,
        )
        assert torch.equal(out_lp, ids)
        sp_lp = det_lp["span_proposals"]
        assert sp_lp["enabled"] is True
        assert sp_lp["proposals_evaluated"] == 3
        assert 0.0 <= sp_lp["mean_gate_prob"] <= 1.0

        # Heterogeneous multi-row left-padding keeps positions valid across all rows
        ids_2 = torch.tensor([[0, 0, 5, 6], [1, 5, 6, 7]], dtype=torch.long)
        left_mask_2 = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
        out_lp2, det_lp2 = v3_core.generate_v3_tree_search(
            model,
            ids_2,
            attention_mask=left_mask_2,
            max_new_tokens=0,
            return_details=True,
            enable_span_proposals=True,
        )
        assert torch.equal(out_lp2, ids_2)
        sp_lp2 = det_lp2["span_proposals"]
        assert sp_lp2["enabled"] is True
        assert sp_lp2["proposals_evaluated"] == 4
        assert 0.0 <= sp_lp2["mean_gate_prob"] <= 1.0

        # All-masked attention_mask disables proposal evaluation cleanly without raising
        zero_mask = torch.zeros_like(ids)
        _out_zm, det_zm = v3_core.generate_v3_tree_search(
            model,
            ids,
            attention_mask=zero_mask,
            max_new_tokens=0,
            return_details=True,
            enable_span_proposals=True,
        )
        assert det_zm["span_proposals"] == {"enabled": False, "proposals_evaluated": 0}

        # Generation-loop branch (k > 1, max_new_tokens >= 2 with mental_compiler_head)
        tree_model = _tiny_v3_model(use_span_delta=True, use_mental_compiler=True)
        out_tree, det_tree = v3_core.generate_v3_tree_search(
            tree_model,
            ids,
            k=2,
            max_new_tokens=2,
            branch_horizon=4,
            return_details=True,
            enable_span_proposals=True,
        )
        assert out_tree.shape[0] == 1 and out_tree.shape[1] >= ids.shape[1]
        sp_tree = det_tree["span_proposals"]
        assert sp_tree["enabled"] is True
        assert sp_tree["proposals_evaluated"] == out_tree.numel()
        assert 0.0 <= sp_tree["mean_gate_prob"] <= 1.0

        # Model without SpanDeltaHead reports enabled=False cleanly
        plain = _tiny_v3_model(use_span_delta=False)
        _out_p, det_p = v3_core.generate_v3_tree_search(
            plain,
            ids,
            max_new_tokens=0,
            return_details=True,
            enable_span_proposals=True,
        )
        assert det_p["span_proposals"] == {"enabled": False, "proposals_evaluated": 0}


def test_wave23_orphans_have_production_callers_in_ast() -> None:
    targets = {
        ("orrery/exec_isolation/__init__.py", "denied_actions"),
        ("orrery/posttrain_preferences.py", "simpo_loss"),
        ("orrery/modeling_orrery.py", "replace_token_embeddings"),
        ("orrery/v3_core.py", "evaluate_proposals"),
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
