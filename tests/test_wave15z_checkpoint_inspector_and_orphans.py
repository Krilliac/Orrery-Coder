"""Wave-15Z tests: zero-mmap checkpoint inspector, Wave-15Y R2 polish, and 4 wired Wave-22 orphans."""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import pickle
import re
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch

from orrery import artifact_paths, formats, quality_baseline, tool_protocol
from orrery import export_checkpoint_cpu_gguf as cpu_export
from orrery.configuration_orrery import OrreryConfig
from orrery.export_checkpoint_cpu_gguf import (
    _CLI_PATH_REDACT_RE,
    _format_sanitized_verify_error,
    _read_confined_config,
    _read_confined_regular_text,
    find_latest_checkpoint_metadata,
    verify_sonder_model_dir_bundle,
)
from orrery.export_gguf import gguf_tensor_names
from orrery.path_confinement import REPARSE_FLAG
from tests.test_wave15w_cpu_export_and_orphans import (
    _run_with_mmap_counter,
    _save_synthetic_moe_pt,
    _tiny_moe_config,
)
from tests.test_wave15y_verify_bundle_and_orphans import (
    _assert_no_host_paths,
    _cpu_env,
    _load_manifest,
    _make_staged_bundle,
    _save_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"


def _write_minimal_pt_zip(
    pt_path: Path,
    *,
    step: int,
    tokens_seen: int = 12345,
    run_id: str = "synth_run",
    tokenizer_sha256: str = "a" * 64,
    manifest_sha256: str = "b" * 64,
    model_config: dict[str, Any] | None = None,
    model_keys: tuple[str, ...] = ("model.embed_tokens.weight",),
    include_storage_bytes: bool = False,
    corrupt_storage_bytes: bool = False,
) -> Path:
    """Create a synthetic PyTorch-style ZIP `.pt` archive without touching torch.save payload writers."""
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    # Build minimal pickle referencing inert tensor rebuild + FloatStorage persistent_load
    from torch._utils import _rebuild_tensor_v2  # noqa: PLC0415

    sd: dict[str, Any] = {}
    storage_keys: list[str] = []
    for idx, key in enumerate(model_keys):
        sk = str(idx)
        storage_keys.append(sk)
        # Use a custom pickler below to emit persistent_id without writing giant buffers.
        sd[key] = ("__LAZY__", sk, "cpu", 4, (2, 2), (2, 1))

    opt_sk = "opt_99"
    payload: dict[str, Any] = {
        "step": step,
        "tokens_seen": tokens_seen,
        "tokenizer_sha256": tokenizer_sha256,
        "manifest_sha256": manifest_sha256,
        "extra": {
            "run_id": run_id,
            "run_config": ({"model_config": model_config} if model_config is not None else {}),
        },
        "model_state_dict": sd,
        "optimizer_state_dict": {"state": {"0": ("__LAZY__", opt_sk, "cpu", 1024, (1024,), (1,))}},
    }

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

    def _convert(obj: Any) -> Any:
        if isinstance(obj, tuple) and len(obj) == 6 and obj[0] == "__LAZY__":
            return _SentinelTensor(obj[1], obj[2], obj[3], obj[4], obj[5])
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        return obj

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

    buf = io.BytesIO()
    _MetaPickler(buf, protocol=4).dump(_convert(payload))
    pkl_bytes = buf.getvalue()

    with zipfile.ZipFile(pt_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", pkl_bytes)
        if include_storage_bytes:
            for sk in storage_keys:
                zf.writestr(f"archive/data/{sk}", b"\x00" * 16)
            zf.writestr(f"archive/data/{opt_sk}", b"\x00" * 4096)
        elif corrupt_storage_bytes:
            # Deliberately write truncated/corrupt bytes for model & optimizer entries
            for sk in storage_keys:
                zf.writestr(f"archive/data/{sk}", b"CORRUPT")
            zf.writestr(f"archive/data/{opt_sk}", b"BAD_OPT")
    return pt_path


def _run_find_latest_cli(
    run_dir: Path,
    allowed_root: Path,
    *,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "orrery.export_checkpoint_cpu_gguf",
        "--find-latest-checkpoint",
        str(run_dir),
        "--allowed-root",
        str(allowed_root),
    ]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )


# --------------------------------------------------------------------------------------
# 1. Wave-15Y R2 polish items
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:11439", "http://127.0.0.1:11439"),
        ("http://127.0.0.1:11439/v1/chat/completions", "http://127.0.0.1:11439/v1/chat/completions"),
        ("https://example.com:8443/api", "https://example.com:8443/api"),
        ("endpoint=http://localhost:11435/health", "endpoint=http://localhost:11435/health"),
        (r"C:\foo\bar.gguf", "<path>"),
        ("D:/bar/baz", "<path>"),
        (r"'C:\secret\tok'", "'<path>'"),
        (r"path=C:\secret\file.pt", "path=<path>"),
        ("failed at " + "\\".join(("C:", "Users", "alice", "model.gguf")) + " via http://127.0.0.1:11439",
         "failed at <path> via http://127.0.0.1:11439"),
        (r"\\server\share\file.pt", "<path>"),
    ],
)
def test_cli_path_redact_preserves_urls_and_redacts_paths(raw: str, expected: str) -> None:
    assert _CLI_PATH_REDACT_RE.sub("<path>", raw) == expected


def test_format_sanitized_verify_error_preserves_loopback_url() -> None:
    exc = ValueError(r"TOML inference.url mismatch vs http://127.0.0.1:11439 reading C:\secret\a.toml")
    out = _format_sanitized_verify_error(exc)
    assert "http://127.0.0.1:11439" in out
    assert r"C:\secret" not in out
    assert "<path>" in out


def test_verify_bundle_rejects_standalone_model_dir_flag(tmp_path: Path) -> None:
    model_dir, _info = _make_staged_bundle(tmp_path, alias="orrery")
    man_path, manifest = _load_manifest(model_dir, "orrery")
    manifest["sonder_infer_args"] = [*manifest["sonder_infer_args"], "--model-dir", "evil"]
    _save_manifest(man_path, manifest)

    with pytest.raises(ValueError, match="'--model-dir' override forbidden"):
        verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path, alias="orrery")

    # Also reject trailing standalone flag without argument
    manifest["sonder_infer_args"] = [*manifest["sonder_infer_args"][:-2], "--model-dir"]
    _save_manifest(man_path, manifest)
    with pytest.raises(ValueError, match="'--model-dir' override forbidden"):
        verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path, alias="orrery")


def test_confined_readers_wrap_missing_file_and_close_fd_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_real = os.path.realpath(str(tmp_path))
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    missing = os.path.join(root_real, "does_not_exist.json")

    with pytest.raises(FileNotFoundError, match=r"^Missing manifest_file$"):
        _read_confined_regular_text(missing, root_pfx=root_pfx, label="manifest_file")
    with pytest.raises(FileNotFoundError, match=r"^Missing base_config_path$"):
        _read_confined_config(missing, root_pfx=root_pfx)

    # Confirm fd is closed in finally if os.fstat raises after os.open succeeds
    cfg_file = Path(root_real) / "base.json"
    cfg_file.write_text('{"model_type": "orrery"}\n', encoding="utf-8")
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

    orig_fstat = os.fstat

    def _boom_fstat(fd: int) -> os.stat_result:
        if fd in opened_fds:
            raise RuntimeError("injected fstat failure")
        return orig_fstat(fd)

    monkeypatch.setattr(cpu_export.os, "open", _track_open)
    monkeypatch.setattr(cpu_export.os, "close", _track_close)
    monkeypatch.setattr(cpu_export.os, "fstat", _boom_fstat)

    with pytest.raises(RuntimeError, match="injected fstat failure"):
        _read_confined_config(str(cfg_file), root_pfx=root_pfx)
    assert len(opened_fds) == 1
    assert closed_fds == opened_fds


# --------------------------------------------------------------------------------------
# 2. find_latest_checkpoint_metadata & --find-latest-checkpoint CLI
# --------------------------------------------------------------------------------------


def test_find_latest_checkpoint_metadata_full_synth_moe_and_gguf_mapping(tmp_path: Path) -> None:
    pt_path, _tok_dir, cfg_dict = _save_synthetic_moe_pt(tmp_path, step=3364, tokens_seen=800000)
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()
    target = run_dir / "state.step000003364.pt"
    pt_path.replace(target)

    # Expected GGUF mapping sum directly from gguf_tensor_names
    norm_cfg = dict(cfg_dict)
    norm_cfg.pop("__recorded__", None)
    norm_cfg.setdefault("model_type", "orrery")
    if not (
        norm_cfg.get("prelude_layer_types")
        or norm_cfg.get("trunk_layer_types")
        or norm_cfg.get("coda_layer_types")
    ):
        norm_cfg = OrreryConfig(**norm_cfg).to_dict()
    with cpu_export.StreamingPtZipStore(target) as store:
        expected_mapped = sum(len(gguf_tensor_names(k, norm_cfg)) for k in store.keys())
        expected_tensor_count = len(store.keys())

    report, mmap_cnt = _run_with_mmap_counter(
        lambda: find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)
    )
    assert mmap_cnt == 0
    assert report == {
        "ok": True,
        "schema": "orrery_checkpoint_metadata_inspection_v1",
        "checkpoint_filename": "state.step000003364.pt",
        "relative_path": "state.step000003364.pt",
        "candidate_count": 1,
        "file_size_bytes": target.stat().st_size,
        "step": 3364,
        "tokens_seen": 800000,
        "run_id": "synth_moe_15w",
        "tokenizer_sha256": report["tokenizer_sha256"],
        "manifest_sha256": "abc",
        "tensor_count": expected_tensor_count,
        "mapped_gguf_tensor_count": expected_mapped,
        "has_model_config": True,
        "opened_storage_entries": 0,
    }
    assert len(report["tokenizer_sha256"]) == 64
    assert report["mapped_gguf_tensor_count"] > 0
    _assert_no_host_paths(json.dumps(report), tmp_path)

    proc = _run_find_latest_cli(run_dir, tmp_path)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    _assert_no_host_paths(proc.stdout, tmp_path)
    assert json.loads(proc.stdout.strip()) == report


def test_find_latest_checkpoint_zero_payload_with_missing_or_corrupt_zip_entries(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_corrupt_payload"
    pt_missing = _write_minimal_pt_zip(
        run_dir / "state.step000000009.pt",
        step=9,
        model_config=None,
        include_storage_bytes=False,
        corrupt_storage_bytes=False,
    )
    pt_corrupt = _write_minimal_pt_zip(
        run_dir / "runs" / "exp1" / "state.step000000010.pt",
        step=10,
        tokens_seen=99999,
        run_id="exp1",
        model_config={"model_type": "other"},  # non-orrery config -> falls back to None
        include_storage_bytes=False,
        corrupt_storage_bytes=True,
    )
    # Ignored partial / tmp / non-matching files with higher numbers
    (run_dir / "state.step000099999.pt.tmp").write_bytes(b"not a zip")
    (run_dir / "state.step000099998.pt.part").write_bytes(b"not a zip")
    (run_dir / "latest.pt").write_bytes(b"not a zip")
    (run_dir / "state.step.pt").write_bytes(b"not a zip")

    assert pt_missing.exists() and pt_corrupt.exists()
    report, mmap_cnt = _run_with_mmap_counter(
        lambda: find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)
    )
    assert mmap_cnt == 0
    assert report["checkpoint_filename"] == "state.step000000010.pt"
    assert report["relative_path"] == "runs/exp1/state.step000000010.pt"
    assert report["candidate_count"] == 2
    assert report["step"] == 10
    assert report["tokens_seen"] == 99999
    assert report["run_id"] == "exp1"
    assert report["tensor_count"] == 1
    assert report["has_model_config"] is True
    assert report["mapped_gguf_tensor_count"] is None
    assert report["opened_storage_entries"] == 0


def test_find_latest_checkpoint_tiebreak_and_child_dir_discovery(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs_root"
    p_a = _write_minimal_pt_zip(run_dir / "alpha" / "state.step100.pt", step=100, run_id="alpha")
    p_b = _write_minimal_pt_zip(run_dir / "beta" / "state.step100.pt", step=100, run_id="beta")
    fixed_ns = 1_700_000_000_000_000_000
    os.utime(p_a, ns=(fixed_ns, fixed_ns))
    os.utime(p_b, ns=(fixed_ns, fixed_ns))

    # Same step & mtime -> rel_path tie-break picks "beta/state.step100.pt"
    report = find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)
    assert report["relative_path"] == "beta/state.step100.pt"
    assert report["candidate_count"] == 2

    # Newer mtime on alpha wins when step is equal
    os.utime(p_a, ns=(fixed_ns + 5_000_000_000, fixed_ns + 5_000_000_000))
    report2 = find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)
    assert report2["relative_path"] == "alpha/state.step100.pt"


def test_find_latest_checkpoint_missing_and_scan_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty_run"
    empty.mkdir()
    (empty / "state.step0001.pt.tmp").write_bytes(b"partial")
    with pytest.raises(FileNotFoundError, match=r"No state\.step\*\.pt checkpoints found in run_dir"):
        find_latest_checkpoint_metadata(empty, allowed_root=tmp_path)

    crowded = tmp_path / "crowded"
    crowded.mkdir()
    for i in range(6):
        (crowded / f"noise_{i}.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(cpu_export, "_MAX_CHECKPOINT_SCAN_ENTRIES", 5)
    with pytest.raises(ValueError, match="entry cap"):
        find_latest_checkpoint_metadata(crowded, allowed_root=tmp_path)

    monkeypatch.setattr(cpu_export, "_MAX_CHECKPOINT_SCAN_ENTRIES", 4096)
    monkeypatch.setattr(cpu_export, "_MAX_CHECKPOINT_SCAN_DIRS", 3)
    for i in range(4):
        (crowded / f"sub_{i}").mkdir()
    with pytest.raises(ValueError, match="directory cap"):
        find_latest_checkpoint_metadata(crowded, allowed_root=tmp_path)


def test_find_latest_checkpoint_confinement_and_symlink_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    run_dir = root / "run_ok"
    _write_minimal_pt_zip(run_dir / "state.step10.pt", step=10)

    with pytest.raises(ValueError, match="escapes allowed_root"):
        find_latest_checkpoint_metadata(outside, allowed_root=root)
    with pytest.raises(ValueError, match="escapes allowed_root"):
        find_latest_checkpoint_metadata(root, allowed_root=root)
    with pytest.raises(ValueError, match="Parent traversal"):
        find_latest_checkpoint_metadata(root / ".." / "outside", allowed_root=root)
    with pytest.raises(ValueError, match="NUL byte"):
        find_latest_checkpoint_metadata(f"{run_dir}\x00x", allowed_root=root)
    reg_file = root / "not_a_dir.txt"
    reg_file.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a directory"):
        find_latest_checkpoint_metadata(reg_file, allowed_root=root)
    with pytest.raises(FileNotFoundError, match="Missing run_dir"):
        find_latest_checkpoint_metadata(root / "nonexistent", allowed_root=root)

    # Simulated reparse point on a higher-step candidate must be ignored
    evil_pt = _write_minimal_pt_zip(run_dir / "state.step999999.pt", step=999999)
    evil_real = os.path.normcase(os.path.realpath(str(evil_pt)))
    orig_lstat = os.lstat

    def _fake_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = orig_lstat(path, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(path))) == evil_real:
            # Wrap stat_result to expose Windows REPARSE_FLAG attribute
            class _ReparseStat:
                def __getattr__(self, name: str) -> Any:
                    if name == "st_file_attributes":
                        return int(getattr(st, "st_file_attributes", 0) or 0) | REPARSE_FLAG
                    return getattr(st, name)

            return _ReparseStat()  # type: ignore[return-value]
        return st

    monkeypatch.setattr(cpu_export.os, "lstat", _fake_lstat)
    report = find_latest_checkpoint_metadata(run_dir, allowed_root=root)
    assert report["checkpoint_filename"] == "state.step10.pt"
    assert report["candidate_count"] == 1

    # Simulated symlink on run_dir itself must be rejected
    run_real = os.path.normcase(os.path.realpath(str(run_dir)))

    def _fake_lstat_run_dir(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = orig_lstat(path, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(path))) == run_real:
            class _SymlinkStat:
                def __getattr__(self, name: str) -> Any:
                    if name == "st_mode":
                        return stat.S_IFLNK | 0o777
                    return getattr(st, name)

            return _SymlinkStat()  # type: ignore[return-value]
        return st

    monkeypatch.setattr(cpu_export.os, "lstat", _fake_lstat_run_dir)
    with pytest.raises(ValueError, match="symlink/reparse"):
        find_latest_checkpoint_metadata(run_dir, allowed_root=root)


def test_find_latest_checkpoint_cli_mutex_and_sanitized_errors(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_cli"
    run_dir.mkdir()

    # Missing checkpoint -> rc=2, sanitized stderr
    proc_missing = _run_find_latest_cli(run_dir, tmp_path)
    assert proc_missing.returncode == 2
    assert proc_missing.stderr.startswith("Checkpoint inspection failed (FileNotFoundError):")
    _assert_no_host_paths(proc_missing.stderr, tmp_path)

    # Corrupt ZIP -> rc=2, sanitized stderr
    (run_dir / "state.step1.pt").write_bytes(b"not a zip archive")
    proc_zip = _run_find_latest_cli(run_dir, tmp_path)
    assert proc_zip.returncode == 2
    assert "Checkpoint inspection failed (BadZipFile):" in proc_zip.stderr
    _assert_no_host_paths(proc_zip.stderr, tmp_path)

    # Malicious pickle global -> rc=2, sanitized stderr
    evil_zip = run_dir / "state.step2.pt"
    with zipfile.ZipFile(evil_zip, mode="w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"x": os.system}))
    proc_pkl = _run_find_latest_cli(run_dir, tmp_path)
    assert proc_pkl.returncode == 2
    assert "Checkpoint inspection failed (UnpicklingError):" in proc_pkl.stderr
    _assert_no_host_paths(proc_pkl.stderr, tmp_path)

    # Oversized >4300-digit integer in metadata -> json.dumps inside try catches ValueError cleanly (rc=2)
    huge_zip = run_dir / "state.step3.pt"
    _write_minimal_pt_zip(huge_zip, step=10**5000, tokens_seen=1)
    proc_huge = _run_find_latest_cli(run_dir, tmp_path)
    assert proc_huge.returncode == 2
    assert "Checkpoint inspection failed (ValueError):" in proc_huge.stderr
    _assert_no_host_paths(proc_huge.stderr, tmp_path)

    # Mutex conflicts with all 6 forbidden flags
    for flag, val in (
        ("--verify-sonder-model-dir", str(tmp_path / "m")),
        ("--state", str(tmp_path / "s.pt")),
        ("--tokenizer", str(tmp_path / "tok")),
        ("--out", str(tmp_path / "out.gguf")),
        ("--base-config", str(tmp_path / "cfg.json")),
        ("--write-sonder-model-dir", str(tmp_path / "wm")),
    ):
        proc = _run_find_latest_cli(run_dir, tmp_path, extra_args=[flag, val])
        assert proc.returncode == 2
        assert "cannot be combined with" in proc.stderr


# --------------------------------------------------------------------------------------
# 3. Direct tests & AST production-caller verification for all 4 Wave-22 orphans
# --------------------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive NTFS RUNS/runs dedup test")
def test_find_latest_checkpoint_dedups_case_variant_dirs(tmp_path: Path) -> None:
    """Case-insensitive NTFS RUNS/ vs runs/ must not double-scan or double-count candidate_count."""
    run_dir = tmp_path / "run_case"
    _write_minimal_pt_zip(run_dir / "RUNS" / "exp_a" / "state.step000000010.pt", step=10)
    report = find_latest_checkpoint_metadata(run_dir, allowed_root=tmp_path)
    assert report["candidate_count"] == 1
    assert report["step"] == 10


def test_wave22_orphan_default_corpus_dirs_wired_in_fetch_cli(tmp_path: Path) -> None:
    if str(_FACTORY_DIR) not in sys.path:
        sys.path.insert(0, str(_FACTORY_DIR))
    import fetch_multilang_corpus as fm  # noqa: PLC0415

    explicit_work = tmp_path / "work"
    args = fm.parse_args(["--status", "--work-root", str(explicit_work)])
    expected = artifact_paths.default_corpus_dirs(explicit_work)
    assert args.out_dir == expected["raw_dir"]
    assert args.tmp_dir == expected["tmp_dir"]


def test_wave22_orphan_heldout_file_path_wired_in_build_anchor(tmp_path: Path) -> None:
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    doc = {"text": "def f():\n    return 1\n", "path": "a.py", "sha1": "1" * 40, "repo": "r", "license": "MIT"}
    raw = (json.dumps(doc) + "\n").encode("utf-8")
    heldout_name = "heldout_python_gen1.jsonl"
    (split_dir / heldout_name).write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    manifest = {
        "languages": ["python"],
        "document_format": formats.FILE_SEP + "v1",
        "heldout_files": {"heldout_python.jsonl": heldout_name},
        "heldout_files_sha256": {heldout_name: sha},
    }
    man_path = split_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "anchor"
    result = quality_baseline.build_anchor(man_path, out_dir, chars_per_language=5)
    assert result["per_language"]["python"]["docs"] == 1
    assert result["per_language"]["python"]["unique_repos"] == 1

    # Traversal in heldout_files is now rejected by heldout_file_path
    bad_manifest = dict(manifest)
    bad_manifest["heldout_files"] = {"heldout_python.jsonl": "../evil.jsonl"}
    bad_path = split_dir / "bad_manifest.json"
    bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid manifest held-out filename"):
        quality_baseline.build_anchor(bad_path, tmp_path / "anchor_bad", chars_per_language=5)


def test_wave22_orphan_use_schema_wired_in_tool_protocol_summary() -> None:
    before = tool_protocol.active_schema()
    try:
        default_summary = tool_protocol.tool_protocol_summary()
        assert default_summary["active_schema"] == before
        assert tool_protocol.active_schema() == before

        tooluse_summary = tool_protocol.tool_protocol_summary("tooluse")
        assert tooluse_summary["active_schema"] == "tooluse"
        assert "run" in tooluse_summary["active_actions"]
        assert tool_protocol.active_schema() == before

        with pytest.raises(ValueError, match="unknown tool schema"):
            tool_protocol.tool_protocol_summary("nonexistent_schema")
        assert tool_protocol.active_schema() == before
    finally:
        tool_protocol.set_schema(before)


def test_wave22_orphans_have_production_callers_in_ast() -> None:
    # All 4 orrery/*.py Wave-22 orphans + default_corpus_dirs in orrery-zero/factory/ (5 total)
    targets = {
        ("orrery/export_checkpoint_cpu_gguf.py", "gguf_tensor_names"),
        ("orrery/quality_baseline.py", "heldout_file_path"),
        ("orrery/quality_baseline.py", "repository_id"),
        ("orrery/tool_protocol.py", "use_schema"),
        ("orrery-zero/factory/fetch_multilang_corpus.py", "default_corpus_dirs"),
    }
    for rel, sym in targets:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        call_count = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if (isinstance(fn, ast.Name) and fn.id == sym) or (
                    isinstance(fn, ast.Attribute) and fn.attr == sym
                ):
                    call_count += 1
        assert call_count >= 1, f"{rel}:{sym} has no AST call site in production code"
