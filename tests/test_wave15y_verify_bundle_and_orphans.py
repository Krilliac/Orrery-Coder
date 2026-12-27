"""Wave-15Y tests: read-only --verify-sonder-model-dir validator and 4 wired Wave-21 AST orphans."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from orrery import artifact_paths, dataset_files, hf_pro_stream
from orrery import export_checkpoint_cpu_gguf as cpu_export
from orrery.configuration_orrery import OrreryConfig
from orrery.export_checkpoint_cpu_gguf import (
    _MAX_CONFIG_BYTES,
    export_checkpoint_to_cpu_gguf,
    stage_sonder_model_dir_bundle,
    verify_sonder_model_dir_bundle,
)
from orrery.export_gguf import GGUF_MAGIC, read_gguf_header
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.path_confinement import REPARSE_FLAG
from tests.test_wave15w_cpu_export_and_orphans import (
    _run_with_mmap_counter,
    _save_synthetic_moe_pt,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_DRIVE_LETTER_RE = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    return env


def _assert_no_host_paths(text: str, root: Path) -> None:
    assert str(root) not in text
    assert not _DRIVE_LETTER_RE.search(text), f"Drive letter leaked in output: {text!r}"
    assert "Users\\" not in text and "Users/" not in text
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if len(user) >= 3:
        assert user.lower() not in text.lower(), f"Username leaked in output: {text!r}"


def _make_staged_bundle(
    base_dir: Path,
    *,
    alias: str = "orrery",
    step: int = 3364,
    tokens_seen: int = 800000,
    context_length: int = 16384,
    sonder_num_ctx: int = 8192,
    infer_port: int = 11439,
    runtime_port: int = 11435,
    monkeypatch: pytest.MonkeyPatch | None = None,
    force_copy: bool = False,
) -> tuple[Path, dict[str, Any]]:
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(base_dir, step=step, tokens_seen=tokens_seen)
    out_gguf = base_dir / "export" / "model.gguf"
    export_checkpoint_to_cpu_gguf(
        pt_path,
        tok_dir,
        out_gguf,
        allowed_root=base_dir,
        configure_chat=True,
        role="chat",
    )
    if force_copy and monkeypatch is not None:
        def _fail_link(_src: str, _dst: str) -> None:
            raise OSError("simulated cross-device link")

        monkeypatch.setattr(cpu_export.os, "link", _fail_link)
    model_dir = base_dir / "models"
    info = stage_sonder_model_dir_bundle(
        out_gguf,
        model_dir,
        allowed_root=base_dir,
        alias=alias,
        step=step,
        tokens_seen=tokens_seen,
        run_id="wave15y_synth",
        context_length=context_length,
        sonder_num_ctx=sonder_num_ctx,
        infer_port=infer_port,
        runtime_port=runtime_port,
    )
    return model_dir, info


def _run_verify_cli(
    model_dir: Path,
    allowed_root: Path,
    *,
    alias: str | None = None,
    extra_args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "orrery.export_checkpoint_cpu_gguf",
        "--verify-sonder-model-dir",
        str(model_dir),
        "--allowed-root",
        str(allowed_root),
    ]
    if alias is not None:
        cmd.extend(["--sonder-model-alias", alias])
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


def _unlink_alias_to_copy(model_dir: Path, alias: str = "orrery") -> tuple[Path, Path]:
    gguf_file = model_dir / f"{alias}.gguf"
    alias_file = model_dir / alias
    tmp_copy = model_dir / f"{alias}.copy_tmp"
    shutil.copy2(alias_file, tmp_copy)
    alias_file.unlink()
    tmp_copy.rename(alias_file)
    return gguf_file, alias_file


def _load_manifest(model_dir: Path, alias: str = "orrery") -> tuple[Path, dict[str, Any]]:
    path = model_dir / f"{alias}.sonder_bundle.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def _save_manifest(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# 1. Round-trip happy paths (API + CLI, hardlink + copy, read-only, zero mmap)
# --------------------------------------------------------------------------------------


def test_verify_bundle_roundtrip_hardlinked_api_and_cli(tmp_path: Path) -> None:
    model_dir, info = _make_staged_bundle(
        tmp_path, alias="orrery", step=3364, tokens_seen=800000, context_length=16384, sonder_num_ctx=8192
    )
    before_entries = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in model_dir.iterdir())

    report, mmap_cnt = _run_with_mmap_counter(
        lambda: verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path, alias="orrery")
    )
    assert mmap_cnt == 0
    assert report["ok"] is True
    assert report["schema"] == "orrery_sonder_model_bundle_verification_v1"
    assert report["alias"] == "orrery"
    assert report["gguf_filename"] == "orrery.gguf"
    assert report["toml_filename"] == "sonder_cpu_orrery.toml"
    assert report["step"] == 3364
    assert report["tokens_seen"] == 800000
    assert report["file_size_bytes"] == info["file_size_bytes"]
    assert report["tensor_count"] == info["tensor_count"]
    assert report["kv_count"] > 0
    assert report["recommended_context_length"] == 16384
    assert report["recommended_sonder_num_ctx"] == 8192
    assert report["infer_port"] == 11439
    assert report["runtime_port"] == 11435
    assert report["hardlinked"] is True
    assert report["manifest_hardlinked"] is True

    _assert_no_host_paths(json.dumps(report), tmp_path)

    # Read-only guarantee: directory contents and mtimes untouched
    after_entries = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in model_dir.iterdir())
    assert after_entries == before_entries

    proc = _run_verify_cli(model_dir, tmp_path, alias="orrery")
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    _assert_no_host_paths(proc.stdout, tmp_path)
    cli_report = json.loads(proc.stdout.strip())
    assert cli_report == report


def test_verify_bundle_copy_fallback_and_hardlink_drift_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir, _info = _make_staged_bundle(
        tmp_path,
        alias="orrery_cpu",
        step=1234,
        tokens_seen=500000,
        context_length=8192,
        sonder_num_ctx=4096,
        infer_port=11539,
        runtime_port=11535,
        monkeypatch=monkeypatch,
        force_copy=True,
    )
    report, mmap_cnt = _run_with_mmap_counter(
        lambda: verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path, alias="orrery_cpu")
    )
    assert mmap_cnt == 0
    assert report["hardlinked"] is False
    assert report["manifest_hardlinked"] is False
    assert report["infer_port"] == 11539
    assert report["runtime_port"] == 11535

    # Simulate manifest claiming hardlinked=true while disk files are separate copies
    man_path, manifest = _load_manifest(model_dir, "orrery_cpu")
    manifest["hardlinked"] = True
    _save_manifest(man_path, manifest)
    report2 = verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path, alias="orrery_cpu")
    assert report2["hardlinked"] is False
    assert report2["manifest_hardlinked"] is True


# --------------------------------------------------------------------------------------
# 2. Adversarial negative cases (confinement, alias, missing, GGUF, JSON, TOML, CLI)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_alias",
    [
        "",
        "CON",
        "con",
        "LPT1",
        "com9",
        "NUL.sub",
        "orrery.",
        ".orrery",
        "orrery.gguf",
        "orrery.json",
        "orrery.toml",
        "../evil",
        "a/b",
        "a\\b",
        "a..b",
        "orrery\n",
        "orrery\x00",
    ],
)
def test_verify_bundle_rejects_bad_aliases(tmp_path: Path, bad_alias: str) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    with pytest.raises(ValueError):
        verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path, alias=bad_alias)


def test_verify_bundle_rejects_traversal_outside_allowed_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    inside = tmp_path / "inside"
    outside.mkdir()
    inside.mkdir()
    model_dir, _info = _make_staged_bundle(outside)

    with pytest.raises(ValueError):
        verify_sonder_model_dir_bundle(model_dir, allowed_root=inside)
    with pytest.raises(ValueError):
        verify_sonder_model_dir_bundle(inside / ".." / "outside" / "models", allowed_root=inside)

    proc = _run_verify_cli(model_dir, inside)
    assert proc.returncode == 2
    _assert_no_host_paths(proc.stderr, tmp_path)


def test_verify_bundle_rejects_missing_files_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir, _info = _make_staged_bundle(tmp_path)

    # Missing model_dir
    with pytest.raises(FileNotFoundError):
        verify_sonder_model_dir_bundle(tmp_path / "does_not_exist", allowed_root=tmp_path)

    # Simulated symlink / reparse point on target file via os.lstat
    real_lstat = os.lstat
    alias_path = str(model_dir / "orrery")

    def _fake_lstat_reparse(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(os.fspath(path)) == os.path.normcase(alias_path):
            class _FakeStat:
                st_mode = stat.S_IFREG | 0o600
                st_size = st.st_size
                st_dev = st.st_dev
                st_ino = st.st_ino
                st_file_attributes = int(getattr(st, "st_file_attributes", 0) or 0) | REPARSE_FLAG

            return _FakeStat()
        return st

    monkeypatch.setattr(cpu_export.os, "lstat", _fake_lstat_reparse)
    with pytest.raises(ValueError, match="symlink|reparse"):
        verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path)
    monkeypatch.setattr(cpu_export.os, "lstat", real_lstat)

    # Remove each expected artifact in turn
    for idx, fname in enumerate(("orrery", "orrery.gguf", "orrery.sonder_bundle.json", "sonder_cpu_orrery.toml")):
        target = model_dir / fname
        backup = tmp_path / f"bak_{fname}"
        shutil.copy2(target, backup)
        target.unlink()
        try:
            with pytest.raises(FileNotFoundError):
                verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path)
            if idx == 0:
                proc = _run_verify_cli(model_dir, tmp_path)
                assert proc.returncode == 2
                _assert_no_host_paths(proc.stderr, tmp_path)
        finally:
            shutil.move(str(backup), str(target))


def test_verify_bundle_rejects_gguf_corruption_and_parity_mismatches(tmp_path: Path) -> None:
    # 1. Bad magic
    d1 = tmp_path / "case_magic"
    d1.mkdir()
    m1, _ = _make_staged_bundle(d1)
    g1, a1 = _unlink_alias_to_copy(m1)
    buf = bytearray(a1.read_bytes())
    buf[0:4] = b"NOPE"
    a1.write_bytes(bytes(buf))
    g1.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="GGUF"):
        verify_sonder_model_dir_bundle(m1, allowed_root=d1)

    # 2. Wrong GGUF version (v2 instead of v3)
    d2 = tmp_path / "case_ver"
    d2.mkdir()
    m2, _ = _make_staged_bundle(d2)
    g2, a2 = _unlink_alias_to_copy(m2)
    buf = bytearray(a2.read_bytes())
    assert bytes(buf[0:4]) == GGUF_MAGIC
    buf[4:8] = (2).to_bytes(4, "little")
    a2.write_bytes(bytes(buf))
    g2.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="version"):
        verify_sonder_model_dir_bundle(m2, allowed_root=d2)

    # 3. Truncated GGUF header (struct.error converted to ValueError)
    d3 = tmp_path / "case_trunc"
    d3.mkdir()
    m3, _ = _make_staged_bundle(d3)
    g3, a3 = _unlink_alias_to_copy(m3)
    man3_p, man3 = _load_manifest(m3)
    tiny = GGUF_MAGIC + b"\x03\x00"
    g3.write_bytes(tiny)
    a3.write_bytes(tiny)
    man3["file_size_bytes"] = len(tiny)
    _save_manifest(man3_p, man3)
    with pytest.raises(ValueError, match="Truncated GGUF|Corrupt GGUF"):
        verify_sonder_model_dir_bundle(m3, allowed_root=d3)

    # 4. Size mismatch between .gguf and extensionless alias
    d4 = tmp_path / "case_size"
    d4.mkdir()
    m4, _ = _make_staged_bundle(d4)
    _g4, a4 = _unlink_alias_to_copy(m4)
    a4.write_bytes(a4.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="size mismatch"):
        verify_sonder_model_dir_bundle(m4, allowed_root=d4)

    # 5. Manifest tensor_count mismatch
    d5 = tmp_path / "case_tcount"
    d5.mkdir()
    m5, _ = _make_staged_bundle(d5)
    man5_p, man5 = _load_manifest(m5)
    man5["tensor_count"] = man5["tensor_count"] + 1
    _save_manifest(man5_p, man5)
    with pytest.raises(ValueError, match="tensor_count mismatch"):
        verify_sonder_model_dir_bundle(m5, allowed_root=d5)

    # 6. Same-size tensor metadata mismatch between .gguf and extensionless alias
    d6 = tmp_path / "case_tmeta"
    d6.mkdir()
    m6, _ = _make_staged_bundle(d6)
    g6, a6 = _unlink_alias_to_copy(m6)
    hdr = read_gguf_header(g6)
    first_tensor_name = next(iter(hdr["tensors"].keys()))
    raw = bytearray(a6.read_bytes())
    name_bytes = first_tensor_name.encode("utf-8")
    pos = raw.rfind(name_bytes)
    assert pos > 0
    raw[pos] = ord("X") if raw[pos] != ord("X") else ord("Y")
    a6.write_bytes(bytes(raw))
    assert g6.stat().st_size == a6.stat().st_size
    with pytest.raises(ValueError, match="tensor metadata mismatch"):
        verify_sonder_model_dir_bundle(m6, allowed_root=d6)


def test_verify_bundle_rejects_bad_manifest_values_and_nonfinite_json(tmp_path: Path) -> None:
    model_dir, _info = _make_staged_bundle(tmp_path)
    man_path = model_dir / "orrery.sonder_bundle.json"
    orig_text = man_path.read_text(encoding="utf-8")
    orig = json.loads(orig_text)

    # Non-finite JSON constants rejected
    for token in ("NaN", "Infinity", "-Infinity"):
        man_path.write_text(orig_text.replace('"step": 3364', f'"step": {token}'), encoding="utf-8")
        with pytest.raises(ValueError, match="Non-finite"):
            verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path)

    # Oversized manifest (> 1 MiB)
    man_path.write_text(" " * (_MAX_CONFIG_BYTES + 16), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds cap"):
        verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path)

    def _mutate(fn: Any) -> None:
        m = json.loads(orig_text)
        fn(m)
        _save_manifest(man_path, m)
        with pytest.raises(ValueError):
            verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path)

    _mutate(lambda m: m.__setitem__("schema", "wrong"))
    _mutate(lambda m: m.__setitem__("alias", "other"))
    _mutate(lambda m: m.__setitem__("gguf_filename", "other.gguf"))
    _mutate(lambda m: m.__setitem__("step", True))
    _mutate(lambda m: m.__setitem__("tokens_seen", -1))
    _mutate(lambda m: m.__setitem__("file_size_bytes", True))
    _mutate(lambda m: m.__setitem__("tensor_count", 0))
    _mutate(lambda m: m.__setitem__("recommended_context_length", 512))
    _mutate(lambda m: m.__setitem__("recommended_sonder_num_ctx", m["recommended_context_length"] + 1))
    _mutate(lambda m: m["sonder_infer_args"].remove("--no-mmap"))
    _mutate(lambda m: m["sonder_infer_args"].__setitem__(0, "run"))
    _mutate(lambda m: m["sonder_infer_args"].__setitem__(m["sonder_infer_args"].index("127.0.0.1"), "0.0.0.0"))
    _mutate(lambda m: m["sonder_infer_args"].__setitem__(m["sonder_infer_args"].index("cpu"), "gpu"))
    _mutate(lambda m: m["sonder_infer_args"].__setitem__(m["sonder_infer_args"].index("0"), "99"))
    _mutate(lambda m: m["sonder_infer_args"].__setitem__(m["sonder_infer_args"].index("11439"), "99999"))
    _mutate(lambda m: m["sonder_infer_args"].extend(["--port", "11439"]))
    _mutate(lambda m: m["sonder_infer_args"].__setitem__(m["sonder_infer_args"].index("16384"), "8192"))
    _mutate(lambda m: m["sonder_runtime_env"].__setitem__("SONDER_MODEL_BACKEND", "ollama"))
    _mutate(lambda m: m["sonder_runtime_env"].__setitem__("SONDER_INFERENCE_MODEL", "evil"))
    _mutate(lambda m: m["sonder_runtime_env"].__setitem__("SONDER_INFERENCE_BASE_URL", "http://0.0.0.0:11439"))
    _mutate(lambda m: m.__setitem__("hardlinked", "false"))
    _mutate(lambda m: m.__setitem__("hardlinked", 1))
    _mutate(lambda m: m["sonder_infer_args"].append("--host=0.0.0.0"))
    _mutate(lambda m: m["sonder_infer_args"].append("--model-dir=/tmp/evil"))
    _mutate(lambda m: m["sonder_infer_args"].__setitem__(m["sonder_infer_args"].index("11439"), "011439"))
    assert orig["schema"] == "orrery_sonder_model_bundle_v1"


def test_verify_bundle_r2_gguf_header_bounds_and_deep_json_cli(tmp_path: Path) -> None:
    import io
    import struct

    # 1. general.alignment = 0 (was ZeroDivisionError), huge n_kv, huge string length
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    bad_align = (
        GGUF_MAGIC
        + struct.pack("<IQQ", 3, 0, 1)
        + _pack_str("general.alignment")
        + struct.pack("<II", 4, 0)  # UINT32 = 0
    )
    with pytest.raises(ValueError, match="alignment"):
        read_gguf_header(tmp_path / "unused.gguf", stream=io.BytesIO(bad_align))

    bad_nkv = GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 100_000)
    with pytest.raises(ValueError, match="kv_count"):
        read_gguf_header(tmp_path / "unused.gguf", stream=io.BytesIO(bad_nkv))

    bad_strlen = GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 20_000_000)
    with pytest.raises(ValueError, match="string length"):
        read_gguf_header(tmp_path / "unused.gguf", stream=io.BytesIO(bad_strlen))

    # Through verify_sonder_model_dir_bundle & CLI (rc=2, no traceback, no raw paths)
    model_dir, _info = _make_staged_bundle(tmp_path)
    g_path, a_path = _unlink_alias_to_copy(model_dir)
    man_path, manifest = _load_manifest(model_dir)
    orig_man_text = man_path.read_text(encoding="utf-8")
    g_path.write_bytes(bad_align)
    a_path.write_bytes(bad_align)
    manifest["file_size_bytes"] = len(bad_align)
    _save_manifest(man_path, manifest)
    with pytest.raises(ValueError, match="alignment|Corrupt GGUF"):
        verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path)
    proc_align = _run_verify_cli(model_dir, tmp_path)
    assert proc_align.returncode == 2
    assert "Traceback" not in proc_align.stderr
    _assert_no_host_paths(proc_align.stderr, tmp_path)

    # 2. Deeply nested JSON manifest ("[" * 2000) -> rc=2, single-line sanitized stderr
    man_path.write_text("[" * 2000, encoding="utf-8")
    proc_deep = _run_verify_cli(model_dir, tmp_path)
    assert proc_deep.returncode == 2
    assert "Traceback" not in proc_deep.stderr
    assert len(proc_deep.stderr.strip().splitlines()) == 1
    _assert_no_host_paths(proc_deep.stderr, tmp_path)

    # 3. POSIX path redaction & untrusted alias non-reflection in CLI error helper
    synth_posix = "/".join(("", "home", "alice"))
    sanitized = cpu_export._format_sanitized_verify_error(ValueError(f"bad {synth_posix}/secret/file.gguf"))
    assert synth_posix not in sanitized
    assert "<path>" in sanitized
    bad_alias_proc = _run_verify_cli(model_dir, tmp_path, alias="SENSITIVE_ALIAS/../bad")
    assert bad_alias_proc.returncode == 2
    assert "SENSITIVE_ALIAS" not in bad_alias_proc.stderr
    _assert_no_host_paths(bad_alias_proc.stderr, tmp_path)
    assert orig_man_text


def test_verify_bundle_rejects_insecure_toml_configs(tmp_path: Path) -> None:
    model_dir, _info = _make_staged_bundle(tmp_path)
    toml_path = model_dir / "sonder_cpu_orrery.toml"
    orig_toml = toml_path.read_text(encoding="utf-8")

    bad_replacements = [
        ("schema_version = 1", "schema_version = 2"),
        ("schema_version = 1", "schema_version = true"),
        ('host = "127.0.0.1"', 'host = "0.0.0.0"'),
        ("port = 11435", "port = 11439"),
        ("port = 11435", "port = true"),
        ('url = "http://127.0.0.1:11439"', 'url = "http://127.0.0.1:11440"'),
        ("[inference]\nurl = \"http://127.0.0.1:11439\"\nallow_remote = false", '[inference]\nurl = "http://127.0.0.1:11439"\nallow_remote = true'),
        ("[ollama]\nallow_remote = false", "[ollama]\nallow_remote = true"),
        ("workers = []", 'workers = ["http://127.0.0.1:11434"]'),
        ("cloud = false", "cloud = true"),
        ("npu = false", "npu = true"),
    ]
    for idx, (old, new) in enumerate(bad_replacements):
        assert old in orig_toml, f"Template missing {old!r}"
        toml_path.write_text(orig_toml.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ValueError):
            verify_sonder_model_dir_bundle(model_dir, allowed_root=tmp_path)
        if idx in (0, 2, 6):
            proc = _run_verify_cli(model_dir, tmp_path)
            assert proc.returncode == 2
            _assert_no_host_paths(proc.stderr, tmp_path)

    # Corrupt TOML syntax
    toml_path.write_text("[broken\n", encoding="utf-8")
    proc = _run_verify_cli(model_dir, tmp_path)
    assert proc.returncode == 2
    _assert_no_host_paths(proc.stderr, tmp_path)


def test_verify_cli_rejects_conflicting_and_missing_flags(tmp_path: Path) -> None:
    model_dir, _info = _make_staged_bundle(tmp_path)
    for flag, val in (
        ("--state", str(tmp_path / "a.pt")),
        ("--tokenizer", str(tmp_path / "tok")),
        ("--out", str(tmp_path / "out.gguf")),
        ("--base-config", str(tmp_path / "cfg.json")),
        ("--write-sonder-model-dir", str(tmp_path / "other")),
    ):
        proc = _run_verify_cli(model_dir, tmp_path, extra_args=[flag, val])
        assert proc.returncode == 2, f"Expected rc=2 for conflict {flag}, got {proc.returncode}"

    # Existing export mode still requires --state, --tokenizer, --out
    proc_missing = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "orrery.export_checkpoint_cpu_gguf",
            "--allowed-root",
            str(tmp_path),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 2
    assert "--state" in proc_missing.stderr


# --------------------------------------------------------------------------------------
# 3. Direct tests & AST production-caller verification for all 4 Wave-21 orphans
# --------------------------------------------------------------------------------------


def test_wave21_orphan_default_corpus_dirs(tmp_path: Path) -> None:
    dirs = artifact_paths.default_corpus_dirs(tmp_path)
    expected_corpus = artifact_paths.default_multilang_corpus_dir(tmp_path)
    assert dirs == {
        "work_root": tmp_path.absolute(),
        "corpus_dir": expected_corpus,
        "raw_dir": expected_corpus / "raw",
        "tmp_dir": expected_corpus / "_dl",
    }


def test_wave21_orphan_heldout_file_path(tmp_path: Path) -> None:
    manifest_legacy: dict[str, Any] = {}
    assert dataset_files.heldout_file_path(tmp_path, manifest_legacy, "heldout_python.jsonl") == (
        tmp_path / "heldout_python.jsonl"
    )
    manifest_gen = {"heldout_files": {"heldout_python.jsonl": "heldout_python_abc123.jsonl"}}
    assert dataset_files.heldout_file_path(tmp_path, manifest_gen, "heldout_python.jsonl") == (
        tmp_path / "heldout_python_abc123.jsonl"
    )
    with pytest.raises(ValueError):
        dataset_files.heldout_file_path(tmp_path, {"heldout_files": {"x.jsonl": "../evil.jsonl"}}, "x.jsonl")


def test_wave21_orphan_default_unseen_shard_indices_wired_in_plan() -> None:
    plan = hf_pro_stream._resolve_shard_plan(
        None, local_paths=None, local_dir=None, exclude_consumed=None
    )
    expected = [(idx, None) for idx in hf_pro_stream.default_unseen_shard_indices()]
    assert plan == expected
    assert len(plan) == hf_pro_stream.OPENCODEINSTRUCT_TOTAL_SHARDS - len(
        hf_pro_stream.OPENCODEINSTRUCT_CONSUMED_SHARDS
    )


def test_wave21_orphan_replace_token_embeddings() -> None:
    cfg = OrreryConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_prelude_layers=1,
        num_trunk_layers=1,
        num_coda_layers=1,
        prelude_layer_types=["gqa"],
        trunk_layer_types=["gqa"],
        coda_layer_types=["gqa"],
        num_experts=1,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    model = OrreryForCausalLM(cfg)
    new_in = nn.Embedding(40, 16)
    new_out = nn.Linear(16, 40, bias=False)
    got_in, got_out = model.replace_token_embeddings(new_in, new_out, retie=True)
    assert got_in is new_in
    assert got_out is new_out
    assert model.get_input_embeddings() is new_in
    assert model.get_output_embeddings() is new_out
    assert model.lm_head.weight is model.model.embed_tokens.weight

    with pytest.raises(TypeError):
        model.replace_token_embeddings(input_embeddings=nn.Linear(4, 4))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model.replace_token_embeddings(output_embeddings=nn.Embedding(4, 4))  # type: ignore[arg-type]

    # Untied mode keeps separate parameter tensors
    model.config.tie_word_embeddings = False
    new_in2 = nn.Embedding(40, 16)
    new_out2 = nn.Linear(16, 40, bias=False)
    model.replace_token_embeddings(new_in2, new_out2, retie=True)
    assert model.lm_head.weight is not model.model.embed_tokens.weight


def test_wave21_orphans_have_production_callers_in_ast() -> None:
    targets = {
        ("orrery/artifact_paths.py", "default_multilang_corpus_dir"),
        ("orrery/dataset_files.py", "heldout_filename"),
        ("orrery/hf_pro_stream.py", "default_unseen_shard_indices"),
        ("orrery/modeling_orrery.py", "set_input_embeddings"),
        ("orrery/modeling_orrery.py", "set_output_embeddings"),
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
