"""Wave-15X tests: atomic Sonder model-dir bundle, portable TOML, security guards, and 4 Wave-20 orphans."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import torch

from orrery import export_checkpoint_cpu_gguf as cpu_export, muon
from orrery.export_checkpoint_cpu_gguf import (
    export_checkpoint_to_cpu_gguf,
    stage_sonder_model_dir_bundle,
)
from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header
from orrery.export_training_core import main as export_training_core_main
from orrery.modeling_orrery import OrreryForCausalLM
from tests.test_wave15w_cpu_export_and_orphans import (
    _run_with_mmap_counter,
    _save_synthetic_moe_pt,
    _tiny_moe_config,
    _write_chat_bytelevel_tokenizer,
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


def _assert_portable_text_no_host_paths(text: str, tmp_path: Path) -> None:
    assert str(tmp_path) not in text
    assert not _DRIVE_LETTER_RE.search(text), f"Drive letter leaked in portable output: {text!r}"
    assert "C:\\" not in text and "C:/" not in text
    assert "Users\\" not in text and "Users/" not in text
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if len(user) >= 3:
        assert user.lower() not in text.lower(), f"Username leaked in portable output: {text!r}"


def _verify_bundle_artifacts(
    model_dir: Path,
    tmp_path: Path,
    *,
    alias: str = "orrery",
    expected_step: int,
    expected_ctx: int = 16384,
    expected_num_ctx: int = 8192,
    expect_hardlinked: bool = True,
) -> dict[str, Any]:
    gguf_file = model_dir / f"{alias}.gguf"
    alias_file = model_dir / alias
    manifest_file = model_dir / f"{alias}.sonder_bundle.json"
    toml_file = model_dir / f"sonder_cpu_{alias}.toml"

    assert gguf_file.is_file()
    assert alias_file.is_file()
    assert manifest_file.is_file()
    assert toml_file.is_file()
    assert not list(model_dir.glob("*.tmp*"))

    st_gguf = os.stat(gguf_file)
    st_alias = os.stat(alias_file)
    if expect_hardlinked:
        assert st_alias.st_ino == st_gguf.st_ino and st_alias.st_ino != 0
    else:
        assert st_alias.st_ino != st_gguf.st_ino
        assert alias_file.read_bytes() == gguf_file.read_bytes()

    hdr = read_gguf_header(alias_file)
    assert hdr["version"] == 3
    assert hdr["tensor_count"] > 0
    assert hdr["metadata"]["orrery.training.source_step"] == expected_step

    manifest_raw = manifest_file.read_text(encoding="utf-8")
    _assert_portable_text_no_host_paths(manifest_raw, tmp_path)
    manifest = json.loads(manifest_raw)
    assert manifest["schema"] == "orrery_sonder_model_bundle_v1"
    assert manifest["alias"] == alias
    assert manifest["gguf_filename"] == f"{alias}.gguf"
    assert manifest["step"] == expected_step
    assert manifest["tensor_count"] == hdr["tensor_count"]
    assert manifest["file_size_bytes"] == st_alias.st_size
    assert manifest["recommended_context_length"] == expected_ctx
    assert manifest["recommended_sonder_num_ctx"] == expected_num_ctx
    assert manifest["hardlinked"] is expect_hardlinked
    assert "--no-mmap" in manifest["sonder_infer_args"]
    assert str(expected_ctx) in manifest["sonder_infer_args"]
    assert manifest["sonder_infer_args"][-2:] == ["--model", alias]
    assert manifest["sonder_runtime_env"] == {
        "SONDER_MODEL_BACKEND": "sonder-inference",
        "SONDER_INFERENCE_BASE_URL": "http://127.0.0.1:11439",
        "SONDER_INFERENCE_MODEL": alias,
    }

    toml_raw = toml_file.read_text(encoding="utf-8")
    _assert_portable_text_no_host_paths(toml_raw, tmp_path)
    parsed = tomllib.loads(toml_raw)
    assert parsed["schema_version"] == 1
    assert parsed["profile"] == "workstation-local"
    assert parsed["server"] == {"host": "127.0.0.1", "port": 11435}
    assert parsed["inference"] == {"url": "http://127.0.0.1:11439", "allow_remote": False}
    assert parsed["ollama"] == {"allow_remote": False, "workers": []}
    assert parsed["features"] == {"cloud": False, "npu": False, "expose_reasoning": True}
    return manifest


def test_export_checkpoint_cpu_gguf_sonder_bundle_and_hot_reload(tmp_path: Path) -> None:
    pt_v1, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, step=3364, tokens_seen=800000)
    out_gguf = tmp_path / "export" / "orrery_latest.gguf"
    model_dir = tmp_path / "sonder_models"

    receipt_v1, mmap_v1 = _run_with_mmap_counter(
        lambda: export_checkpoint_to_cpu_gguf(
            pt_v1,
            tok_dir,
            out_gguf,
            allowed_root=tmp_path,
            configure_chat=True,
            role="chat",
            sonder_model_dir=model_dir,
            sonder_model_alias="orrery",
            sonder_context_length=16384,
        )
    )
    assert mmap_v1 == 0
    assert receipt_v1["chat_template_smoke_token_count"] > 0
    assert "sonder_bundle" in receipt_v1
    manifest_v1 = _verify_bundle_artifacts(model_dir, tmp_path, expected_step=3364)
    assert receipt_v1["sonder_bundle"] == manifest_v1
    disk_receipt = json.loads(out_gguf.with_name(f"{out_gguf.name}.receipt.json").read_text(encoding="utf-8"))
    assert disk_receipt["sonder_bundle"] == manifest_v1

    # Hot-reload atomic overwrite from step 3364 -> step 3750
    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    pt_v2 = v2_dir / "ckpt.pt"
    payload = torch.load(pt_v1, map_location="cpu", weights_only=True)
    payload["step"] = 3750
    payload["tokens_seen"] = 950000
    torch.save(payload, pt_v2)

    receipt_v2, mmap_v2 = _run_with_mmap_counter(
        lambda: export_checkpoint_to_cpu_gguf(
            pt_v2,
            tok_dir,
            out_gguf,
            allowed_root=tmp_path,
            configure_chat=True,
            role="chat",
            sonder_model_dir=model_dir,
            sonder_model_alias="orrery",
            sonder_context_length=16384,
        )
    )
    assert mmap_v2 == 0
    manifest_v2 = _verify_bundle_artifacts(model_dir, tmp_path, expected_step=3750)
    assert receipt_v2["sonder_bundle"] == manifest_v2
    assert manifest_v2["tokens_seen"] == 950000


def test_stage_bundle_copy_fallback_when_hardlink_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, step=1234)
    out_gguf = tmp_path / "out" / "base.gguf"
    export_checkpoint_to_cpu_gguf(pt_path, tok_dir, out_gguf, allowed_root=tmp_path, configure_chat=True)

    def _fail_link(_src: str, _dst: str) -> None:
        raise OSError("simulated cross-device link")

    monkeypatch.setattr(cpu_export.os, "link", _fail_link)
    model_dir = tmp_path / "fallback_models"
    info, mmap_cnt = _run_with_mmap_counter(
        lambda: stage_sonder_model_dir_bundle(
            out_gguf,
            model_dir,
            allowed_root=tmp_path,
            alias="orrery_cpu",
            step=1234,
            tokens_seen=917504000,
            run_id="synth_copy",
            context_length=8192,
            sonder_num_ctx=4096,
        )
    )
    assert mmap_cnt == 0
    assert info["hardlinked"] is False
    _verify_bundle_artifacts(
        model_dir,
        tmp_path,
        alias="orrery_cpu",
        expected_step=1234,
        expected_ctx=8192,
        expected_num_ctx=4096,
        expect_hardlinked=False,
    )


def test_cli_export_training_core_and_cpu_gguf_sonder_bundle(tmp_path: Path) -> None:
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, step=3500)
    out_gguf = tmp_path / "cli_out" / "model.gguf"
    model_dir = tmp_path / "cli_bundle"
    env = _cpu_env()

    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "orrery.export_training_core",
            "--state",
            str(pt_path),
            "--tokenizer",
            str(tok_dir),
            "--out",
            str(out_gguf),
            "--allowed-root",
            str(tmp_path),
            "--cpu-playground-q4q8",
            "--write-sonder-model-dir",
            str(model_dir),
            "--sonder-model-alias",
            "orrery",
            "--sonder-context-length",
            "16384",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    receipt = json.loads(proc.stdout.strip().splitlines()[-1])
    assert receipt["sonder_bundle"]["step"] == 3500
    assert receipt["chat_template_smoke_token_count"] > 0
    _verify_bundle_artifacts(model_dir, tmp_path, expected_step=3500)

    # export_training_core rejects --write-sonder-model-dir without --cpu-playground-q4q8
    bad_proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "orrery.export_training_core",
            "--state",
            str(pt_path),
            "--tokenizer",
            str(tok_dir),
            "--out",
            str(tmp_path / "hf_bad"),
            "--allowed-root",
            str(tmp_path),
            "--write-sonder-model-dir",
            str(model_dir),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2
    assert "--cpu-playground-q4q8" in bad_proc.stderr

    # Direct export_checkpoint_cpu_gguf CLI supports --write-sonder-model-dir
    model_dir_direct = tmp_path / "direct_bundle"
    proc2 = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "orrery.export_checkpoint_cpu_gguf",
            "--state",
            str(pt_path),
            "--tokenizer",
            str(tok_dir),
            "--out",
            str(tmp_path / "direct_out" / "m.gguf"),
            "--allowed-root",
            str(tmp_path),
            "--write-sonder-model-dir",
            str(model_dir_direct),
            "--sonder-model-alias",
            "orrery-alt",
            "--sonder-context-length",
            "4096",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"stderr={proc2.stderr}\nstdout={proc2.stdout}"
    _verify_bundle_artifacts(
        model_dir_direct,
        tmp_path,
        alias="orrery-alt",
        expected_step=3500,
        expected_ctx=4096,
        expected_num_ctx=4096,
    )


def test_adversarial_bundle_alias_confinement_and_bounds(tmp_path: Path) -> None:
    allowed = tmp_path / "root"
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(allowed, step=100)
    out_gguf = allowed / "out" / "base.gguf"
    export_checkpoint_to_cpu_gguf(pt_path, tok_dir, out_gguf, allowed_root=allowed)

    bad_aliases = [
        "../evil",
        "a/b",
        "a\\b",
        ".hidden",
        "foo.gguf",
        "foo.json",
        "foo.toml",
        "a..b",
        "",
        "x" * 65,
        "bad alias",
        "orrery\n",
        "orrery\r",
        "foo.",
        "CON",
        "con.v1",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "lpt9.model",
    ]
    for bad in bad_aliases:
        with pytest.raises(ValueError, match="alias"):
            stage_sonder_model_dir_bundle(out_gguf, allowed / "bundle", allowed_root=allowed, alias=bad)

    # Direct call with context_length=4096 and default sonder_num_ctx=None derives 4096 cleanly
    info_4k = stage_sonder_model_dir_bundle(
        out_gguf, allowed / "bundle_4k", allowed_root=allowed, context_length=4096
    )
    assert info_4k["recommended_context_length"] == 4096
    assert info_4k["recommended_sonder_num_ctx"] == 4096

    # Outside allowed_root and parent traversal
    with pytest.raises(ValueError, match="escapes allowed_root"):
        stage_sonder_model_dir_bundle(out_gguf, tmp_path / "outside_dir", allowed_root=allowed)
    with pytest.raises(ValueError, match="Parent traversal"):
        stage_sonder_model_dir_bundle(out_gguf, allowed / "sub" / ".." / "bundle", allowed_root=allowed)

    # CLI non-zero exit when --write-sonder-model-dir escapes allowed_root
    bad_cli = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "orrery.export_checkpoint_cpu_gguf",
            "--state",
            str(pt_path),
            "--tokenizer",
            str(tok_dir),
            "--out",
            str(allowed / "cli_ok.gguf"),
            "--allowed-root",
            str(allowed),
            "--write-sonder-model-dir",
            str(tmp_path / "outside_cli_bundle"),
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cli.returncode != 0

    # Symlink escape rejected when host allows symlink creation
    sym_dir = allowed / "sym_bundle"
    outside_target = tmp_path / "symlink_target"
    outside_target.mkdir()
    try:
        os.symlink(outside_target, sym_dir, target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="symlink/reparse"):
            stage_sonder_model_dir_bundle(out_gguf, sym_dir, allowed_root=allowed)

    # Bool / out-of-range context and port rejection
    for bad_ctx in (True, False, 512, 262145):
        with pytest.raises(ValueError, match="context_length"):
            stage_sonder_model_dir_bundle(
                out_gguf, allowed / "b", allowed_root=allowed, context_length=bad_ctx  # type: ignore[arg-type]
            )
    for bad_num_ctx in (True, False, 256, 16385):
        with pytest.raises(ValueError, match="sonder_num_ctx"):
            stage_sonder_model_dir_bundle(
                out_gguf,
                allowed / "b",
                allowed_root=allowed,
                context_length=16384,
                sonder_num_ctx=bad_num_ctx,  # type: ignore[arg-type]
            )
    for bad_port in (True, False, 0, 65536):
        with pytest.raises(ValueError, match="infer_port"):
            stage_sonder_model_dir_bundle(
                out_gguf, allowed / "b", allowed_root=allowed, infer_port=bad_port  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="runtime_port"):
            stage_sonder_model_dir_bundle(
                out_gguf, allowed / "b", allowed_root=allowed, runtime_port=bad_port  # type: ignore[arg-type]
            )


def test_orphan_1_get_ns_small_block_fp32_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    prev = muon.get_ns_small_block_fp32_dim()
    calls = 0
    orig_getter = muon.get_ns_small_block_fp32_dim

    def _spy() -> int:
        nonlocal calls
        calls += 1
        return orig_getter()

    monkeypatch.setattr(muon, "get_ns_small_block_fp32_dim", _spy)
    try:
        muon.set_ns_small_block_fp32_dim(0)
        assert muon._ns_use_small_block_fp32(torch.zeros(16, 16)) is False
        muon.set_ns_small_block_fp32_dim(32)
        assert muon._ns_use_small_block_fp32(torch.zeros(16, 64)) is True
        assert muon._ns_use_small_block_fp32(torch.zeros(64, 64)) is False
        assert calls >= 3
    finally:
        muon.set_ns_small_block_fp32_dim(prev)


def test_orphan_2_prompt_token_ids_smoke_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, step=55)
    out_gguf = tmp_path / "smoke.gguf"
    receipt = export_checkpoint_to_cpu_gguf(
        pt_path, tok_dir, out_gguf, allowed_root=tmp_path, configure_chat=True
    )
    assert receipt["chat_template_smoke_token_count"] > 0

    monkeypatch.setattr(cpu_export, "prompt_token_ids", lambda _tok, _prompt: [])
    with pytest.raises(RuntimeError, match="prompt_token_ids"):
        export_checkpoint_to_cpu_gguf(
            pt_path, tok_dir, tmp_path / "fail.gguf", allowed_root=tmp_path, configure_chat=True
        )


def test_orphan_3_set_inference_mode_in_export_training_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, step=77)
    out_dir = tmp_path / "hf_export"
    calls: list[tuple[str, str]] = []
    orig_set = OrreryForCausalLM.set_inference_mode

    def _spy(self, mode: str, *, reason: str = "mode_switch", timeout: float | None = 30.0):
        calls.append((mode, reason))
        return orig_set(self, mode, reason=reason, timeout=timeout)

    monkeypatch.setattr(OrreryForCausalLM, "set_inference_mode", _spy)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_training_core",
            "--state",
            str(pt_path),
            "--tokenizer",
            str(tok_dir),
            "--out",
            str(out_dir),
            "--allowed-root",
            str(tmp_path),
            "--stream-no-mmap",
        ],
    )
    _res, mmap_count = _run_with_mmap_counter(export_training_core_main)
    assert mmap_count == 0
    assert calls == [("standard", "export_training_core")]
    origin = json.loads((out_dir / "training_origin.json").read_text(encoding="utf-8"))
    assert origin["fast_inference_enabled"] is False


def test_orphan_4_restore_release_document_start_local_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir = tmp_path / "hf_rel"
    _write_chat_bytelevel_tokenizer(ckpt_dir, vocab_size=128)
    cfg = _tiny_moe_config(vocab_size=128)
    with torch.device("cpu"):
        model = OrreryForCausalLM(cfg)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    cfg_dict = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg_dict["bos_token_id"] = 1
    cfg_dict["document_start"] = None
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    (ckpt_dir / "training_metrics.json").write_text(
        json.dumps({"data_manifest": {"doc_start_kind": "bos", "doc_start_id": 1}}),
        encoding="utf-8",
    )

    from orrery import document_prompts

    seen_calls: list[dict[str, Any]] = []
    orig_restore = document_prompts.restore_release_document_start

    def _spy(config: Any, source: str, *, local_files_only: bool, token: str | None = None) -> None:
        seen_calls.append({"source": source, "local_files_only": local_files_only})
        orig_restore(config, source, local_files_only=local_files_only, token=token)

    monkeypatch.setattr(document_prompts, "restore_release_document_start", _spy)
    out_gguf = tmp_path / "recovered.gguf"
    export_orrery_to_gguf(ckpt_dir, out_gguf, outtype="q4_q8_cpu", role="base", write_modelfile=False)

    assert len(seen_calls) == 1
    assert seen_calls[0]["local_files_only"] is True
    hdr = read_gguf_header(out_gguf)
    assert hdr["metadata"]["orrery.document_start.kind"] == "bos"
    assert hdr["metadata"]["orrery.document_start.id"] == 1


def test_wave20_orphans_and_new_helpers_have_at_least_two_ast_occurrences() -> None:
    targets = {
        # 4 Wave-20 orphans
        "get_ns_small_block_fp32_dim",
        "prompt_token_ids",
        "set_inference_mode",
        "restore_release_document_start",
        # New Wave-15X functions/helpers in export_checkpoint_cpu_gguf.py
        "stage_sonder_model_dir_bundle",
        "_validate_sonder_model_alias",
        "_validate_bounded_int",
        "_write_bytes_atomic_confined",
        "_stage_file_hardlink_or_copy_confined",
        "_render_sonder_cpu_toml",
    }
    counts: dict[str, int] = {t: 0 for t in targets}
    for py_file in sorted((REPO_ROOT / "orrery").glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in targets:
                counts[node.name] += 1
            elif isinstance(node, ast.Attribute) and node.attr in targets:
                counts[node.attr] += 1
            elif isinstance(node, ast.Name) and node.id in targets:
                counts[node.id] += 1
    for name, occ in counts.items():
        assert occ >= 2, f"Symbol {name} has occ={occ} < 2"


def test_atomic_tmp_cleanup_on_fsync_and_copy_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _root_real, root_pfx, _root_nc, _root_pfx_nc = cpu_export.resolve_root_dir(tmp_path)

    # 1. Fault-injected fsync failure in _write_bytes_atomic_confined leaves 0 *.tmp* files
    target_json = str(tmp_path / "manifest.json")

    def _boom_fsync(_fd: int) -> None:
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(cpu_export.os, "fsync", _boom_fsync)
    with pytest.raises(OSError, match="simulated fsync failure"):
        cpu_export._write_bytes_atomic_confined(target_json, b"{}", root_pfx=root_pfx, label="test_json")
    assert not list(tmp_path.glob("*.tmp*"))
    assert not Path(target_json).exists()

    # 2. Fault-injected write/fsync failure during copy fallback leaves 0 *.tmp* files
    src_file = tmp_path / "src.gguf"
    src_file.write_bytes(b"GGUF" + b"\x00" * 64)
    dst_file = tmp_path / "dst.gguf"

    def _fail_link(_src: str, _dst: str) -> None:
        raise OSError("cross-device")

    monkeypatch.setattr(cpu_export.os, "link", _fail_link)
    with pytest.raises(OSError, match="simulated fsync failure"):
        cpu_export._stage_file_hardlink_or_copy_confined(
            str(src_file),
            str(dst_file),
            ".dst.gguf.tmp.test",
            root_pfx=root_pfx,
            label="test_copy",
        )
    assert not list(tmp_path.glob("*.tmp*"))
    assert not dst_file.exists()
