"""find_llama_quantize resolves explicit path, then ORRERY_LLAMA_BIN_DIR, then PATH; no install path is guessed."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from orrery import export_gguf

EXE = "llama-quantize.exe" if sys.platform == "win32" else "llama-quantize"


def _fake(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / EXE
    path.write_bytes(b"")
    return path


def test_env_dir_wins_over_path(tmp_path, monkeypatch):
    env_bin = _fake(tmp_path / "env")
    path_bin = _fake(tmp_path / "onpath")
    monkeypatch.setenv("ORRERY_LLAMA_BIN_DIR", str(env_bin.parent))
    monkeypatch.setattr(export_gguf.shutil, "which", lambda name: str(path_bin))
    assert export_gguf.find_llama_quantize() == env_bin


def test_path_used_when_env_unset(tmp_path, monkeypatch):
    path_bin = _fake(tmp_path / "onpath")
    monkeypatch.delenv("ORRERY_LLAMA_BIN_DIR", raising=False)
    monkeypatch.setattr(export_gguf.shutil, "which", lambda name: str(path_bin))
    assert export_gguf.find_llama_quantize() == path_bin


def test_clear_error_when_nothing_resolves(monkeypatch):
    monkeypatch.delenv("ORRERY_LLAMA_BIN_DIR", raising=False)
    monkeypatch.setattr(export_gguf.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="ORRERY_LLAMA_BIN_DIR") as exc:
        export_gguf.find_llama_quantize()
    assert "PATH" in str(exc.value)


def test_env_dir_without_binary_is_an_error_not_a_fallthrough(tmp_path, monkeypatch):
    path_bin = _fake(tmp_path / "onpath")
    monkeypatch.setenv("ORRERY_LLAMA_BIN_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(export_gguf.shutil, "which", lambda name: str(path_bin))
    with pytest.raises(FileNotFoundError, match="ORRERY_LLAMA_BIN_DIR"):
        export_gguf.find_llama_quantize()


def test_explicit_beats_env_and_path(tmp_path, monkeypatch):
    explicit = _fake(tmp_path / "explicit")
    monkeypatch.setenv("ORRERY_LLAMA_BIN_DIR", str(_fake(tmp_path / "env").parent))
    monkeypatch.setattr(export_gguf.shutil, "which", lambda name: str(_fake(tmp_path / "onpath")))
    assert export_gguf.find_llama_quantize(explicit) == explicit


def test_missing_explicit_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="--quantize-bin"):
        export_gguf.find_llama_quantize(tmp_path / "nope")


def test_no_hardcoded_install_paths_in_source():
    src = Path(export_gguf.__file__).read_text(encoding="utf-8")
    assert "Programs" not in src and "D:/ollama" not in src and "PrismML-Eng" not in src
