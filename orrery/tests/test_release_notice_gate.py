"""push_to_hf refuses a model release without a LICENSE and a non-empty NOTICE/ATTRIBUTION file (lane L, O01-08)."""
from __future__ import annotations

from pathlib import Path

import pytest

from orrery import push_to_hf
from orrery.tests.test_hf_pro_stream import _write_minimal_model_release


class _Hub:
    """Stands in for huggingface_hub.HfApi; records every call. No network."""

    calls: list = []
    ops: list = []

    def __init__(self, *a, **kw):
        pass

    def create_repo(self, **kw):
        type(self).calls.append("create_repo")

    def list_repo_files(self, **kw):
        return []

    def create_commit(self, **kw):
        type(self).calls.append("create_commit")
        type(self).ops = sorted(op.path_in_repo for op in kw["operations"])
        return type("Commit", (), {"commit_url": "https://example.invalid/commit/1"})()


@pytest.fixture()
def hub(monkeypatch):
    import huggingface_hub

    _Hub.calls = []
    _Hub.ops = []
    monkeypatch.setattr(huggingface_hub, "HfApi", _Hub)
    return _Hub


def _release(tmp_path: Path, *, license_text="MIT licence text\n", notice_name="NOTICE.md",
             notice_text="# Notice\nSchema: orrery-v5-notice-v1\nsource: example\n") -> Path:
    rel = _write_minimal_model_release(tmp_path / "rel")
    for stale in ("LICENSE", "NOTICE.md", "ATTRIBUTION.md"):
        if (rel / stale).exists():
            (rel / stale).unlink()
    if license_text is not None:
        (rel / "LICENSE").write_text(license_text, encoding="utf-8")
    if notice_name is not None:
        (rel / notice_name).write_text(notice_text, encoding="utf-8")
    return rel


def _push(rel: Path, *extra: str):
    return push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", *extra])


def test_allowlist_names_notice_and_attribution():
    assert "NOTICE.md" in push_to_hf.UPLOAD_ALLOWLIST
    assert "ATTRIBUTION.md" in push_to_hf.UPLOAD_ALLOWLIST
    assert "LICENSE" in push_to_hf.UPLOAD_ALLOWLIST


@pytest.mark.parametrize("extra", [(), ("--dry-run",)])
def test_refuses_release_without_notice(tmp_path, hub, extra):
    rel = _release(tmp_path, notice_name=None)
    with pytest.raises(FileNotFoundError, match="NOTICE"):
        _push(rel, *extra)
    assert hub.calls == []


@pytest.mark.parametrize("text", ["", "   \n\t\n"])
def test_refuses_empty_notice(tmp_path, hub, text):
    rel = _release(tmp_path, notice_text=text)
    with pytest.raises(ValueError, match="empty"):
        _push(rel)
    assert hub.calls == []


@pytest.mark.parametrize("license_text", [None, "", "\n"])
def test_refuses_missing_or_empty_license(tmp_path, hub, license_text):
    rel = _release(tmp_path, license_text=license_text)
    with pytest.raises((FileNotFoundError, ValueError), match="LICENSE"):
        _push(rel, "--dry-run")
    assert hub.calls == []


def test_skip_card_check_does_not_skip_the_notice_gate(tmp_path, hub):
    rel = _release(tmp_path, notice_name=None)
    with pytest.raises(FileNotFoundError, match="NOTICE"):
        _push(rel, "--skip-card-check")
    assert hub.calls == []


@pytest.mark.parametrize("name", ["NOTICE.md", "ATTRIBUTION.md"])
def test_accepts_either_notice_file_and_uploads_it(tmp_path, hub, name):
    rel = _release(tmp_path, notice_name=name)
    _push(rel)
    assert hub.calls == ["create_repo", "create_commit"]
    assert name in hub.ops and "LICENSE" in hub.ops


def test_dry_run_with_notice_still_uploads_nothing(tmp_path, hub, capsys):
    rel = _release(tmp_path)
    _push(rel, "--dry-run")
    assert hub.calls == []
    assert "Dry run complete" in capsys.readouterr().out


_NOTICE = "# NOTICE\nSchema: orrery-v5-notice-v1\n"
_INVISIBLE = [b"\xef\xbb\xbf", "\u200b".encode(), b"\xef\xbb\xbf \n\t\r\n ", b"\xef\xbb\xbf\xe2\x80\x8b\n", "\u2060\u200d".encode()]


@pytest.mark.parametrize("blob", _INVISIBLE)
def test_refuses_invisible_only_notice(tmp_path, hub, blob):
    rel = _release(tmp_path)
    (rel / "NOTICE.md").write_bytes(blob)
    with pytest.raises(ValueError, match="NOTICE.md is empty"):
        _push(rel, "--dry-run")
    assert hub.calls == []


@pytest.mark.parametrize("blob", _INVISIBLE)
def test_refuses_invisible_only_license(tmp_path, hub, blob):
    rel = _release(tmp_path)
    (rel / "LICENSE").write_bytes(blob)
    with pytest.raises(ValueError, match="LICENSE is empty"):
        _push(rel, "--dry-run")
    assert hub.calls == []


@pytest.mark.parametrize("name", ["NOTICE.md", "ATTRIBUTION.md"])
@pytest.mark.parametrize("text", ["x", "# Notice\nTraining-data attribution.\n", "Schema: orrery-v5-notice-v2\n",
                                  "Schema: orrery-v5-notice-v1 extra\n"])
def test_refuses_a_notice_that_is_not_compiled(tmp_path, hub, name, text):
    rel = _release(tmp_path, notice_name=name, notice_text=text)
    with pytest.raises(ValueError, match="not a compiled notice"):
        _push(rel, "--dry-run")
    assert hub.calls == []


def test_refuses_when_only_one_of_two_notices_is_compiled(tmp_path, hub):
    rel = _release(tmp_path)
    (rel / "ATTRIBUTION.md").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="ATTRIBUTION.md is not a compiled notice"):
        _push(rel, "--dry-run")


def test_accepts_a_compiled_notice_with_a_bom_and_crlf(tmp_path, hub):
    rel = _release(tmp_path)
    (rel / "NOTICE.md").write_bytes(b"\xef\xbb\xbf" + _NOTICE.replace("\n", "\r\n").encode())
    (rel / "LICENSE").write_bytes(b"\xef\xbb\xbfMIT\n")
    assert push_to_hf.check_release_notice(rel) == ["NOTICE.md"]
