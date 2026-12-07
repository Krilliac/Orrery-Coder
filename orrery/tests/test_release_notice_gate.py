"""push_to_hf refuses a model release without a LICENSE and a non-empty NOTICE/ATTRIBUTION file (lane L, O01-08)."""
from __future__ import annotations

from pathlib import Path

import pytest

from orrery import push_to_hf
from orrery.release_notice import NOTICE_SCHEMA_LINE, NOTICE_TITLE, check_notice_structure
from orrery.tests.notice_fixture import MINIMAL_NOTICE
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
             notice_text=MINIMAL_NOTICE) -> Path:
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


_NOTICE = MINIMAL_NOTICE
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


# ---------------------------------------------------------------------------------------------------------------
# cycle 3: the gate checks the compiled structure (orrery/release_notice.py), not only the schema line (DESIGN 13)
# ---------------------------------------------------------------------------------------------------------------
def test_minimal_notice_fixture_is_structurally_valid():
    assert check_notice_structure(MINIMAL_NOTICE) == []
    assert MINIMAL_NOTICE.splitlines()[0] == NOTICE_TITLE and NOTICE_SCHEMA_LINE in MINIMAL_NOTICE.splitlines()
    assert push_to_hf.NOTICE_SCHEMA_LINE == NOTICE_SCHEMA_LINE


@pytest.mark.parametrize("text", ["Schema: orrery-v5-notice-v1\n", "# Notice\nSchema: orrery-v5-notice-v1\n",
                                  "# Notice\nSchema: orrery-v5-notice-v1\nsource: example\n",
                                  f"{NOTICE_TITLE}\n\n{NOTICE_SCHEMA_LINE}\n"])
def test_refuses_a_schema_only_notice(tmp_path, hub, text):
    assert check_notice_structure(text) != []
    rel = _release(tmp_path, notice_text=text)
    with pytest.raises(ValueError, match="not a compiled notice"):
        _push(rel, "--dry-run")
    assert hub.calls == []


def _swap(old: str, new: str):
    def f(text: str) -> str:
        assert text.count(old) == 1, old
        return text.replace(old, new)
    return f


_VIOLATIONS = {
    "title": _swap("# NOTICE: training-data attribution\n", "# Notice\n"),
    "title_not_first": lambda t: "\n" + t,
    "schema_missing": _swap("Schema: orrery-v5-notice-v1\n", ""),
    "schema_twice": _swap("Schema: orrery-v5-notice-v1\n", "Schema: orrery-v5-notice-v1\nSchema: orrery-v5-notice-v1\n"),
    "schema_other_version": _swap("Schema: orrery-v5-notice-v1\n", "Schema: orrery-v5-notice-v2\n"),
    "totals_missing": _swap("Families: 1; sources: 1; documents: 2; tokens: 40 (token bytes: 80)\n", ""),
    "totals_twice": lambda t: t + "Families: 1; sources: 1; documents: 2; tokens: 40 (token bytes: 80)\n",
    "totals_zero_families": _swap("Families: 1; sources: 1;", "Families: 0; sources: 1;"),
    "family_count": _swap("Families: 1; sources: 1;", "Families: 2; sources: 1;"),
    "source_count": _swap("Families: 1; sources: 1;", "Families: 1; sources: 2;"),
    "source_header_missing": _swap("### pd_src\n", "pd_src\n"),
    "licences_line_missing": _swap("- Licences:\n", "- Licenses:\n"),
    "licences_without_rows": _swap("  - public domain (public domain): 2 documents, 40 tokens\n", ""),
    "invisible_quote": lambda t: t + "\n> \u200b\n",
    "quote_without_space": lambda t: t + "\n>text\n",
    "attribution_without_text": lambda t: t + "\nRequired attribution:\n\n>\n",
    "attribution_at_end": lambda t: t + "\nRequired attribution:\n",
    "attribution_invisible": lambda t: t + "\nRequired attribution:\n\n> \u3164\u2800\n",
}


@pytest.mark.parametrize("rule", sorted(_VIOLATIONS))
def test_refuses_each_single_structure_violation(tmp_path, hub, rule):
    text = _VIOLATIONS[rule](MINIMAL_NOTICE)
    assert check_notice_structure(text) != [], rule
    rel = _release(tmp_path, notice_text=text)
    with pytest.raises(ValueError, match="not a compiled notice"):
        _push(rel, "--dry-run")
    assert hub.calls == []


def test_refuses_a_license_of_invisible_letters(tmp_path, hub):
    rel = _release(tmp_path, license_text="\u3164\u2800")  # Hangul filler + blank Braille pattern
    with pytest.raises(ValueError, match="LICENSE is empty"):
        _push(rel, "--dry-run")
    assert hub.calls == []


def test_accepts_the_minimal_notice(tmp_path, hub):
    rel = _release(tmp_path)
    assert push_to_hf.check_release_notice(rel) == ["NOTICE.md"]
