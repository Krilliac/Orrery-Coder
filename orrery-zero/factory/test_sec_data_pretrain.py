"""Regressions for sec-data H9 and M3 in build_pretrain_corpus / build_orrery_zero_corpus / code_tokenizer."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_pretrain_corpus as B  # noqa: E402


def test_h9_module_family_ignores_group_case():
    assert B.canon_module_family("numpy-1.26.0", "NumPy/Core", "") == B.canon_module_family("numpy", "numpy/core", "")
    assert B.canon_module_family("numpy", "", "doc:NumPy/Core") == B.canon_module_family("numpy", "numpy/core", "")


def test_h9_orrery_zero_family_collapses_versioned_sources():
    import build_orrery_zero_corpus as Z

    assert Z._canon_module_family("cpython-v3.13.11", "", "cpython/Lib/x.py") == Z._canon_module_family("cpython", "", "cpython/Lib/x.py")
    assert Z._canon_module_family("boost-geometry-boost-1.89.0", "", "g/a") == Z._canon_module_family("boost-geometry", "", "g/a")
    assert Z._is_bigcode_source(" BigCode-Code-Blocks ") and not Z._is_bigcode_source("numpy")


@pytest.mark.parametrize("spelling", ["release-001/sub", "./release-002", "x/Release-003/y"])
def test_m3_relative_and_mixed_case_forbidden_release_is_refused(tmp_path, monkeypatch, spelling):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="superseded"):
        B._validate_source_dir_safe(Path(spelling))


def test_m3_symlink_to_forbidden_release_is_refused(tmp_path):
    target = tmp_path / "release-001"
    target.mkdir()
    link = tmp_path / "innocent"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {type(exc).__name__}")
    with pytest.raises(ValueError, match="superseded"):
        B._validate_source_dir_safe(link)


def test_m3_clean_directory_is_accepted(tmp_path):
    B._validate_source_dir_safe(tmp_path / "release-004")


def test_m3_tokenizer_sample_reports_unchecked_without_a_decontaminator(tmp_path):
    import json

    from orrery.code_tokenizer import collect_balanced_code_sample

    train = tmp_path / "train_documents.jsonl"
    rows = [
        {"id": f"d{i}", "source": "numpy", "split": "train", "group": "g",
         "text": f"def f{i}(a):\n    return a + {i}\n" * 8}
        for i in range(40)
    ]
    train.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    class AllBlocked:
        def check_document(self, doc):
            return "blocked"

    kwargs = dict(release_004_train=train, cpt_v2_train=tmp_path / "none.jsonl", target_bytes=10_000)
    _, unchecked = collect_balanced_code_sample(**kwargs)
    assert unchecked.excluded_eval_blocks is None
    _, checked = collect_balanced_code_sample(**kwargs, decontaminator=AllBlocked())
    assert checked.excluded_eval_blocks and checked.excluded_eval_blocks > 0


# ------------------------------------------------------------------ M3 (round 2): configured inputs must exist


def _foundation(tmp_path):
    found = tmp_path / "found"
    found.mkdir()
    (found / "train_documents.jsonl").write_text("", encoding="utf-8")
    (found / "dev_documents.jsonl").write_text("", encoding="utf-8")
    return found


def test_m3_missing_configured_cpt_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="cpt_dir"):
        B.build_pretrain_corpus(
            foundation_dir=_foundation(tmp_path),
            cpt_dir=tmp_path / "typo-cpt",
            tokenizer_dir=tmp_path / "tok",
            out_dir=tmp_path / "out",
            manifest_out=tmp_path / "m.json",
        )


def test_m3_cpt_is_opt_out_only_through_none_or_no_cpt_flag(monkeypatch, tmp_path):
    monkeypatch.delenv(B.CPT_V2_DIR_ENV, raising=False)
    with pytest.raises(SystemExit):
        B._parse_args(["--work-root", str(tmp_path)])
    assert B._parse_args(["--work-root", str(tmp_path), "--no-cpt"]).cpt_dir is None
    with pytest.raises(SystemExit):
        B._parse_args(["--work-root", str(tmp_path), "--no-cpt", "--cpt-dir", str(tmp_path)])
    assert B._parse_args(["--work-root", str(tmp_path), "--cpt-dir", str(tmp_path)]).cpt_dir == tmp_path
    monkeypatch.setenv(B.CPT_V2_DIR_ENV, str(tmp_path))
    assert B._parse_args(["--work-root", str(tmp_path)]).cpt_dir == tmp_path


def test_m3_no_hardcoded_drive_path_default_for_cpt():
    import inspect

    assert not hasattr(B, "DEFAULT_CPT_V2_DIR")
    assert inspect.signature(B.build_pretrain_corpus).parameters["cpt_dir"].default is None


def test_m3_orrery_zero_loaders_raise_on_a_missing_configured_jsonl(tmp_path):
    import build_orrery_zero_corpus as Z

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="release-004"):
        Z._load_release_doctest_closures(empty, empty, None)
    with pytest.raises(FileNotFoundError, match="curriculum"):
        Z._load_curriculum_seeds(empty, None)
    only_foundation = tmp_path / "f"
    only_foundation.mkdir()
    (only_foundation / "train_documents.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="cpt-v2-permissive"):
        Z._load_release_doctest_closures(only_foundation, empty, None)


def test_m3_orrery_zero_build_refuses_a_legacy_cpt_dir(tmp_path, monkeypatch):
    import build_orrery_zero_corpus as Z

    def _reached_build(*_a, **_k):
        raise RuntimeError("legacy cpt_dir was not refused before the build started")

    monkeypatch.setattr(Z, "OrreryZeroDecontaminator", _reached_build)
    legacy = tmp_path / "release-002"
    legacy.mkdir()
    with pytest.raises(ValueError, match="banned legacy release"):
        Z.build_corpus(
            out_dir=tmp_path / "o", manifest_path=tmp_path / "m.json", proof_path=tmp_path / "p.json",
            foundation_dir=tmp_path / "ok", cpt_dir=legacy,
        )
