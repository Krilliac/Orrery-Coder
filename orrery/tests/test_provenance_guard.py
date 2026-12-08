"""Tests for T5(d): provenance guard refusing repo scripts that pull Magicoder or self-oss-instruct."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery import provenance_guard as pg  # noqa: E402
from orrery import prepare_code_corpus, prepare_coding_data, prepare_multilang_instructions  # noqa: E402


@pytest.mark.parametrize("source", [
    "ise-uiuc/Magicoder-OSS-Instruct-75K",
    "bigcode/self-oss-instruct-sc2-exec-filter-50k",
    "MAGICODER",
    "Self_OSS_Instruct",
    "".join(chr(ord(c) + 0xFEE0) for c in "Magicoder"),
])
def test_check_source_provenance_refuses_model_generated_sources(source):
    with pytest.raises(pg.ProvenanceRefusalError, match="model-generated"):
        pg.check_source_provenance(source, context="test")


@pytest.mark.parametrize("source", [
    "common-pile/stackexchange_filtered",
    "bigcode/commitpackft",
    "databricks/databricks-dolly-15k",
    "OpenAssistant/oasst2",
])
def test_check_source_provenance_allows_human_sources(source):
    pg.check_source_provenance(source, context="test")


def test_prepare_multilang_instructions_main_is_refused(tmp_path):
    with pytest.raises(pg.ProvenanceRefusalError, match="(?i)magicoder"):
        prepare_multilang_instructions.main([
            "--source-jsonl", str(tmp_path / "in.jsonl"),
            "--benchmark-jsonl", str(tmp_path / "b.jsonl"),
            "--out-dir", str(tmp_path / "out"),
            "--license-file", str(tmp_path / "LICENSE"),
        ])
    assert not (tmp_path / "out").exists()


def test_prepare_coding_data_main_is_refused(tmp_path):
    with pytest.raises(pg.ProvenanceRefusalError, match="(?i)self-oss-instruct"):
        prepare_coding_data.main([
            "--source-parquet", str(tmp_path / "in.parquet"),
            "--benchmark-jsonl", str(tmp_path / "b.jsonl"),
            "--out-dir", str(tmp_path / "out"),
        ])
    assert not (tmp_path / "out").exists()


def test_prepare_code_corpus_main_is_refused(tmp_path):
    with pytest.raises(pg.ProvenanceRefusalError, match="(?i)self-oss-instruct"):
        prepare_code_corpus.main([
            "--sft-train", str(tmp_path / "tr.jsonl"),
            "--sft-dev", str(tmp_path / "dv.jsonl"),
            "--tokenizer-dir", str(tmp_path / "tok"),
            "--benchmark-jsonl", str(tmp_path / "b.jsonl"),
            "--out-dir", str(tmp_path / "out"),
        ])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("module_name", [
    "orrery.prepare_multilang_instructions",
    "orrery.prepare_coding_data",
    "orrery.prepare_code_corpus",
])
def test_prep_scripts_fail_closed_as_cli(module_name):
    proc = subprocess.run(
        [sys.executable, "-m", module_name],
        cwd=str(ROOT), capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode != 0
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "provenancerefusalerror" in combined or "model-generated" in combined


def test_audit_repo_prep_scripts_reports_zero_unguarded_scripts():
    unguarded = pg.audit_repo_prep_scripts(ROOT)
    assert unguarded == [], f"unguarded model-generated prep scripts: {unguarded}"


def test_audit_repo_prep_scripts_catches_subdirectories_and_comment_spoofing(tmp_path):
    sft_dir = tmp_path / "orrery-zero" / "factory" / "sft"
    sft_dir.mkdir(parents=True)
    spoof = sft_dir / "sneaky_prep.py"
    spoof.write_text(
        '# excluded_llm_sources_by_default\nREPO = "ise-uiuc/Magicoder-OSS-Instruct-75K"\n',
        encoding="utf-8",
    )
    hits = pg.audit_repo_prep_scripts(tmp_path)
    assert [h["path"] for h in hits] == ["orrery-zero/factory/sft/sneaky_prep.py"]


def test_factory_corpus_builders_refuse_allow_llm_generated_seeds(tmp_path):
    factory = ROOT / "orrery-zero" / "factory"
    if str(factory) not in sys.path:
        sys.path.insert(0, str(factory))
    import build_orrery_zero_corpus as boz
    import build_pretrain_corpus as bpc

    with pytest.raises(pg.ProvenanceRefusalError, match="self-oss-instruct"):
        bpc.build_pretrain_corpus(
            foundation_dir=tmp_path / "f",
            cpt_dir=None,
            tokenizer_dir=tmp_path / "tok",
            out_dir=tmp_path / "out",
            manifest_out=tmp_path / "m.json",
            allow_llm_generated_seeds=True,
        )
    assert not (tmp_path / "out").exists()

    with pytest.raises(pg.ProvenanceRefusalError, match="self-oss-instruct"):
        boz.build_corpus(
            out_dir=tmp_path / "zout",
            manifest_path=tmp_path / "zm.json",
            proof_path=tmp_path / "zp.json",
            allow_llm_generated_seeds=True,
        )
    assert not (tmp_path / "zout").exists()

