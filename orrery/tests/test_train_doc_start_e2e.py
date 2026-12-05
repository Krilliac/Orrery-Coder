"""End-to-end wiring of the document-start token through ``train_lm.main`` (CPU, tiny synthetic shards).

Multi-language shards (manifest ``document_format`` starting with ``<|file_sep|>``) have no ``<bos>``: a document opens
with the ``file_sep_token_id``. These tests drive ``main`` itself, so removing the ``doc_start`` argument from the config
builder or the loader kwargs, or the startup presence guard, makes one of them fail.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.data_pipeline as data_pipeline  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.modeling_orrery import OrreryConfig, OrreryForCausalLM  # noqa: E402
from orrery.tests.test_training_fixes import run_env  # noqa: E402,F401

BOS, EOS = 1, 2
FILE_SEP = 399  # the largest id of the 400-token fixture tokenizer; the prose corpus never emits it
FORMAT = "<|file_sep|>{path}\n{code}<eos>"


def _rewrite_shards(data_dir: Path, *, doc_start: int | None) -> None:
    """Turn the fixture's bos-opened shards into file_sep-format ones: every <bos> becomes ``doc_start``.

    ``doc_start=None`` drops the opener instead (replaced by <eos>), so no document-start id occurs anywhere.
    """
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, info in [("val", manifest["shards"]["val"]), ("train", manifest["shards"]["train"])]:
        path = data_dir / info["filename"]
        toks = np.fromfile(path, dtype="<u2")
        assert FILE_SEP not in toks and (toks == BOS).any(), "fixture assumption: bos opens documents, FILE_SEP unused"
        toks[toks == BOS] = FILE_SEP if doc_start is not None else EOS
        toks.tofile(path)
        info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["document_format"] = FORMAT
    manifest["file_sep_token_id"] = FILE_SEP
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assert not (np.fromfile(data_dir / "train.bin", dtype="<u2") == BOS).any()


@pytest.fixture()
def file_sep_env(run_env):  # noqa: F811
    _rewrite_shards(run_env["data"], doc_start=FILE_SEP)
    return run_env


@pytest.fixture()
def spy_loader(monkeypatch):
    seen: list[dict] = []
    orig = train_lm.PinnedShardLoader.__init__

    def spy(self, *args, **kwargs):
        seen.append(dict(kwargs))
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(train_lm.PinnedShardLoader, "__init__", spy)
    return seen


def _find_configs(out: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in out.rglob("config.json")]


def test_file_sep_shards_wire_the_file_sep_id_through_main(file_sep_env, spy_loader):
    env = file_sep_env
    train_lm.main(env["argv"]("--steps", "3", "--intra-doc-mask", "--doc-shuffle"))
    # the loader really got the file_sep id (not <bos>) as its document boundary
    train_loaders = [kw for kw in spy_loader if "bos_id" in kw]
    assert train_loaders, "no PinnedShardLoader was built with a bos_id"
    assert {kw["bos_id"] for kw in train_loaders} == {FILE_SEP}
    # the saved model masks at the file_sep id
    configs = _find_configs(env["out"])
    assert configs, "no config.json was saved"
    assert all(c["intra_doc_mask"] is True and c["bos_token_id"] == FILE_SEP for c in configs)
    # the run's data-manifest telemetry records what the shards open documents with
    metric_files = list(env["out"].rglob("training_metrics.json"))
    assert metric_files, "no training_metrics.json was written"
    for mf in metric_files:
        telemetry = json.loads(mf.read_text(encoding="utf-8"))["data_manifest"]
        assert telemetry["doc_start_id"] == FILE_SEP and telemetry["doc_start_kind"] == "file_sep"


def test_file_sep_id_absent_from_the_shards_is_refused_at_startup(run_env):
    _rewrite_shards(run_env["data"], doc_start=None)
    with pytest.raises(ValueError, match="does not occur"):
        train_lm.main(run_env["argv"]("--steps", "3", "--intra-doc-mask", "--doc-shuffle"))


def test_resume_of_a_bos_masking_checkpoint_on_file_sep_shards_is_refused(file_sep_env, tmp_path):
    cfg = OrreryConfig(
        **{**train_lm.PRESETS["tiny"], "vocab_size": 400, "bos_token_id": BOS, "eos_token_id": EOS, "pad_token_id": 0,
           "mtp_steps": 0, "intra_doc_mask": True}
    )
    ckpt = tmp_path / "bos_masking_ckpt"
    OrreryForCausalLM(cfg).save_pretrained(ckpt)
    assert OrreryForCausalLM.from_pretrained(ckpt).config.bos_token_id == BOS
    with pytest.raises(ValueError, match="never open"):
        train_lm.main(file_sep_env["argv"]("--steps", "3", "--resume", str(ckpt)))
