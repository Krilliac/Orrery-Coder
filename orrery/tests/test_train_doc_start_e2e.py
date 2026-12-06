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
    argv = file_sep_env["argv"]("--steps", "3", "--resume", str(ckpt))
    i = argv.index("--preset")
    del argv[i : i + 2]  # --resume brings its own config; an explicit --preset would be refused (audit #87)
    with pytest.raises(ValueError, match="never open"):
        train_lm.main(argv)


def test_qualitative_samples_use_manifest_document_start(file_sep_env, monkeypatch):
    from transformers import PreTrainedTokenizerFast
    from orrery.checkpointing import load_state_file
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    seen = []

    def generate(self, input_ids, **kwargs):
        seen.append(input_ids.detach().cpu().tolist()[0])
        return input_ids

    monkeypatch.setattr(OrreryForCausalLM, "generate", generate)
    argv = file_sep_env["argv"]("--steps", "1")
    argv.remove("--skip-samples")
    train_lm.main(argv)
    tok = PreTrainedTokenizerFast.from_pretrained(file_sep_env["tok"], local_files_only=True)
    prompts = [
        "The solar system consists of",
        "In computer science, an algorithm is",
        "Water freezes at zero degrees Celsius because",
    ]
    assert seen == [shard_prompt_tokens(tok, "sample.txt", prompt, FILE_SEP) for prompt in prompts]
    expected = {"id": FILE_SEP, "kind": "file_sep"}
    assert all(cfg["document_start"] == expected for cfg in _find_configs(file_sep_env["out"]))
    state = load_state_file(file_sep_env["out"] / "training_state.pt")
    assert state["extra"]["document_start"] == expected


@pytest.mark.parametrize("sep_id", [FILE_SEP, None], ids=["special", "literal"])
def test_state_export_preserves_document_opener(file_sep_env, monkeypatch, sep_id):
    import torch
    from types import SimpleNamespace
    from transformers import PreTrainedTokenizerFast
    from orrery import export_training_core
    from orrery.document_prompts import resolve_checkpoint_doc_start
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    env = file_sep_env
    path = env["data"] / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["file_sep_token_id"] = sep_id
    path.write_text(json.dumps(manifest), encoding="utf-8")
    train_lm.main(env["argv"]("--steps", "2"))
    # Run the standalone prompt example shipped with this release on the CPU.
    card = next(env["out"].glob("orrery-*/README.md")).read_text(encoding="utf-8")
    example = card[card.index("\nbody = "):card.index("\nout = model.generate")]
    tokenizer = PreTrainedTokenizerFast.from_pretrained(env["tok"], local_files_only=True)
    scope = {"torch": torch, "model": SimpleNamespace(device="cpu"), "tokenizer": tokenizer}
    exec(example, scope)
    assert scope["inputs"]["input_ids"][0].tolist() == shard_prompt_tokens(
        tokenizer, "sample.txt", "The solar system consists of", sep_id
    )
    target = env["tmp"] / "export"
    monkeypatch.setattr(sys, "argv", ["export_training_core", "--state", str(env["out"] / "training_state.pt"),
                                     "--tokenizer", str(env["tok"]), "--out", str(target)])
    export_training_core.main()
    config = OrreryConfig.from_pretrained(target, local_files_only=True)
    assert resolve_checkpoint_doc_start(None, config) == (
        sep_id, "file_sep" if sep_id is not None else "file_sep-literal"
    )


def test_legacy_release_uses_recorded_training_metrics(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from transformers.utils import hub
    from orrery.document_prompts import resolve_checkpoint_doc_start, restore_release_document_start

    metrics = tmp_path / "training_metrics.json"
    metrics.write_text(json.dumps({"data_manifest": {"doc_start_id": None, "doc_start_kind": "file_sep-literal"}}),
                       encoding="utf-8")
    config = SimpleNamespace(model_type="orrery", _commit_hash="f" * 40)
    calls = []

    def cached_file(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs["revision"], kwargs["local_files_only"]))
        return str(metrics)

    monkeypatch.setattr(hub, "cached_file", cached_file)
    for source in (str(tmp_path), "owner/legacy"):
        config.document_start = None
        restore_release_document_start(config, source, local_files_only=True)
        assert resolve_checkpoint_doc_start(None, config) == (None, "file_sep-literal")
    assert calls == [("owner/legacy", "training_metrics.json", "f" * 40, True)]


def test_legacy_shuffled_checkpoint_records_its_separator():
    from types import SimpleNamespace
    from orrery import formats
    from orrery.document_prompts import resolve_checkpoint_doc_start, shuffled_document_id

    tokenizer = SimpleNamespace(get_vocab=lambda: {formats.FILE_SEP: 15}, bos_token_id=BOS)
    state = {"loader_state_dict": {"doc_shuffle": True, "bos_id": 15}}
    assert resolve_checkpoint_doc_start(tokenizer, shuffled_start_id=shuffled_document_id(state)) == (15, "file_sep")
    state["loader_state_dict"]["bos_id"] = BOS
    assert resolve_checkpoint_doc_start(tokenizer, shuffled_start_id=shuffled_document_id(state)) is None
