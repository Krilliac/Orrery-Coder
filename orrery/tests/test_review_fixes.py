"""Regression tests for the review-cycle fixes (rotation after an older resume, log failures, GGUF BOS,
literal special-token text, tokenizer/val/train disjointness, local parquet source, incomplete manifests,
resume settings, loader ring events, legacy tokenizers, native DeltaNet solver in bf16).

CPU-only and synthetic unless a test says CUDA (those skip with a reason when CUDA is absent).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.data_pipeline as data_pipeline  # noqa: E402
import orrery.modeling_orrery as modeling_orrery  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.data_pipeline import PinnedShardLoader, prepare_shards, verify_manifest  # noqa: E402
from orrery.tests.test_training_fixes import (  # noqa: E402,F401  (run_env is a fixture)
    _legacy_tokenizer_dir,
    _load_state,
    _only_run_dir,
    _patch_training_forward,
    _prose_docs,
    _read_jsonl,
    run_env,
)

# pytest.MonkeyPatch.setattr(torch.cuda, "is_available", ...) in run_env must not hide the real answer here.
HAS_CUDA = torch.cuda.is_available()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _new_tokenizer(tmp_path: Path, docs: list[dict[str, str]], name: str = "new_tok", **kwargs) -> Path:
    """A tokenizer built by the code under test (64 specials, 256 byte symbols, BOS post-processor)."""
    tok_dir = tmp_path / name
    kwargs.setdefault("vocab_size", 600)
    train_lm.build_or_load_tokenizer(tok_dir, "synthetic/unit-test", "v1", dataset_iter=docs, **kwargs)
    return tok_dir


def _rotator_env(tmp_path: Path):
    docs = _prose_docs(120)
    tok_dir = _legacy_tokenizer_dir(tmp_path, docs)
    data_dir = tmp_path / "d"
    prepare_shards(out_dir=data_dir, tokenizer_dir=tok_dir, skip_tokenizer_docs=0, val_docs=5, train_tokens=500, dataset_iter=docs)
    common = dict(
        model=nn.Linear(4, 4), optimizer=None, loader=None, tokenizer_dir=tok_dir, manifest_path=data_dir / "manifest.json"
    )
    return tmp_path / "ck" / "training_state.pt", common


def _step_names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.glob("state.step*.pt"))


# --------------------------------------------------------------------------------------
# 1. Rotation after resuming from an older state (each run has its own directory: test_run_identity.py)
# --------------------------------------------------------------------------------------
def test_rotation_after_resume_from_older_state_keeps_new_states(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    first = checkpointing.CheckpointRotator(state_path, keep_last=2)
    for step in (500, 900, 1000):
        info = first.save(step=step, tokens_seen=step, milestone="step500" if step == 500 else None, **common)
        if step == 500:
            milestone_500 = Path(info["milestone_path"])
    assert _step_names(first.run_dir) == ["state.step000000900.pt", "state.step000001000.pt"]
    stale = {p.name: _sha(p) for p in first.run_dir.iterdir()}

    # The user resumes the step-500 milestone and keeps training: a new run with its own directory.
    resumed = checkpointing.CheckpointRotator(
        state_path, keep_last=2, parent={"run_id": first.run_id, "step": 500, "file": str(milestone_500)}
    )
    assert resumed.run_id != first.run_id
    for step in (600, 700, 800):
        resumed.save(step=step, tokens_seen=step, **common)
        assert resumed.step_path(step).is_file(), "a new state was deleted on write"
        assert _load_state(state_path)["step"] == step
    assert _step_names(resumed.run_dir) == ["state.step000000700.pt", "state.step000000800.pt"]
    assert {p.name: _sha(p) for p in first.run_dir.iterdir()} == stale, "the earlier run's files must stay as they were"
    assert not (state_path.parent / "superseded").exists()

    dst = resumed.mark_milestone(800, "pre-decay")
    assert dst.parent == resumed.run_dir and _load_state(dst)["step"] == 800


def test_mark_milestone_falls_back_to_latest_state_when_step_file_is_gone(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    rot.save(step=40, tokens_seen=40, **common)
    rot.step_path(40).unlink()
    assert _load_state(rot.mark_milestone(40, "pre-decay"))["step"] == 40
    # A step this rotator never saved has no state to mark: a clear error for the caller to handle.
    with pytest.raises(FileNotFoundError):
        rot.mark_milestone(41, "other")


def test_training_resumed_from_older_milestone_passes_decay_boundary(run_env):
    """Reach step 20, resume the step-5 milestone: the run must get through the pre-decay milestone at 17."""
    base = ("--steps", "20", "--save-state-every", "1", "--milestone-every", "5")
    train_lm.main(run_env["argv"](*base))
    out = run_env["out"]
    first_run = _only_run_dir(out)
    assert _step_names(first_run) == ["state.step000000019.pt", "state.step000000020.pt"]
    stale = {p.name: _sha(p) for p in first_run.iterdir()}
    assert _load_state(first_run / "milestone-pre-decay.pt")["step"] == 17

    metrics = train_lm.main(run_env["argv"](*base, "--resume-state", str(first_run / "milestone-step000000005.pt")))
    assert metrics["steps_completed"] == 20 and metrics["resumed_from_step"] == 5
    second_run = out / "runs" / metrics["run_id"]
    assert second_run != first_run
    assert _load_state(second_run / "milestone-pre-decay.pt")["step"] == 17
    assert _step_names(second_run) == ["state.step000000019.pt", "state.step000000020.pt"]
    assert {p.name: _sha(p) for p in first_run.iterdir()} == stale, "the earlier run's states and milestones must be untouched"
    saves = [r["step"] for r in _read_jsonl(out / "metrics.jsonl") if r.get("event") == "save"]
    assert saves[-15:] == list(range(6, 21)), "every step after the resume point must have been saved"


def test_milestone_bookkeeping_failure_does_not_abort_training(run_env, monkeypatch, capsys):
    def broken(self, step, tag):
        raise FileNotFoundError(f"simulated missing state for step {step}")

    monkeypatch.setattr(checkpointing.CheckpointRotator, "mark_milestone", broken)
    metrics = train_lm.main(run_env["argv"]("--steps", "20", "--save-state-every", "1"))
    assert metrics["steps_completed"] == 20
    assert "WARNING" in capsys.readouterr().out
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 20


# --------------------------------------------------------------------------------------
# 2. A metrics-log failure never masks the run's own error or blocks the emergency save
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("fail_on", ["every-event", "abort-event"])
def test_metrics_log_failure_keeps_emergency_save_and_original_exception(run_env, monkeypatch, capsys, fail_on):
    def hook(n, out):
        if n == 5:
            raise RuntimeError("simulated crash")
        return out

    def failing_append(path, record):
        if fail_on == "every-event" or record.get("event") == "abort":
            raise OSError("simulated full disk for metrics.jsonl")
        return real_append(path, record)

    real_append = checkpointing.append_jsonl
    _patch_training_forward(monkeypatch, hook)
    monkeypatch.setattr(train_lm, "append_jsonl", failing_append)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_lm.main(run_env["argv"]("--steps", "8", "--save-state-every", "0"))
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 4
    printed = capsys.readouterr().out
    assert "metrics log" in printed and "simulated full disk" in printed
    if fail_on == "every-event":
        assert printed.count("simulated full disk") <= 2, "log-failure warnings must be rate-limited"


def test_metrics_log_failure_with_broken_stdout_does_not_stop_training(run_env, monkeypatch):
    """The warning about a failed log write is itself best effort: a closed/broken stdout must not raise."""
    import builtins

    warned = {"n": 0}

    def broken_print(*args, **kwargs):
        if args and "metrics log write" in str(args[0]):
            warned["n"] += 1
            raise BrokenPipeError(32, "simulated: stdout is a closed pipe")
        return builtins.print(*args, **kwargs)

    def failing_append(path, record):
        raise OSError("simulated full disk for metrics.jsonl")

    monkeypatch.setattr(train_lm, "print", broken_print, raising=False)
    monkeypatch.setattr(checkpointing, "print", broken_print, raising=False)  # safe_print lives there
    monkeypatch.setattr(train_lm, "append_jsonl", failing_append)
    metrics = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "1"))
    assert metrics["steps_completed"] == 3 and warned["n"] >= 1
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 3


# --------------------------------------------------------------------------------------
# 3. GGUF: add_bos_token follows the tokenizer
# --------------------------------------------------------------------------------------
def test_gguf_add_bos_follows_tokenizer_post_processor(tmp_path):
    from orrery.export_gguf import _load_tokenizer_payload

    docs = _prose_docs(300)
    new_dir = _new_tokenizer(tmp_path, docs)
    tok = PreTrainedTokenizerFast.from_pretrained(new_dir)
    assert tok("hello")["input_ids"][0] == tok.bos_token_id

    payload = _load_tokenizer_payload(new_dir, vocab_size=len(tok), cfg={})
    assert payload["add_bos_token"] is True, "llama.cpp must prepend BOS like the HF tokenizer and the training data"
    assert payload["add_eos_token"] is False
    assert "<bos>" not in payload["chat_template"] and "bos_token" not in payload["chat_template"]

    legacy_dir = _legacy_tokenizer_dir(tmp_path, docs)
    legacy = PreTrainedTokenizerFast.from_pretrained(legacy_dir)
    assert legacy("hello")["input_ids"][0] != legacy.bos_token_id
    assert _load_tokenizer_payload(legacy_dir, vocab_size=len(legacy), cfg={})["add_bos_token"] is False

    # tokenizer_config.json can state it for a tokenizer without the post-processor.
    cfg_path = legacy_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["add_bos_token"] = True
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert _load_tokenizer_payload(legacy_dir, vocab_size=len(legacy), cfg={})["add_bos_token"] is True

    # A template that writes BOS itself would double it when llama.cpp also adds one.
    new_cfg_path = new_dir / "tokenizer_config.json"
    new_cfg = json.loads(new_cfg_path.read_text(encoding="utf-8"))
    new_cfg["chat_template"] = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"
    new_cfg_path.write_text(json.dumps(new_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)bos"):
        _load_tokenizer_payload(new_dir, vocab_size=len(tok), cfg={})


def test_gguf_metadata_add_bos_for_freshly_built_tokenizer(tmp_path):
    from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header
    from orrery.modeling_orrery import OrreryForCausalLM

    tok_dir = _new_tokenizer(tmp_path, _prose_docs(300))
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    cfg = OrreryConfig(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_prelude_layers=0, num_trunk_layers=1,
        num_coda_layers=0, num_recursions=1, max_recursions=1, num_attention_heads=4, num_key_value_heads=2,
        trunk_layer_types=["gqa"], use_loop_cond=False, use_engram=False, num_experts=1, logit_softcap=0.0,
        max_position_embeddings=64, tie_word_embeddings=True, bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )
    ckpt = tmp_path / "ckpt"
    OrreryForCausalLM(cfg).save_pretrained(ckpt, safe_serialization=True)
    tok.save_pretrained(ckpt)
    export_orrery_to_gguf(ckpt, tmp_path / "m.gguf", outtype="f32")
    meta = read_gguf_header(tmp_path / "m.gguf")["metadata"]
    assert meta["tokenizer.ggml.add_bos_token"] is True
    assert meta["tokenizer.ggml.bos_token_id"] == tok.bos_token_id == 1
    assert "<bos>" not in meta["tokenizer.chat_template"]


# --------------------------------------------------------------------------------------
# 4. Literal special-token text in documents never becomes control ids
# --------------------------------------------------------------------------------------
def test_literal_special_token_text_never_yields_control_ids(tmp_path):
    tok_dir = _new_tokenizer(tmp_path, _prose_docs(300))
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    specials = train_lm.build_special_tokens()
    assert len(specials) == 64 and [tok.convert_tokens_to_ids(s) for s in specials] == list(range(64))

    texts = [f"a {s} b{s}c" for s in specials] + ["a <eos> b <|im_start|> c", "".join(specials)]
    encoded = data_pipeline.encode_literal_batch(tok, texts)
    for text, ids in zip(texts, encoded):
        assert min(ids) >= 64, f"{text!r} produced control id {min(ids)}"
        assert tok.decode(ids) == text

    # The switch is restored on the backend `tokenizers.Tokenizer` itself. (Asserting through
    # `tok.encode` proves nothing: transformers sets the backend flag again on every call of its own.)
    backend = tok._tokenizer
    marker_id = tok.convert_tokens_to_ids("<|im_start|>")
    for previous in (False, True):
        backend.encode_special_tokens = previous
        data_pipeline.encode_literal_batch(tok, ["plain text", "a <|im_start|> b"])
        assert backend.encode_special_tokens is previous, f"flag not restored after a normal call (was {previous})"
        with pytest.raises(Exception):
            data_pipeline.encode_literal_batch(tok, ["ok", None])  # the backend rejects a non-string
        assert backend.encode_special_tokens is previous, f"flag not restored after an exception (was {previous})"
    # With the flag off, the backend parses chat markers as control tokens again (prompts depend on it).
    backend.encode_special_tokens = False
    assert marker_id in backend.encode("<|im_start|>user", add_special_tokens=False).ids
    assert data_pipeline.encode_literal_batch(tok, []) == [] and backend.encode_special_tokens is False


def test_tokenizer_source_match_includes_the_split(tmp_path):
    """A tokenizer built on the train split does not vouch for documents of another split."""
    docs = _prose_docs(300)
    tok_dir = _new_tokenizer(tmp_path, docs, sample_bytes=3000)
    build = json.loads((tok_dir / "tokenizer_build.json").read_text(encoding="utf-8"))
    assert build["split"] == "train" and build["sample_layout"] == "head_range"
    common = dict(tokenizer_dir=tok_dir, dataset="synthetic/unit-test", config="v1", val_docs=20, train_tokens=2000, dataset_iter=docs)
    same = prepare_shards(out_dir=tmp_path / "same", **common)
    assert same["tokenizer_sample"]["same_source"] is True and same["tokenizer_sample"]["disjoint_from_val_and_train"] is True
    other = prepare_shards(out_dir=tmp_path / "other", split="validation", **common)
    assert other["tokenizer_sample"]["same_source"] is False, "a different split is a different document stream"
    assert other["tokenizer_sample"]["disjoint_from_val_and_train"] is None

    same_source = data_pipeline._same_document_source
    hub = {"dataset": "d", "dataset_config": "c", "dataset_revision": "r1"}
    assert same_source(hub, "d", "c", "r1", None, "train") and not same_source(hub, "d", "c", "r1", None, "validation")
    assert same_source({**hub, "split": "validation"}, "d", "c", "r1", None, "validation")
    assert not same_source({**hub, "split": "validation"}, "d", "c", "r1", None, "train")
    # Local files are the stream themselves: the split label does not enter.
    files = [{"name": "a.parquet", "num_bytes": 10}]
    assert same_source({**hub, "data_files": files}, "d", "c", None, files, "validation")


def test_prepared_shards_and_stream_packer_hold_only_inserted_bos_eos(tmp_path):
    base = _prose_docs(200)
    tok_dir = _new_tokenizer(tmp_path, base)
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    specials = train_lm.build_special_tokens()
    docs = [{"text": f"{d['text']} {specials[i % 64]} tail"} for i, d in enumerate(base)]

    out = tmp_path / "shards"
    manifest = prepare_shards(
        out_dir=out, tokenizer_dir=tok_dir, skip_tokenizer_docs=0, val_docs=70, train_tokens=3000, dataset_iter=docs
    )
    for name, n_docs in (("val.bin", manifest["doc_counts"]["val_nonempty_docs"]), ("train.bin", manifest["doc_counts"]["train_nonempty_docs"])):
        arr = np.fromfile(out / name, dtype=np.uint16)
        control = arr[arr < 64]
        assert sorted(set(control.tolist())) == [tok.bos_token_id, tok.eos_token_id], f"{name}: {sorted(set(control.tolist()))}"
        assert int((arr == tok.bos_token_id).sum()) == n_docs and int((arr == tok.eos_token_id).sum()) == n_docs

    packer = train_lm.PackedTokenStream(iter(docs), tok)
    x, _ = packer.next_batch(4, 64, torch.device("cpu"))
    assert sorted(set(x[x < 64].tolist())) == [tok.bos_token_id, tok.eos_token_id]


# --------------------------------------------------------------------------------------
# 5. Tokenizer sample of a document stream is a head range, and val/train start after it
#    (local parquet files are split by row groups instead: test_row_group_split.py)
# --------------------------------------------------------------------------------------
class _RecordingDocs:
    """Iterable of rows that records which rows were pulled."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.pulled: list[int] = []

    def __iter__(self):
        for i, row in enumerate(self.rows):
            self.pulled.append(i)
            yield row


def _doc_markers(tok: PreTrainedTokenizerFast, shard_path: Path) -> set[int]:
    arr = np.fromfile(shard_path, dtype=np.uint16)
    text = tok.decode(arr.tolist(), skip_special_tokens=True)
    return {int(seg[:5]) for seg in text.split("doc")[1:]}


def test_tokenizer_val_and_train_documents_are_disjoint(tmp_path):
    docs = _prose_docs(600)
    docs[3] = {"text": ""}  # an empty row inside the tokenizer range still counts as a stream document
    target = sum(len(d["text"].encode("utf-8")) for d in docs[:120])
    stream = _RecordingDocs(docs)
    tok_dir = tmp_path / "tok"
    assert train_lm.build_arg_parser().parse_args([]).tokenizer_sample_prob == 1.0
    train_lm.build_or_load_tokenizer(
        tok_dir, "synthetic/unit-test", "v1", vocab_size=600, sample_bytes=target, dataset_iter=stream
    )
    build = json.loads((tok_dir / "tokenizer_build.json").read_text(encoding="utf-8"))
    consumed = build["docs_consumed"]
    assert stream.pulled == list(range(consumed)), "the tokenizer must read a contiguous head range and stop"
    assert 120 <= consumed <= 122, f"default sampling must stop at the byte target, read {consumed} documents"
    assert build["bytes_kept"] >= target

    out = tmp_path / "shards"
    manifest = prepare_shards(
        out_dir=out, tokenizer_dir=tok_dir, dataset="synthetic/unit-test", config="v1", val_docs=40,
        train_tokens=4000, dataset_iter=docs,
    )
    assert manifest["doc_ranges"]["tokenizer_skip"] == [0, consumed]
    assert manifest["doc_ranges"]["val"] == [consumed, consumed + 40]
    assert manifest["tokenizer_sample"] == {"docs_consumed": consumed, "same_source": True, "disjoint_from_val_and_train": True}

    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    tok_docs = set(stream.pulled)
    val_docs = _doc_markers(tok, out / "val.bin")
    train_docs = _doc_markers(tok, out / "train.bin")
    assert val_docs == set(range(consumed, consumed + 40))
    assert train_docs and min(train_docs) == consumed + 40
    assert not (tok_docs & val_docs) and not (tok_docs & train_docs) and not (val_docs & train_docs)

    # Asking for val/train inside the tokenizer's range is refused instead of recorded as disjoint.
    with pytest.raises(ValueError, match="(?i)tokenizer"):
        prepare_shards(
            out_dir=tmp_path / "overlap", tokenizer_dir=tok_dir, dataset="synthetic/unit-test", config="v1",
            skip_tokenizer_docs=10, val_docs=40, train_tokens=4000, dataset_iter=docs,
        )

    # A tokenizer with no build record cannot back the claim: the manifest says so.
    legacy_dir = _legacy_tokenizer_dir(tmp_path, docs)
    with pytest.raises(ValueError, match="skip-tokenizer-docs"):
        prepare_shards(out_dir=tmp_path / "noinfo", tokenizer_dir=legacy_dir, val_docs=40, train_tokens=4000, dataset_iter=docs)
    unknown = prepare_shards(
        out_dir=tmp_path / "unknown", tokenizer_dir=legacy_dir, skip_tokenizer_docs=5, val_docs=40, train_tokens=4000,
        dataset_iter=docs,
    )
    assert unknown["tokenizer_sample"]["disjoint_from_val_and_train"] is None


# --------------------------------------------------------------------------------------
# 6. Local parquet source
# --------------------------------------------------------------------------------------
def _write_parquet_corpus(directory: Path, docs: list[dict[str, str]], n_files: int = 3, row_group_size: int = 7) -> list[Path]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory.mkdir(parents=True, exist_ok=True)
    per_file = math.ceil(len(docs) / n_files)
    paths = []
    # Written in reverse so creation order differs from name order.
    for i in reversed(range(n_files)):
        rows = docs[i * per_file : (i + 1) * per_file]
        table = pa.table({"text": [r["text"] for r in rows], "id": [f"row{i}-{j}" for j in range(len(rows))]})
        path = directory / f"{i:03d}_00000.parquet"
        pq.write_table(table, path, row_group_size=row_group_size)
        paths.append(path)
    (directory / "README.md").write_text("not a data file\n", encoding="utf-8")
    return sorted(paths)


def test_parquet_source_is_ordered_streamed_and_recorded(tmp_path, monkeypatch):
    docs = _prose_docs(300)
    corpus = tmp_path / "corpus"
    paths = _write_parquet_corpus(corpus, docs)

    files = data_pipeline.resolve_data_files(corpus)
    assert files == paths
    assert data_pipeline.resolve_data_files(str(corpus / "*.parquet")) == paths
    assert data_pipeline.resolve_data_files(str(corpus / "001_*.parquet")) == [paths[1]]
    with pytest.raises(FileNotFoundError):
        data_pipeline.resolve_data_files(tmp_path / "missing")

    assert [r["text"] for r in data_pipeline.iter_parquet_documents(files)] == [d["text"] for d in docs]

    # Row-group streaming: one document costs one row-group read, not a whole file.
    reads: list[int] = []
    real_read = data_pipeline._read_parquet_row_group

    def spy(parquet_file, index, text_field):
        reads.append(index)
        table = real_read(parquet_file, index, text_field)
        assert table.num_rows <= 7 and table.column_names == ["text"]
        return table

    monkeypatch.setattr(data_pipeline, "_read_parquet_row_group", spy)
    it = data_pipeline.iter_parquet_documents(files)
    assert next(it)["text"] == docs[0]["text"]
    assert len(reads) == 1
    it.close()
    monkeypatch.setattr(data_pipeline, "_read_parquet_row_group", real_read)

    revision = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
    tok_dir = tmp_path / "tok"
    target = sum(len(d["text"].encode("utf-8")) for d in docs[:50])
    train_lm.build_or_load_tokenizer(
        tok_dir, "HuggingFaceFW/fineweb-edu", "sample-10BT", vocab_size=600, sample_bytes=target,
        data_files=corpus, dataset_revision=revision,
    )
    build = json.loads((tok_dir / "tokenizer_build.json").read_text(encoding="utf-8"))
    # Local files are sampled as whole row groups spread over the files (test_row_group_split.py), not a head range.
    assert build["sample_layout"] == "row_groups" and build["docs_consumed"] is None
    assert build["dataset_revision"] == revision and build["split"] == "train"
    assert [f["name"] for f in build["data_files"]] == [p.name for p in paths]
    assert len({f for f, _g in build["row_groups"]}) == 3, "the sample must touch all three files"

    from_parquet = prepare_shards(
        out_dir=tmp_path / "pq", data_files=corpus, dataset_revision=revision, tokenizer_dir=tok_dir,
        dataset="HuggingFaceFW/fineweb-edu", val_tokens=1500, train_tokens=3000,
    )
    assert from_parquet["doc_ranges"]["tokenizer_skip"] is None and from_parquet["doc_ranges"]["val"] is None
    assert from_parquet["row_group_split"]["tokenizer"] == build["row_groups"]
    assert from_parquet["tokenizer_sample"]["disjoint_from_val_and_train"] is True
    assert from_parquet["dataset_revision"] == revision
    assert from_parquet["data_files"] == [
        {"name": p.name, "num_bytes": p.stat().st_size, "num_rows": 100} for p in paths
    ]
    verify_manifest(tmp_path / "pq", tokenizer_dir=tok_dir)

    # The CLIs accept the option.
    assert data_pipeline._build_arg_parser().parse_args(["--data-files", str(corpus)]).data_files == str(corpus)
    cli = train_lm.build_arg_parser().parse_args(["--data-files", str(corpus), "--build-tokenizer-only"])
    assert cli.data_files == str(corpus) and cli.build_tokenizer_only is True


def test_build_tokenizer_only_cli_from_parquet(tmp_path):
    docs = _prose_docs(200)
    corpus = tmp_path / "corpus"
    _write_parquet_corpus(corpus, docs, n_files=2)
    tok_dir = tmp_path / "tok"
    result = train_lm.main(
        [
            "--build-tokenizer-only", "--tokenizer-dir", str(tok_dir), "--data-files", str(corpus),
            "--vocab-size", "600", "--tokenizer-sample-bytes", "4000", "--dataset-revision", "rev-abc",
        ]
    )
    assert result["tokenizer_dir"] == str(tok_dir) and result["vocab_size"] == len(PreTrainedTokenizerFast.from_pretrained(tok_dir))
    build = json.loads((tok_dir / "tokenizer_build.json").read_text(encoding="utf-8"))
    assert build["dataset_revision"] == "rev-abc" and 0 < build["rows_read"] < 200
    assert result["sample_layout"] == "row_groups" and result["row_groups"] == len(build["row_groups"]) > 0


# --------------------------------------------------------------------------------------
# 7. Incomplete manifests
# --------------------------------------------------------------------------------------
def test_incomplete_manifest_is_refused_unless_allowed(run_env, tmp_path):
    docs = _prose_docs(300)
    data_dir = tmp_path / "sharded"
    prepare_shards(
        out_dir=data_dir, tokenizer_dir=run_env["tok"], skip_tokenizer_docs=0, val_docs=20, train_tokens=6000,
        shard_tokens=2000, dataset_iter=docs,
    )
    verify_manifest(data_dir, tokenizer_dir=run_env["tok"])
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    manifest["complete"] = False
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="allow-incomplete-data"):
        verify_manifest(data_dir, tokenizer_dir=run_env["tok"])
    assert verify_manifest(data_dir, tokenizer_dir=run_env["tok"], allow_incomplete=True)["complete"] is False

    argv = run_env["argv"]("--steps", "3", "--save-state-every", "0")
    argv[argv.index("--data-dir") + 1] = str(data_dir)
    with pytest.raises(ValueError, match="allow-incomplete-data"):
        train_lm.main(argv)
    assert train_lm.main(argv + ["--allow-incomplete-data"])["steps_completed"] == 3


# --------------------------------------------------------------------------------------
# 8. Resume settings: optimizer, seed and architecture are checked; a changed LR applies and is logged
# --------------------------------------------------------------------------------------
def test_resume_checks_new_settings_and_cli_learning_rate_wins(run_env, monkeypatch, capsys):
    def hook(n, out):
        if n == 5:
            raise RuntimeError("simulated crash")
        return out

    counter = _patch_training_forward(monkeypatch, hook)
    base = ("--steps", "8", "--save-state-every", "0", "--adam-lr", "0.001")
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_lm.main(run_env["argv"](*base))
    state_path = run_env["out"] / "training_state.pt"
    saved = _load_state(state_path)
    for key in ("adam_lr", "muon_lr", "engram_lr", "weight_decay", "train_expert", "seed", "architecture"):
        assert key in saved["extra"]["run_config"], f"run_config lacks {key}"
    assert saved["extra"]["run_config"]["adam_lr"] == 0.001
    assert saved["extra"]["run_config"]["architecture"]["trunk_layer_types"] == ["gqa", "gqa"]
    assert set(saved["extra"]["base_lrs"]) == {0.001}

    counter["n"] = 100
    tmp_path_copy = run_env["tmp"] / "state_copy.pt"
    tmp_path_copy.write_bytes(state_path.read_bytes())
    for changed in (("--weight-decay", "0.2"), ("--seed", "7"), ("--logit-softcap", "15")):
        with pytest.raises(ValueError, match="allow-resume-mismatch"):
            train_lm.main(run_env["argv"](*base, "--resume-state", str(tmp_path_copy), *changed))

    capsys.readouterr()
    argv = run_env["argv"]("--steps", "8", "--save-state-every", "0", "--adam-lr", "0.0005", "--resume-state", str(tmp_path_copy))
    metrics = train_lm.main(argv)
    assert metrics["steps_completed"] == 8
    printed = capsys.readouterr().out
    assert "adam_lr" in printed and "0.001" in printed and "0.0005" in printed
    final = _load_state(state_path)
    assert set(final["extra"]["base_lrs"]) == {0.0005}, "the command-line learning rate must win on resume"
    assert final["extra"]["run_config"]["adam_lr"] == 0.0005
    events = [r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r.get("event") == "resume_lr_change"]
    assert events and "adam_lr" in events[-1]["changes"][0]


# --------------------------------------------------------------------------------------
# 9. Pinned ring: an event per slot guards the host buffer until its copy has finished
# --------------------------------------------------------------------------------------
def test_loader_cpu_path_records_no_events(tmp_path):
    arr = np.arange(4096, dtype=np.uint16)
    path = tmp_path / "train.bin"
    arr.tofile(path)
    with PinnedShardLoader(path, seq_len=16, batch_size=4, pin_memory=False) as loader:
        x, _ = loader.next_batch("cpu")
        assert x.view(-1).tolist() == list(range(64))
        assert loader._ring_events == [None] * loader.ring_size


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required: pinned ring events only exist for non-blocking H2D copies")
def test_loader_ring_slot_waits_for_its_copy_on_cuda(tmp_path):
    arr = (np.arange(1 << 20, dtype=np.int64) % 60000).astype(np.uint16)
    path = tmp_path / "train.bin"
    arr.tofile(path)
    with PinnedShardLoader(path, seq_len=1024, batch_size=16, ring_size=1, pin_memory=True) as loader:
        got = []
        for _ in range(48):
            x, _ = loader.next_batch("cuda")
            got.append(x)
            assert isinstance(loader._ring_events[0], torch.cuda.Event), "each used slot must carry a CUDA event"
        torch.cuda.synchronize()
        assert loader._ring_events[0].query()
        flat = torch.cat([g.view(-1) for g in got]).cpu().numpy()
        np.testing.assert_array_equal(flat, arr[: flat.size].astype(np.int64))
        loader.set_shape(8, 512)
        assert loader._ring_events == [None]
        x, _ = loader.next_batch("cuda")
        np.testing.assert_array_equal(x.view(-1).cpu().numpy(), arr[flat.size : flat.size + 4096].astype(np.int64))


# --------------------------------------------------------------------------------------
# 10. Legacy tokenizers are refused for a new run
# --------------------------------------------------------------------------------------
def test_new_run_refuses_legacy_tokenizer_unless_allowed(run_env, monkeypatch):
    def _without_flag(argv: list[str]) -> list[str]:
        return [a for a in argv if a != "--allow-legacy-tokenizer"]

    legacy = PreTrainedTokenizerFast.from_pretrained(run_env["tok"])
    assert train_lm.tokenizer_adds_bos(legacy) is False

    argv = run_env["argv"]("--steps", "3", "--save-state-every", "1")
    with pytest.raises(ValueError, match="allow-legacy-tokenizer"):
        train_lm.main(_without_flag(argv))
    assert not (run_env["out"] / "training_state.pt").exists()
    assert train_lm.main(argv)["steps_completed"] == 3

    # Continuing a run that already uses the tokenizer is not a new run.
    resumed = _without_flag(run_env["argv"]("--steps", "3", "--save-state-every", "1", "--resume-state", str(run_env["out"] / "training_state.pt")))
    assert train_lm.main(resumed)["steps_completed"] == 3

    new_dir = _new_tokenizer(run_env["tmp"], _prose_docs(300))
    assert train_lm.tokenizer_adds_bos(PreTrainedTokenizerFast.from_pretrained(new_dir)) is True
    assert train_lm.build_or_load_tokenizer(new_dir, "x", "y", allow_legacy=False) is not None


# --------------------------------------------------------------------------------------
# 12a. Native DeltaNet chunk solver in bf16 on CUDA against an fp32 recurrence
# --------------------------------------------------------------------------------------
def _gdn_layer(chunk: int = 64) -> modeling_orrery.GatedDeltaNetAttention:
    cfg = OrreryConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_prelude_layers=0, num_trunk_layers=1,
        num_coda_layers=0, num_recursions=1, max_recursions=1, num_attention_heads=4, num_key_value_heads=2,
        deltanet_heads=2, deltanet_head_dim=32, deltanet_chunk_size=chunk, use_engram=False, num_experts=1,
        max_position_embeddings=512,
    )
    return modeling_orrery.GatedDeltaNetAttention(cfg).eval()


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required: the bf16 matmul path of the native DeltaNet chunk solver is CUDA-only")
@pytest.mark.parametrize("key_cos,beta_bias,seq_len", [(0.0, 0.0, 130), (0.9, 3.0, 200), (0.99, 6.0, 200)])
def test_native_deltanet_chunk_solver_bf16_cuda_matches_fp32_recurrence(monkeypatch, key_cos, beta_bias, seq_len):
    monkeypatch.setattr(modeling_orrery, "_FLA_CHUNK_GDN", None)
    monkeypatch.setattr(modeling_orrery, "_FLA_RECURRENT_GDN", None)
    layer = _gdn_layer().cuda()
    g = torch.Generator().manual_seed(1)
    B, H, D = 2, 2, 32
    shared = F.normalize(torch.randn(B, H, 1, D, generator=g), dim=-1)
    noise = F.normalize(torch.randn(B, H, seq_len, D, generator=g), dim=-1)
    k = F.normalize(math.sqrt(key_cos) * shared + math.sqrt(1 - key_cos) * noise, dim=-1).cuda()
    q = F.normalize(torch.randn(B, H, seq_len, D, generator=g), dim=-1).cuda()
    v = torch.randn(B, H, seq_len, D, generator=g).cuda()
    beta = torch.sigmoid(beta_bias + 0.1 * torch.randn(B, H, seq_len, generator=g)).cuda()
    log_alpha = (-0.05 * torch.rand(B, H, seq_len, generator=g)).cuda()
    s0 = (torch.randn(B, H, D, D, generator=g) * 0.1).cuda()

    with torch.no_grad():
        # Reference: the step recurrence in fp32 on the same bf16-rounded inputs the solver receives.
        qb, kb, vb = q.bfloat16(), k.bfloat16(), v.bfloat16()
        o_ref, s_ref = layer._step_recurrent(qb.float(), kb.float(), vb.float(), log_alpha.exp(), beta, s0)
        o_bf, s_bf = layer._chunkwise_parallel(qb, kb, vb, log_alpha, beta, s0)
    assert o_bf.dtype == torch.bfloat16 and s_bf.dtype == torch.float32
    assert torch.isfinite(o_bf).all() and torch.isfinite(s_bf).all()
    out_scale = float(o_ref.abs().max())
    state_scale = float(s_ref.abs().max())
    out_err = float((o_bf.float() - o_ref).abs().max()) / out_scale
    state_err = float((s_bf - s_ref).abs().max()) / state_scale
    print(f"cos={key_cos} beta_bias={beta_bias} T={seq_len}: rel out err {out_err:.3e}, rel state err {state_err:.3e}")
    assert out_err < 5e-2, f"bf16 chunk solver output off by {out_err:.3e} of the output scale"
    assert state_err < 5e-2, f"bf16 chunk solver state off by {state_err:.3e} of the state scale"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required: native DeltaNet layer under bf16 autocast")
def test_native_deltanet_layer_bf16_autocast_chunk_path_matches_step_recurrence(monkeypatch):
    """Whole layer under bf16 autocast with FLA off: chunk solver path against the fp32 step recurrence.

    Both runs share the same bf16 projections, so the difference is the solver's alone.
    """
    monkeypatch.setattr(modeling_orrery, "_FLA_CHUNK_GDN", None)
    monkeypatch.setattr(modeling_orrery, "_FLA_RECURRENT_GDN", None)
    torch.manual_seed(3)
    layer = _gdn_layer().cuda()
    x = torch.randn(2, 150, 64, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = layer(x, force_recurrent=True)
        out = layer(x)
    assert out.dtype == torch.bfloat16 and ref.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    rel = float((out.float() - ref.float()).abs().max() / ref.float().abs().max())
    print(f"native DeltaNet layer under bf16 autocast, chunk path vs step recurrence: rel err {rel:.3e}")
    assert rel < 5e-2
