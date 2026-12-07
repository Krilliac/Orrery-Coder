"""FamilyShardWriter: disk-free floor, crash-resumable builds, pii_redactions column (O02-09, O06-01, O06-08)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v5 import shard_writer as sw, stream_source as ss  # noqa: E402
from orrery.data_pipeline import verify_manifest  # noqa: E402
from v5.test_shard_writer import GATE, SOURCES, _docs, _write, sep_tok  # noqa: E402,F401

GIB = 1024 ** 3


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    monkeypatch.setattr(sw, "_free_bytes", lambda _p: 500 * GIB)


def _writer(fam, tok_dir, tok, **kw):
    kw.setdefault("sources", SOURCES)
    kw.setdefault("shard_tokens", 400)
    kw.setdefault("val_frac", 0.2)
    return sw.FamilyShardWriter(fam, tok, tok_dir, "wiki", gate_config_sha256=GATE, **kw)


def _feed(w, tok, docs):
    bodies = sw.encode_bodies(tok, "wiki", [(None, d["text"]) for d in docs])
    for b, d in zip(bodies, docs):
        w.add_document(b, d)


def _snapshot(fam: Path) -> dict:
    gen = sw.current_generation(fam)
    out = {"manifest": (gen / "manifest.json").read_bytes(), "files": {}}
    for p in sorted(gen.iterdir()):
        out["files"][p.name] = p.read_bytes() if p.suffix == ".bin" else None
    out["rows"] = [(r["id"], r["shard"], r["token_offset"], r["split"]) for r in
                   sw.find_documents(fam, ids=[f"toy/{i}" for i in range(400)])]
    out["names"] = sorted(out["files"])
    return out


def _reference(tmp_path, tok_dir, tok, docs, **kw):
    fam = tmp_path / "ref"
    _write(fam, tok_dir, tok, "wiki", docs, **kw)
    return _snapshot(fam)


def _crash_after(tmp_path, tok_dir, tok, docs, k, rid="b1", **kw):
    fam = tmp_path / "fam"
    w = _writer(fam, tok_dir, tok, resume_id=rid, **kw)
    _feed(w, tok, docs[:k])
    w.abandon()  # the process "dies": handles released, nothing deleted
    return fam


# --------------------------------------------------------------------------- disk floor

def test_default_floor_is_20_gib_like_stream_source():
    assert sw.DEFAULT_MIN_FREE_BYTES == 20 * GIB == ss.DEFAULT_MIN_FREE_BYTES


def test_refuses_to_start_below_the_floor(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    monkeypatch.setattr(sw, "_free_bytes", lambda _p: 5 * GIB)
    with pytest.raises(sw.DiskFloorError, match="below the floor"):
        _writer(tmp_path / "fam", tok_dir, tok)
    assert list((tmp_path / "fam").glob(".staging-*")) == []
    _writer(tmp_path / "fam", tok_dir, tok, min_free_bytes=4 * GIB).abort()  # configurable
    _writer(tmp_path / "fam2", tok_dir, tok, min_free_bytes=0).abort()       # 0 switches the check off


def test_refuses_to_continue_when_the_disk_fills_mid_build(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    w = _writer(tmp_path / "fam", tok_dir, tok)
    docs = _docs("wiki", 150)
    _feed(w, tok, docs[:30])
    monkeypatch.setattr(sw, "_free_bytes", lambda _p: 1 * GIB)
    with pytest.raises(sw.DiskFloorError):
        _feed(w, tok, docs[30:])
    assert w.state == "failed"
    with pytest.raises(sw.ShardWriterError):
        w.close()
    assert not (tmp_path / "fam" / sw.POINTER_NAME).exists()


# --------------------------------------------------------------------------- resume

@pytest.mark.parametrize("shuffle", [0, 8])
def test_resume_after_a_crash_mid_shard_gives_the_uninterrupted_result(sep_tok, tmp_path, shuffle):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 150)
    ref = _reference(tmp_path, tok_dir, tok, docs, shuffle_buffer=shuffle)
    fam = _crash_after(tmp_path, tok_dir, tok, docs, 97, shuffle_buffer=shuffle)
    staging = fam / f"{sw.STAGING_PREFIX}resume-b1"
    assert (staging / "resume.json").is_file()
    w = _writer(fam, tok_dir, tok, resume_id="b1", shuffle_buffer=shuffle)
    assert w.resumed_docs > 0 and w.state == "open"
    _feed(w, tok, docs)  # the driver replays the whole input; committed documents are skipped, not written twice
    w.close()
    got = _snapshot(fam)
    assert got["manifest"] == ref["manifest"] and got["names"] == ref["names"]
    assert got["files"] == ref["files"] and got["rows"] == ref["rows"]
    ids = [r[0] for r in got["rows"]]
    assert len(ids) == len(set(ids)) == 150
    verify_manifest(sw.current_generation(fam), tokenizer_dir=tok_dir)
    assert list(fam.glob(".staging-*")) == []  # the resume directory is gone once published


def test_partial_and_stray_files_after_the_crash_are_discarded(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 150)
    ref = _reference(tmp_path, tok_dir, tok, docs)
    fam = _crash_after(tmp_path, tok_dir, tok, docs, 97)
    staging = fam / f"{sw.STAGING_PREFIX}resume-b1"
    finished = json.loads((staging / "resume.json").read_text(encoding="utf-8"))["train_records"]
    n = len(finished)
    assert n >= 2
    open_shard = staging / f"train_{n:03d}.bin"
    assert open_shard.exists()
    open_shard.write_bytes(open_shard.read_bytes()[:-3])               # truncated open shard
    with open(staging / "val.bin", "ab") as fh:
        fh.write(b"\x01\x02\x03")                                       # val bytes written after the checkpoint
    (staging / "manifest.json").write_text("{}", encoding="utf-8")      # stray partial finalisation
    (staging / "train_099.bin").write_bytes(b"junk")
    w = _writer(fam, tok_dir, tok, resume_id="b1")
    _feed(w, tok, docs)
    w.close()
    got = _snapshot(fam)
    assert got["manifest"] == ref["manifest"] and got["files"] == ref["files"]


def test_crash_between_a_finished_shard_and_its_checkpoint(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 150)
    ref = _reference(tmp_path, tok_dir, tok, docs)
    fam = tmp_path / "fam"
    real, calls = sw._write_resume, {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("injected crash before the checkpoint is replaced")
        return real(*a, **k)

    monkeypatch.setattr(sw, "_write_resume", boom)
    w = _writer(fam, tok_dir, tok, resume_id="b1")
    with pytest.raises(OSError, match="injected"):
        _feed(w, tok, docs)
    with pytest.raises(sw.ShardWriterError):
        w.close()  # failed writer: refuses to publish, keeps the checkpoint for resume
    monkeypatch.setattr(sw, "_write_resume", real)
    assert (fam / f"{sw.STAGING_PREFIX}resume-b1" / "resume.json").is_file()
    w2 = _writer(fam, tok_dir, tok, resume_id="b1")
    _feed(w2, tok, docs)
    w2.close()
    got = _snapshot(fam)
    assert got["manifest"] == ref["manifest"] and got["files"] == ref["files"]


def test_a_damaged_finished_shard_refuses_to_resume(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 150)
    fam = _crash_after(tmp_path, tok_dir, tok, docs, 97)
    shard = fam / f"{sw.STAGING_PREFIX}resume-b1" / "train_000.bin"
    shard.write_bytes(shard.read_bytes()[:-2])
    with pytest.raises(sw.ShardWriterError, match="train_000.bin"):
        _writer(fam, tok_dir, tok, resume_id="b1")


def test_resume_refuses_a_different_configuration(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = _crash_after(tmp_path, tok_dir, tok, _docs("wiki", 150), 97)
    with pytest.raises(sw.ShardWriterError, match="different"):
        _writer(fam, tok_dir, tok, resume_id="b1", shard_tokens=800)


def test_resume_detects_a_changed_input(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 150)
    fam = _crash_after(tmp_path, tok_dir, tok, docs, 97)
    changed = [dict(d, text=d["text"] + "x") if d["doc_id"] == "toy/5" else d for d in docs]
    w = _writer(fam, tok_dir, tok, resume_id="b1")
    with pytest.raises(sw.ShardWriterError, match="input differs"):
        _feed(w, tok, changed)


def test_replay_that_ends_early_is_refused_at_close(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 150)
    fam = _crash_after(tmp_path, tok_dir, tok, docs, 97)
    w = _writer(fam, tok_dir, tok, resume_id="b1")
    _feed(w, tok, docs[:20])
    with pytest.raises(sw.ShardWriterError, match="replay"):
        w.close()
    assert (fam / f"{sw.STAGING_PREFIX}resume-b1" / "resume.json").is_file()


def test_resumable_writer_keeps_its_checkpoint_when_the_block_raises(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 150)
    fam = tmp_path / "fam"
    with pytest.raises(RuntimeError, match="stop"):
        with _writer(fam, tok_dir, tok, resume_id="b1") as w:
            _feed(w, tok, docs[:97])
            raise RuntimeError("stop")
    assert (fam / f"{sw.STAGING_PREFIX}resume-b1" / "resume.json").is_file()
    # a plain (non-resumable) writer still discards on the same path
    with pytest.raises(RuntimeError, match="stop"):
        with _writer(tmp_path / "plain", tok_dir, tok) as w2:
            _feed(w2, tok, docs[:20])
            raise RuntimeError("stop")
    assert list((tmp_path / "plain").glob(".staging-*")) == []


def test_published_generation_has_no_resume_files_and_next_build_starts_fresh(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 60)
    fam = tmp_path / "fam"
    with _writer(fam, tok_dir, tok, resume_id="b1") as w:
        assert w.resumed_docs == 0
        _feed(w, tok, docs)
        w.close()
    gen = sw.current_generation(fam)
    assert not (gen / "resume.json").exists() and not list(gen.glob("*.part*"))
    w2 = _writer(fam, tok_dir, tok, resume_id="b1")
    assert w2.resumed_docs == 0
    w2.abort()


@pytest.mark.parametrize("bad", ["", "a/b", "..", "x" * 65, "sp ace", ".hidden"])
def test_resume_id_is_validated(sep_tok, tmp_path, bad):
    tok_dir, tok = sep_tok
    with pytest.raises(sw.ShardWriterError, match="resume_id"):
        _writer(tmp_path / "fam", tok_dir, tok, resume_id=bad)


# --------------------------------------------------------------------------- pii_redactions column

def test_pii_redactions_is_a_doc_meta_column(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 40)
    for i, d in enumerate(docs):
        if i % 3 == 0:
            d["pii_redactions"] = i
    _write(tmp_path / "fam", tok_dir, tok, "wiki", docs)
    rows = sw.find_documents(tmp_path / "fam", ids=[d["doc_id"] for d in docs])
    by_id = {r["id"]: r["pii_redactions"] for r in rows}
    assert by_id["toy/3"] == 3 and by_id["toy/4"] == -1 and len(by_id) == 40  # -1: the PII gate never ran
    assert "pii_redactions" in sw.DOC_META_COLUMNS


def test_pii_redactions_zero_means_the_gate_ran_and_found_nothing(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 40)
    for d in docs:
        d["pii_redactions"] = 0
    _write(tmp_path / "fam", tok_dir, tok, "wiki", docs)
    assert {r["pii_redactions"] for r in sw.find_documents(tmp_path / "fam", ids=[d["doc_id"] for d in docs])} == {0}


@pytest.mark.parametrize("bad", [-2, 1.5, "2", True])
def test_pii_redactions_must_be_a_non_negative_int(sep_tok, tmp_path, bad):
    tok_dir, tok = sep_tok
    w = _writer(tmp_path / "fam", tok_dir, tok)
    d = dict(_docs("wiki", 1)[0], pii_redactions=bad)
    with pytest.raises(sw.ShardWriterError, match="pii_redactions"):
        w.add_document([100, 101], d)
    assert w.state == "open"
    w.abort()


# --------------------------------------------------------------------------- review cycle 2

def test_val_prefix_damage_is_detected_on_resume(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = _crash_after(tmp_path, tok_dir, tok, _docs("wiki", 150), 97)
    val = fam / f"{sw.STAGING_PREFIX}resume-b1" / "val.bin"
    raw = bytearray(val.read_bytes())
    raw[2] ^= 0xFF  # same length, one flipped byte inside the committed prefix
    val.write_bytes(bytes(raw))
    with pytest.raises(sw.ShardWriterError, match="validation data was damaged"):
        _writer(fam, tok_dir, tok, resume_id="b1")


def test_val_doc_meta_part_damage_is_detected_on_resume(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = _crash_after(tmp_path, tok_dir, tok, _docs("wiki", 150), 97)
    staging = fam / f"{sw.STAGING_PREFIX}resume-b1"
    parts = json.loads((staging / "resume.json").read_text(encoding="utf-8"))["val"]["parts"]
    assert parts
    p = staging / parts[0]
    p.write_bytes(p.read_bytes()[:-1] + b"\x00")
    with pytest.raises(sw.ShardWriterError, match=parts[0]):
        _writer(fam, tok_dir, tok, resume_id="b1")


def test_a_checkpoint_naming_a_part_outside_the_directory_is_refused(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = _crash_after(tmp_path, tok_dir, tok, _docs("wiki", 150), 97)
    rp = fam / f"{sw.STAGING_PREFIX}resume-b1" / "resume.json"
    st = json.loads(rp.read_text(encoding="utf-8"))
    st["val"]["parts"][0] = "../escape.parquet"
    rp.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a plain file name"):
        _writer(fam, tok_dir, tok, resume_id="b1")


def test_a_failed_rename_leaves_a_build_that_resume_refuses_to_wipe(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    docs = _docs("wiki", 60)
    fam = tmp_path / "fam"
    real = sw._rename_with_retry

    def boom(src, dst):
        raise OSError("injected: a scanner holds a file open")

    monkeypatch.setattr(sw, "_rename_with_retry", boom)
    w = _writer(fam, tok_dir, tok, resume_id="b1")
    _feed(w, tok, docs)
    with pytest.raises(sw.ShardWriterError, match="publish_staging"):
        w.close()
    assert w.state == "staged"
    staging = fam / f"{sw.STAGING_PREFIX}resume-b1"
    before = sorted(p.name for p in staging.iterdir())
    assert "manifest.json" in before and (staging / "resume.json").exists()
    with pytest.raises(sw.ShardWriterError, match="publish_staging"):
        _writer(fam, tok_dir, tok, resume_id="b1")
    assert sorted(p.name for p in staging.iterdir()) == before  # nothing was deleted
    monkeypatch.setattr(sw, "_rename_with_retry", real)
    gen = sw.publish_staging(fam, staging.name, family="wiki")
    assert sw.current_generation(fam) == gen
    assert not (gen / "resume.json").exists() and not (gen / sw.STAGED_MARKER).exists()
    verify_manifest(gen, tokenizer_dir=tok_dir)


def test_a_successful_publish_leaves_no_marker(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    with _writer(fam, tok_dir, tok, resume_id="b1") as w:
        _feed(w, tok, _docs("wiki", 60))
        w.close()
    gen = sw.current_generation(fam)
    assert not (gen / sw.STAGED_MARKER).exists() and not (gen / "resume.json").exists()


# --------------------------------------------------------------------------- review cycle 3

def test_a_crash_between_the_marker_and_the_part_deletes_still_points_at_publish_staging(sep_tok, tmp_path, monkeypatch):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"

    def boom(path):
        raise OSError("injected crash while deleting the merged val parts")

    monkeypatch.setattr(sw, "_unlink_part", boom)
    w = _writer(fam, tok_dir, tok, resume_id="b1")
    _feed(w, tok, _docs("wiki", 60))
    with pytest.raises(OSError, match="injected"):
        w.close()
    staging = fam / f"{sw.STAGING_PREFIX}resume-b1"
    assert (staging / sw.STAGED_MARKER).is_file() and list(staging.glob("*.part*"))  # marker first, parts still there
    monkeypatch.undo()
    with pytest.raises(sw.ShardWriterError, match="publish_staging"):
        _writer(fam, tok_dir, tok, resume_id="b1")
    assert staging.is_dir()
    gen = sw.publish_staging(fam, staging.name, family="wiki")
    verify_manifest(gen, tokenizer_dir=tok_dir)


def test_remove_stale_staging_skips_a_finished_staged_build(sep_tok, tmp_path, monkeypatch, caplog):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    monkeypatch.setattr(sw, "_rename_with_retry", lambda s, d: (_ for _ in ()).throw(OSError("injected")))
    w = _writer(fam, tok_dir, tok, resume_id="b1")
    _feed(w, tok, _docs("wiki", 60))
    with pytest.raises(sw.ShardWriterError):
        w.close()
    monkeypatch.undo()
    (fam / ".staging-deadbeef").mkdir()
    with caplog.at_level("WARNING"):
        assert sw.remove_stale_staging(fam) == [".staging-deadbeef"]
    assert (fam / f"{sw.STAGING_PREFIX}resume-b1" / "manifest.json").is_file()
    assert "publish_staging" in caplog.text


def test_a_locked_resume_file_cannot_stop_the_pointer_swap(sep_tok, tmp_path, monkeypatch, caplog):
    tok_dir, tok = sep_tok
    fam = tmp_path / "fam"
    real = Path.unlink

    def locked(self, *a, **k):
        if self.name == "resume.json":
            raise PermissionError("injected: a scanner holds the file")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", locked)
    with caplog.at_level("WARNING"):
        with _writer(fam, tok_dir, tok, resume_id="b1") as w:
            _feed(w, tok, _docs("wiki", 60))
            w.close()
    monkeypatch.undo()
    gen = sw.current_generation(fam)  # CURRENT.json was swapped
    verify_manifest(gen, tokenizer_dir=tok_dir)
    assert "could not remove resume.json" in caplog.text


def test_an_old_resume_schema_is_refused_with_a_clear_message(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    fam = _crash_after(tmp_path, tok_dir, tok, _docs("wiki", 150), 97)
    rp = fam / f"{sw.STAGING_PREFIX}resume-b1" / "resume.json"
    st = json.loads(rp.read_text(encoding="utf-8"))
    st["schema"] = "orrery-v5-shard-resume-v1"
    rp.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(sw.ShardWriterError, match="old resume schema"):
        _writer(fam, tok_dir, tok, resume_id="b1")
