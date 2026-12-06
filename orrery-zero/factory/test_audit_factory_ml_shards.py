"""Regression tests for the factory-ml API audit findings in build_multilang_shards (CPU only, tiny fixtures)."""
from __future__ import annotations

import json
import os
import random
import shutil
import socket
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_multilang_shards as M  # noqa: E402
from orrery import formats  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402
import test_build_multilang_shards as T  # noqa: E402


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join((json.dumps(r) + "\n").encode("utf-8") for r in rows))


def _row(lang: str, repo, i: int, text: str | None = None, path: str | None = None) -> dict:
    row = {"text": text if text is not None else T._doc_text(lang, str(repo), i), "lang": lang,
           "path": path or f"src/{repo}/file_{i}.{lang}", "license": "permissive", "source": "synthetic",
           "sha1": f"{lang}-{repo}-{i}"}
    if repo is not None:
        row["repo"] = repo
    return row


# ----------------------------------------------------------------------------- finding 53 / 54: "unknown"
def test_unknown_bucket_is_never_chosen_as_heldout():
    repo_bytes = {"unknown": 10, "  ": 10, **{f"o/r{i}": 1000 for i in range(20)}}
    for seed in range(40):
        chosen, _ = M.choose_heldout_repos(repo_bytes, lang="python", seed=seed, min_bytes=100, max_bytes=100_000)
        assert chosen and "unknown" not in chosen and "  " not in chosen


def test_unknown_repos_are_exempt_from_the_repo_cap_and_never_held_out(tmp_path):
    raw = tmp_path / "raw"
    rows = [_row("python", None, i) for i in range(60)]  # no repo field at all: 60 unrelated repos
    for r in range(20):
        rows += [_row("python", f"real/r{r:02d}", i) for i in range(3)]
    _write_rows(raw / "python.jsonl", rows)
    man = M.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1,
                      heldout_min_bytes=1000, heldout_max_bytes=20000)
    split = M.split_generation_dir(tmp_path / "split", man)
    info = man["languages"]["python"]
    assert "unknown" not in info["heldout_repos_list"]
    assert "unknown" not in info["repos_capped_list"]
    train = T._read(split / "train" / "python.jsonl")
    held = T._read(split / "heldout" / "python.jsonl")
    assert sum(1 for r in train if r["repo"] == "unknown") == 60
    assert all(r["repo"] != "unknown" for r in held)


# ----------------------------------------------------------------------------- finding 14: split memory
def test_hash_set_matches_python_set():
    rng = random.Random(7)
    values = [rng.getrandbits(64) for _ in range(5000)] + [0, 1, 2 ** 64 - 1]
    s = M._HashSet64(capacity=4)
    ref: set[int] = set()
    for v in values:
        s.add(v)
        ref.add(v)
        s.add(v)  # idempotent
    assert len(s) == len(ref)
    assert all(v in s for v in ref)
    assert not any(rng.getrandbits(64) in s for _ in range(2000))
    # colliding low bits exercise linear probing
    colliding = M._HashSet64(capacity=4)
    keys = [(i << 20) | 5 for i in range(1, 300)]
    colliding.update(keys)
    assert all(k in colliding for k in keys) and ((1 << 40) | 5) not in colliding and len(colliding) == len(keys)


def test_iter_jsonl_located_offsets_reread_exact_rows(tmp_path):
    path = tmp_path / "x.jsonl"
    rows = [{"text": "café 世界", "n": 1}, {"text": "b", "n": 2}, {"text": "c\nd", "n": 3}]
    path.write_bytes(b"\n".join(json.dumps(r).encode("utf-8") for r in rows[:2]) + b"\n\n" +
                     json.dumps(rows[2]).encode("utf-8") + b"\n")
    located = list(M._iter_jsonl_located(path))
    assert [r for _, _, r in located] == rows
    with path.open("rb") as f:
        for off, length, row in located:
            f.seek(off)
            assert json.loads(f.read(length)) == row


def test_split_keeps_no_document_text_resident(tmp_path, monkeypatch):
    """kept entries are positions in the raw file; text is re-read only while writing the split."""
    seen_types = []
    real = M._KeptDoc

    class Probe(real):  # noqa: D401 - records what a kept entry holds
        __slots__ = ()

        def __new__(cls, *a):
            seen_types.append(a)
            return super().__new__(cls, *a)

    monkeypatch.setattr(M, "_KeptDoc", Probe)
    T._split(tmp_path, {"python": T._many_repos("py", 12, 3)}, with_meta=True)
    assert seen_types
    for fields in seen_types:
        assert all(not isinstance(f, str) or len(f) < 200 for f in fields)  # no document body in the entry
        assert isinstance(fields[-1], int) and isinstance(fields[-2], int)


def test_trivial_duplicate_documents_are_deduplicated_within_a_language(tmp_path):
    raw = tmp_path / "raw"
    trivial = "x = 1\n"  # no substantive (>= 8 character) line, so line hashing cannot see duplicates
    rows = [_row("python", f"o/r{i}", 0, text=trivial, path=f"a{i}.py") for i in range(10)]
    rows += [_row("python", f"o/s{i}", i) for i in range(10)]
    _write_rows(raw / "python.jsonl", rows)
    man = M.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1, heldout_min_bytes=10, heldout_max_bytes=500)
    split = M.split_generation_dir(tmp_path / "split", man)
    kept = T._read(split / "train" / "python.jsonl") + T._read(split / "heldout" / "python.jsonl")
    assert sum(1 for r in kept if r["text"] == trivial) == 1
    assert man["languages"]["python"]["near_dup_removed_docs"] == 9


# ----------------------------------------------------------------------------- finding 10: streamed tokens
def test_tokenize_language_streams_a_valid_npy_matching_encode_documents(tmp_path):
    tok_dir = tiny_tokenizer_dir()
    rows = [_row("python", f"o/r{i % 3}", i) for i in range(700)]  # more than two 256-doc batches
    train = tmp_path / "train" / "python.jsonl"
    _write_rows(train, rows)
    cache = tmp_path / "cache"
    res = M.tokenize_language({"lang": "python", "train_path": str(train), "tokenizer_dir": str(tok_dir),
                              "cache_dir": str(cache), "sample_fraction": 1.0})
    tok = M.load_tokenizer(tok_dir)
    expected = M.encode_documents(tok, [(r["path"], r["text"]) for r in rows], M.file_sep_token_id(tok))
    toks = np.load(cache / "python.tok.npy", mmap_mode="r")
    lens = np.load(cache / "python.len.npy")
    assert toks.dtype == np.uint16 and toks.shape == (res["tokens"],)
    assert (cache / "python.tok.npy").stat().st_size == M._NPY_HEADER_BYTES + 2 * res["tokens"]
    assert res["docs"] == len(rows) == len(lens)
    assert lens.tolist() == [len(a) for a in expected]
    assert np.array_equal(np.asarray(toks), np.concatenate(expected))
    assert json.loads((cache / "python.repos.json").read_text(encoding="utf-8")) == [r["repo"] for r in rows]
    del toks


def test_tokenize_language_with_no_documents_writes_an_empty_array(tmp_path):
    train = tmp_path / "train" / "python.jsonl"
    _write_rows(train, [])
    res = M.tokenize_language({"lang": "python", "train_path": str(train), "tokenizer_dir": str(tiny_tokenizer_dir()),
                              "cache_dir": str(tmp_path / "cache"), "sample_fraction": 1.0})
    assert res["docs"] == 0 and res["tokens"] == 0
    assert np.load(tmp_path / "cache" / "python.tok.npy").shape == (0,)
    assert np.load(tmp_path / "cache" / "python.len.npy").shape == (0,)


def test_tokenize_language_does_not_hold_per_document_arrays(tmp_path, monkeypatch):
    """Peak residency is one batch: encode_documents is only ever handed <= 256 documents."""
    sizes = []
    real = M.encode_documents

    def spy(tok, docs, sep_id):
        sizes.append(len(docs))
        return real(tok, docs, sep_id)

    monkeypatch.setattr(M, "encode_documents", spy)
    train = tmp_path / "train" / "python.jsonl"
    _write_rows(train, [_row("python", "o/r", i) for i in range(600)])
    M.tokenize_language({"lang": "python", "train_path": str(train), "tokenizer_dir": str(tiny_tokenizer_dir()),
                        "cache_dir": str(tmp_path / "cache"), "sample_fraction": 1.0})
    assert sizes == [256, 256, 88]


# ----------------------------------------------------------------------------- finding 97: dead worker
def _run_with_deadline(fn, seconds: float):
    """Run ``fn`` on a daemon thread; a regression that hangs fails here instead of stalling the suite."""
    import threading

    box: dict[str, object] = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed back to the test thread
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"did not finish within {seconds}s"
    return box


def test_map_raises_instead_of_hanging_when_a_worker_dies():
    from concurrent.futures.process import BrokenProcessPool

    # os._exit kills the spawned worker without reporting a result, as the OOM killer would.
    box = _run_with_deadline(lambda: M._map(os._exit, [3, 3], workers=2), 120)
    assert isinstance(box.get("error"), BrokenProcessPool)


def test_map_failure_does_not_wait_for_the_remaining_languages():
    import time

    # time.sleep(-1) raises at once; the other tasks would each sleep 40 s if the pool waited for them.
    t0 = time.perf_counter()
    box = _run_with_deadline(lambda: M._map(time.sleep, [-1, 40, 40, 40, 40], workers=2), 120)
    assert isinstance(box.get("error"), ValueError)
    assert time.perf_counter() - t0 < 30


def test_map_failure_kills_the_running_workers(tmp_path, monkeypatch):
    import time

    # Returning quickly is not enough: a failed split must not keep running languages alive (a CLI run would
    # block at interpreter exit until they finish). Every worker pid is recorded and must be gone afterwards.
    (tmp_path / "pids").mkdir()
    (tmp_path / "pid_task_helper.py").write_text(
        textwrap.dedent(
            """            import os, time
            from pathlib import Path

            def task(arg):
                root, kind = arg
                pids = Path(root)
                (pids / str(os.getpid())).write_text("x")
                if kind == "fail":
                    deadline = time.time() + 60
                    while len(list(pids.iterdir())) < 2 and time.time() < deadline:
                        time.sleep(0.05)
                    raise ValueError("boom")
                time.sleep(300)
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import pid_task_helper

    root = str(tmp_path / "pids")
    tasks = [(root, "fail"), (root, "sleep"), (root, "sleep"), (root, "sleep")]
    pids: list[int] = []
    try:
        box = _run_with_deadline(lambda: M._map(pid_task_helper.task, tasks, workers=2), 120)
        assert isinstance(box.get("error"), ValueError)
        pids = [int(p.name) for p in (tmp_path / "pids").iterdir()]
        assert len(pids) >= 2
        deadline = time.time() + 20
        while any(M._pid_alive(p) for p in pids) and time.time() < deadline:
            time.sleep(0.1)
        assert not [p for p in pids if M._pid_alive(p)], "worker processes survived a failed _map"
    finally:
        for p in pids:
            if M._pid_alive(p):
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/PID", str(p)], capture_output=True)
                else:
                    os.kill(p, 9)


def test_map_returns_results_in_task_order():
    assert M._map(abs, [-3, 1, -2, 5], workers=2) == [3, 1, 2, 5]
    assert M._map(abs, [-3], workers=2) == [3]


# ----------------------------------------------------------------------------- finding 106: staging leaks
def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_pid_alive():
    assert M._pid_alive(os.getpid())
    assert not M._pid_alive(_dead_pid())
    assert not M._pid_alive(0)


def test_stale_staging_directories_are_reclaimed(tmp_path):
    dest = tmp_path / "out"
    stale = tmp_path / ".out.staging-dead"
    live = tmp_path / ".out.staging-live"
    legacy = tmp_path / ".out.staging-legacy"
    other = tmp_path / ".other.staging-dead"
    for d in (stale, live, legacy, other):
        (d / "generation").mkdir(parents=True)
        (d / "generation" / "blob.bin").write_bytes(b"x" * 100)
    (stale / M._STAGING_OWNER).write_text(json.dumps({"pid": _dead_pid()}), encoding="utf-8")
    (live / M._STAGING_OWNER).write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    (other / M._STAGING_OWNER).write_text(json.dumps({"pid": _dead_pid()}), encoding="utf-8")
    with pytest.warns(UserWarning, match="no owner file"):
        removed = M.reclaim_stale_staging(dest)
    assert removed == [stale]
    assert not stale.exists() and live.exists() and legacy.exists() and other.exists()


def test_staging_owned_by_another_host_is_never_reclaimed(tmp_path):
    dest = tmp_path / "out"
    foreign = tmp_path / ".out.staging-foreign"
    local = tmp_path / ".out.staging-local"
    for d in (foreign, local):
        (d / "generation").mkdir(parents=True)
    # Same dead pid in both: only the entry owned by this host may be removed.
    (foreign / M._STAGING_OWNER).write_text(
        json.dumps({"pid": _dead_pid(), "host": socket.gethostname() + "-other"}), encoding="utf-8")
    (local / M._STAGING_OWNER).write_text(
        json.dumps({"pid": _dead_pid(), "host": socket.gethostname()}), encoding="utf-8")
    assert M.reclaim_stale_staging(dest) == [local]
    assert foreign.exists() and not local.exists()


def test_run_split_reclaims_staging_left_by_a_killed_build(tmp_path):
    raw = tmp_path / "raw"
    _write_rows(raw / "python.jsonl", [_row("python", f"o/r{i}", 0) for i in range(30)])
    leaked = tmp_path / ".split.staging-killed"
    (leaked / "generation").mkdir(parents=True)
    (leaked / "generation" / "blob.bin").write_bytes(b"x" * 1000)
    (leaked / M._STAGING_OWNER).write_text(json.dumps({"pid": _dead_pid()}), encoding="utf-8")
    M.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1, heldout_min_bytes=100, heldout_max_bytes=2000)
    assert not leaked.exists()
    assert not list(tmp_path.glob(".split.staging-*"))  # and the live one cleaned itself up


def test_live_staging_directory_names_its_owner(tmp_path):
    with M._staging_dir(tmp_path / "out") as temp:
        owner = json.loads((Path(temp) / M._STAGING_OWNER).read_text(encoding="utf-8"))
        assert owner == {"pid": os.getpid(), "host": socket.gethostname()}
    assert not Path(temp).exists()


# ----------------------------------------------------------------------------- finding 112: tokenizer pin
def _tok_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "tok"
    shutil.copytree(tiny_tokenizer_dir(), dest)
    return dest


def test_worker_refuses_a_tokenizer_that_differs_from_the_pinned_digest(tmp_path):
    train = tmp_path / "train" / "python.jsonl"
    _write_rows(train, [_row("python", "o/r", 0)])
    with pytest.raises(ValueError, match="tokenizer.json changed"):
        M.tokenize_language({"lang": "python", "train_path": str(train), "tokenizer_dir": str(tiny_tokenizer_dir()),
                            "tokenizer_sha256": "0" * 64, "cache_dir": str(tmp_path / "cache"),
                            "sample_fraction": 1.0})


def test_tokenizer_edited_during_the_build_is_refused(tmp_path, monkeypatch):
    tok_dir = _tok_copy(tmp_path)
    _, split = T._split(tmp_path, {"python": T._many_repos("py", 10, 4), "go": T._many_repos("go", 10, 3)})
    real = M.encode_documents
    state = {"edited": False}

    def edit_then_encode(tok, docs, sep_id):
        if not state["edited"]:  # a concurrent retrain rewrites tokenizer.json mid-build
            with (tok_dir / "tokenizer.json").open("ab") as f:
                f.write(b"\n")
            state["edited"] = True
        return real(tok, docs, sep_id)

    monkeypatch.setattr(M, "encode_documents", edit_then_encode)
    with pytest.raises(ValueError, match="tokenizer.json changed"):
        T._shards(split, tok_dir, tmp_path / "out")
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_manifest_pins_the_digest_taken_before_dispatch(tmp_path):
    tok_dir = _tok_copy(tmp_path)
    _, split = T._split(tmp_path, {"python": T._many_repos("py", 10, 4)})
    man = T._shards(split, tok_dir, tmp_path / "out")
    assert man["tokenizer_json_sha256"] == M.compute_tokenizer_sha256(tok_dir)


# ----------------------------------------------------------------------------- finding 120: val twins
def test_validation_documents_leave_train_in_every_language(tmp_path):
    raw = tmp_path / "raw"
    shared = [(f"shared/file_{i}.txt", T._doc_text("shared", "x", i)) for i in range(40)]
    for lang in ("python", "lua"):
        _write_rows(raw / f"{lang}.jsonl", [
            _row(lang, f"{lang}/r{i % 8}", i, text=text, path=path) for i, (path, text) in enumerate(shared)
        ])
    man = M.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1, heldout_min_bytes=1000, heldout_max_bytes=20000)
    out = tmp_path / "out"
    smanifest = T._shards(tmp_path / "split", tiny_tokenizer_dir(), out, val_tokens=400)

    def docs(arr):
        ends = np.where(arr == formats.EOS_ID)[0]
        return [arr[(0 if i == 0 else ends[i - 1] + 1): e + 1].tobytes() for i, e in enumerate(ends)]

    val = set(docs(np.fromfile(out / smanifest["shards"]["val"]["filename"], dtype="<u2")))
    train = set(docs(T._all_train_tokens(out, smanifest)))
    assert val and not (val & train)
    excl = smanifest["val_duplicate_exclusion"]
    assert excl["train_docs"] >= 1 and excl["train_copies"] >= excl["train_docs"] and excl["train_tokens"] > 0
    assert man["languages"]["python"]["near_dup_removed_docs"] == 0  # per-language dedup alone cannot see the twins


def test_validation_text_twins_under_another_path_and_language_leave_train(tmp_path):
    raw = tmp_path / "raw"
    texts = [T._doc_text("shared", "x", i) for i in range(40)]
    assert all(len(t.encode("utf-8")) >= M._TWIN_MIN_TEXT_BYTES for t in texts)
    for lang, folder in (("python", "a"), ("lua", "b")):
        _write_rows(raw / f"{lang}.jsonl", [
            _row(lang, f"{lang}/r{i % 8}", i, text=text, path=f"{folder}/dir_{i}/{folder}_{i}.txt")
            for i, text in enumerate(texts)
        ])
    M.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1, heldout_min_bytes=1000, heldout_max_bytes=20000)
    out = tmp_path / "out"
    man = T._shards(tmp_path / "split", tiny_tokenizer_dir(), out, val_tokens=400, keep_cache=True)
    # The two copies of a document differ in their path header, so a token-sequence comparison cannot match them.
    excl = man["val_duplicate_exclusion"]
    assert excl["match"] == "document-text-blake2b-16"
    assert excl["train_docs"] >= 1 and excl["train_tokens"] > 0
    # the per-document digest cache is a published, verified part of the cache
    assert (out / man["token_cache_dir"] / "python.txt.npy").is_file()
    T.verify_manifest(out, tokenizer_dir=tiny_tokenizer_dir())


def test_short_documents_are_matched_on_path_and_text():
    short = "x = 1" + chr(10)
    assert M._twin_digest("a.py", short) != M._twin_digest("b.py", short)
    assert M._twin_digest("a.py", short) == M._twin_digest("a.py", short)
    long = ("x = 1" + chr(10)) * 40
    assert M._twin_digest("a.py", long) == M._twin_digest("b/c.lua", long)
    assert len(M._twin_digest("a.py", long)) == 16


def test_val_exclusion_is_zero_when_nothing_is_duplicated(split_dir_small, tmp_path):
    man = T._shards(split_dir_small, tiny_tokenizer_dir(), tmp_path / "out")
    assert man["val_duplicate_exclusion"] == {
        "scope": "train copies whose document text equals a validation document, any language or path",
        "match": "document-text-blake2b-16",
        "train_docs": 0, "train_copies": 0, "train_tokens": 0,
    }


@pytest.fixture(scope="module")
def split_dir_small(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("small_split")
    T._split(tmp, {"python": T._many_repos("py", 10, 4), "go": T._many_repos("go", 10, 3)})
    return tmp / "split"


# ----------------------------------------------------------------------------- uncertain 14: second hashing pass
def test_smoke_loader_gets_the_verified_digest_and_only_the_first_shard(split_dir_small, tmp_path, monkeypatch):
    calls = []

    class Loader:
        def __init__(self, paths, *args, **kwargs):
            calls.append((list(paths), kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def next_batch(self, device):
            return np.zeros((1, 16)), np.zeros((1, 16))

    monkeypatch.setattr(M, "PinnedShardLoader", Loader)
    man = T._shards(split_dir_small, tiny_tokenizer_dir(), tmp_path / "out", shard_tokens=800)
    records = man["shards"]["train_shards"]
    assert len(records) >= 2
    (paths, kwargs), = calls
    assert [Path(p).name for p in paths] == ["train_000.bin"]  # staged name; publication prefixes the generation
    assert kwargs["known_sha256"] == [records[0]["sha256"]]
