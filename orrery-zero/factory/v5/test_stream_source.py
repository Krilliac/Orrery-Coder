"""Offline tests for the v5 streaming source adapter (no network)."""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v5 import stream_cli, stream_source as ss  # noqa: E402

SHA = "a" * 40


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    monkeypatch.setattr(ss._fm, "_SLEEP", lambda _s: None)


def base(**over):
    raw = {"schema": ss.SCHEMA, "name": "toy", "dataset_id": "org/toy", "revision": SHA,
           "file_globs": ["data/*.parquet"], "text_field": "text", "id_field": "id", "url_field": "url",
           "licence": "cc0-1.0", "licence_url": "https://example.org/licence", "attribution_text": "Toy data, CC0.",
           "max_download_bytes": 1000, "family": "qa", "provenance": "human"}
    raw.update(over)
    return raw


def spec_of(**over):
    return ss.parse_spec(base(**over))


class FakeHub:
    """Fake lister + fetcher: files are built on demand into the scratch dir, like a real download."""

    def __init__(self, files: dict[str, list[dict]], row_group_size=2, gated=False):
        self.files, self.rgs, self.gated = files, row_group_size, gated
        self.fetched: list[str] = []
        self.seen_paths: list[Path] = []
        self.fail_on: str | None = None

    def lister(self, spec):
        return ss.Listing(tuple(self.files) + ("README.md",), self.gated)

    def fetcher(self, spec, filename, dest):
        self.fetched.append(filename)
        target = Path(dest) / Path(filename).name
        rows = self.files[filename]
        if filename.endswith(".parquet"):
            pq.write_table(pa.Table.from_pylist(rows), target, row_group_size=self.rgs)
        else:
            with gzip.open(target, "wt", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        self.seen_paths.append(target)
        return target


def rows(n, start=0, **extra):
    return [{"id": f"d{start + i}", "text": f"text {start + i}", "url": f"http://x/{start + i}", **extra}
            for i in range(n)]


def run(spec, hub, tmp_path, **kw):
    kw.setdefault("min_free_bytes", 1)
    return ss.iter_documents(spec, tmp_path / "scratch", tmp_path / "state.json", fetcher=hub.fetcher,
                             lister=hub.lister, **kw)


def test_streams_parquet_by_row_group_without_whole_file_read(tmp_path, monkeypatch):
    hub = FakeHub({"data/a.parquet": rows(7)}, row_group_size=2)
    calls = {"read": 0}
    orig = pq.ParquetFile.read
    monkeypatch.setattr(pq.ParquetFile, "read", lambda self, *a, **k: calls.__setitem__("read", calls["read"] + 1) or orig(self, *a, **k))
    seen_groups = []
    orig_iter = pq.ParquetFile.iter_batches

    def spy(self, *a, **k):
        seen_groups.append(tuple(k.get("row_groups", ())))
        return orig_iter(self, *a, **k)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy)
    docs = list(run(spec_of(), hub, tmp_path))
    assert [d["text"] for d in docs] == [f"text {i}" for i in range(7)]
    assert calls["read"] == 0
    assert seen_groups == [(0,), (1,), (2,), (3,)]


def test_normalized_fields_and_fixed_licence(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(2)})
    docs = list(run(spec_of(family="wiki", provenance="mixed"), hub, tmp_path))
    d = docs[0]
    assert d == {"doc_id": "toy/d0", "text": "text 0", "source_id": "toy", "licence": "cc0-1.0",
                 "url": "http://x/0", "family": "wiki", "provenance": "mixed", "upstream_file": "data/a.parquet"}


def test_per_row_licence_from_nested_field_and_unknown_fallback(tmp_path):
    rs = [{"id": "1", "text": "a", "metadata": {"license": "CC BY 4.0", "url": "u1"}},
          {"id": "2", "text": "b", "metadata": {"license": ""}},
          {"id": "3", "text": "c", "metadata": None}]
    hub = FakeHub({"data/a.jsonl.gz": rs})
    spec = spec_of(file_globs=["data/*.jsonl.gz"], licence=None, licence_field="metadata.license",
                   url_field="metadata.url")
    docs = list(run(spec, hub, tmp_path))
    assert [d["licence"] for d in docs] == ["CC BY 4.0", "unknown", "unknown"]
    assert [d["url"] for d in docs] == ["u1", None, None]


def test_per_row_licence_from_parquet_struct_column(tmp_path):
    rs = [{"id": "1", "text": "a", "metadata": {"license": "MIT"}}, {"id": "2", "text": "b", "metadata": {"license": "CC0"}}]
    hub = FakeHub({"data/a.parquet": rs})
    spec = spec_of(licence=None, licence_field="metadata.license", url_field=None)
    assert [d["licence"] for d in run(spec, hub, tmp_path)] == ["MIT", "CC0"]


def test_blank_or_non_string_text_rows_are_skipped_and_counted(tmp_path):
    hub = FakeHub({"data/a.jsonl.gz": [{"id": "1", "text": "ok"}, {"id": "2", "text": "  "}, {"id": "3", "text": None}]})
    stats: dict = {}
    docs = list(run(spec_of(file_globs=["data/*.jsonl.gz"], url_field=None), hub, tmp_path, stats=stats))
    assert len(docs) == 1 and stats["skipped_rows"] == 2


def test_doc_id_falls_back_to_file_and_row_without_id_field(tmp_path):
    hub = FakeHub({"data/a.parquet": [{"text": "x"}, {"text": "y"}]})
    docs = list(run(spec_of(id_field=None, url_field=None), hub, tmp_path))
    assert [d["doc_id"] for d in docs] == ["toy/data/a.parquet#0", "toy/data/a.parquet#1"]


def test_file_deleted_after_consumed_and_scratch_is_empty(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(3), "data/b.parquet": rows(3, 10)})
    gen = run(spec_of(), hub, tmp_path)
    for i, _ in enumerate(gen):
        live = [p for p in hub.seen_paths if p.exists()]
        assert len(live) == 1  # never more than the one file being read
    assert not any(p.exists() for p in hub.seen_paths)
    assert sorted(ss.completed_files(tmp_path / "state.json")) == ["data/a.parquet", "data/b.parquet"]


def test_file_deleted_on_early_close_and_not_marked_complete(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(5)})
    gen = run(spec_of(), hub, tmp_path)
    next(gen)
    gen.close()
    assert not hub.seen_paths[0].exists()
    assert ss.completed_files(tmp_path / "state.json") == {}


def test_file_deleted_when_reader_raises(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(2)})
    with pytest.raises(ss.SchemaError):
        list(run(spec_of(text_field="nope"), hub, tmp_path))
    assert not hub.seen_paths[0].exists()


def test_resume_after_crash_mid_file_rereads_that_file_only(tmp_path):
    files = {"data/a.parquet": rows(4), "data/b.parquet": rows(4, 10), "data/c.parquet": rows(4, 20)}
    hub = FakeHub(files)
    first = run(spec_of(), hub, tmp_path)
    got = [next(first) for _ in range(6)]  # all of a, two of b, then the "process dies"
    first.close()
    assert ss.completed_files(tmp_path / "state.json") == {"data/a.parquet": 4}
    hub2 = FakeHub(files)
    rest = list(run(spec_of(), hub2, tmp_path))
    assert hub2.fetched == ["data/b.parquet", "data/c.parquet"]  # a is never fetched again
    ids = [d["doc_id"] for d in got] + [d["doc_id"] for d in rest]
    # at-least-once: b's first two docs repeat, nothing from the committed file a repeats
    assert ids.count("toy/d10") == 2 and ids.count("toy/d0") == 1
    assert {d["doc_id"] for d in rest} == {f"toy/d{i}" for i in (10, 11, 12, 13, 20, 21, 22, 23)}


def test_on_file_end_gives_exactly_once_file_output(tmp_path):
    files = {"data/a.parquet": rows(3), "data/b.parquet": rows(3, 10)}
    published: dict[str, list[str]] = {}
    staging: dict[str, list[str]] = {}

    def consume(hub, stop_after=None):
        n = 0
        for d in run(spec_of(), hub, tmp_path, on_file_end=lambda f, c: published.__setitem__(f, staging.pop(f))):
            staging.setdefault(d["upstream_file"], []).append(d["doc_id"])
            n += 1
            if n == stop_after:
                return  # simulated crash: staging for the open file is lost
    consume(FakeHub(files), stop_after=5)
    staging.clear()
    consume(FakeHub(files))
    assert published == {"data/a.parquet": ["toy/d0", "toy/d1", "toy/d2"],
                         "data/b.parquet": ["toy/d10", "toy/d11", "toy/d12"]}


def test_on_file_end_failure_leaves_file_uncommitted(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(2)})

    def boom(f, c):
        raise OSError("disk full")
    with pytest.raises(OSError):
        list(run(spec_of(), hub, tmp_path, on_file_end=boom))
    assert ss.completed_files(tmp_path / "state.json") == {}


def test_state_for_other_revision_is_refused(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)})
    list(run(spec_of(), hub, tmp_path))
    with pytest.raises(ss.StateMismatchError):
        list(run(spec_of(revision="b" * 40), hub, tmp_path))


def test_gated_listing_is_refused_before_any_fetch(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)}, gated=True)
    with pytest.raises(ss.GatedError):
        list(run(spec_of(), hub, tmp_path))
    assert hub.fetched == []


def test_spec_marked_gated_is_refused(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)})
    with pytest.raises(ss.GatedError):
        list(run(spec_of(gated=True), hub, tmp_path))


def test_gated_error_from_fetcher_propagates(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)})

    def gated_fetch(spec, filename, dest):
        raise ss.GatedError("terms not accepted")
    with pytest.raises(ss.GatedError):
        list(ss.iter_documents(spec_of(), tmp_path / "s", tmp_path / "st.json", fetcher=gated_fetch,
                               lister=hub.lister, min_free_bytes=1))


def test_disk_floor_refusal_before_listing_or_fetch(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)})
    with pytest.raises(ss.DiskLowError):
        list(run(spec_of(), hub, tmp_path, min_free_bytes=10 ** 18))
    assert hub.fetched == []


def test_default_disk_floor_is_20_gb():
    assert ss.DEFAULT_MIN_FREE_BYTES == 20 * 1024 ** 3


@pytest.mark.parametrize("bad", ["main", "A" * 40, "a" * 39, "a" * 41, "g" * 40, "", None])
def test_revision_must_be_40_hex(bad):
    with pytest.raises(ss.SpecError):
        ss.parse_spec(base(revision=bad))


def test_revision_override_is_validated():
    assert ss.parse_spec(base(), revision="c" * 40).revision == "c" * 40
    with pytest.raises(ss.SpecError):
        ss.parse_spec(base(), revision="main")


@pytest.mark.parametrize("over", [
    {"family": "nonsense"}, {"provenance": "model"}, {"licence": None},
    {"licence_field": "metadata.license"}, {"file_globs": []}, {"max_files": 0}, {"name": "../x"},
    {"dataset_id": "noslash"}, {"text_field": ""}, {"schema": "other"},
    {"licence_url": None}, {"attribution_text": ""}, {"licence_url": "ftp://x"},
])
def test_invalid_specs_rejected(over):
    with pytest.raises(ss.SpecError):
        ss.parse_spec(base(**over))


def test_disabled_spec_refused(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)})
    with pytest.raises(ss.SourceDisabledError):
        list(run(spec_of(enabled=False, disabled_reason="no data files"), hub, tmp_path))


def test_glob_allowlist_excludes_and_max_files(tmp_path):
    hub = FakeHub({f"data/f{i}.parquet": rows(1, i) for i in range(4)} | {"other/x.parquet": rows(1, 99)})
    spec = spec_of(exclude_globs=["data/f1.*"], max_files=2)
    docs = list(run(spec, hub, tmp_path))
    assert hub.fetched == ["data/f0.parquet", "data/f2.parquet"]
    assert len(docs) == 2


def test_max_docs_stops_midfile_records_offset_and_does_not_commit_it(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(5)})
    docs = list(run(spec_of(max_docs=3), hub, tmp_path))
    assert len(docs) == 3
    assert ss.completed_files(tmp_path / "state.json") == {}
    assert ss.partial_files(tmp_path / "state.json") == {"data/a.parquet": {"next_row": 3, "docs": 3}}
    assert not hub.seen_paths[0].exists()


def test_call_level_cap_smaller_than_a_file_still_makes_progress(tmp_path):
    files = {"data/a.parquet": rows(5), "data/b.parquet": rows(2, 10)}
    got = []
    for _ in range(6):  # each call may take at most 2 docs
        batch = list(run(spec_of(), FakeHub(files), tmp_path, max_docs=2))
        if not batch:
            break
        got += [d["doc_id"] for d in batch]
    assert got == ["toy/d0", "toy/d1", "toy/d2", "toy/d3", "toy/d4", "toy/d10", "toy/d11"]  # no repeats, no gaps
    assert ss.completed_files(tmp_path / "state.json") == {"data/a.parquet": 5, "data/b.parquet": 2}
    assert ss.partial_files(tmp_path / "state.json") == {}


def test_spec_cap_counts_partial_docs_across_runs(tmp_path):
    files = {"data/a.parquet": rows(5)}
    assert len(list(run(spec_of(max_docs=3), FakeHub(files), tmp_path))) == 3
    assert list(run(spec_of(max_docs=3), FakeHub(files), tmp_path)) == []


def test_exactly_n_of_n_then_close_is_uncommitted_but_exhaustion_commits(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(3)})
    gen = run(spec_of(), hub, tmp_path / "x")
    for _ in range(3):
        next(gen)
    gen.close()
    assert ss.completed_files(tmp_path / "x" / "state.json") == {}
    gen = run(spec_of(), hub, tmp_path / "y")
    for _ in range(3):
        next(gen)
    with pytest.raises(StopIteration):
        next(gen)
    assert ss.completed_files(tmp_path / "y" / "state.json") == {"data/a.parquet": 3}


def test_jsonl_without_text_field_fails_closed_and_is_not_committed(tmp_path):
    hub = FakeHub({"data/a.jsonl.gz": [{"id": "1", "body": "x"}, {"id": "2", "body": "y"}]})
    stats: dict = {}
    with pytest.raises(ss.SchemaError):
        list(run(spec_of(file_globs=["data/*.jsonl.gz"], url_field=None), hub, tmp_path, stats=stats))
    assert ss.completed_files(tmp_path / "state.json") == {}
    assert not (tmp_path / "state.json").exists()
    assert not hub.seen_paths[0].exists()


def test_jsonl_without_licence_root_key_fails_closed(tmp_path):
    hub = FakeHub({"data/a.jsonl.gz": [{"id": "1", "text": "x", "meta": {"license": "MIT"}}]})
    spec = spec_of(file_globs=["data/*.jsonl.gz"], licence=None, licence_field="metadata.license", url_field=None)
    with pytest.raises(ss.SchemaError):
        list(run(spec, hub, tmp_path))
    assert ss.completed_files(tmp_path / "state.json") == {}


def test_jsonl_with_only_garbage_lines_fails_closed(tmp_path):
    t = tmp_path / "scratch"
    t.mkdir()

    def fetch(spec, filename, dest):
        p = Path(dest) / "a.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write("not json\n[1,2]\n")
        return p
    lister = lambda spec: ss.Listing(("data/a.jsonl.gz",))  # noqa: E731
    with pytest.raises(ss.SchemaError):
        list(ss.iter_documents(spec_of(file_globs=["data/*.jsonl.gz"]), t, tmp_path / "st.json", fetcher=fetch,
                               lister=lister, min_free_bytes=1))


def test_silent_drops_are_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(ss, "MAX_LINE_CHARS", 64)

    def fetch(spec, filename, dest):
        p = Path(dest) / "a.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "1", "text": "ok"}) + "\n")
            fh.write("garbage\n[1]\n")
            fh.write(json.dumps({"id": "2", "text": "x" * 500}) + "\n")
        return p
    stats: dict = {}
    docs = list(ss.iter_documents(spec_of(file_globs=["data/*.jsonl.gz"], url_field=None), tmp_path / "s",
                                  tmp_path / "st.json", fetcher=fetch, min_free_bytes=1, stats=stats,
                                  lister=lambda spec: ss.Listing(("data/a.jsonl.gz",))))
    assert len(docs) == 1
    assert (stats["bad_lines"], stats["oversize_lines"]) == (2, 1)


def test_unknown_licence_counted_and_warned_when_all_unknown(tmp_path):
    hub = FakeHub({"data/a.jsonl.gz": [{"id": "1", "text": "a", "metadata": {"license": ""}},
                                       {"id": "2", "text": "b", "metadata": {"license": None}}]})
    spec = spec_of(file_globs=["data/*.jsonl.gz"], licence=None, licence_field="metadata.license", url_field=None)
    stats: dict = {}
    with pytest.warns(RuntimeWarning, match="unknown licence"):
        docs = list(run(spec, hub, tmp_path, stats=stats))
    assert stats["unknown_licence"] == 2 and all(d["licence"] == "unknown" for d in docs)


def test_free_space_must_cover_floor_plus_max_download(tmp_path, monkeypatch):
    import collections
    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10 ** 6, 0, 1000))
    hub = FakeHub({"data/a.parquet": rows(1)})
    with pytest.raises(ss.DiskLowError):
        list(run(spec_of(max_download_bytes=600), hub, tmp_path, min_free_bytes=500))
    assert hub.fetched == []
    assert len(list(run(spec_of(max_download_bytes=400), hub, tmp_path / "ok", min_free_bytes=500))) == 1


def test_default_fetcher_gated_message_is_v5_specific(tmp_path, monkeypatch):
    def boom(unit):
        raise ss._fm.GatedError(ss._fm.GATED_MESSAGE)
    monkeypatch.setattr(ss._fm, "make_hf_fetcher", lambda *a, **k: boom)
    fetch = ss.make_default_fetcher(spec_of(), tmp_path, 1)
    with pytest.raises(ss.GatedError) as ei:
        fetch(spec_of(), "data/a.parquet", tmp_path)
    assert "starcoder" not in str(ei.value).lower() and "org/toy" in str(ei.value)


def test_call_level_max_docs(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(3), "data/b.parquet": rows(3, 10)})
    assert len(list(run(spec_of(), hub, tmp_path, max_docs=4))) == 4
    assert hub.fetched == ["data/a.parquet", "data/b.parquet"]


def test_oversize_json_line_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(ss, "MAX_LINE_CHARS", 64)
    hub = FakeHub({"data/a.jsonl.gz": [{"id": "1", "text": "ok"}, {"id": "2", "text": "x" * 500}, {"id": "3", "text": "fine"}]})
    docs = list(run(spec_of(file_globs=["data/*.jsonl.gz"], url_field=None), hub, tmp_path))
    assert [d["doc_id"] for d in docs] == ["toy/1", "toy/3"]


def test_family_and_provenance_propagate(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)})
    for fam, prov in (("papers", "human"), ("llm_filtered", "llm_filtered"), ("books_pd", "mixed")):
        d = next(run(spec_of(family=fam, provenance=prov), hub, tmp_path / fam))
        assert (d["family"], d["provenance"]) == (fam, prov)


def test_second_iterator_on_same_scratch_is_locked_out(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(3)})
    g1 = run(spec_of(), hub, tmp_path)
    next(g1)
    with pytest.raises(ss.LockError):
        list(run(spec_of(), hub, tmp_path))
    g1.close()


def test_leftover_scratch_files_from_crash_are_wiped(tmp_path):
    hub = FakeHub({"data/a.parquet": rows(1)})
    stale = tmp_path / "scratch" / "toy" / "stale.parquet"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"x")
    list(run(spec_of(), hub, tmp_path))
    assert not stale.exists()


def test_registry_entries_load_and_are_pinned():
    reg = ss.load_registry()
    assert {"fineweb_sample_100bt", "pg19", "cp_stackexchange", "cp_arxiv_papers", "cp_pes2o", "cp_libretexts",
            "cp_pressbooks", "cp_doab", "cp_project_gutenberg", "cp_wikimedia", "cp_peps"} <= set(reg)
    assert not any(n in reg for n in ("cp_stackv2_edu", "cp_cccc"))
    assert reg["fineweb_sample_100bt"].licence == "odc-by-1.0" and reg["fineweb_sample_100bt"].family == "web_rule"
    assert reg["cp_stackexchange"].family == "qa" and reg["cp_stackexchange"].licence_field == "metadata.license"
    assert reg["cp_pes2o"].family == "papers" and reg["cp_wikimedia"].family == "wiki"
    assert reg["cp_pes2o"].licence_field == "metadata.oa_license"  # found on a real sample: peS2o differs
    assert reg["cp_project_gutenberg"].family == "books_pd" and reg["cp_doab"].family == "textbooks"
    assert not reg["pg19"].enabled and reg["pg19"].family == "books_pd"
    assert all(s.licence_url for s in reg.values())
    assert all(s.attribution_text for s in reg.values() if s.licence is not None)
    assert all("stackv2" not in s.dataset_id and "cccc" not in s.dataset_id for s in reg.values())


def test_fineweb_file_cap_fits_real_file_size():
    fw = ss.load_registry()["fineweb_sample_100bt"]
    assert fw.max_download_bytes > 2_148_849_091  # largest of the 150 sample files at the pinned revision (Hub sizes)


def test_cli_list_files_and_gated_exit_code(tmp_path, capsys):
    hub = FakeHub({"data/a.parquet": rows(1)})
    spec_path = tmp_path / "toy.json"
    spec_path.write_text(json.dumps(base()), encoding="utf-8")
    assert stream_cli.main(["list-files", str(spec_path), "--no-sizes"], lister=hub.lister) == 0
    assert "data/a.parquet" in capsys.readouterr().out
    hub.gated = True
    assert stream_cli.main(["list-files", str(spec_path), "--no-sizes"], lister=hub.lister) == 3
    assert stream_cli.main(["list-files", str(spec_path), "--revision", "main"], lister=hub.lister) == 2
