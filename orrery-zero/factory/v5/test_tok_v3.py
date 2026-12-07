"""Offline tests for the tok32k_mix_v3 sampler, trainer and report (lane V5-E; no network, tiny fixtures).

Prose fixtures are windows of consecutive sentences from public-domain texts (``fixture_public_domain_prose.txt``);
code fixtures are line windows of ``fixture_python_module.txt``. Sources are served by a fake Hub (lister + fetcher)
that writes the files into the adapter's scratch directory like a real download.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent.parent))
from v5 import stream_source as ss  # noqa: E402
from v5 import tok_report as tr  # noqa: E402
from v5 import tok_sample as ts  # noqa: E402
from v5 import tok_train as tt  # noqa: E402

SHA = "b" * 40
CCBYSA = "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"
TINY_VOCAB = 400


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    monkeypatch.setattr(ss._fm, "_SLEEP", lambda _s: None)


# --------------------------------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------------------------------
def prose_docs() -> list[str]:
    """Distinct windows of 4, 5 and 6 consecutive sentences inside each public-domain work (deterministic)."""
    works = [w.split("\n") for w in (HERE / "fixture_public_domain_prose.txt").read_text(encoding="utf-8").strip().split("\n\n")]
    out: list[str] = []
    for size in (5, 4, 6):
        for w in works:
            for i in range(0, max(1, len(w) - size + 1)):
                doc = " ".join(w[i:i + size])
                if doc not in out:
                    out.append(doc)
    return out


def code_docs(window: int, step: int, start: int = 0) -> list[str]:
    lines = (HERE / "fixture_python_module.txt").read_text(encoding="utf-8").split("\n")
    return ["\n".join(lines[i:i + window]) + "\n" for i in range(start, len(lines) - window, step)]


class FakeHub:
    def __init__(self, files: dict[str, dict[str, list[dict]]]):
        self.files = files  # dataset_id -> filename -> rows
        self.fetched: list[tuple[str, str]] = []

    def lister(self, spec):
        return ss.Listing(tuple(self.files[spec.dataset_id]) + ("README.md",), False)

    def fetcher(self, spec, filename, dest):
        self.fetched.append((spec.dataset_id, filename))
        target = Path(dest) / Path(filename).name
        with gzip.open(target, "wt", encoding="utf-8") as fh:
            for r in self.files[spec.dataset_id][filename]:
                fh.write(json.dumps(r) + "\n")
        return target

    @staticmethod
    def sizes(spec, files):
        return {f: 100 - i for i, f in enumerate(files)}  # reverse of name order


def write_spec(d: Path, **over) -> None:
    raw = {"schema": ss.SCHEMA, "revision": SHA, "file_globs": ["data/*.json.gz"], "text_field": "text",
           "id_field": "id", "url_field": "url", "provenance": "human", "max_download_bytes": 10 ** 7}
    raw.update(over)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{raw['name']}.json").write_text(json.dumps(raw), encoding="utf-8")


def rows_of(texts, prefix, licence=None, url=True):
    out = []
    for i, t in enumerate(texts):
        r = {"id": f"{prefix}{i}", "text": t, "url": f"https://example.org/{prefix}/{i}" if url else None}
        if licence is not None:
            r["metadata"] = {"license": licence}
        out.append(r)
    return out


@pytest.fixture
def world(tmp_path):
    """Sources dir + fake hub for families wiki (one source) and qa (two sources), plus a tiny code split."""
    docs = prose_docs()
    assert len(docs) >= 60
    wiki, qa_a, qa_b = docs[:30], docs[30:45], docs[45:60]
    srcdir = tmp_path / "sources"
    write_spec(srcdir, name="fake_wiki", dataset_id="org/fake-wiki", family="wiki", licence_field="metadata.license")
    write_spec(srcdir, name="fake_qa_a", dataset_id="org/fake-qa-a", family="qa", licence="cc0-1.0",
               licence_url="https://example.org/cc0", attribution_text="Fixture, CC0.")
    write_spec(srcdir, name="fake_qa_b", dataset_id="org/fake-qa-b", family="qa", licence_field="metadata.license")
    write_spec(srcdir, name="fake_off", dataset_id="org/fake-off", family="qa", licence="cc0-1.0",
               licence_url="https://example.org/cc0", attribution_text="Fixture, CC0.", enabled=False,
               disabled_reason="fixture: disabled source")
    gpl = rows_of([docs[60]], "gpl", "GPL-3.0") if len(docs) > 60 else []
    hub = FakeHub({
        "org/fake-wiki": {"data/w0.json.gz": rows_of(wiki[:3], "w0-", CCBYSA) + rows_of([wiki[0]], "dup-", CCBYSA)
                          + rows_of(wiki[3:12], "w0b-", CCBYSA),
                          "data/w1.json.gz": rows_of(wiki[12:], "w1-", CCBYSA)},
        "org/fake-qa-a": {"data/a0.json.gz": rows_of(qa_a, "a0-")},
        "org/fake-qa-b": {"data/b0.json.gz": rows_of(qa_b[:8], "b0-", CCBYSA) + gpl
                          + rows_of([qa_b[8]], "nourl-", CCBYSA, url=False),
                          "data/b1.json.gz": rows_of(qa_b[9:], "b1-", CCBYSA) + rows_of([docs[61]], "unk-", "some licence")},
        "org/fake-off": {"data/o0.json.gz": rows_of(qa_a[:2], "o-")},
    })
    split = tmp_path / "split"
    for sub, (window, step, start) in (("train", (24, 6, 0)), ("heldout", (19, 9, 3))):
        (split / sub).mkdir(parents=True)
        for lang, off in (("python", 0), ("c", 2)):
            with open(split / sub / f"{lang}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
                for j, text in enumerate(code_docs(window, step, start + off)):
                    fh.write(json.dumps({"text": text, "path": f"pkg/{lang}_{sub}_{j}.py", "license": "permissive",
                                         "source": "fixture", "repo": "fixture/repo", "sha1": "0" * 40,
                                         "lang": lang}) + "\n")
    return {"sources": srcdir, "hub": hub, "split": split, "docs": docs}


def make_sampler(world, out_dir, **kw):
    hub = world["hub"]
    args = dict(families=["code", "wiki", "qa"], total_bytes=9_000, eval_bytes=1_500, seed=7,
                code_split_dir=world["split"], sources_dir=world["sources"], lister=hub.lister, fetcher=hub.fetcher,
                sizes_fn=hub.sizes, min_free_bytes=1, min_out_free_bytes=1, base_gate_sha256="fixture-base",
                commit_bytes=1)
    args.update(kw)
    return ts.Sampler(out_dir, **args)


def read_records(out_dir: Path):
    recs = {}
    for split in ts.SPLITS:
        for p in sorted((out_dir / split).glob("*.jsonl")):
            recs[(split, p.stem)] = [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]
    return recs


def tree_bytes(out_dir: Path) -> dict[str, bytes]:
    return {p.relative_to(out_dir).as_posix(): p.read_bytes()
            for p in sorted(out_dir.rglob("*")) if p.is_file() and p.parent.name in ("train", "eval")
            or p.name == ts.MANIFEST_NAME}


# --------------------------------------------------------------------------------------------------------------
# shares
# --------------------------------------------------------------------------------------------------------------
def test_default_weights_code_030_rest_even():
    w = ts.default_family_weights()
    assert w["code"] == pytest.approx(0.30)
    others = [v for f, v in w.items() if f != "code"]
    assert len(others) == 7 and all(v == pytest.approx(0.10) for v in others)
    assert "llm_filtered" not in w


def test_shares_follow_temperature():
    shares = ts.compute_family_shares(ts.default_family_weights(), alpha=0.5, floor=0.04)
    z = 0.30 ** 0.5 + 7 * 0.10 ** 0.5
    assert shares["code"] == pytest.approx(0.30 ** 0.5 / z)
    assert shares["wiki"] == pytest.approx(0.10 ** 0.5 / z)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_shares_floor_is_applied_and_mass_renormalised():
    shares = ts.compute_family_shares({"a": 1.0, "b": 1e-4, "c": 1e-4}, alpha=0.5, floor=0.04)
    # tempered: 1, 0.01, 0.01 -> b, c below 4% -> fixed at 4%, a takes the rest
    assert shares["b"] == pytest.approx(0.04) and shares["c"] == pytest.approx(0.04)
    assert shares["a"] == pytest.approx(0.92)
    assert sum(shares.values()) == pytest.approx(1.0)


def test_shares_floor_cascades():
    # after fixing the smallest, the renormalised second family also drops below the floor
    shares = ts.compute_family_shares({"a": 1.0, "b": 0.0016, "c": 1e-6}, alpha=0.5, floor=0.04)
    assert shares["c"] == pytest.approx(0.04)
    assert shares["b"] >= 0.04 - 1e-12
    assert sum(shares.values()) == pytest.approx(1.0)
    assert min(shares.values()) >= 0.04 - 1e-12


@pytest.mark.parametrize("bad", [{}, {"a": 0.0}, {"a": -1.0}, {"a": float("nan")}, {"a": True}])
def test_shares_reject_bad_weights(bad):
    with pytest.raises(ts.SampleError):
        ts.compute_family_shares(bad)


def test_shares_reject_floor_too_high():
    with pytest.raises(ts.SampleError):
        ts.compute_family_shares({f: 1.0 for f in "abcdefghijk"}, floor=0.1)  # 11 x 10% > 1


def test_plan_targets_and_parse_helpers():
    t = ts.plan_targets({"a": 0.25, "b": 0.75}, 1000, 30)
    assert t == {"a": {"train": 250, "eval": 30}, "b": {"train": 750, "eval": 30}}
    assert ts.parse_weights("code=0.3, wiki=0.7") == {"code": 0.3, "wiki": 0.7}
    with pytest.raises(ts.SampleError):
        ts.parse_weights("code")
    assert ts.parse_aliases(["open_licensed=textbooks"]) == {"open_licensed": "textbooks"}


# --------------------------------------------------------------------------------------------------------------
# sampler
# --------------------------------------------------------------------------------------------------------------
def test_sample_train_eval_disjoint_and_deduped(world, tmp_path):
    out = tmp_path / "s"
    manifest = make_sampler(world, out).run()
    recs = read_records(out)
    texts = {k: [r["text"] for r in v] for k, v in recs.items()}
    for fam in ("code", "wiki", "qa"):
        train, ev = texts[("train", fam)], texts[("eval", fam)]
        assert train and ev, fam
        assert not set(train) & set(ev), fam
        e = manifest["families"][fam]
        assert e["train_docs"] == len(train) and e["eval_docs"] == len(ev)
        assert e["train_bytes"] == sum(len(t.encode()) for t in train)
        assert e["train_chars"] == sum(len(t) for t in train)
        for split in ts.SPLITS:
            p = out / split / f"{fam}.jsonl"
            assert e["files"][split]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    every = [t for v in texts.values() for t in v]
    assert len(every) == len(set(every)), "exact duplicate text in the sample"
    ids = [r["id"] for v in recs.values() for r in v if r["id"] is not None]
    assert len(ids) == len(set(ids))
    wiki_src = manifest["families"]["wiki"]["sources"][0]
    assert wiki_src["duplicate"] >= 1  # the dup- row repeats an earlier wiki text
    assert manifest["complete"] and manifest["source_failures"] == []
    ts.verify_sample_files(out, manifest)


def test_sample_applies_licence_policy_and_prose_gate(world, tmp_path):
    out = tmp_path / "s"
    manifest = make_sampler(world, out, families=["qa"], weights={"qa": 1.0}, total_bytes=50_000,
                            eval_bytes=2_000).run()
    qa = manifest["families"]["qa"]
    assert qa["dropped"].get("row_licence:copyleft_id") == 1
    assert qa["quarantined"].get("row_licence:attribution_missing") == 1
    assert qa["quarantined"].get("row_licence:licence_unknown") == 1
    assert set(qa["licence_class_counts"]) <= {"public_domain", "share_alike_text"}
    assert qa["licence_counts"]["cc0-1.0"] >= 1 and qa["licence_counts"][CCBYSA] >= 1
    kept_ids = {r["id"] for v in read_records(out).values() for r in v}
    assert not any(i.startswith(("fake_qa_b/gpl", "fake_qa_b/nourl", "fake_qa_b/unk")) for i in kept_ids)
    off = next(s for s in qa["sources"] if s["name"] == "fake_off")
    assert off["failed"].startswith("disabled") and off["train_docs"] == 0
    assert manifest["complete"], "a disabled source is skipped, not a failure"
    assert qa["gate_config_sha256"] == manifest["gate_config"]["v5_gate_config_sha256"]
    assert qa["sources"][0]["revision"] == SHA


def _config_without_profile(family):
    """The shipped prose config with one family's profile removed (every sampled family has a profile today)."""
    cfg = ts.ProseConfig.load()
    del cfg._profiles[family]  # the profile dict is built once at load; dropping an entry is what "no profile" means
    assert family not in cfg.families()
    return cfg


def test_family_without_profile_is_quarantined_unless_aliased(world, tmp_path):
    write_spec(world["sources"], name="fake_ol", dataset_id="org/fake-ol", family="open_licensed",
               licence="cc0-1.0", licence_url="https://example.org/cc0", attribution_text="Fixture, CC0.")
    world["hub"].files["org/fake-ol"] = {"data/x.json.gz": rows_of(world["docs"][:6], "ol-")}
    m = make_sampler(world, tmp_path / "a", families=["open_licensed"], weights={"open_licensed": 1.0},
                     total_bytes=2_000, eval_bytes=500,
                     prose_config=_config_without_profile("open_licensed")).run()
    assert m["families"]["open_licensed"]["train_docs"] == 0
    assert "hygiene:unknown_family" in m["families"]["open_licensed"]["quarantined"]
    m2 = make_sampler(world, tmp_path / "b", families=["open_licensed"], weights={"open_licensed": 1.0},
                      total_bytes=2_000, eval_bytes=500, profile_aliases={"open_licensed": "wiki"},
                      prose_config=_config_without_profile("open_licensed")).run()
    assert m2["families"]["open_licensed"]["train_docs"] > 0
    assert m2["families"]["open_licensed"]["gate_profile"] == "wiki"
    assert m2["params"]["profile_aliases"] == {"open_licensed": "wiki"}


def test_open_licensed_has_own_profile_and_is_kept(world, tmp_path):
    write_spec(world["sources"], name="fake_ol", dataset_id="org/fake-ol", family="open_licensed",
               licence="cc0-1.0", licence_url="https://example.org/cc0", attribution_text="Fixture, CC0.")
    world["hub"].files["org/fake-ol"] = {"data/x.json.gz": rows_of(world["docs"][:6], "ol-")}
    m = make_sampler(world, tmp_path / "a", families=["open_licensed"], weights={"open_licensed": 1.0},
                     total_bytes=2_000, eval_bytes=500).run()
    e = m["families"]["open_licensed"]
    assert e["train_docs"] > 0
    assert e["gate_profile"] == "open_licensed" and e["gate_profile_alias"] is False
    assert "hygiene:unknown_family" not in e["quarantined"]
    assert m["params"]["profile_aliases"] == {}
    with pytest.raises(ts.SampleError, match="has its own prose profile"):
        make_sampler(world, tmp_path / "c", families=["open_licensed"], weights={"open_licensed": 1.0},
                     profile_aliases={"open_licensed": "wiki"})


@pytest.mark.parametrize("crash_after,commit_bytes", [(2, 1), (5, 1), (9, 10 ** 9), (14, 1), (25, 1)])
def test_resume_after_crash_gives_identical_sample(world, tmp_path, crash_after, commit_bytes):
    ref = tmp_path / "ref"
    make_sampler(world, ref).run()
    out = tmp_path / "crash"
    with pytest.raises(RuntimeError, match="test crash"):
        make_sampler(world, out, crash_after_docs=crash_after, commit_bytes=commit_bytes).run()
    assert not (out / ts.MANIFEST_NAME).exists()
    make_sampler(world, out, commit_bytes=commit_bytes).run()
    assert tree_bytes(out) == tree_bytes(ref)


def test_resume_refuses_other_parameters(world, tmp_path):
    out = tmp_path / "s"
    with pytest.raises(RuntimeError, match="test crash"):
        make_sampler(world, out, crash_after_docs=3).run()
    with pytest.raises(ts.SampleError, match="other parameters"):
        make_sampler(world, out, total_bytes=12_345).run()


def test_completed_sample_reruns_as_noop(world, tmp_path):
    out = tmp_path / "s"
    first = make_sampler(world, out).run()
    fetched = len(world["hub"].fetched)
    again = make_sampler(world, out).run()
    assert again == first and len(world["hub"].fetched) == fetched


def test_file_order_size_reads_smallest_first(world, tmp_path):
    make_sampler(world, tmp_path / "s", families=["wiki"], weights={"wiki": 1.0}, total_bytes=1_000,
                 eval_bytes=300, file_order="size").run()
    wiki_files = [f for d, f in world["hub"].fetched if d == "org/fake-wiki"]
    assert wiki_files[0] == "data/w1.json.gz"  # fake sizes reverse the name order


def test_redistribution_moves_shortfall_to_families_that_filled(world, tmp_path):
    out = tmp_path / "s"
    m = make_sampler(world, out, families=["code", "wiki"], total_bytes=120_000, eval_bytes=1_000).run()
    wiki = m["families"]["wiki"]
    assert wiki["train_underfilled"]  # 30 short documents cannot fill ~60 kB
    assert m["redistribution"]["shortfall_bytes"]["wiki"] > 0
    assert m["targets"]["code"]["train"] > m["base_targets"]["code"]["train"]
    assert m["families"]["code"]["train_bytes"] >= ts.SHORT_TOLERANCE * m["base_targets"]["code"]["train"]


def test_code_heldout_row_equal_to_a_train_row_is_a_duplicate_not_eval(world, tmp_path):
    """A held-out code row identical to a sampled train row must be counted as a duplicate and kept out of eval."""
    split = tmp_path / "dupsplit"
    train_docs, held_docs = code_docs(24, 30, 0), code_docs(19, 30, 5)
    assert len(train_docs) >= 3 and len(held_docs) >= 2
    shared = {"text": train_docs[1], "path": "pkg/shared.py"}
    rows = {"train": [{"text": t, "path": f"pkg/t{i}.py"} for i, t in enumerate(train_docs)] + [shared],
            "heldout": [shared] + [{"text": t, "path": f"pkg/h{i}.py"} for i, t in enumerate(held_docs)]}
    for sub, rs in rows.items():
        (split / sub).mkdir(parents=True)
        with open(split / sub / "c.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in rs:
                fh.write(json.dumps({**r, "license": "permissive", "source": "fixture", "lang": "c"}) + "\n")
    out = tmp_path / "s"
    # budgets above the file sizes: sample_language takes every row, so the shared row is in train for sure
    m = make_sampler(world, out, families=["code"], weights={"code": 1.0}, total_bytes=10 ** 6,
                     eval_bytes=10 ** 6, code_split_dir=split).run()
    body = f"pkg/shared.py\n{shared['text']}"
    recs = read_records(out)
    assert body in [r["text"] for r in recs[("train", "code")]]
    assert body not in [r["text"] for r in recs[("eval", "code")]]
    assert m["families"]["code"]["languages"]["eval"]["c"]["duplicate"] == 1
    assert m["families"]["code"]["eval_docs"] == len(held_docs)


def _ids_routed(seed, family, source, p_eval, want_eval, prefix):
    k = 0
    while True:
        ident = f"{prefix}{k}"
        if (ts.route_unit(seed, family, f"{source}/{ident}") < p_eval) == want_eval:
            return ident
        k += 1


def test_prose_duplicate_routed_to_eval_is_dropped(world, tmp_path):
    """The exact duplicate of a train document whose doc_id routes to eval must not reach eval."""
    docs = world["docs"]
    only = tmp_path / "only_sources"
    write_spec(only, name="fake_wiki2", dataset_id="org/fake-wiki2", family="wiki", licence_field="metadata.license")
    seed, p_eval = 7, 0.5  # one source, train target == eval target -> p_eval 0.5
    orig_id = _ids_routed(seed, "wiki", "fake_wiki2", p_eval, False, "orig")
    dup_id = _ids_routed(seed, "wiki", "fake_wiki2", p_eval, True, "dup")
    rows = rows_of([docs[0]], "x", CCBYSA) + rows_of([docs[0]], "y", CCBYSA) + rows_of(docs[1:20], "f", CCBYSA)
    rows[0]["id"], rows[1]["id"] = orig_id, dup_id
    world["hub"].files["org/fake-wiki2"] = {"data/z.json.gz": rows}
    out = tmp_path / "s"
    m = make_sampler(world, out, families=["wiki"], weights={"wiki": 1.0}, total_bytes=3_000, eval_bytes=3_000,
                     sources_dir=only).run()
    recs = read_records(out)
    train_ids = [r["id"] for r in recs[("train", "wiki")]]
    eval_texts = [r["text"] for r in recs[("eval", "wiki")]]
    assert f"fake_wiki2/{orig_id}" in train_ids
    assert docs[0] not in eval_texts
    assert m["families"]["wiki"]["sources"][0]["duplicate"] == 1
    assert eval_texts, "the eval slice must be in use, or the routing check is vacuous"


def test_records_carry_url_and_licence_for_attribution(world, tmp_path):
    out = tmp_path / "s"
    m = make_sampler(world, out).run()
    recs = read_records(out)
    assert '"url"' in m["format"] and '"licence"' in m["format"]
    prose = [(fam, r) for (_split, fam), rs in recs.items() if fam != "code" for r in rs]
    assert prose
    for fam, r in prose:
        assert list(r) == ["id", "source", "url", "licence", "text"]
        prefix, idx = r["id"].split("/", 1)[1].rsplit("-", 1)
        assert r["url"] == f"https://example.org/{prefix}-/{idx}", r  # the row's own url, kept for attribution
    wiki = [r for fam, r in prose if fam == "wiki"]
    assert wiki and all(r["licence"] == CCBYSA for r in wiki)  # share-alike prose keeps its licence string
    qa_a = [r for fam, r in prose if r["source"] == "fake_qa_a"]
    assert qa_a and all(r["licence"] == "cc0-1.0" for r in qa_a)
    code = [r for (_s, fam), rs in recs.items() if fam == "code" for r in rs]
    assert code and all(r["url"] is None and r["licence"] == "permissive" for r in code)


@pytest.mark.parametrize("method", ["write", "sync"])
def test_local_write_error_stops_the_run_and_is_not_a_source_failure(world, tmp_path, monkeypatch, method):
    def broken(self, *a):  # EIO, not disk-full: only the write wrapping (not the errno) makes it local
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(ts.FamilyFiles, method, broken)
    out = tmp_path / "s"
    sampler = make_sampler(world, out, families=["wiki"], weights={"wiki": 1.0})
    with pytest.raises(ts.LocalWriteError, match="Input/output error"):
        sampler.run()
    assert not (out / ts.MANIFEST_NAME).exists()
    src = sampler.state["families"]["wiki"]["sources"]["fake_wiki"]  # what a source-failure record would commit
    assert src["rows_in"] >= 1 and src["failed"] is None and src["failures"] == 0, src
    on_disk = json.loads((out / ts.STATE_NAME).read_text(encoding="utf-8"))["families"]["wiki"]["sources"]
    assert all(s["failed"] is None for s in on_disk.values()), on_disk


def test_out_dir_free_space_floor_is_checked_at_every_commit(world, tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    make_sampler(world, ref).run()
    out = tmp_path / "s"
    real = ss._fm.shutil.disk_usage
    calls = {"out": 0}

    def fake_usage(path):
        if Path(path) == out:
            calls["out"] += 1
            free = 10 ** 12 if calls["out"] < 4 else 0  # the floor is hit at the 4th out_dir check
            return type("U", (), {"total": 10 ** 12, "used": 0, "free": free})()
        return real(path)

    monkeypatch.setattr(ss._fm.shutil, "disk_usage", fake_usage)
    with pytest.raises(ss.DiskLowError):
        make_sampler(world, out, min_out_free_bytes=10 ** 6).run()
    assert calls["out"] == 4  # the run-start check plus three commits
    state = json.loads((out / ts.STATE_NAME).read_text(encoding="utf-8"))
    written = {f: {s: (out / s / f"{f}.jsonl").stat().st_size for s in ts.SPLITS} for f in state["families"]}
    assert {f: v["offsets"] for f, v in state["families"].items()} == written  # saved before the check
    assert sum(sum(v.values()) for v in written.values()) > 0
    monkeypatch.setattr(ss._fm.shutil, "disk_usage", real)
    make_sampler(world, out).run()
    assert tree_bytes(out) == tree_bytes(ref)
    with pytest.raises(ss.DiskLowError):  # a floor no drive meets refuses to start
        make_sampler(world, tmp_path / "huge", min_out_free_bytes=1 << 62).run()


def _sample_files(out: Path) -> dict[str, bytes]:
    return {k: v for k, v in tree_bytes(out).items() if k != ts.MANIFEST_NAME}


def _manifest_without_recovery(m: dict) -> dict:
    """The manifest with each prose source's ``recovered_failures`` emptied: the only field a recovered run may
    differ in from an uninterrupted one."""
    m = json.loads(json.dumps(m))
    for fam in m["families"].values():
        for src in fam.get("sources", []):
            src["recovered_failures"] = []
    return m


def test_transient_source_failure_is_retried_on_the_next_run(world, tmp_path):
    hub = world["hub"]
    kw = dict(families=["code", "wiki"], total_bytes=120_000, eval_bytes=1_000)  # wiki falls short -> redistribution
    ref = tmp_path / "ref"
    assert make_sampler(world, ref, **kw).run()["redistribution"] is not None
    state = {"fail": 1}

    def flaky(spec, filename, dest):
        if filename == "data/w1.json.gz" and state["fail"]:
            state["fail"] -= 1
            raise ConnectionError("hub unreachable")
        return hub.fetcher(spec, filename, dest)

    out = tmp_path / "s"
    m1 = make_sampler(world, out, fetcher=flaky, **kw).run()
    src = m1["families"]["wiki"]["sources"][0]
    assert src["failure_kind"] == "transient" and src["failures"] == 1 and src["failed"].startswith("ConnectionError")
    assert not m1["complete"] and m1["retryable_source_failures"] == ["wiki/fake_wiki"]
    assert m1["redistribution"] is None  # no redistribution while a source can still recover
    assert json.loads((out / ts.STATE_NAME).read_text(encoding="utf-8"))["complete"] is False
    m2 = make_sampler(world, out, fetcher=flaky, **kw).run()
    assert m2["complete"] and m2["source_failures"] == [] and m2["retryable_source_failures"] == []
    rec = m2["families"]["wiki"]["sources"][0]
    assert rec["failures"] == 0 and rec["failure_kind"] is None
    assert rec["recovered_failures"] == ["ConnectionError: hub unreachable"]
    assert _sample_files(out) == _sample_files(ref)  # the retry resumes where the failure stopped
    m_ref = json.loads((ref / ts.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert _manifest_without_recovery(m2) == m_ref

    # retry limit: with 0 retries the failure is final, the sample is done (incomplete) and a rerun is a no-op
    state["fail"] = 1
    lim = tmp_path / "lim"
    m3 = make_sampler(world, lim, fetcher=flaky, max_source_retries=0, **kw).run()
    assert not m3["complete"] and m3["retryable_source_failures"] == []
    fetched = len(hub.fetched)
    assert make_sampler(world, lim, fetcher=flaky, max_source_retries=0, **kw).run() == m3
    assert len(hub.fetched) == fetched


def _flaky_iter(after: int, which_file: str, counter: dict):
    """``ss.iter_documents`` that raises ConnectionError mid-file once: after ``after`` documents of ``which_file``."""
    real = ss.iter_documents

    def wrapped(spec, *a, **k):
        gen = real(spec, *a, **k)
        fname = spec.file_globs[0]

        def docs():
            n = 0
            try:
                for d in gen:
                    if fname.endswith(which_file) and counter["fail"] and n >= after:
                        counter["fail"] -= 1
                        raise ConnectionError(f"mid-file after {n}")
                    n += 1
                    yield d
            finally:
                gen.close()
        return docs()
    return wrapped


def _three_wiki_world(world, tmp_path) -> Path:
    """Sources dir with three wiki sources (two files each) and the CC0 qa source, whose texts overlap the third
    wiki source (cross-family duplicates, so the order of families matters for dedup)."""
    d, docs = tmp_path / "three_sources", world["docs"]
    for i, name in enumerate(("s_a", "s_b", "s_c")):
        write_spec(d, name=name, dataset_id=f"org/{name}", family="wiki", licence_field="metadata.license")
        world["hub"].files[f"org/{name}"] = {
            f"data/{name}0.json.gz": rows_of(docs[12 * i:12 * i + 6], f"{name}0-", CCBYSA),
            f"data/{name}1.json.gz": rows_of(docs[12 * i + 6:12 * i + 12], f"{name}1-", CCBYSA)}
    write_spec(d, name="fake_qa_a", dataset_id="org/fake-qa-a", family="qa", licence="cc0-1.0",
               licence_url="https://example.org/cc0", attribution_text="Fixture, CC0.")
    return d


MID_FILE_CASES = [
    # (fixture, family kwargs, failing file, failing source)
    ("two", dict(families=["code", "qa"], total_bytes=9_000, eval_bytes=1_500), "a0.json.gz", "fake_qa_a"),
    ("three", dict(families=["wiki", "qa"], total_bytes=30_000, eval_bytes=1_500), "s_a0.json.gz", "s_a"),
    ("three", dict(families=["wiki", "qa"], total_bytes=30_000, eval_bytes=1_500), "s_a1.json.gz", "s_a"),
    ("three", dict(families=["wiki", "qa"], total_bytes=30_000, eval_bytes=1_500), "s_b0.json.gz", "s_b"),
    ("three", dict(families=["wiki", "qa"], total_bytes=30_000, eval_bytes=1_500), "s_b1.json.gz", "s_b"),
]


@pytest.mark.parametrize("after", [1, 2, 3])
@pytest.mark.parametrize("case", range(len(MID_FILE_CASES)))
def test_mid_file_transient_failure_retry_is_byte_identical(world, tmp_path, monkeypatch, case, after):
    """A transient failure inside a file of the first or a middle source: the rerun that retries it must give the
    same sample files and the same manifest (apart from recovered_failures) as an uninterrupted run, resuming after
    the last processed document (not from the file start)."""
    fixture, kw, which_file, failing = MID_FILE_CASES[case]
    if fixture == "three":
        kw = dict(kw, sources_dir=_three_wiki_world(world, tmp_path))
    family = "qa" if failing == "fake_qa_a" else "wiki"
    ref = tmp_path / "ref"
    m_ref = make_sampler(world, ref, **kw).run()
    counter = {"fail": 1}
    out = tmp_path / "s"
    with monkeypatch.context() as mp:
        mp.setattr(ss, "iter_documents", _flaky_iter(after, which_file, counter))
        m1 = make_sampler(world, out, **kw).run()
    assert counter["fail"] == 0, "the failure point was never reached; the case is vacuous"
    assert not m1["complete"] and m1["retryable_source_failures"] == [f"{family}/{failing}"]
    st = json.loads((out / ts.STATE_NAME).read_text(encoding="utf-8"))
    sst = st["families"][family]["sources"][failing]
    assert sst["file"] == f"data/{which_file}" and sst["file_docs_seen"] == after  # the resume point
    m2 = make_sampler(world, out, **kw).run()
    assert m2["complete"]
    assert _sample_files(out) == _sample_files(ref)
    assert _manifest_without_recovery(m2) == json.loads((ref / ts.MANIFEST_NAME).read_text(encoding="utf-8"))
    src = next(x for x in m2["families"][family]["sources"] if x["name"] == failing)
    src_ref = next(x for x in m_ref["families"][family]["sources"] if x["name"] == failing)
    assert (src["rows_in"], src["duplicate"]) == (src_ref["rows_in"], src_ref["duplicate"])  # no re-read rows
    assert src["recovered_failures"] == [f"ConnectionError: mid-file after {after}"]


@pytest.mark.parametrize("exc", [
    OSError(28, "No space left on device"),
    OSError(30, "Read-only file system"),
    PermissionError(13, "Access is denied", "SCRATCH"),
])
def test_scratch_disk_errors_are_local_not_source_failures(world, tmp_path, exc):
    out = tmp_path / "s"
    if exc.filename == "SCRATCH":
        exc = PermissionError(13, "Access is denied", str(out / "scratch" / "fake_wiki" / "w0.json.gz"))

    def fetcher(spec, filename, dest):
        raise exc

    sampler = make_sampler(world, out, families=["wiki"], weights={"wiki": 1.0}, fetcher=fetcher)
    with pytest.raises(ts.LocalWriteError, match="scratch"):
        sampler.run()
    src = sampler.state["families"]["wiki"]["sources"]["fake_wiki"]
    assert src["failed"] is None and src["failures"] == 0
    assert not ts._local_disk_error(ConnectionError(104, "reset"), out / "scratch")
    assert not ts._local_disk_error(OSError(5, "remote I/O", "/elsewhere/x"), out / "scratch")


def test_run_file_writes_are_local_and_cli_exits_6(world, tmp_path, monkeypatch, capsys):
    real = ts._fm.atomic_write_json

    def broken(path, obj):
        if Path(path).name == ts.MANIFEST_NAME:
            raise OSError(28, "No space left on device")
        return real(path, obj)

    monkeypatch.setattr(ts._fm, "atomic_write_json", broken)
    with pytest.raises(ts.LocalWriteError, match="sample_manifest"):
        make_sampler(world, tmp_path / "s", families=["wiki"], weights={"wiki": 1.0}).run()
    monkeypatch.setattr(ts._fm, "atomic_write_json", real)
    capsys.readouterr()  # drop the sampler's progress log

    for err in (ts.LocalWriteError("writing x: OSError: disk\nsecond line"), OSError(28, "No space left")):
        class Boom:
            def __init__(self, *a, **k):
                pass

            def run(self, _err=err):
                raise _err

        monkeypatch.setattr(ts, "Sampler", Boom)
        assert ts.main(["--out-dir", str(tmp_path / "cli"), "--families", "wiki"]) == 6
        lines = capsys.readouterr().err.strip().splitlines()
        assert lines[0].startswith("local io error:"), lines
        assert "\n".join(lines) == f"local io error: {type(err).__name__}: {err}", lines  # the full text, no cut


def test_profile_alias_is_refused_for_a_family_with_its_own_profile(world, tmp_path):
    with pytest.raises(ts.SampleError, match="own prose profile"):
        make_sampler(world, tmp_path / "s", families=["qa"], weights={"qa": 1.0}, profile_aliases={"qa": "wiki"})


def test_registry_max_docs_caps_a_source(world, tmp_path):
    only = tmp_path / "only_sources"
    write_spec(only, name="fake_capped", dataset_id="org/fake-capped", family="wiki",
               licence_field="metadata.license", max_docs=5)
    world["hub"].files["org/fake-capped"] = {"data/c0.json.gz": rows_of(world["docs"][:3], "c0-", CCBYSA),
                                             "data/c1.json.gz": rows_of(world["docs"][3:20], "c1-", CCBYSA)}
    m = make_sampler(world, tmp_path / "s", families=["wiki"], weights={"wiki": 1.0}, total_bytes=50_000,
                     eval_bytes=2_000, sources_dir=only).run()
    src = m["families"]["wiki"]["sources"][0]
    assert src["max_docs"] == 5 and src["capped"] and src["exhausted"]
    assert src["rows_in"] == 5
    assert src["train_docs"] + src["eval_docs"] <= 5
    assert m["params"]["sources"]["wiki"][0]["max_docs"] == 5


def test_manifest_paths_are_validated_before_use(sample_dir, tmp_path):
    m, _ = ts.load_manifest(sample_dir)
    assert ts.manifest_file(sample_dir, "wiki", "eval", m["families"]["wiki"]["files"]["eval"]) == \
        sample_dir / "eval" / "wiki.jsonl"
    bads = ["../outside.jsonl", "train/qa.jsonl", str(tmp_path / "abs.jsonl"), "eval/wiki.jsonl/../wiki.jsonl",
            "{split}/WIKI.jsonl", "{SPLIT}/wiki.jsonl", "{split}/wiki.JSONL",  # case variants (equal on NTFS)
            "C:{split}/wiki.jsonl", "C:wiki.jsonl",  # drive-relative
            "\\\\server\\share\\{split}\\wiki.jsonl", "//server/share/{split}/wiki.jsonl",  # UNC
            "{split}\\wiki.jsonl", "./{split}/wiki.jsonl"]
    for bad in bads:
        mm = json.loads(json.dumps(m))
        for split in ts.SPLITS:  # each split gets its own variant, so one valid split cannot mask the other
            mm["families"]["wiki"]["files"][split]["path"] = bad.format(split=split, SPLIT=split.upper())
        with pytest.raises(ts.SampleError, match="expected"):
            ts.verify_sample_files(sample_dir, mm)
        with pytest.raises(ts.SampleError, match="expected"):
            tt.training_files(sample_dir, mm)
        with pytest.raises(ts.SampleError, match="expected"):
            tt.load_eval_texts(sample_dir, mm, 10 ** 6)
    mm = json.loads(json.dumps(m))
    mm["families"]["../x"] = mm["families"]["wiki"]
    with pytest.raises(ts.SampleError, match="expected"):
        ts.verify_sample_files(sample_dir, mm)


def test_sample_language_on_accept_reports_rows_in_doc_order(tmp_path):
    import train_multilang_tokenizer as tmt
    p = tmp_path / "python.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for i, text in enumerate(code_docs(10, 3)):
            fh.write(json.dumps({"text": text, "path": f"f{i}.py", "license": f"lic{i}"}) + "\n")
    rows: list[dict] = []
    docs, _ = tmt.sample_language(p, 2_000, p.stat().st_size, seed=1, lang="python", salt="t", max_doc_bytes=10_000,
                                  on_accept=rows.append)
    plain, _ = tmt.sample_language(p, 2_000, p.stat().st_size, seed=1, lang="python", salt="t", max_doc_bytes=10_000)
    assert docs == plain and len(rows) == len(docs)
    assert all(d == f"{r['path']}\n{r['text']}" for d, r in zip(docs, rows))


def test_sample_language_row_filter_hook(tmp_path):
    import train_multilang_tokenizer as tmt
    p = tmp_path / "python.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for i, text in enumerate(code_docs(10, 3)):
            fh.write(json.dumps({"text": text, "path": f"f{i}.py", "license": "bad" if i % 2 else "ok"}) + "\n")
    args = dict(seed=1, lang="python", salt="t", max_doc_bytes=10_000)
    plain, st0 = tmt.sample_language(p, 10 ** 6, p.stat().st_size, **args)
    same, _ = tmt.sample_language(p, 10 ** 6, p.stat().st_size, row_filter=None, **args)
    rows: list[dict] = []
    kept, st = tmt.sample_language(p, 10 ** 6, p.stat().st_size, on_accept=rows.append,
                                   row_filter=lambda r: r["license"] == "ok", **args)
    assert same == plain and "rejected_filtered" not in st0
    assert rows and all(r["license"] == "ok" for r in rows)
    assert st["rejected_filtered"] == len(plain) - len(kept) > 0


# --------------------------------------------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------------------------------------------
@pytest.fixture
def sample_dir(world, tmp_path):
    out = tmp_path / "sample"
    make_sampler(world, out, total_bytes=12_000, eval_bytes=2_000).run()
    return out


def train_args(sample: Path, out: Path, **over) -> argparse.Namespace:
    a = dict(sample_dir=sample, out_dir=out, name="tok_fixture_v3", vocab_size=TINY_VOCAB, seed=1337,
             round_trip_cases=10_000, check_eval_bytes=100_000, specials_template=tt.TEMPLATE_PATH,
             allow_incomplete=False, force=False)
    a.update(over)
    return argparse.Namespace(**a)


def test_trainer_is_deterministic(sample_dir, tmp_path):
    a, b = tmp_path / "tok_a", tmp_path / "tok_b"
    ra = tt.run(train_args(sample_dir, a))
    rb = tt.run(train_args(sample_dir, b))
    assert (a / "tokenizer.json").read_bytes() == (b / "tokenizer.json").read_bytes()
    assert (a / "tokenizer_config.json").read_bytes() == (b / "tokenizer_config.json").read_bytes()
    assert (a / "tokenizer_manifest.json").read_bytes() == (b / "tokenizer_manifest.json").read_bytes()
    assert ra["tokenizer_json_sha256"] == rb["tokenizer_json_sha256"]
    prov = json.loads((a / tt.PROVENANCE_NAME).read_text(encoding="utf-8"))
    _, msha = ts.load_manifest(sample_dir)
    assert prov["tokenizer_json_sha256"] == hashlib.sha256((a / "tokenizer.json").read_bytes()).hexdigest()
    assert prov["sample_manifest_sha256"] == msha
    tm = json.loads((a / "tokenizer_manifest.json").read_text(encoding="utf-8"))
    assert tm["sample_report"]["sample_manifest_sha256"] == msha
    assert sorted(p.name for p in a.iterdir()) == sorted(
        ["tokenizer.json", "tokenizer_config.json", "tokenizer_manifest.json", tt.PROVENANCE_NAME])


def test_trainer_output_depends_on_the_sample(sample_dir, tmp_path):
    """Guards the determinism test against a vacuous comparison: other data -> other tokenizer.json."""
    other = tmp_path / "other_sample"
    shutil.copytree(sample_dir, other)
    p = other / "train" / "wiki.jsonl"
    p.write_bytes(p.read_bytes() + (json.dumps({"id": "x", "source": "x", "text": "zyzzyva quokka " * 50}) + "\n").encode())
    m = json.loads((other / ts.MANIFEST_NAME).read_text(encoding="utf-8"))
    m["families"]["wiki"]["files"]["train"].update(bytes=p.stat().st_size, sha256=ts.file_sha256(p))
    (other / ts.MANIFEST_NAME).write_text(json.dumps(m), encoding="utf-8")
    ra = tt.run(train_args(sample_dir, tmp_path / "t1"))
    rb = tt.run(train_args(other, tmp_path / "t2"))
    assert ra["tokenizer_json_sha256"] != rb["tokenizer_json_sha256"]


def test_trainer_specials_equal_v2r1_template(sample_dir, tmp_path):
    out = tmp_path / "tok"
    tt.run(train_args(sample_dir, out))
    tpl = tt.load_template()
    assert tpl["copied_from"]["tokenizer_name"] == "tok32k_ml_v2r1"
    assert len(tpl["added_tokens"]) == 40
    problems = [p for p in tt.template_mismatches(out, tpl) if not p.startswith("vocab size")]
    assert problems == []
    ref = {"added_tokens": tpl["added_tokens"], "config": tpl["tokenizer_config"], "post_processor": None}
    res = tr.compare_specials(tr.special_table(out), ref)
    assert res["equal"], res["mismatches"]
    assert res["ids"]["<|file_sep|>"] == 15 and res["ids"]["<eos>"] == 2
    cfg = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["add_bos_token"] is False and cfg["document_format"].startswith("<|file_sep|>")
    assert not tr.adds_bos(tr.load_tokenizer(out))


def test_specials_mismatch_is_detected(sample_dir, tmp_path):
    out = tmp_path / "tok"
    tt.run(train_args(sample_dir, out))
    bad = tmp_path / "bad"
    shutil.copytree(out, bad)
    data = json.loads((bad / "tokenizer.json").read_text(encoding="utf-8"))
    a, b = data["added_tokens"][4], data["added_tokens"][5]
    a["content"], b["content"] = b["content"], a["content"]
    (bad / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")
    tpl = tt.load_template()
    assert any("added_tokens" in p for p in tt.template_mismatches(bad, tpl))
    res = tr.compare_specials(tr.special_table(bad), tr.special_table(out))
    assert not res["equal"] and any(m.startswith("id 4") for m in res["mismatches"])


def test_trainer_refuses_tampered_or_incomplete_sample(sample_dir, tmp_path):
    p = sample_dir / "train" / "qa.jsonl"
    original = p.read_bytes()
    p.write_bytes(original.replace(b"the", b"teh", 1))
    with pytest.raises(ts.SampleError, match="does not match the manifest"):
        tt.run(train_args(sample_dir, tmp_path / "t"))
    p.write_bytes(original)
    m = json.loads((sample_dir / ts.MANIFEST_NAME).read_text(encoding="utf-8"))
    m["complete"] = False
    (sample_dir / ts.MANIFEST_NAME).write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(tt.TrainError, match="incomplete"):
        tt.run(train_args(sample_dir, tmp_path / "t"))
    assert not (tmp_path / "t").exists() and not (tmp_path / "t.tmp").exists()


def test_trainer_refuses_a_vocab_the_sample_cannot_fill(sample_dir, tmp_path):
    with pytest.raises(tt.TrainError, match="too small"):
        tt.run(train_args(sample_dir, tmp_path / "t", vocab_size=tt.VOCAB_SIZE))
    assert not (tmp_path / "t").exists() and not (tmp_path / "t.tmp").exists()


# --------------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------------
def test_report_fields_round_trip_and_byte_table(sample_dir, tmp_path):
    cand, base = tmp_path / "tok_mix", tmp_path / "tok_base"
    tt.run(train_args(sample_dir, cand))
    tt.run(train_args(sample_dir, base, vocab_size=TINY_VOCAB - 60))
    report = tr.build_report(sample_dir, cand, base, template_path=tt.TEMPLATE_PATH)
    assert report["passed"], report["checks"]
    assert set(report["checks"]) == {"round_trip_all_docs", "byte_length_table", "specials_equal_baseline",
                                     "specials_equal_template", "no_auto_bos"}
    c = report["tokenizers"]["tok_mix"]
    m, _ = ts.load_manifest(sample_dir)
    n_eval = sum(e["eval_docs"] for e in m["families"].values())
    assert c["round_trip"]["docs"] == n_eval and c["round_trip"]["failed"] == 0
    assert c["byte_table_doc_check"]["docs"] == n_eval and c["byte_table_doc_check"]["mismatches"] == 0
    assert c["byte_length_table_check"]["passed"]
    for fam in ("code", "wiki", "qa"):
        pf = c["per_family"][fam]
        assert pf["docs"] == m["families"][fam]["eval_docs"] and pf["bytes"] == m["families"][fam]["eval_bytes"]
        assert pf["bytes_per_token"] == pytest.approx(pf["bytes"] / pf["tokens"])
        assert pf["tokens_per_doc_mean"] > 0 and pf["tokens_per_doc_median"] > 0
        assert set(report["comparison"][fam]) == {"candidate_bytes_per_token", "baseline_bytes_per_token", "gain",
                                                  "candidate_tokens_per_doc", "baseline_tokens_per_doc"}
    u = c["under_trained"]
    assert u["held_out_tokens"] == sum(c["per_family"][f]["tokens"] for f in c["per_family"])
    assert u["zero_count"] + u["near_zero_count"] == u["zero_or_near_zero_count"]
    assert u["ordinary_vocab"] == TINY_VOCAB - 40
    assert len(u["zero_examples"]) == min(u["zero_merged"], tr.DEFAULT_MAX_EXAMPLES)
    assert u["byte_symbols"] == 256 and u["merged_tokens"] == TINY_VOCAB - 40 - 256
    assert u["zero_merged"] + u["zero_byte_symbols"] == u["zero_count"]
    assert report["specials"]["vs_baseline"]["equal"] and report["specials"]["vs_template"]["equal"]
    jpath, mpath = tr.write_report(report, tmp_path / "rep")
    assert json.loads(jpath.read_text(encoding="utf-8"))["passed"] is True
    md = mpath.read_text(encoding="utf-8")
    assert "| family | eval docs |" in md and "| wiki |" in md and "Under-trained" in md


def test_report_detects_a_lossy_tokenizer(sample_dir, tmp_path):
    cand = tmp_path / "tok_mix"
    tt.run(train_args(sample_dir, cand))
    lossy = tmp_path / "tok_lossy"
    shutil.copytree(cand, lossy)
    data = json.loads((lossy / "tokenizer.json").read_text(encoding="utf-8"))
    data["normalizer"] = {"type": "Lowercase"}
    (lossy / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")
    report = tr.build_report(sample_dir, lossy, cand)
    lab = report["labels"]["candidate"]
    assert report["tokenizers"][lab]["round_trip"]["failed"] > 0
    assert report["tokenizers"][lab]["round_trip"]["examples"]
    assert not report["checks"]["round_trip_all_docs"] and not report["passed"]


def test_under_trained_counts_zero_and_near_zero(sample_dir, tmp_path):
    import numpy as np
    out = tmp_path / "tok"
    tt.run(train_args(sample_dir, out))
    tok = tr.load_tokenizer(out)
    hist = np.zeros(TINY_VOCAB, dtype=np.int64)
    hist[:40] = 1000          # specials are never counted as under-trained
    hist[40:300] = 10_000_000
    hist[300:310] = 1         # near zero (threshold max(1, ~2.6e9 * 0.1 / 1e6) = 260)
    hist[310:320] = 200       # near zero too
    hist[320:330] = 1000      # above the threshold
    hist[330:] = 0            # never seen
    u = tr.under_trained(tok, hist, per_million=0.1, max_examples=5)
    assert u["near_zero_max_count"] == int(hist.sum() * 0.1 / 1e6)
    assert u["zero_count"] == TINY_VOCAB - 330
    assert u["near_zero_count"] == 20
    assert [e["id"] for e in u["zero_examples"]] == list(range(330, 335))
    assert all(e["count"] == 0 for e in u["zero_examples"])
    assert u["zero_byte_symbols"] == 0 and u["zero_merged"] == TINY_VOCAB - 330
    assert u["near_zero_merged"] == 20 and u["byte_symbols"] == 256
    hist[100] = 0  # an unused byte symbol is counted apart from the merged tokens
    u2 = tr.under_trained(tok, hist, per_million=0.1, max_examples=5)
    assert u2["zero_byte_symbols"] == 1 and u2["zero_merged"] == u["zero_merged"]
    assert [e["id"] for e in u2["zero_byte_examples"]] == [100]


def _fail_plan_iter(plan, log):
    """``ss.iter_documents`` that raises ConnectionError mid-file. ``plan`` entries are dicts {file, after, call}:
    the ``call``-th invocation (1-based, per file name) of a file ending in ``file`` fails once at document
    ``after`` or later. Each entry fires once; ``log`` collects (file, doc index, call) for every firing."""
    real = ss.iter_documents
    calls: dict[str, int] = {}

    def wrapped(spec, *a, **k):
        gen = real(spec, *a, **k)
        fn = spec.file_globs[0]
        calls[fn] = calls.get(fn, 0) + 1
        mine = calls[fn]

        def docs():
            n = 0
            try:
                for d in gen:
                    for p in plan:
                        if not p.get("fired") and fn.endswith(p["file"]) and n >= p["after"] \
                                and p.get("call") in (None, mine):
                            p["fired"] = True
                            log.append((fn, n, mine))
                            raise ConnectionError(f"boom {p['file']}@{n}")
                    n += 1
                    yield d
            finally:
                gen.close()
        return docs()
    return wrapped


def _run_failing(world, out, monkeypatch, kw, plan):
    log: list = []
    with monkeypatch.context() as mp:
        mp.setattr(ss, "iter_documents", _fail_plan_iter(plan, log))
        manifest = make_sampler(world, out, **kw).run()
    return manifest, log


def _big_wiki_world(world, tmp_path) -> Path:
    """Three wiki sources of two files each, larger than _three_wiki_world's, plus the CC0 qa source: the later
    sources still have rows to write in round 2."""
    d, docs = tmp_path / "big_sources", world["docs"]
    per = min(10, len(docs) // 6)
    for i, name in enumerate(("s_a", "s_b", "s_c")):
        write_spec(d, name=name, dataset_id=f"org/{name}", family="wiki", licence_field="metadata.license")
        base = 2 * per * i
        world["hub"].files[f"org/{name}"] = {
            f"data/{name}0.json.gz": rows_of(docs[base:base + per], f"{name}0-", CCBYSA),
            f"data/{name}1.json.gz": rows_of(docs[base + per:base + 2 * per], f"{name}1-", CCBYSA)}
    write_spec(d, name="fake_qa_a", dataset_id="org/fake-qa-a", family="qa", licence="cc0-1.0",
               licence_url="https://example.org/cc0", attribution_text="Fixture, CC0.")
    return d


@pytest.mark.parametrize("total", [30_000, 36_000])
def test_round_two_double_fail_big(world, tmp_path, monkeypatch, total):
    """Two transient failures in successive runs, both in round 2 (after redistribution). The second run starts
    with s_a1 already failed and retryable, so _run_round must stop at it (return True) instead of skipping it
    with ``continue`` and writing the later sources first; the bytes must equal the uninterrupted run's."""
    kw = dict(families=["wiki", "qa"], total_bytes=total, eval_bytes=1_500,
              sources_dir=_big_wiki_world(world, tmp_path))
    m_ref = make_sampler(world, tmp_path / "ref", **kw).run()
    assert m_ref["redistribution"], "fixture must redistribute, or there is no round 2"
    out = tmp_path / "s"
    m1, l1 = _run_failing(world, out, monkeypatch, kw, [{"file": "s_a1.json.gz", "after": 0, "call": 2}])
    assert l1, "s_a1 was not read a second time (round 2)"
    assert json.loads((out / ts.STATE_NAME).read_text(encoding="utf-8"))["round"] == 2
    m2, l2 = _run_failing(world, out, monkeypatch, kw, [{"file": "s_a1.json.gz", "after": 0, "call": 1}])
    assert l2 and not m2["complete"]
    m3, _ = _run_failing(world, out, monkeypatch, kw, [])
    assert m3["complete"]
    assert _sample_files(out) == _sample_files(tmp_path / "ref")
    assert _manifest_without_recovery(m3) == m_ref


@pytest.mark.parametrize("retries", [1, 3])
def test_retry_cap_boundary_a_permanently_failing_source_becomes_final(world, tmp_path, monkeypatch, retries):
    """A source that fails transiently on every run is retryable for exactly max_source_retries runs; the failure
    after that is final (the state is complete and nothing is left to retry)."""
    kw = dict(families=["wiki", "qa"], total_bytes=30_000, eval_bytes=1_500, max_source_retries=retries,
              sources_dir=_three_wiki_world(world, tmp_path))
    out = tmp_path / "s"
    for run in range(1, retries + 1):
        m, log = _run_failing(world, out, monkeypatch, kw, [{"file": "s_b0.json.gz", "after": 1}])
        assert log, run
        st = json.loads((out / ts.STATE_NAME).read_text(encoding="utf-8"))
        assert st["complete"] is False and m["retryable_source_failures"] == ["wiki/s_b"], run
    m, log = _run_failing(world, out, monkeypatch, kw, [{"file": "s_b0.json.gz", "after": 1}])
    assert log
    st = json.loads((out / ts.STATE_NAME).read_text(encoding="utf-8"))
    assert st["complete"] is True and m["retryable_source_failures"] == []
    assert any("s_b" in f for f in m["source_failures"])
    again, log = _run_failing(world, out, monkeypatch, kw, [{"file": "s_b0.json.gz", "after": 1}])
    assert not log and again == m  # final: a further run is a no-op


def test_resume_refuses_a_changed_row_filter(world, tmp_path):
    kw = dict(families=["code"], weights={"code": 1.0}, total_bytes=6_000, eval_bytes=500)
    assert "row_filter" not in make_sampler(world, tmp_path / "p0", **kw).params()["code_sampler"]
    assert make_sampler(world, tmp_path / "p1", row_filter=lambda r: True, row_filter_id="lic-v1",
                        **kw).params()["code_sampler"]["row_filter"] == "lic-v1"
    with pytest.raises(ts.SampleError, match="together"):
        make_sampler(world, tmp_path / "p2", row_filter=lambda r: True, **kw)
    with pytest.raises(ts.SampleError, match="together"):
        make_sampler(world, tmp_path / "p3", row_filter_id="lic-v1", **kw)
    out = tmp_path / "s"
    with pytest.raises(RuntimeError, match="test crash"):
        make_sampler(world, out, crash_after_docs=3, row_filter=lambda r: True, row_filter_id="lic-v1", **kw).run()
    for other in (dict(row_filter=lambda r: True, row_filter_id="lic-v2"), {}):
        with pytest.raises(ts.SampleError, match="other parameters"):
            make_sampler(world, out, **other, **kw).run()
    done = make_sampler(world, out, row_filter=lambda r: True, row_filter_id="lic-v1", **kw).run()
    assert done["complete"]
