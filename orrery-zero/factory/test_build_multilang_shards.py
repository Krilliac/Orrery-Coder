"""Offline tests for build_multilang_shards (tiny synthetic jsonl, tiny tokenizers built in-process)."""
from __future__ import annotations

import json
import shutil
import sys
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
from orrery.data_pipeline import PinnedShardLoader, load_manifest, verify_manifest  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------------------------------------------
def _doc_text(lang: str, repo: str, i: int) -> str:
    # every line is unique to the doc so the near-dup filter keeps everything
    body = "\n".join(f"value_{lang}_{repo}_{i}_{j} = compute_something({i * 31 + j}, '{repo}')" for j in range(6))
    return body + "\n"


def _write_raw(raw_dir: Path, spec: dict[str, dict[str, int]], *, with_meta: bool = False) -> None:
    """spec: lang -> {repo: n_docs}."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for lang, repos in spec.items():
        with (raw_dir / f"{lang}.jsonl").open("wb") as f:
            for repo, n in repos.items():
                for i in range(n):
                    text = _doc_text(lang, repo, i)
                    path = f"src/{repo}/file_{i}.{lang}"
                    if with_meta and i % 2 == 0:
                        text = f"<reponame>{repo}<filename>{path}<gh_stars>1-10\n" + text
                    row = {"text": text, "lang": lang, "repo": repo, "path": path, "license": "permissive",
                           "source": "synthetic", "sha1": f"{lang}-{repo}-{i}"}
                    f.write((json.dumps(row) + "\n").encode("utf-8"))


def _many_repos(prefix: str, n_repos: int, docs: int) -> dict[str, int]:
    return {f"{prefix}/r{k:03d}": docs for k in range(n_repos)}


def _split(tmp_path: Path, spec, **kw):
    raw = tmp_path / "raw"
    _write_raw(raw, spec, with_meta=kw.pop("with_meta", False))
    kw.setdefault("heldout_min_bytes", 1000)
    kw.setdefault("heldout_max_bytes", 20000)
    return M.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1, **kw), tmp_path / "split"


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_bytes().split(b"\n") if x.strip()]


# ---------------------------------------------------------------------------------------------------------------
# stage 1
# ---------------------------------------------------------------------------------------------------------------
def test_repo_disjoint_heldout(tmp_path):
    man, split = _split(tmp_path, {"python": _many_repos("p", 40, 5), "go": _many_repos("g", 30, 4)})
    assert man["raw_dir"].startswith("<WORK>/")
    split = M.split_generation_dir(split, man)
    for lang in ("python", "go"):
        tr = {r["repo"] for r in _read(split / "train" / f"{lang}.jsonl")}
        ho = {r["repo"] for r in _read(split / "heldout" / f"{lang}.jsonl")}
        assert ho and tr and not (tr & ho)
        assert sorted(ho) == man["languages"][lang]["heldout_repos_list"]
    assert len(man["heldout_repo_list_sha256"]) == 64 and man["seed"] == 1337
    clean = _read(split / "heldout" / "heldout_clean.jsonl")
    assert {r["lang"] for r in clean} == {"python", "go"}
    assert len(clean) == man["heldout_clean"]["docs"]
    assert {clean[0]["lang"], clean[1]["lang"]} == {"python", "go"}  # round-robin interleave


def test_non_string_repository_stays_unknown_in_split(tmp_path):
    man, split = _split(tmp_path, {"python": {42: 3, "owner/repo": 3}})
    split = M.split_generation_dir(split, man)
    rows = [row for side in ("train", "heldout") for row in _read(split / side / "python.jsonl")]
    assert {row["repo"] for row in rows} == {"unknown", "owner/repo"}


def test_split_rebuild_reduced_languages_removes_stale_files(tmp_path):
    old, split = _split(tmp_path, {"python": _many_repos("p", 10, 3), "go": _many_repos("g", 10, 3)})
    old_files = M.split_generation_dir(split, old)
    new = M.run_split(raw_dir=tmp_path / "raw", split_dir=split, langs=["python"], workers=1)
    assert not old_files.exists()
    split = M.split_generation_dir(split, new)
    assert (split / "train" / "python.jsonl").is_file()
    assert not (split / "heldout" / "go.jsonl").exists()
    assert not (split / "train" / "go.jsonl").exists()


def test_split_rebuild_manifest_failure_preserves_generation(tmp_path, monkeypatch):
    _, split = _split(tmp_path, {"python": _many_repos("p", 10, 3), "go": _many_repos("g", 10, 3)})
    before = {str(p.relative_to(split)): p.read_bytes() for p in split.rglob("*") if p.is_file()}
    original = M._write_json

    def fail_manifest(path, obj):
        if path.name == M.SPLIT_MANIFEST_NAME:
            raise OSError("injected split manifest failure")
        original(path, obj)

    monkeypatch.setattr(M, "_write_json", fail_manifest)
    with pytest.raises(OSError, match="injected split manifest failure"):
        M.run_split(raw_dir=tmp_path / "raw", split_dir=split, langs=["python"], workers=1, seed=99)
    assert {str(p.relative_to(split)): p.read_bytes() for p in split.rglob("*") if p.is_file()} == before


def test_heldout_floor_and_cap(tmp_path):
    spec = {"python": _many_repos("p", 60, 8)}
    man, _ = _split(tmp_path, spec, heldout_frac=0.0001, heldout_min_bytes=2000, heldout_max_bytes=5000)
    r = man["languages"]["python"]
    assert 2000 <= r["heldout_bytes"] <= 5000 and not r["heldout_selection"]["below_floor"]
    man2, _ = _split(tmp_path / "b", spec, heldout_frac=0.5, heldout_min_bytes=100, heldout_max_bytes=5000)
    assert man2["languages"]["python"]["heldout_bytes"] <= 5000
    # a single repo bigger than the cap is skipped, never split
    chosen, info = M.choose_heldout_repos({"huge": 10_000, "a": 400, "b": 400, "c": 400}, lang="x", seed=1,
                                          frac=0.5, min_bytes=100, max_bytes=1000)
    assert "huge" not in chosen and info["heldout_bytes"] <= 1000


def test_heldout_selection_is_seeded(tmp_path):
    rb = {f"r{i}": 100 for i in range(50)}
    a, _ = M.choose_heldout_repos(rb, lang="l", seed=1, frac=0.1, min_bytes=0, max_bytes=10_000)
    b, _ = M.choose_heldout_repos(rb, lang="l", seed=1, frac=0.1, min_bytes=0, max_bytes=10_000)
    c, _ = M.choose_heldout_repos(rb, lang="l", seed=2, frac=0.1, min_bytes=0, max_bytes=10_000)
    assert a == b and a != c


def test_per_repo_cap(tmp_path):
    repos = _many_repos("p", 39, 5)
    repos["p/giant"] = 400
    man, split = _split(tmp_path, {"python": repos}, heldout_frac=0.0, heldout_min_bytes=0)
    r = man["languages"]["python"]
    assert r["repo_cap_applied"] and r["repos_capped"] == 1 and r["repos_capped_list"] == ["p/giant"]
    assert r["repo_cap_truncated_docs"] > 0 and r["repo_cap_truncated_bytes"] > 0
    rows = _read(M.split_generation_dir(split, man) / "train" / "python.jsonl")
    per: dict[str, int] = {}
    for row in rows:
        per[row["repo"]] = per.get(row["repo"], 0) + len(row["text"].encode("utf-8"))
    assert max(per.values()) / sum(per.values()) <= 0.05 + 0.006  # doc granularity slack
    assert per["p/giant"] > per["p/r000"]  # still the biggest repo, just truncated


def test_cap_not_applied_with_too_few_repos():
    assert M.solve_repo_cap([1000, 10, 10], 0.05) is None
    cap = M.solve_repo_cap([10_000] + [100] * 40, 0.05)
    assert cap is not None and abs(cap - 0.05 * (cap + 4000)) < 2


def test_near_dup_and_metadata_strip(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    same = "\n".join(f"identical_line_number_{j} = {j}" for j in range(10)) + "\n"
    rows = [{"text": "<filename>a.py\n" + same, "lang": "py", "repo": f"r{i}", "path": "a.py", "license": "p",
             "source": "s", "sha1": f"h{i}"} for i in range(3)]
    rows.append({"text": _doc_text("py", "z", 0), "lang": "py", "repo": "z", "path": "z.py", "license": "p", "source": "s", "sha1": "hz"})
    (raw / "py.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
    man = M.run_split(raw_dir=raw, split_dir=tmp_path / "s", workers=1, heldout_frac=0.0, heldout_min_bytes=0, heldout_max_bytes=0)
    r = man["languages"]["py"]
    assert r["near_dup_removed_docs"] == 2 and r["docs_after_near_dup"] == 2 and r["metadata_lines_stripped"] == 3
    out = _read(M.split_generation_dir(tmp_path / "s", man) / "train" / "py.jsonl")
    assert all(not row["text"].startswith("<filename>") for row in out)


def test_split_drops_malware_signatures(tmp_path):
    """Raw files fetched before the fetch-time filter existed are filtered again at split time."""
    raw = tmp_path / "raw"
    raw.mkdir()
    shell = "<?php " + "ev" + "al(base64" + "_decode($_POST['x'])); ?>\n"  # split so this file is not an AV hit
    rows = [{"text": shell + _doc_text("php", "bad", 0), "lang": "php", "repo": "bad", "path": "a.php",
             "license": "p", "source": "s", "sha1": "hb"},
            {"text": _doc_text("php", "ok", 0), "lang": "php", "repo": "ok", "path": "b.php", "license": "p",
             "source": "s", "sha1": "ho"}]
    (raw / "php.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
    man = M.run_split(raw_dir=raw, split_dir=tmp_path / "s", workers=1, heldout_frac=0.0, heldout_min_bytes=0, heldout_max_bytes=0)
    assert man["languages"]["php"]["dropped_malware_signature"] == 1
    assert [row["repo"] for row in _read(M.split_generation_dir(tmp_path / "s", man) / "train" / "php.jsonl")] == ["ok"]


# ---------------------------------------------------------------------------------------------------------------
# stage 2 math
# ---------------------------------------------------------------------------------------------------------------
def test_temperature_weights_math():
    w = M.temperature_weights({"a": 100, "b": 400}, 0.5)
    assert w["a"] == pytest.approx(10 / 30) and w["b"] == pytest.approx(20 / 30)
    assert M.temperature_weights({"a": 100, "b": 400}, 1.0)["b"] == pytest.approx(0.8)
    assert M.temperature_weights({"a": 100, "b": 400}, 0.0)["a"] == pytest.approx(0.5)
    assert sum(M.temperature_weights({"a": 1, "b": 2, "c": 3}, 0.5).values()) == pytest.approx(1.0)


def test_plan_budgets_total_and_repeat_limit():
    avail = {"big": 1_000_000, "small": 10_000}
    byts = {"big": 4_000_000, "small": 40_000}  # weights 10:1... sqrt(100)=10 -> 0.909 / 0.0909
    plan = M.plan_budgets(avail, byts, alpha=0.5, total_tokens=None, max_repeat=4.0)
    total = sum(avail.values())
    assert plan["big"]["planned_tokens"] + plan["small"]["planned_tokens"] == pytest.approx(total)
    # small would want ~91k tokens (9x repeat) -> capped at 4x = 40k; the rest goes to big
    assert plan["small"]["budget_tokens"] == 40_000 and plan["small"]["capped_by_max_repeat"]
    assert plan["small"]["repeat"] == pytest.approx(4.0)
    assert plan["big"]["budget_tokens"] + plan["small"]["budget_tokens"] == total
    assert plan["big"]["repeat"] <= 4.0
    # uncapped when max_repeat is generous
    loose = M.plan_budgets(avail, byts, alpha=0.5, total_tokens=500_000, max_repeat=100.0)
    assert loose["small"]["budget_tokens"] == pytest.approx(loose["small"]["planned_tokens"], abs=1)
    assert not loose["small"]["capped_by_max_repeat"]
    # infeasible total: everything capped, total shrinks to sum(max_repeat * avail)
    inf = M.plan_budgets(avail, byts, alpha=0.5, total_tokens=100_000_000, max_repeat=2.0)
    assert inf["big"]["budget_tokens"] == 2_000_000 and inf["small"]["budget_tokens"] == 20_000


def test_select_multiplicity_repeat_and_subsample():
    lens = np.full(100, 10, dtype=np.int64)  # 1000 tokens
    rng = np.random.default_rng(0)
    m = M.select_multiplicity(lens, 2500, rng)  # 2.5 passes
    assert m.min() == 2 and m.max() == 3 and int((m * lens).sum()) == 2500
    sub = M.select_multiplicity(lens, 300, np.random.default_rng(0))  # subsample
    assert set(np.unique(sub)) <= {0, 1} and int((sub * lens).sum()) == 300
    assert M.select_multiplicity(lens, 4000, rng).max() == 4
    assert M.select_multiplicity(lens, 0, rng).sum() == 0


# ---------------------------------------------------------------------------------------------------------------
# stage 2 end to end
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def specials_tokenizer_dir(tmp_path_factory) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tok40")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, min_frequency=2, special_tokens=list(formats.SPECIAL_TOKENS),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([_doc_text("python", f"r{i}", i) for i in range(200)], trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    tok.save(str(d / "tokenizer.json"))
    PreTrainedTokenizerFast(tokenizer_file=str(d / "tokenizer.json"), bos_token="<bos>", eos_token="<eos>",
                            pad_token="<pad>", unk_token="<unk>", clean_up_tokenization_spaces=False).save_pretrained(d)
    return d


@pytest.fixture(scope="module")
def split_dir(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("splitdata")
    spec = {"python": _many_repos("py", 30, 6), "go": _many_repos("go", 25, 4), "lua": _many_repos("lua", 22, 2)}
    _split(tmp, spec)
    return tmp / "split"


def _shards(split_dir, tok_dir, out, **kw):
    kw.setdefault("val_tokens", 600)
    kw.setdefault("shard_tokens", 2500)
    kw.setdefault("workers", 1)
    kw.setdefault("verify_seq_len", 16)
    return M.run_shards(split_dir=split_dir, tokenizer_dir=tok_dir, out_dir=out, **kw)


def _all_train_tokens(out: Path, man: dict) -> np.ndarray:
    return np.concatenate([np.fromfile(out / r["filename"], dtype="<u2") for r in man["shards"]["train_shards"]])


def test_shards_load_with_pinned_loader_and_count(split_dir, tmp_path):
    tok_dir = tiny_tokenizer_dir()
    out = tmp_path / "out"
    man = _shards(split_dir, tok_dir, out)
    verify_manifest(out, tokenizer_dir=tok_dir)
    files = [out / r["filename"] for r in man["shards"]["train_shards"]]
    assert len(files) >= 2
    with PinnedShardLoader(files, seq_len=16, batch_size=2, pin_memory=False) as loader:
        assert loader.total_tokens == man["token_counts"]["train"] == sum(r["num_tokens"] for r in man["shards"]["train_shards"])
        x, y = loader.next_batch("cpu")
        assert tuple(x.shape) == (2, 16)
    assert (out / man["shards"]["val"]["filename"]).stat().st_size == man["token_counts"]["val"] * 2
    assert man["token_counts"]["val"] >= 600
    toks = _all_train_tokens(out, man)
    assert len(toks) == man["token_counts"]["train"] and int(toks.max()) < man["vocab_size"]
    assert formats.BOS_ID not in set(np.fromfile(out / man["shards"]["val"]["filename"], dtype="<u2").tolist())  # no BOS anywhere


def test_document_format_literal_file_sep(split_dir, tmp_path):
    from transformers import PreTrainedTokenizerFast

    tok_dir = tiny_tokenizer_dir()
    out = tmp_path / "out"
    man = _shards(split_dir, tok_dir, out)
    assert man["file_sep_encoding"] == "literal-bytes"
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    toks = _all_train_tokens(out, man)
    end = int(np.where(toks == formats.EOS_ID)[0][0])
    text = tok.decode(toks[: end + 1].tolist(), skip_special_tokens=False)
    assert text.startswith(formats.FILE_SEP + "src/") and text.endswith("<eos>")
    assert "\nvalue_" in text


def test_document_format_with_file_sep_token(split_dir, specials_tokenizer_dir, tmp_path):
    from transformers import PreTrainedTokenizerFast

    out = tmp_path / "out"
    man = _shards(split_dir, specials_tokenizer_dir, out)
    assert man["file_sep_encoding"] == "special-token-id" and man["file_sep_token_id"] == 15
    tok = PreTrainedTokenizerFast.from_pretrained(str(specials_tokenizer_dir), local_files_only=True)
    toks = _all_train_tokens(out, man)
    assert int(toks[0]) == 15
    end = int(np.where(toks == formats.EOS_ID)[0][0])
    assert int(np.sum(toks[: end + 1] == 15)) == 1  # one header per document
    text = tok.decode(toks[: end + 1].tolist(), skip_special_tokens=False)
    assert text.startswith(formats.FILE_SEP + "src/") and text.endswith("<eos>")
    # every document starts with the header id and ends with eos
    starts = np.where(toks == 15)[0]
    ends = np.where(toks == formats.EOS_ID)[0]
    assert len(starts) == len(ends) == man["doc_counts"]["train_raw_docs"]
    assert all(int(s) == 0 or int(toks[s - 1]) == formats.EOS_ID for s in starts)


def test_manifest_fields_and_mix_accounting(split_dir, tmp_path):
    tok_dir = tiny_tokenizer_dir()
    out = tmp_path / "out"
    man = _shards(split_dir, tok_dir, out, alpha=0.5, max_repeat=4.0)
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["format"] == "orrery-file-sep-v1"
    assert not Path(on_disk["tokenizer_dir"]).is_absolute()
    assert (out / on_disk["tokenizer_dir"]).resolve() == tok_dir.resolve()
    assert on_disk["format_version"] == 2 and on_disk["dtype"] == "uint16" and on_disk["complete"] is True
    from orrery.data_pipeline import compute_tokenizer_sha256
    assert on_disk["tokenizer_json_sha256"] == compute_tokenizer_sha256(tok_dir)
    mix = on_disk["mix"]
    assert mix["alpha"] == 0.5 and mix["max_repeat"] == 4.0
    per = mix["per_language"]
    assert set(per) == {"python", "go", "lua"}
    for lang, r in per.items():
        for key in ("planned_tokens", "budget_tokens", "actual_train_tokens", "effective_repeat", "tokens_available", "weight"):
            assert key in r
        assert r["budget_tokens"] <= 4.0 * r["tokens_available"] + 1
        assert r["max_copies_per_doc"] <= 4
    assert sum(r["actual_train_tokens"] for r in per.values()) == on_disk["token_counts"]["train"]
    assert sum(r["val_tokens"] for r in per.values()) == on_disk["token_counts"]["val"]
    assert sum(r["weight"] for r in per.values()) == pytest.approx(1.0)
    # heldout copied in the ladder layout
    for key in ("heldout_clean.jsonl", "heldout_python.jsonl"):
        name = on_disk["heldout_files"][key]
        assert M.compute_file_sha256(out / name) == on_disk["heldout_files_sha256"][name]
    assert not (out / ".tok_cache").exists()
    assert man["mix"]["per_language"] == per


def test_repeat_limit_enforced_end_to_end(split_dir, tmp_path):
    out = tmp_path / "out"
    man = _shards(split_dir, tiny_tokenizer_dir(), out, total_tokens=10_000_000, max_repeat=2.0, val_tokens=200)
    for r in man["mix"]["per_language"].values():
        assert r["budget_tokens"] <= 2.0 * r["tokens_available"] + 1
        assert r["max_copies_per_doc"] <= 2
        assert r["effective_repeat"] <= 2.0 + 1e-9


def test_determinism_same_seed_same_sha256(split_dir, tmp_path):
    tok_dir = tiny_tokenizer_dir()
    a = _shards(split_dir, tok_dir, tmp_path / "a", seed=7)
    b = _shards(split_dir, tok_dir, tmp_path / "b", seed=7)
    c = _shards(split_dir, tok_dir, tmp_path / "c", seed=8)
    sha = lambda m: [r["sha256"] for r in m["shards"]["train_shards"]] + [m["shards"]["val"]["sha256"]]  # noqa: E731
    assert sha(a) == sha(b)
    assert sha(a) != sha(c)


def test_val_docs_disjoint_from_train(split_dir, tmp_path):
    out = tmp_path / "out"
    man = _shards(split_dir, tiny_tokenizer_dir(), out, val_tokens=900)
    toks = _all_train_tokens(out, man)
    ends = np.where(toks == formats.EOS_ID)[0]
    train_docs = {toks[(0 if i == 0 else ends[i - 1] + 1): e + 1].tobytes() for i, e in enumerate(ends)}
    val = np.fromfile(out / man["shards"]["val"]["filename"], dtype="<u2")
    vends = np.where(val == formats.EOS_ID)[0]
    val_docs = {val[(0 if i == 0 else vends[i - 1] + 1): e + 1].tobytes() for i, e in enumerate(vends)}
    assert val_docs and not (val_docs & train_docs)
    assert len(vends) == man["doc_counts"]["val_raw_docs"]


def test_rebuild_migrates_legacy_fixed_split_and_shard_files(tmp_path):
    raw, split, out = (tmp_path / name for name in ("raw", "split", "shards"))
    tok = tiny_tokenizer_dir()
    _write_raw(raw, {"go": _many_repos("g", 20, 4)})
    # These build the original flat layouts, without the publication wrapper.
    old_split = M._build_split(raw_dir=raw, split_dir=split, workers=1)
    old_shards = M._build_shards(split_dir=split, tokenizer_dir=tok, out_dir=out, workers=1,
                                 val_tokens=200, shard_tokens=400, verify_seq_len=16, keep_cache=True)
    del old_shards["languages"]
    # Legacy builders could emit held-out files for languages without training documents.
    extra = out / "heldout_emptytrain.jsonl"
    extra.write_bytes(b"")
    np.save(out / ".tok_cache" / "emptytrain.tok.npy", np.array([], dtype=np.uint16))
    old_shards["heldout_files_sha256"][extra.name] = M.compute_file_sha256(extra)
    M._write_json(out / "manifest.json", old_shards)
    assert (split / "train" / "go.jsonl").is_file() and "generation_dir" not in old_split
    assert (out / "train_000.bin").is_file() and (out / ".tok_cache").is_dir()
    verify_manifest(out, tokenizer_dir=tok)

    manifest = M.run_split(raw_dir=raw, split_dir=split, workers=1, seed=99)
    physical = M.split_generation_dir(split, manifest)
    assert M.compute_file_sha256(physical / "train" / "go.jsonl") == manifest["languages"]["go"]["train_sha256"]
    assert not (split / "train").exists() and not (split / "heldout").exists()

    notes = out / "heldout_notes.jsonl"
    notes.mkdir()
    (notes / "keep").write_bytes(b"private")
    with pytest.raises(ValueError, match="unrelated"):
        _shards(split, tok, out)
    assert (notes / "keep").read_bytes() == b"private" and extra.is_file()
    (notes / "keep").unlink()
    notes.rmdir()

    # The oldest fixed-name builder did not create per-language repository caches.
    historical = dict(old_shards)
    del historical["training_repositories"]
    M._write_json(out / "manifest.json", historical)
    repo_cache = out / ".tok_cache" / "go.repos.json"
    original_cache = repo_cache.read_bytes()
    repo_cache.write_bytes(b"private notes")
    with pytest.raises(ValueError, match=r"unrelated.*go\.repos\.json"):
        _shards(split, tok, out)
    assert repo_cache.read_bytes() == b"private notes"
    assert load_manifest(out / "manifest.json") == historical

    # The subsequent fixed-name builder recorded repository provenance and wrote this file.
    repo_cache.write_bytes(original_cache)
    M._write_json(out / "manifest.json", old_shards)
    current = _shards(split, tok, out, seed=99)
    verify_manifest(out, tokenizer_dir=tok)
    assert current["split_manifest_sha256"] == M.compute_file_sha256(split / M.SPLIT_MANIFEST_NAME)
    assert not any((out / filename).exists() for filename in old_shards["heldout_files_sha256"])
    assert not any((out / row["filename"]).exists() for row in old_shards["shards"]["train_shards"])
    assert not (out / "val.bin").exists() and not (out / ".tok_cache").exists()


def test_rebuild_failure_preserves_published_dataset(split_dir, tmp_path, monkeypatch):
    out = tmp_path / "out"
    tok_dir = tiny_tokenizer_dir()
    _shards(split_dir, tok_dir, out)
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    original = M._write_json

    def fail_manifest(path, obj):
        if path.name == "manifest.json":
            raise OSError("injected manifest failure")
        original(path, obj)

    monkeypatch.setattr(M, "_write_json", fail_manifest)
    with pytest.raises(OSError, match="injected manifest failure"):
        _shards(split_dir, tok_dir, out, seed=99)
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == before
    verify_manifest(out, tokenizer_dir=tok_dir)


def test_rebuild_rejects_corrupted_staged_manifest(split_dir, tmp_path, monkeypatch):
    out = tmp_path / "out"
    tok_dir = tiny_tokenizer_dir()
    _shards(split_dir, tok_dir, out)
    before = (out / "manifest.json").read_bytes()
    write_bytes = Path.write_bytes

    def corrupt(path, data):
        if path.name == "manifest.json":
            # Still parses and its shard hashes still verify.
            data = data.replace(b'"dataset": "orrery-multilang-code-v1"', b'"dataset": "changed"')
        return write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", corrupt)
    with pytest.raises(OSError, match="manifest.*SHA-256"):
        _shards(split_dir, tok_dir, out, seed=99)
    assert (out / "manifest.json").read_bytes() == before
    verify_manifest(out, tokenizer_dir=tok_dir)


def test_rebuild_removes_languages_absent_from_manifest(split_dir, tmp_path):
    out = tmp_path / "out"
    tok_dir = tiny_tokenizer_dir()
    old = _shards(split_dir, tok_dir, out)
    reduced = tmp_path / "reduced"
    import shutil

    shutil.copytree(split_dir, reduced)
    manifest_path = reduced / M.SPLIT_MANIFEST_NAME
    split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del split_manifest["languages"]["lua"]
    M._write_json(manifest_path, split_manifest)
    man = _shards(reduced, tok_dir, out)
    assert "heldout_lua.jsonl" not in man["heldout_files"]
    assert not (out / old["heldout_files"]["heldout_lua.jsonl"]).exists()
    assert man["languages"] == ["go", "python"]


def test_manifest_training_repositories_cover_only_emitted_documents(split_dir, specials_tokenizer_dir, tmp_path):
    out = tmp_path / "out"
    man = _shards(split_dir, specials_tokenizer_dir, out, total_tokens=10_000, val_tokens=100)
    tok = M.load_tokenizer(specials_tokenizer_dir)
    tokens = _all_train_tokens(out, man)
    ends = np.where(tokens == formats.EOS_ID)[0]
    split = M.split_generation_dir(split_dir, load_manifest(split_dir / M.SPLIT_MANIFEST_NAME))
    by_path = {
        row["path"]: row["repo"]
        for lang in ("go", "lua", "python")
        for row in _read(split / "train" / f"{lang}.jsonl")
    }
    expected = set()
    for i, end in enumerate(ends):
        start = 0 if i == 0 else int(ends[i - 1]) + 1
        text = tok.decode(tokens[start:int(end)].tolist(), skip_special_tokens=False)
        path = text[len(formats.FILE_SEP):].split("\n", 1)[0]
        expected.add(by_path[path])
    assert man["training_repositories"] == sorted(expected)
    assert expected < set(by_path.values())


def test_manifest_counts_unknown_provenance_for_each_emitted_training_copy(specials_tokenizer_dir, tmp_path, monkeypatch):
    from derive_training_repositories import derive_training_repositories

    split = tmp_path / "split"
    (split / "train").mkdir(parents=True)
    (split / "heldout").mkdir()
    (split / "heldout" / "heldout_clean.jsonl").write_bytes(b"")
    python_rows = [
        {"path": f"src/python_{i}.py", "text": f"# caf\u00e9 {i}\n", "repo": repo}
        for i, repo in enumerate([None, None, "", " \t ", "  UnKnOwN ", 42, "UNKNOWN", "unknown"])
    ]
    del python_rows[0]["repo"]
    by_language = {
        "go": [{"path": "src/main.go", "text": "package main\n", "repo": "owner/go"}],
        "python": python_rows,
    }
    split_languages = {}
    for lang, rows in by_language.items():
        train = split / "train" / f"{lang}.jsonl"
        train.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
        )
        held = split / "heldout" / f"{lang}.jsonl"
        held.write_bytes(b"")
        split_languages[lang] = {"train_bytes": sum(len(row["text"].encode("utf-8")) for row in rows),
                                 "train_sha256": M.compute_file_sha256(train),
                                 "heldout_sha256": M.compute_file_sha256(held)}
    M._write_json(split / M.SPLIT_MANIFEST_NAME, {
        "languages": split_languages,
        "heldout_clean": {"sha256": M.compute_file_sha256(split / "heldout" / "heldout_clean.jsonl")}})

    # Seed 1 puts Python row 6 in validation. It has two copies, while row 7 is unselected.
    copies = {1: [1], len(python_rows): [2, 2, 2, 2, 2, 1, 2, 0]}
    monkeypatch.setattr(M, "select_multiplicity", lambda lens, budget, rng: np.asarray(copies[len(lens)]))
    out = tmp_path / "out"
    man = _shards(split, specials_tokenizer_dir, out, seed=1, val_tokens=1)
    tok = M.load_tokenizer(specials_tokenizer_dir)
    val = np.fromfile(out / man["shards"]["val"]["filename"], dtype="<u2")
    assert "src/python_6.py\n" in tok.decode(val.tolist())
    assert man["doc_counts"]["train_raw_docs"] == 12

    python_counts = {"docs": 11, "utf8_bytes": sum(
        copies[len(python_rows)][i] * len(row["text"].encode("utf-8")) for i, row in enumerate(python_rows[:6])
    )}
    expected = {**python_counts, "per_language": {"go": {"docs": 0, "utf8_bytes": 0}, "python": python_counts}}
    assert load_manifest(out / "manifest.json")["unknown_training_provenance"] == expected
    del man["unknown_training_provenance"]
    M._write_json(out / "manifest.json", man)
    derive_training_repositories(out, split_dir=split, tokenizer_dir=specials_tokenizer_dir)
    assert load_manifest(out / "training_repositories.json")["unknown_training_provenance"] == expected


def test_rebuild_refuses_unrelated_destination_files(split_dir, tmp_path):
    out = tmp_path / "out"
    tok_dir = tiny_tokenizer_dir()
    _shards(split_dir, tok_dir, out)
    (out / "user-notes.txt").write_text("keep me", encoding="utf-8")
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="unrelated"):
        _shards(split_dir, tok_dir, out, seed=99)
    assert (out / "user-notes.txt").read_text(encoding="utf-8") == "keep me"
    assert (out / "manifest.json").read_bytes() == before


def test_rebuild_discards_old_verification_cache_after_publication(split_dir, tmp_path, monkeypatch):
    out = tmp_path / "out"
    tok_dir = tiny_tokenizer_dir()
    _shards(split_dir, tok_dir, out)
    # At a kill before replace, an unfinished sidecar must be outside the managed tree.
    import orrery.data_pipeline as pipeline
    replace = pipeline.os.replace
    staged = []
    def capture_replace(source, target):
        if Path(target).name == ".verified_sha256.json":
            staged.append(Path(source).parent)
        return replace(source, target)
    monkeypatch.setattr(pipeline.os, "replace", capture_replace)
    verify_manifest(out, tokenizer_dir=tok_dir, use_cache=True)
    assert staged == [out.parent]
    cache = out / ".verified_sha256.json"
    assert cache.is_file()
    before = (out / "manifest.json").read_bytes()

    _shards(split_dir, tok_dir, out, seed=99)

    assert (out / "manifest.json").read_bytes() != before
    assert not cache.exists()
    stats = {}
    verify_manifest(out, tokenizer_dir=tok_dir, use_cache=True, cache_stats=stats)
    assert stats["hashed"] > 0 and stats["trusted"] == 0


@pytest.mark.parametrize("kind", ["shards", "split"])
def test_every_publication_crash_point_has_one_complete_recoverable_manifest(kind, split_dir, tmp_path, monkeypatch):
    """Freeze the canonical tree after every durable install, commit and cleanup mutation.

    Hash the frozen state as a reader would, then exercise restart recovery on that copy.
    No exception unwinding or in-process rollback can repair the observed tree.
    """
    root = tmp_path / "active"
    name = "manifest.json" if kind == "shards" else M.SPLIT_MANIFEST_NAME
    tok = tiny_tokenizer_dir() if kind == "shards" else None
    if kind == "shards":
        def build(seed):
            return _shards(split_dir, tok, root, seed=seed, shard_tokens=1_000_000)
    else:
        raw = tmp_path / "raw"
        _write_raw(raw, {"go": _many_repos("g", 8, 3)})
        def build(seed):
            return M.run_split(raw_dir=raw, split_dir=root, workers=1, seed=seed)

    old = build(13)
    if kind == "shards":
        verify_manifest(root, tokenizer_dir=tok, use_cache=True)
    states = []
    def verify_snapshot(snapshot):
        manifest = load_manifest(snapshot / name)
        if kind == "shards":
            verify_manifest(snapshot, tokenizer_dir=tok)
            for fname, digest in manifest["heldout_files_sha256"].items():
                assert M.compute_file_sha256(snapshot / fname) == digest
        else:
            physical = M.split_generation_dir(snapshot, manifest)
            assert (physical / name).read_bytes() == (snapshot / name).read_bytes()
            assert M.compute_file_sha256(physical / "heldout" / "heldout_clean.jsonl") == manifest["heldout_clean"]["sha256"]
            for lang, meta in manifest["languages"].items():
                for side in ("train", "heldout"):
                    assert M.compute_file_sha256(physical / side / f"{lang}.jsonl") == meta[side + "_sha256"]
        return manifest

    def observe(path):
        if path != root and root not in path.parents:
            return
        copy = tmp_path / f"crash-{len(states)}"
        shutil.copytree(root, copy)
        observed = verify_snapshot(copy)
        M._recover_publication(copy, name)
        assert verify_snapshot(copy) == observed
        assert not (copy / M._JOURNAL).exists()
        states.append(observed)

    move, unlink, rmdir = M._move_published, Path.unlink, Path.rmdir
    def observed_move(source, dest):
        move(source, dest)
        observe(dest)
    def observed_unlink(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        observe(path)
    def observed_rmdir(path):
        rmdir(path)
        observe(path)
    monkeypatch.setattr(M, "_move_published", observed_move)
    monkeypatch.setattr(Path, "unlink", observed_unlink)
    monkeypatch.setattr(Path, "rmdir", observed_rmdir)
    new = build(37)
    assert len(states) >= 5
    first_new = states.index(new)
    assert first_new >= 2
    assert all(m == old for m in states[:first_new])
    assert all(m == new for m in states[first_new:])


@pytest.mark.parametrize("entry", ["heldout_notes.jsonl", "manifest.json", "training_repositories.json"])
def test_rebuild_refuses_directory_with_owned_looking_name(split_dir, tmp_path, entry):
    out = tmp_path / "out"
    tok = tiny_tokenizer_dir()
    _shards(split_dir, tok, out)
    path = out / entry
    path.unlink(missing_ok=True)
    path.mkdir()
    notes = path / "private.txt"
    notes.write_bytes(b"keep me")
    with pytest.raises(ValueError, match="unrelated"):
        _shards(split_dir, tok, out, seed=99)
    assert notes.read_bytes() == b"keep me"


def test_legacy_training_repository_sidecar_replays_verified_shards(split_dir, specials_tokenizer_dir, tmp_path):
    import derive_training_repositories as D

    out = tmp_path / "out"
    man = _shards(split_dir, specials_tokenizer_dir, out, total_tokens=10_000, val_tokens=100)
    expected = man.pop("training_repositories")
    man.pop("unknown_training_provenance", None)
    man.pop("languages")
    M._write_json(out / "manifest.json", man)
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    result = D.derive_training_repositories(out, split_dir=split_dir, tokenizer_dir=specials_tokenizer_dir)
    assert result["training_repositories"] == expected
    assert result["unknown_training_provenance"] == {
        "docs": 0,
        "utf8_bytes": 0,
        "per_language": {lang: {"docs": 0, "utf8_bytes": 0} for lang in ("go", "lua", "python")},
    }
    assert result["manifest_sha256"] == M.compute_file_sha256(out / "manifest.json")
    assert {name: (out / name).read_bytes() for name in before} == before
    assert json.loads((out / "training_repositories.json").read_text(encoding="utf-8")) == result

    # The same split with changed content must never certify a repository set.
    snapshot = M.split_generation_dir(split_dir, load_manifest(split_dir / M.SPLIT_MANIFEST_NAME))
    first_train = snapshot / "train" / "go.jsonl"
    original = first_train.read_bytes()
    try:
        first_train.write_bytes(original.replace(b"value_", b"other_"))
        with pytest.raises(ValueError, match="split train hash"):
            D.derive_training_repositories(out, split_dir=split_dir, tokenizer_dir=specials_tokenizer_dir)
    finally:
        first_train.write_bytes(original)


def test_shard_verification_shape_is_explicit_exception(split_dir, tmp_path, monkeypatch):
    class BadLoader:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def next_batch(self, device):
            return np.zeros((1, 2)), np.zeros((1, 2))

    monkeypatch.setattr(M, "PinnedShardLoader", BadLoader)
    with pytest.raises(ValueError, match="verification batch shape"):
        _shards(split_dir, tiny_tokenizer_dir(), tmp_path / "out")


# ---------------------------------------------------------------------------------------------------------------
# --heldout-repos-from (pin held-out repos to a previous split)
# ---------------------------------------------------------------------------------------------------------------
import hashlib  # noqa: E402

# Produced by the pre-change builder (commit 634cdf3) on the fixture in test_default_split_output_is_byte_identical.
GOLDEN_MANIFEST_SHA256 = "2413f313a0064552ca846b3353070f9b0d0b2506bb85b9de999a306e9d7ef002"
GOLDEN_FILES = {
    "heldout/go.jsonl": "056d72720b19e86bab46c279e49d75076b4cccfe94f213a21f84dee6949d6c97",
    "heldout/heldout_clean.jsonl": "3b0cf43be49b370949d475613f27502dc0a92e024b802c0b641b2968fa0b80bb",
    "heldout/python.jsonl": "7b70989a02188cb62b9b3d2ccb46fbf7b47f92e8e75a04fab54cd3cdd0c0b879",
    "train/go.jsonl": "03a5f912d07e56f05f16638e673055b15ced36d6df87bdafc435cbf0eb5f4cb7",
    "train/python.jsonl": "c43f2ac4b0239255afe1224ee25c411521719e4967e0c42dc9d4cc9aa292629d"
}


def _pin_fixture(tmp_path: Path):
    """v1 split over a small corpus; the v2 raw corpus is 3x larger (unpinned selection would pick other repos)."""
    spec1 = {"python": _many_repos("p", 30, 5), "go": _many_repos("g", 20, 4)}
    man1, split1 = _split(tmp_path / "v1", spec1)
    spec2 = {"python": _many_repos("p", 90, 5), "go": _many_repos("g", 60, 4)}
    _write_raw(tmp_path / "v2raw", spec2)
    return man1, split1 / M.SPLIT_MANIFEST_NAME, tmp_path / "v2raw"


def _run_pinned(tmp_path: Path, raw: Path, pin: Path, **kw):
    kw.setdefault("heldout_min_bytes", 1000)
    kw.setdefault("heldout_max_bytes", 20000)
    man = M.run_split(raw_dir=raw, split_dir=tmp_path / "v2split", workers=1, heldout_repos_from=pin, **kw)
    return man, M.split_generation_dir(tmp_path / "v2split", man)


def _rows(path: Path) -> list[dict]:
    return _read(path)


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_bytes(b"".join((json.dumps(r) + "\n").encode("utf-8") for r in rows))


def _row(lang: str, repo: str, text: str, i: int = 0) -> dict:
    return {"text": text, "lang": lang, "repo": repo, "path": f"f{i}.{lang}", "license": "permissive",
            "source": "synthetic", "sha1": f"{lang}-{repo}-{i}"}


def _rehash(doc: dict) -> None:
    """Recompute the integrity fields of a (mutated) source manifest so a test exercises one failure at a time."""
    if not isinstance(doc.get("languages"), dict):
        return
    for lang, entry in doc["languages"].items():
        lst = entry.get("heldout_repos_list")
        if isinstance(lst, list):
            entry["heldout_repo_list_sha256"] = hashlib.sha256("\n".join(map(str, lst)).encode("utf-8")).hexdigest()
    doc["heldout_repo_list_sha256"] = hashlib.sha256("\n".join(sorted(
        f"{lang}:{r}" for lang, e in doc["languages"].items() if isinstance(e.get("heldout_repos_list"), list)
        for r in e["heldout_repos_list"])).encode("utf-8")).hexdigest()


def _edit_pin(pin: Path, mutate, rehash: bool = True) -> None:
    doc = json.loads(pin.read_bytes())
    mutate(doc)
    if rehash:
        _rehash(doc)
    pin.write_text(json.dumps(doc), encoding="utf-8")


def _canon_ids(repos) -> set:
    from orrery.dataset_files import repository_id
    return {repository_id(r) for r in repos}


def test_pinned_heldout_is_exactly_previous_set_and_excluded_from_train(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    man2, split2 = _run_pinned(tmp_path, raw, pin)
    unpinned = M.run_split(raw_dir=raw, split_dir=tmp_path / "unpinned", workers=1,
                           heldout_min_bytes=1000, heldout_max_bytes=20000)
    assert any(unpinned["languages"][l]["heldout_repos_list"] != man1["languages"][l]["heldout_repos_list"]
               for l in ("python", "go"))
    for lang in ("python", "go"):
        want = man1["languages"][lang]["heldout_repos_list"]
        assert want and man2["languages"][lang]["heldout_repos_list"] == want
        ho = {r["repo"] for r in _read(split2 / "heldout" / f"{lang}.jsonl")}
        tr = {r["repo"] for r in _read(split2 / "train" / f"{lang}.jsonl")}
        assert ho == set(want)
        assert tr and not (tr & set(want))  # train exclusion
        pinst = man2["languages"][lang]["heldout_pin"]
        assert (pinst["pinned"], pinst["found"], pinst["found_after_near_dup"]) == (len(want),) * 3
        assert pinst["source_heldout_docs_missing"] == 0 and pinst["repos_with_doc_shortfall"] == 0
        assert all(v["docs"] == v["source_docs"] > 0 for v in pinst["repos"].values())
        assert man2["languages"][lang]["heldout_selection"]["pinned"] is True
        assert {"target_bytes", "hard_limit_bytes", "below_floor"} <= set(man2["languages"][lang]["heldout_selection"])
    assert man2["heldout_repo_list_sha256"] == man1["heldout_repo_list_sha256"]
    clean = _read(split2 / "heldout" / "heldout_clean.jsonl")
    assert {(r["lang"], r["repo"]) for r in clean} == {
        (l, r) for l in ("python", "go") for r in man1["languages"][l]["heldout_repos_list"]}


def test_pinned_manifest_records_provenance(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    man2, _ = _run_pinned(tmp_path, raw, pin)
    rec = man2["heldout_pin"]
    assert rec["source_sha256"] == hashlib.sha256(pin.read_bytes()).hexdigest()
    # The pin lives outside the split dir, so it gets an external label. That label keeps the basename unless the
    # path may name a user (any "users"/"home" component, e.g. a temp dir under C:\Users), when it says "input".
    from orrery.artifact_paths import _may_name_a_user
    want_name = "input" if _may_name_a_user(pin.resolve()) else M.SPLIT_MANIFEST_NAME
    assert rec["source"].startswith("<WORK>/") and rec["source"].endswith("/" + want_name)
    assert rec["source_heldout_repo_list_sha256"] == man1["heldout_repo_list_sha256"]
    assert rec["source_generation_dir"] == man1["generation_dir"]
    assert rec["languages"]["python"]["pinned"] == len(man1["languages"]["python"]["heldout_repos_list"])
    assert rec["unpinned_languages"] == [] and rec["strict"] is False
    assert man2["languages"]["go"]["heldout_pin"]["source_heldout_sha256"] == man1["languages"]["go"]["heldout_sha256"]
    assert "heldout_near_dup_in_train" in man2["languages"]["python"]
    assert rec["heldout_near_dup_in_train_docs"] == 0


def test_pinned_repo_missing_from_raw_fails(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    victim = man1["languages"]["go"]["heldout_repos_list"][0]
    _write_rows(raw / "go.jsonl", [r for r in _rows(raw / "go.jsonl") if r["repo"] != victim])
    with pytest.raises(ValueError, match="not in the raw input"):
        _run_pinned(tmp_path, raw, pin)


def test_pin_manifest_missing_language_fails_unless_allowed(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    _edit_pin(pin, lambda d: d["languages"].pop("go"))
    with pytest.raises(ValueError, match="no languages"):
        _run_pinned(tmp_path, raw, pin)
    man2, split2 = _run_pinned(tmp_path, raw, pin, pin_allow_new_langs=True)
    assert man2["heldout_pin"]["unpinned_languages"] == ["go"] and man2["heldout_pin"]["languages"]["go"] is None
    assert man2["languages"]["python"]["heldout_repos_list"] == man1["languages"]["python"]["heldout_repos_list"]
    assert man2["languages"]["go"]["heldout_repos_list"] and "pinned" not in man2["languages"]["go"]["heldout_selection"]


def test_pin_flags_require_a_pin(tmp_path):
    spec = {"python": _many_repos("p", 10, 3)}
    _write_raw(tmp_path / "raw", spec)
    with pytest.raises(ValueError, match="need --heldout-repos-from"):
        M.run_split(raw_dir=tmp_path / "raw", split_dir=tmp_path / "s", workers=1, strict_pin=True)


@pytest.mark.parametrize("name,mutate,rehash", [
    ("schema", lambda d: d.update(schema="something-else"), True),
    ("format", lambda d: d.update(format="other-format"), True),
    ("languages-not-object", lambda d: d.update(languages=[]), True),
    ("list-not-list", lambda d: d["languages"]["go"].update(heldout_repos_list="nope"), True),
    ("empty-list", lambda d: d["languages"]["go"].update(heldout_repos_list=[]), True),
    ("non-string-entry", lambda d: d["languages"]["go"]["heldout_repos_list"].append(42), True),
    ("unknown-entry", lambda d: d["languages"]["go"]["heldout_repos_list"].append("unknown"), True),
    ("blank-entry", lambda d: d["languages"]["go"]["heldout_repos_list"].append("  "), True),
    ("duplicate-entry", lambda d: d["languages"]["go"]["heldout_repos_list"].append(d["languages"]["go"]["heldout_repos_list"][0]), True),
    ("list-hash-mismatch", lambda d: d["languages"]["go"]["heldout_repos_list"].append("extra/repo"), False),
    ("overall-hash-mismatch", lambda d: d.update(heldout_repo_list_sha256="0" * 64), False),
    ("source-heldout-hash", lambda d: d["languages"]["go"].update(heldout_sha256="0" * 64), True),
])
def test_pin_manifest_malformed_is_refused(tmp_path, name, mutate, rehash):
    man1, pin, raw = _pin_fixture(tmp_path)
    _edit_pin(pin, mutate, rehash)
    with pytest.raises(ValueError, match="heldout-repos-from"):
        _run_pinned(tmp_path, raw, pin)


def test_pin_manifest_invalid_json_is_refused(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    pin.write_bytes(b"{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        _run_pinned(tmp_path, raw, pin)


def test_pin_source_heldout_file_missing_is_refused(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    (M.split_generation_dir(pin.parent, man1) / "heldout" / "go.jsonl").unlink()
    with pytest.raises(ValueError, match="source split files are missing"):
        _run_pinned(tmp_path, raw, pin)


def test_default_split_output_matches_pre_change_golden_on_fixture(tmp_path):
    """Golden hashes came from the 634cdf3 builder. This holds for this fixture only (no case variants, no repo shared
    across languages); on real data canonical keying changes train_repos/max_repo_share_of_train and cross-language
    exclusion changes train files."""
    _write_raw(tmp_path / "raw", {"python": _many_repos("p", 40, 5), "go": _many_repos("g", 30, 4)}, with_meta=True)
    man = M.run_split(raw_dir=tmp_path / "raw", split_dir=tmp_path / "split", workers=1,
                      heldout_min_bytes=1000, heldout_max_bytes=20000)
    gen = M.split_generation_dir(tmp_path / "split", man)
    assert "heldout_pin" not in man and all("heldout_pin" not in v and "heldout_near_dup_in_train" not in v
                                            and "heldout_variant_repos_list" not in v
                                            for v in man["languages"].values())
    # an unpinned build with nothing to exclude still records the (zero) exclusion marker; the golden predates it
    assert all(v["cross_language_excluded"] == {"docs": 0, "bytes": 0, "repos": 0} for v in man["languages"].values())
    assert man["totals"]["cross_language_excluded_docs"] == 0 and man["totals"]["cross_language_excluded_bytes"] == 0
    doc = json.loads(json.dumps(man))
    for v in doc["languages"].values():
        del v["cross_language_excluded"]
    del doc["totals"]["cross_language_excluded_docs"], doc["totals"]["cross_language_excluded_bytes"]
    for k in ("wall_seconds", "raw_dir", "generation_dir"):
        doc.pop(k, None)
    for v in doc["languages"].values():
        v.pop("seconds", None)
    assert hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest() == GOLDEN_MANIFEST_SHA256
    files = {str(p.relative_to(gen)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(gen.rglob("*.jsonl"))}
    assert files == GOLDEN_FILES


def test_pinned_repo_case_and_whitespace_variants_are_held_out_never_train(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    victim = man1["languages"]["python"]["heldout_repos_list"][0]
    variant = "  " + victim.upper() + " "
    assert variant != victim
    rows = _rows(raw / "python.jsonl")
    for n, r in enumerate(x for x in rows if x["repo"] == victim):
        if n % 2:
            r["repo"] = variant
    _write_rows(raw / "python.jsonl", rows)
    man2, split2 = _run_pinned(tmp_path, raw, pin)
    lang = man2["languages"]["python"]
    assert lang["heldout_repos_list"] == man1["languages"]["python"]["heldout_repos_list"]
    assert lang["heldout_variant_repos_list"] == [variant]
    ho = {r["repo"] for r in _read(split2 / "heldout" / "python.jsonl")}
    tr = {r["repo"] for r in _read(split2 / "train" / "python.jsonl")}
    assert variant in ho and victim in ho
    assert not (_canon_ids(tr) & _canon_ids(ho))
    assert lang["heldout_pin"]["repos"][victim]["docs"] == 5  # exact + variant spellings together


def test_pinned_repo_present_only_as_variant_is_found(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    victim = man1["languages"]["go"]["heldout_repos_list"][0]
    rows = _rows(raw / "go.jsonl")
    for r in rows:
        if r["repo"] == victim:
            r["repo"] = victim.upper()
    _write_rows(raw / "go.jsonl", rows)
    man2, split2 = _run_pinned(tmp_path, raw, pin)
    assert victim.upper() in {r["repo"] for r in _read(split2 / "heldout" / "go.jsonl")}
    assert victim.upper() not in {r["repo"] for r in _read(split2 / "train" / "go.jsonl")}


def test_unpinned_selection_never_splits_a_repo_across_case_variants(tmp_path):
    spec = {f"Owner{k}/Repo{k}": 3 for k in range(25)} | {f"owner{k}/repo{k} ": 3 for k in range(25)}
    man, split = _split(tmp_path, {"python": spec}, heldout_frac=0.4, heldout_min_bytes=100)
    split = M.split_generation_dir(split, man)
    ho = {r["repo"] for r in _read(split / "heldout" / "python.jsonl")}
    tr = {r["repo"] for r in _read(split / "train" / "python.jsonl")}
    assert ho and tr and not (_canon_ids(ho) & _canon_ids(tr))
    assert man["languages"]["python"].get("heldout_variant_repos_list")


def test_pin_shortfall_warns_and_strict_pin_fails(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    victim = man1["languages"]["go"]["heldout_repos_list"][0]
    seen = 0
    kept = []
    for r in _rows(raw / "go.jsonl"):
        if r["repo"] == victim:
            seen += 1
            if seen > 2:
                continue
        kept.append(r)
    _write_rows(raw / "go.jsonl", kept)
    man2, _ = _run_pinned(tmp_path, raw, pin)
    pinst = man2["languages"]["go"]["heldout_pin"]
    assert pinst["repos_with_doc_shortfall"] == 1 and pinst["source_heldout_docs_missing"] == 2
    assert pinst["repos"][victim] == {"docs": 2, "bytes": pinst["repos"][victim]["bytes"], "source_docs": 4}
    assert any("fewer held-out docs" in w for w in man2["heldout_pin"]["warnings"])
    with pytest.raises(ValueError, match="strict pin"):
        M.run_split(raw_dir=raw, split_dir=tmp_path / "strict", workers=1, heldout_repos_from=pin, strict_pin=True,
                    heldout_min_bytes=1000, heldout_max_bytes=20000)


def test_pinned_repo_fully_near_dup_removed_is_found_in_raw_but_not_after_near_dup(tmp_path):
    """A different repo carrying identical docs earlier in the file (cross-repo near-dup) removes the pinned repo's docs."""
    man1, pin, raw = _pin_fixture(tmp_path)
    victim = man1["languages"]["go"]["heldout_repos_list"][0]
    rows = _rows(raw / "go.jsonl")
    decoy = [dict(r, repo="decoy/clone", sha1="decoy-" + r["sha1"]) for r in rows if r["repo"] == victim]
    _write_rows(raw / "go.jsonl", decoy + rows)
    man2, split2 = _run_pinned(tmp_path, raw, pin)
    pinst = man2["languages"]["go"]["heldout_pin"]
    assert pinst["found"] == pinst["pinned"] and pinst["found_after_near_dup"] == pinst["pinned"] - 1
    assert pinst["repos"][victim]["docs"] == 0 and pinst["source_heldout_docs_missing"] == 4
    assert victim in man2["languages"]["go"]["heldout_repos_list"]  # the pinned set itself is unchanged
    assert not any(r["repo"] == victim for r in _read(split2 / "train" / "go.jsonl"))
    with pytest.raises(ValueError, match="strict pin"):
        M.run_split(raw_dir=raw, split_dir=tmp_path / "strict", workers=1, heldout_repos_from=pin, strict_pin=True,
                    heldout_min_bytes=1000, heldout_max_bytes=20000)


def test_heldout_near_dup_exposure_to_train_is_measured_not_dropped(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    base, _ = _run_pinned(tmp_path / "base", raw, pin)
    assert base["languages"]["python"]["heldout_near_dup_in_train"]["docs"] == 0
    victim = man1["languages"]["python"]["heldout_repos_list"][0]
    lines = _doc_text("python", victim, 0).splitlines()
    half = len(lines) // 2

    def filler(tag):
        return [f"filler_{tag}_{j} = unique_filler_value({j}, 'zzz{tag}')" for j in range(20)]

    t1 = "\n".join(lines[:half] + filler("a")) + "\n"
    t2 = "\n".join(lines[half:] + filler("b")) + "\n"
    rows = _rows(raw / "python.jsonl") + [_row("python", "extra/t1", t1, 1), _row("python", "extra/t2", t2, 2)]
    _write_rows(raw / "python.jsonl", rows)
    man2, split2 = _run_pinned(tmp_path / "exp", raw, pin)
    ex = man2["languages"]["python"]["heldout_near_dup_in_train"]
    assert ex["docs"] == 1 and ex["bytes"] > 0 and ex["heldout_docs"] == man2["languages"]["python"]["heldout_docs"]
    assert man2["heldout_pin"]["heldout_near_dup_in_train_docs"] == 1
    # measured only: the held-out set and its docs are exactly the unexposed run's
    assert man2["languages"]["python"]["heldout_docs"] == base["languages"]["python"]["heldout_docs"]
    assert man2["languages"]["python"]["heldout_repos_list"] == man1["languages"]["python"]["heldout_repos_list"]


def _tamper_and_build(split_dir, tmp_path, tok, relpath, new_bytes=None, drop_key=None):
    split_dir = Path(shutil.copytree(split_dir, tmp_path / "splitcopy"))  # the fixture is shared; never edit it
    man = json.loads((split_dir / M.SPLIT_MANIFEST_NAME).read_bytes())
    gen = M.split_generation_dir(split_dir, man)
    if new_bytes is not None:
        (gen / relpath).write_bytes(new_bytes)
    if drop_key is not None:
        # the manifest is read as-is by the builder, so edit it in place
        lang, key = drop_key
        man["languages"][lang].pop(key)
        (split_dir / M.SPLIT_MANIFEST_NAME).write_text(json.dumps(man), encoding="utf-8")
    return _shards(split_dir, tok, tmp_path / "out")


@pytest.mark.parametrize("relpath", ["train/python.jsonl", "heldout/go.jsonl", "heldout/heldout_clean.jsonl"])
def test_shards_refuse_split_files_that_differ_from_the_manifest(split_dir, tmp_path, relpath):
    tok = tiny_tokenizer_dir()
    with pytest.raises(ValueError, match="does not match the sha256"):
        _tamper_and_build(split_dir, tmp_path, tok, relpath, new_bytes=b'{"text": "tampered", "repo": "x/y"}\n')
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_shards_refuse_split_manifest_without_recorded_sha(split_dir, tmp_path):
    tok = tiny_tokenizer_dir()
    with pytest.raises(ValueError, match="records no sha256"):
        _tamper_and_build(split_dir, tmp_path, tok, "", drop_key=("python", "train_sha256"))


def test_repo_cap_applies_per_repository_identity_not_per_spelling(tmp_path):
    spec = _many_repos("p", 40, 3) | {"Org/Big": 5, "org/big ": 5}
    man, split = _split(tmp_path, {"python": spec}, heldout_frac=0.0, heldout_min_bytes=0, heldout_max_bytes=0)
    lang = man["languages"]["python"]
    assert lang["repo_cap_applied"] and lang["repo_cap_bytes"]
    split = M.split_generation_dir(split, man)
    big = [r for r in _read(split / "train" / "python.jsonl") if r["repo"].strip().casefold() == "org/big"]
    assert 0 < len(big) < 10  # each spelling alone (5 docs) is under the cap; together they are over it
    assert sum(len(r["text"].encode()) for r in big) <= lang["repo_cap_bytes"]


def test_revision_is_carried_to_train_and_heldout_rows_when_present(tmp_path):
    spec = {"python": _many_repos("p", 30, 3)}
    raw = tmp_path / "raw"
    _write_raw(raw, spec)
    rows = _read(raw / "python.jsonl")
    for i, r in enumerate(rows):
        if i % 3 == 0:
            continue  # leave some rows without a revision (older corpora) -> field omitted, build still works
        r["revision"] = "a" * 39 + str(i % 10) if i % 7 else ""  # empty string counts as absent
    (raw / "python.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
    man = M.run_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1, heldout_min_bytes=1000, heldout_max_bytes=20000)
    gen = M.split_generation_dir(tmp_path / "split", man)
    by_sha = {r["sha1"]: r.get("revision") for r in rows}
    out = _read(gen / "train" / "python.jsonl") + _read(gen / "heldout" / "python.jsonl")
    assert len(out) == len(rows)
    for r in out:
        want = by_sha[r["sha1"]] or None
        assert r.get("revision") == want
        assert ("revision" in r) == (want is not None)
    assert any("revision" in r for r in _read(gen / "train" / "python.jsonl"))
    assert any("revision" in r for r in _read(gen / "heldout" / "python.jsonl"))


def _held_and_train_canon(split, man, langs):
    held, train = {}, {}
    for lang in langs:
        for side, acc in (("heldout", held), ("train", train)):
            for r in _read(split / side / f"{lang}.jsonl"):
                acc.setdefault(lang, set()).add(_canon_ids([r["repo"]]).pop())
    return held, train


def test_unpinned_heldout_repo_never_reaches_another_languages_train(tmp_path):
    shared = {f"Shared{k}/Repo{k}": 3 for k in range(30)}
    spec = {"python": _many_repos("p", 20, 3) | shared,
            "go": _many_repos("g", 20, 3) | {k.lower() + " ": v for k, v in shared.items()}}
    man, split = _split(tmp_path, spec, heldout_frac=0.5, heldout_min_bytes=100, heldout_max_bytes=100000)
    split = M.split_generation_dir(split, man)
    held, train = _held_and_train_canon(split, man, ("python", "go"))
    all_held = set().union(*held.values())
    for lang in ("python", "go"):
        assert not (train[lang] & all_held)
    dropped = sum(man["languages"][l]["cross_language_excluded"]["docs"] for l in ("python", "go"))
    assert dropped > 0 and man["totals"]["cross_language_excluded_docs"] == dropped
    for lang in ("python", "go"):  # the exclusion never touches held-out files
        assert man["languages"][lang]["heldout_sha256"] == M.compute_file_sha256(split / "heldout" / f"{lang}.jsonl")
    # train stats and sha256 were recomputed for the rewritten files
    for lang in ("python", "go"):
        r = man["languages"][lang]
        rows = _read(split / "train" / f"{lang}.jsonl")
        assert r["train_docs"] == len(rows) and r["train_bytes"] == sum(len(x["text"].encode()) for x in rows)
        assert r["train_sha256"] == M.compute_file_sha256(split / "train" / f"{lang}.jsonl")


def test_pinned_heldout_repo_in_another_language_is_excluded_from_that_train(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    victim = man1["languages"]["python"]["heldout_repos_list"][0]
    extra = [_row("go", victim.upper(), _doc_text("go", victim, i), 900 + i) for i in range(3)]
    _write_rows(raw / "go.jsonl", _rows(raw / "go.jsonl") + extra)
    base_held = {l: man1["languages"][l]["heldout_repos_list"] for l in ("python", "go")}
    man2, split2 = _run_pinned(tmp_path, raw, pin)
    go_train = {r["repo"] for r in _read(split2 / "train" / "go.jsonl")}
    assert victim.upper() not in go_train and victim not in go_train
    assert man2["languages"]["go"]["cross_language_excluded"]["docs"] == 3
    assert man2["languages"]["python"]["cross_language_excluded"]["docs"] == 0  # recorded even when zero (pin run)
    assert {l: man2["languages"][l]["heldout_repos_list"] for l in ("python", "go")} == base_held  # held-out unchanged
    assert victim.upper() not in {r["repo"] for r in _read(split2 / "heldout" / "go.jsonl")}
    train_canon = {l: {_canon_ids([r["repo"]]).pop() for r in _read(split2 / "train" / f"{l}.jsonl")} for l in ("python", "go")}
    all_held = _canon_ids(base_held["python"]) | _canon_ids(base_held["go"])
    assert not (train_canon["python"] & all_held) and not (train_canon["go"] & all_held)


def test_pin_list_duplicate_check_uses_canonical_identity(tmp_path):
    man1, pin, raw = _pin_fixture(tmp_path)
    _edit_pin(pin, lambda d: d["languages"]["go"]["heldout_repos_list"].append(
        "  " + d["languages"]["go"]["heldout_repos_list"][0].upper()))
    with pytest.raises(ValueError, match="duplicate repos"):
        _run_pinned(tmp_path, raw, pin)


def test_unpinned_variants_over_hard_limit_are_flagged(tmp_path):
    spec = {f"Owner{k}/Repo{k}": 3 for k in range(25)} | {f"owner{k}/repo{k} ": 3 for k in range(25)}
    with pytest.warns(UserWarning, match="above the"):
        man, _ = _split(tmp_path, {"python": spec}, heldout_frac=0.4, heldout_min_bytes=100)
    sel = man["languages"]["python"]["heldout_selection"]
    assert man["languages"]["python"].get("heldout_variant_repos_list") and sel.get("over_hard_limit") is True


def _shared_repo_spec():
    shared = {f"Shared{k}/Repo{k}": 3 for k in range(30)}
    return {"python": _many_repos("p", 20, 3) | shared,
            "go": _many_repos("g", 20, 3) | {k.lower() + " ": v for k, v in shared.items()}}


def test_manifest_stats_reconcile_after_cross_language_exclusion(tmp_path):
    man, split = _split(tmp_path, _shared_repo_spec(), heldout_frac=0.5, heldout_min_bytes=100, heldout_max_bytes=100000)
    assert man["totals"]["cross_language_excluded_docs"] > 0
    for lang, r in man["languages"].items():
        x = r["cross_language_excluded"]
        assert r["docs_after_near_dup"] == r["train_docs"] + r["heldout_docs"] + r["repo_cap_truncated_docs"] + x["docs"]
        assert r["bytes_after_near_dup"] == r["train_bytes"] + r["heldout_bytes"] + r["repo_cap_truncated_bytes"] + x["bytes"]
    t = man["totals"]
    assert t["cross_language_excluded_docs"] == sum(r["cross_language_excluded"]["docs"] for r in man["languages"].values())
    assert t["cross_language_excluded_bytes"] == sum(r["cross_language_excluded"]["bytes"] for r in man["languages"].values())
    assert t["train_docs"] == sum(r["train_docs"] for r in man["languages"].values())


def test_unpinned_build_with_nothing_to_exclude_records_zero_marker(tmp_path):
    man, _ = _split(tmp_path, {"python": _many_repos("p", 20, 3), "go": _many_repos("g", 20, 3)})
    for r in man["languages"].values():
        assert r["cross_language_excluded"] == {"docs": 0, "bytes": 0, "repos": 0}
        assert r["docs_after_near_dup"] == r["train_docs"] + r["heldout_docs"] + r["repo_cap_truncated_docs"]
    assert man["totals"]["cross_language_excluded_docs"] == 0 and man["totals"]["cross_language_excluded_bytes"] == 0


def test_cross_language_exclusion_reuses_the_write_time_hash(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_raw(raw, _shared_repo_spec())
    hashed: list[str] = []
    real = M.compute_file_sha256
    monkeypatch.setattr(M, "compute_file_sha256", lambda p: hashed.append(Path(p).as_posix()) or real(p))
    split = tmp_path / "split"
    man = M._build_split(raw_dir=raw, split_dir=split, workers=1, heldout_frac=0.5,
                         heldout_min_bytes=100, heldout_max_bytes=100000)
    assert man["totals"]["cross_language_excluded_docs"] > 0
    for lang, r in man["languages"].items():
        train = split / "train" / f"{lang}.jsonl"
        assert hashed.count(train.as_posix()) == 1  # hashed once (after the initial write), never again after the rewrite
        assert r["train_sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()


def test_cross_language_exclusion_failure_removes_temp_and_keeps_train_file(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_raw(raw, _shared_repo_spec())
    real_replace = M.os.replace

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(M.os, "replace", boom)
    split = tmp_path / "split"
    with pytest.raises(OSError, match="replace failed"):
        M._build_split(raw_dir=raw, split_dir=split, workers=1, heldout_frac=0.5,
                       heldout_min_bytes=100, heldout_max_bytes=100000)
    monkeypatch.setattr(M.os, "replace", real_replace)
    assert not list((split / "train").glob("*.xlang-tmp"))


def test_cross_language_exclusion_temp_goes_through_checked_path(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_raw(raw, _shared_repo_spec())
    seen: list[tuple[str, bool]] = []
    real = M.checked_path
    monkeypatch.setattr(M, "checked_path", lambda p, for_write=False: seen.append((Path(p).name, for_write)) or real(p, for_write=for_write))
    M._build_split(raw_dir=raw, split_dir=tmp_path / "split", workers=1, heldout_frac=0.5,
                   heldout_min_bytes=100, heldout_max_bytes=100000)
    assert any(name.endswith(".xlang-tmp") and w for name, w in seen)


def test_heldout_limit_warnings_reach_the_cli_summary(tmp_path, capsys):
    raw = tmp_path / "raw"
    _write_raw(raw, {"python": {f"Owner{k}/Repo{k}": 3 for k in range(25)} | {f"owner{k}/repo{k} ": 3 for k in range(25)}})
    args = ["--stage", "split", "--raw-dir", str(raw), "--split-dir", str(tmp_path / "split"), "--workers", "1",
            "--heldout-frac", "0.4", "--heldout-min-bytes", "100"]
    with pytest.warns(UserWarning, match="above the"):
        assert M.main(args) == 0
    out = capsys.readouterr().out
    assert "HELDOUT WARNING: python: held-out is" in out and "spelling variants" in out
    assert M.heldout_limit_warnings({"languages": {"go": {"heldout_selection": {"heldout_bytes": 1, "hard_limit_bytes": 2}}}}) == []


def _stable_split_manifest(man: dict) -> dict:
    doc = json.loads(json.dumps(man))
    for k in ("wall_seconds", "raw_dir", "generation_dir"):
        doc.pop(k, None)
    for v in doc["languages"].values():
        v.pop("seconds", None)
    return doc


def test_workers_two_split_and_shards_equal_workers_one(tmp_path):
    raw = tmp_path / "raw"
    _write_raw(raw, {"python": _many_repos("py", 20, 4), "go": _many_repos("go", 18, 3), "lua": _many_repos("lua", 16, 2)})
    kw = dict(heldout_min_bytes=1000, heldout_max_bytes=20000)
    m1 = M.run_split(raw_dir=raw, split_dir=tmp_path / "s1", workers=1, **kw)
    m2 = M.run_split(raw_dir=raw, split_dir=tmp_path / "s2", workers=2, **kw)
    assert _stable_split_manifest(m1) == _stable_split_manifest(m2)
    g1, g2 = M.split_generation_dir(tmp_path / "s1", m1), M.split_generation_dir(tmp_path / "s2", m2)
    files1 = {p.relative_to(g1).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(g1.rglob("*.jsonl"))}
    files2 = {p.relative_to(g2).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(g2.rglob("*.jsonl"))}
    assert files1 == files2 and files1
    tok_dir = tiny_tokenizer_dir()
    o1, o2 = tmp_path / "o1", tmp_path / "o2"
    t1 = _shards(g1, tok_dir, o1, workers=1)
    t2 = _shards(g2, tok_dir, o2, workers=2)
    assert t1["token_counts"] == t2["token_counts"] and t1["doc_counts"] == t2["doc_counts"]
    assert [r["sha256"] for r in t1["shards"]["train_shards"]] == [r["sha256"] for r in t2["shards"]["train_shards"]]
    assert t1["shards"]["val"]["sha256"] == t2["shards"]["val"]["sha256"]
