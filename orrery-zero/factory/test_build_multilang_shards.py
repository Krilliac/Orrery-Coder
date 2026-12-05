"""Offline tests for build_multilang_shards (tiny synthetic jsonl, tiny tokenizers built in-process)."""
from __future__ import annotations

import json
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
from orrery.data_pipeline import PinnedShardLoader, verify_manifest  # noqa: E402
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
    rows = _read(split / "train" / "python.jsonl")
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
    out = _read(tmp_path / "s" / "train" / "py.jsonl")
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
    assert [row["repo"] for row in _read(tmp_path / "s" / "train" / "php.jsonl")] == ["ok"]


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
    assert (out / "val.bin").stat().st_size == man["token_counts"]["val"] * 2
    assert man["token_counts"]["val"] >= 600
    toks = _all_train_tokens(out, man)
    assert len(toks) == man["token_counts"]["train"] and int(toks.max()) < man["vocab_size"]
    assert formats.BOS_ID not in set(np.fromfile(out / "val.bin", dtype="<u2").tolist())  # no BOS anywhere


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
    assert (out / "heldout_clean.jsonl").is_file() and (out / "heldout_python.jsonl").is_file()
    assert on_disk["heldout_files_sha256"]["heldout_clean.jsonl"]
    from orrery.data_pipeline import compute_file_sha256
    assert compute_file_sha256(out / "heldout_clean.jsonl") == on_disk["heldout_files_sha256"]["heldout_clean.jsonl"]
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
    val = np.fromfile(out / "val.bin", dtype="<u2")
    vends = np.where(val == formats.EOS_ID)[0]
    val_docs = {val[(0 if i == 0 else vends[i - 1] + 1): e + 1].tobytes() for i, e in enumerate(vends)}
    assert val_docs and not (val_docs & train_docs)
    assert len(vends) == man["doc_counts"]["val_raw_docs"]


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
