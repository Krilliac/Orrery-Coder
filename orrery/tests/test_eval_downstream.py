"""Tests for the zero-shot downstream evaluation harness (``orrery/eval_downstream.py``).

The scoring tests use a fake bigram model whose log-likelihoods can be computed by hand, and a fake character
tokenizer, so they need no trained model, tokenizer or downloaded dataset.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery import eval_downstream as ed

# Fake vocabulary: 0 = <bos>/<pad>, 1 = "a", 2 = "b", 3 = "c", 4 = " ".
CHAR_IDS = {"a": 1, "b": 2, "c": 3, " ": 4}
# P(next | previous), one row per previous token (rows sum to 1).
BIGRAM = [
    [0.02, 0.90, 0.02, 0.02, 0.04],  # after <bos>
    [0.02, 0.02, 0.02, 0.02, 0.92],  # after "a"
    [0.10, 0.10, 0.10, 0.10, 0.60],  # after "b"
    [0.10, 0.10, 0.10, 0.60, 0.10],  # after "c"
    [0.04, 0.04, 0.40, 0.50, 0.02],  # after " "
]


def fake_encode(text: str) -> list[int]:
    return [CHAR_IDS.get(c.lower(), 4) for c in text]  # any other character acts as a space


class BigramModel(torch.nn.Module):
    """logits[b, t] = log P(next | input_ids[b, t]); also records the inputs it saw."""

    def __init__(self, max_len: int = 64) -> None:
        super().__init__()
        self.table = torch.tensor(BIGRAM).log()
        self.config = SimpleNamespace(max_position_embeddings=max_len)
        self.seen: list[torch.Tensor] = []
        self.anchor = torch.nn.Parameter(torch.zeros(1))  # so .to(device, dtype) has something to move

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        self.seen.append(input_ids.clone())
        return SimpleNamespace(logits=self.table.to(input_ids.device)[input_ids])


def scorer(model: BigramModel | None = None, max_len: int = 64, **kw) -> ed.Scorer:
    return ed.Scorer(model or BigramModel(max_len), bos_id=0, pad_id=0, max_len=max_len, **kw)


def mc(task: str, doc: ed.MCDoc, sc: ed.Scorer) -> dict:
    return ed.run_multiple_choice(task, [doc], fake_encode, sc)


# ---------------------------------------------------------------------------------------------------------------
# Scoring math
# ---------------------------------------------------------------------------------------------------------------
def test_loglik_matches_hand_computation():
    # <bos> a | " b": P(" "|a) * P(b|" ") = .92 * .4 ; " cc": .92 * .5 * .6
    got = scorer().score([([1], [4, 2]), ([1], [4, 3, 3])])
    assert got[0].loglik == pytest.approx(math.log(0.92 * 0.4), abs=1e-5)
    assert got[1].loglik == pytest.approx(math.log(0.92 * 0.5 * 0.6), abs=1e-5)
    assert not got[0].ctx_truncated and not got[0].cont_clipped


def test_batching_with_padding_equals_single_scoring():
    reqs = [([1], [4, 2]), ([1, 2, 3, 1, 1, 2], [4, 3, 3]), ([], [1, 4, 3])]
    single = [scorer().score([r])[0].loglik for r in reqs]
    for bs in (1, 2, 8):
        batched = scorer(batch_size=bs).score(reqs)
        assert [s.loglik for s in batched] == pytest.approx(single, abs=1e-5)
    # token budget forces one request per batch as well
    tiny_budget = scorer(batch_size=8, max_batch_tokens=1).score(reqs)
    assert [s.loglik for s in tiny_budget] == pytest.approx(single, abs=1e-5)


def test_acc_and_acc_norm_each_pick_the_right_answer():
    # " b" (1 byte): ll = ln .368 = -0.9997, per byte -0.9997.  " cc" (2 bytes): ll = ln .276 = -1.2873,
    # per byte -0.6437.  acc prefers "b", acc_norm prefers "cc": they disagree.
    sc = scorer()
    gold_b = mc("piqa", ed.MCDoc("a", ("b", "cc"), 0), sc)
    assert (gold_b["acc"], gold_b["acc_norm"]) == (1.0, 0.0)
    gold_cc = mc("piqa", ed.MCDoc("a", ("b", "cc"), 1), sc)
    assert (gold_cc["acc"], gold_cc["acc_norm"]) == (0.0, 1.0)
    assert gold_b["n"] == 1 and gold_b["requests"] == 2 and gold_b["chance_acc"] == 0.5


def test_acc_norm_divides_by_characters_not_bytes():
    # X = "cc": ll -1.2873, 2 chars = 2 bytes -> -0.6437 either way.
    # Y = "é" (one char, two bytes, token 3): ll = ln(.92 * .5) = -0.7765; per char -0.7765 (loses to X),
    # per byte -0.3882 (would beat X). lm-eval divides by len(choice) in characters, so X wins acc_norm,
    # while the raw log-likelihood (acc) prefers Y.
    enc = {"a": 1, "b": 2, "c": 3, " ": 4, "é": 3}
    res = ed.run_multiple_choice("piqa", [ed.MCDoc("a", ("cc", "é"), 0)], lambda t: [enc[c] for c in t], scorer())
    assert res["acc_norm"] == 1.0 and res["acc"] == 0.0


def test_lambada_multi_token_target_and_perplexity():
    docs = [ed.LambadaDoc("a", "cc"), ed.LambadaDoc("a", "cb")]
    res = ed.run_lambada("lambada_openai", docs, fake_encode, scorer())
    # " cc" = [4,3,3]: argmax after a is " ", after " " is c, after c is c: every token greedy.
    # " cb" = [4,3,2]: the last token is b but the argmax after c is c, so one wrong token fails the word.
    assert res["acc"] == 0.5 and res["n"] == 2
    ll1 = math.log(0.92 * 0.5 * 0.6)
    ll2 = math.log(0.92 * 0.5 * 0.1)
    assert res["mean_target_loglik"] == pytest.approx((ll1 + ll2) / 2, abs=1e-5)
    assert res["perplexity"] == pytest.approx(math.exp(-(ll1 + ll2) / 2), rel=1e-5)


def test_encode_pair_moves_trailing_whitespace_and_splits_by_context_length():
    ctx, cont = ed.encode_pair(fake_encode, "a  ", "b")
    assert ctx == [1] and cont == [4, 4, 2]
    # all trailing whitespace moves, not only spaces (the fake encoder maps "\n" to the space token)
    ctx, cont = ed.encode_pair(fake_encode, "a \n", "b")
    assert ctx == [1] and cont == [4, 4, 2]
    ctx, cont = ed.encode_pair(fake_encode, "ab", " c")
    assert ctx == [1, 2] and cont == [4, 3]


# ---------------------------------------------------------------------------------------------------------------
# Truncation
# ---------------------------------------------------------------------------------------------------------------
def test_build_request_ids_left_truncates_context_and_keeps_bos():
    ids, cont, trunc, clip = ed.build_request_ids(list(range(1, 11)), [4, 2], bos_id=0, max_len=6)
    assert (trunc, clip) == (True, False)
    assert ids == [0, 7, 8, 9, 10, 4]  # bos + the 4 newest context tokens + all but the last continuation token
    assert cont == [4, 2] and len(ids) == 6


def test_build_request_ids_exact_fit_is_not_truncated():
    ids, cont, trunc, clip = ed.build_request_ids([1, 2, 3, 1], [4, 2], bos_id=0, max_len=6)
    assert (trunc, clip) == (False, False) and ids == [0, 1, 2, 3, 1, 4]


def test_build_request_ids_clips_a_continuation_longer_than_the_window():
    ids, cont, trunc, clip = ed.build_request_ids([1, 2], [1, 2, 3, 1, 2, 3, 1], bos_id=0, max_len=4)
    assert (trunc, clip) == (True, True)
    assert cont == [1, 2, 3, 1] and ids == [0, 1, 2, 3]


def test_truncated_requests_are_counted_and_still_scored_exactly():
    model = BigramModel(max_len=8)
    sc = scorer(model, max_len=8)
    long_ctx = "abcabcabcabcabcabca"  # 19 tokens, far over the window of 8
    res = mc("hellaswag", ed.MCDoc(long_ctx, ("b", "cc"), 0), sc)
    assert res["truncated_requests"] == 2 and res["clipped_continuations"] == 0
    assert max(x.shape[1] for x in model.seen) <= 8
    # a bigram model only sees the previous token, so truncation must not change the log-likelihood
    short = scorer(max_len=64).score([(fake_encode("a"), [4, 2])])[0].loglik
    long = sc.score([(fake_encode(long_ctx), [4, 2])])[0]
    assert long.ctx_truncated
    # the last context token is "a" in both, so the likelihoods agree exactly
    assert long.loglik == pytest.approx(short, abs=1e-5)
    untouched = mc("hellaswag", ed.MCDoc("a", ("b", "cc"), 0), sc)
    assert untouched["truncated_requests"] == 0


@pytest.mark.parametrize("kind", ["file_sep", "file_sep-literal"])
def test_file_headers_and_joint_token_boundaries_survive_tight_windows(kind):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from orrery import formats
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    # Force one merge across the path/body boundary and another across the context/target boundary.
    specials = ["<pad>", "<bos>", "<eos>", "<unk>", formats.FILE_SEP]
    merges = [("Ċ", "a"), ("s", "Ġ"), ("sĠ", "x")]
    symbols = specials + sorted(pre_tokenizers.ByteLevel.alphabet()) + [left + right for left, right in merges]
    vocab = {token: index for index, token in enumerate(symbols)}
    backend = Tokenizer(models.BPE(vocab, merges, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", bos_token="<bos>",
                                  eos_token="<eos>", unk_token="<unk>", additional_special_tokens=[formats.FILE_SEP])
    sep = vocab[formats.FILE_SEP] if kind == "file_sep" else None
    path = "task.txt"
    encode = ed.make_encoder(tok, (sep, kind), path)
    header = shard_prompt_tokens(tok, path, "a", sep)
    assert header[-1] == vocab["Ċa"]
    context = "a" + "z" * 32 + "s"
    targets = [vocab["sĠx"], vocab["!"]]
    seen = []

    def model(input_ids):
        seen.append(input_ids[0].tolist())
        logits = torch.zeros((*input_ids.shape, len(tok)))
        for offset, target in enumerate(reversed(targets), 1):
            logits[:, -offset, target] = 20.0
        return SimpleNamespace(logits=logits)

    sc = ed.Scorer(model, sep, tok.pad_token_id, len(header) + len(targets))
    result = ed.run_lambada("lambada_openai", [ed.LambadaDoc(context, "x!")], encode, sc)
    assert seen == [header + [vocab["z"], targets[0]]]
    assert result["acc"] == 1.0 and result["truncated_requests"] == 1 and result["clipped_continuations"] == 0

    request = ed.encode_pair(encode, context, " x!")
    assert isinstance(request, ed.FileRequest)
    assert request.continuation == targets
    ids, cont, truncated, clipped = ed.build_request_ids(request.context, request.continuation, sep, len(header),
                                                        header_tokens=request.header_tokens)
    assert (ids, cont, truncated, clipped) == (header, targets[:1], True, True)
    with pytest.raises(ValueError, match="cannot fit.*file header and score a target"):
        ed.Scorer(model, sep, tok.pad_token_id, len(header) - 1).score([request])
    with pytest.raises(ValueError, match="overlaps the mandatory file header"):
        ed.encode_pair(encode, "", "a")


# ---------------------------------------------------------------------------------------------------------------
# Task preprocessing
# ---------------------------------------------------------------------------------------------------------------
def test_hellaswag_preprocessing():
    assert ed.hellaswag_preprocess("  A man [header] plays [title] the  drums [step] now. ") == "A man plays. the drums now."
    doc = ed.hellaswag_doc(
        {
            "activity_label": "Roof shingle removal",
            "ctx_a": "A man is sitting on a roof.",
            "ctx_b": "he",
            "endings": ["is using wrap [substeps] to wrap skis.", "starts pulling up roofing."],
            "label": "1",
        }
    )
    assert doc.context == "Roof shingle removal: A man is sitting on a roof. He"
    assert doc.choices == ("is using wrap to wrap skis.", "starts pulling up roofing.")
    assert doc.gold == 1


def test_arc_piqa_lambada_docs():
    arc = ed.arc_doc({"question": "Q?", "choices": {"text": ["x", "y"], "label": ["1", "2"]}, "answerKey": "2"})
    assert arc == ed.MCDoc("Question: Q?\nAnswer:", ("x", "y"), 1)
    assert ed.arc_doc({"question": "Q?", "choices": {"text": ["x"], "label": ["A"]}, "answerKey": "Z"}) is None
    assert ed.piqa_doc({"goal": "G", "sol1": "s1", "sol2": "s2", "label": 1}) == ed.MCDoc("Question: G\nAnswer:", ("s1", "s2"), 1)
    assert ed.lambada_doc({"text": "one two three"}) == ed.LambadaDoc("one two", "three")
    assert ed.lambada_doc({"text": "one two three\n"}) == ed.LambadaDoc("one two", "three\n")  # no strip, as lm-eval


# ---------------------------------------------------------------------------------------------------------------
# Output schema (tiny synthetic dataset directory + fake model)
# ---------------------------------------------------------------------------------------------------------------
def _write_parquet(path: Path, rows: list[dict]) -> str:
    pa = pytest.importorskip("pyarrow", reason="synthetic parquet fixtures need the optional data dependency")
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_data_dir(root: Path) -> Path:
    rows = {
        "hellaswag": [{"activity_label": "a", "ctx_a": "a b", "ctx_b": "c", "endings": ["b", "cc", "a", "c"], "label": "1"}] * 3,
        "arc_easy": [{"id": "x", "question": "a", "choices": {"text": ["b", "c"], "label": ["A", "B"]}, "answerKey": "B"}] * 3,
        "arc_challenge": [{"id": "x", "question": "a", "choices": {"text": ["b", "c"], "label": ["A", "B"]}, "answerKey": "A"}] * 3,
        "piqa": [{"goal": "a", "sol1": "b", "sol2": "cc", "label": 0}] * 3,
        "lambada_openai": [{"text": "a b a cc"}] * 3,
    }
    manifest = {}
    for task, rel in ed.DATASET_FILES.items():
        digest = _write_parquet(root / rel, rows[task])
        manifest[task] = {
            "repo": f"fake/{task}",
            "revision": "0" * 40,
            "files": [{"file": Path(rel).relative_to(task).as_posix(), "size": 1, "sha256": digest}],
        }
    (root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_padding_invariance_with_a_real_small_model():
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.tests.test_orrery import small_config

    torch.manual_seed(0)
    model = OrreryForCausalLM(small_config(vocab_size=64, max_position_embeddings=64)).eval()
    rng = torch.Generator().manual_seed(1)
    reqs = []
    for n_ctx, n_cont in [(3, 2), (17, 4), (9, 1), (30, 5), (1, 3)]:
        ctx = torch.randint(4, 64, (n_ctx,), generator=rng).tolist()
        cont = torch.randint(4, 64, (n_cont,), generator=rng).tolist()
        reqs.append((ctx, cont))
    sc = lambda **kw: ed.Scorer(model, bos_id=1, pad_id=0, max_len=64, **kw)  # noqa: E731
    single = [sc(batch_size=1).score([r])[0].loglik for r in reqs]
    batched = [s.loglik for s in sc(batch_size=8).score(reqs)]
    assert batched == pytest.approx(single, abs=1e-4)


def fake_tokenizer() -> SimpleNamespace:
    return SimpleNamespace(bos_token_id=0, pad_token_id=0)


def test_evaluate_json_schema_and_determinism(tmp_path):
    data = make_data_dir(tmp_path / "evals")
    identity = {"kind": "release", "path": "fake", "step": 7, "tokens": 700}
    kw = dict(limit=2, encode=fake_encode)
    first = ed.evaluate(BigramModel(), dict(identity), fake_tokenizer(), list(ed.ALL_TASKS), data, **kw)
    second = ed.evaluate(BigramModel(), dict(identity), fake_tokenizer(), list(ed.ALL_TASKS), data, **kw)
    assert first == second  # deterministic
    json.loads(json.dumps(first))  # serialisable
    assert first["schema_version"] == ed.SCHEMA_VERSION
    assert first["model"] == identity
    assert set(first) == {"schema_version", "model", "eval", "datasets", "tasks"}
    assert set(first["eval"]) >= {"limit", "max_seq_len", "device", "dtype", "batch_size", "bos_prepended", "truncation_keeps_bos", "acc_norm_rule", "num_recursions", "harness_git_revision"}
    assert first["eval"]["acc_norm_rule"] == "chars_no_delimiter (lm-eval)" and first["eval"]["truncation_keeps_bos"] is True
    rev = first["eval"]["harness_git_revision"]
    assert rev is None or (len(rev.split("-")[0]) == 40 and rev[40:] in ("", "-dirty"))
    assert first["eval"]["limit"] == 2 and first["eval"]["max_seq_len"] == 64
    assert list(first["tasks"]) == list(ed.ALL_TASKS)
    for task in ed.MC_TASKS:
        r = first["tasks"][task]
        assert set(r) >= {"n", "acc", "acc_stderr", "acc_norm", "acc_norm_stderr", "chance_acc", "truncated_requests"}
        assert r["n"] == 2
    assert set(first["tasks"]["lambada_openai"]) >= {"n", "acc", "perplexity", "truncated_requests"}
    for task in ed.ALL_TASKS:
        d = first["datasets"][task]
        assert d["revision"] == "0" * 40 and d["repo"] == f"fake/{task}" and len(d["sha256"]) == 64
    assert "lambada_openai" in ed.format_table(first)


@pytest.mark.parametrize("kind", ["file_sep", "file_sep-literal"])
def test_evaluate_encodes_file_formatted_likelihood_inputs(tmp_path, kind):
    from orrery import code_tokenizer, formats
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["a b cc"], vocab_size=400)
    sep = tok.get_vocab()[formats.FILE_SEP] if kind == "file_sep" else None
    data = make_data_dir(tmp_path / "evals")
    seen = []

    class Model(torch.nn.Module):
        config = SimpleNamespace(max_position_embeddings=128, document_start={"id": sep, "kind": kind})

        def forward(self, input_ids):
            seen.append(input_ids[0].tolist())
            return SimpleNamespace(logits=torch.zeros((*input_ids.shape, len(tok))))

    result = ed.evaluate(Model(), {}, tok, ["piqa"], data, limit=1, batch_size=1)
    expected = [shard_prompt_tokens(tok, "piqa.txt", f"Question: a\nAnswer: {choice}", sep)[:-1]
                for choice in ("b", "cc")]
    assert sorted(seen) == sorted(expected)
    assert result["eval"]["doc_start_kind"] == kind
    assert result["eval"]["bos_prepended"] is False


def test_evaluate_rejects_a_dataset_whose_hash_changed(tmp_path):
    data = make_data_dir(tmp_path / "evals")
    target = data / ed.DATASET_FILES["piqa"]
    target.write_bytes(target.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="sha256"):
        ed.evaluate(BigramModel(), {}, fake_tokenizer(), ["piqa"], data, encode=fake_encode)


def test_evaluate_reports_a_missing_dataset(tmp_path):
    data = make_data_dir(tmp_path / "evals")
    (data / ed.DATASET_FILES["piqa"]).unlink()
    with pytest.raises(FileNotFoundError):
        ed.evaluate(BigramModel(), {}, fake_tokenizer(), ["piqa"], data, encode=fake_encode)


@pytest.mark.parametrize("use_engram,mode", [(True, "cpu"), (False, "off")])
def test_evaluate_delegates_placement_without_direct_cuda_move(tmp_path, monkeypatch, use_engram, mode):
    """Exercise the placement contract with CPU fakes; no CUDA execution occurs."""
    from orrery import train_lm

    casts, placements = [], []

    class RecordingModel:
        config = SimpleNamespace(max_position_embeddings=64, use_engram=use_engram)

        def to(self, *args, **kwargs):
            assert not args, "evaluation must delegate device movement to the CPU-Engram-aware helper"
            casts.append(kwargs)
            return self

    model = RecordingModel()
    monkeypatch.setattr(train_lm, "place_model_on_device", lambda m, device, engram_mode: placements.append((m, str(device), engram_mode)))
    monkeypatch.setattr(ed, "resolve_datasets", lambda *args: ({"piqa": tmp_path}, {}))
    monkeypatch.setattr(ed, "load_task_docs", lambda *args: [])
    monkeypatch.setattr(ed, "run_task", lambda *args: {"n": 0})
    ed.evaluate(model, {}, fake_tokenizer(), ["piqa"], tmp_path, device="cuda", encode=fake_encode)
    assert casts == [{"dtype": torch.float32}]
    assert placements == [(model, "cuda", mode)]


def test_missing_manifest_is_named_before_any_model_load(tmp_path, monkeypatch):
    empty = tmp_path / "no_evals"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="ORRERY_EVAL_DATA"):
        ed.resolve_datasets(empty, ["piqa"])

    def _no_load(*a, **k):
        raise AssertionError("model loaded before the data dir was checked")

    monkeypatch.setattr(ed, "load_model", _no_load)
    with pytest.raises(SystemExit):
        ed.main(["--release", str(tmp_path), "--tokenizer-dir", str(tmp_path), "--data-dir", str(empty)])


@pytest.mark.parametrize("record,expected", [({"hidden_size": 64, "engram_num_buckets": 17}, {"hidden_size": 64, "engram_num_buckets": 17}),
                                           ({"__recorded__": False}, {"hidden_size": 99})])
def test_state_loader_prefers_complete_current_model_config(tmp_path, monkeypatch, record, expected):
    from orrery import checkpointing, configuration_orrery, modeling_orrery

    captured = {}
    payload = {"model_state_dict": {}, "step": 1, "tokens_seen": 7,
               "extra": {"run_config": {"model_config": record, "architecture": {"hidden_size": 99}}}}

    class FakeModel:
        def __init__(self, config): captured["config"] = config
        def eval(self): return self

    monkeypatch.setattr(checkpointing, "load_state_file", lambda *args, **kwargs: payload)
    monkeypatch.setattr(checkpointing, "load_clean_model_state_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(configuration_orrery, "OrreryConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(modeling_orrery, "OrreryForCausalLM", FakeModel)
    if "__recorded__" in record:
        with pytest.warns(UserWarning, match="not the state's full recorded model_config"):
            _, identity = ed.load_model(None, tmp_path / "synthetic_state.pt", None)
        assert identity["config_complete"] is False
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, identity = ed.load_model(None, tmp_path / "synthetic_state.pt", None)
        assert identity["config_complete"] is True
    assert captured["config"] == expected
    assert identity["config_source"] == ("state extra.run_config.model_config" if "__recorded__" not in record
                                         else "state extra.run_config.architecture")


# ---------------------------------------------------------------------------------------------------------------
# Smoke test against the real tiny run (skipped when the files are absent)
# ---------------------------------------------------------------------------------------------------------------
# Set ORRERY_SMOKE_RELEASE (release dir) and ORRERY_SMOKE_TOKENIZER (tokenizer dir); optionally
# ORRERY_SMOKE_STATE (training state .pt) and ORRERY_EVAL_DATA (datasets dir, see ed.DEFAULT_DATA_DIR).
SMOKE_RELEASE = Path(os.environ["ORRERY_SMOKE_RELEASE"]) if os.environ.get("ORRERY_SMOKE_RELEASE") else None
SMOKE_STATE = Path(os.environ["ORRERY_SMOKE_STATE"]) if os.environ.get("ORRERY_SMOKE_STATE") else None
SMOKE_TOKENIZER = Path(os.environ["ORRERY_SMOKE_TOKENIZER"]) if os.environ.get("ORRERY_SMOKE_TOKENIZER") else None


def _data_ready() -> bool:
    return (ed.DEFAULT_DATA_DIR / "MANIFEST.json").is_file() and all(
        (ed.DEFAULT_DATA_DIR / rel).is_file() for rel in ed.DATASET_FILES.values()
    )


def _smoke_ready() -> bool:
    return (
        SMOKE_RELEASE is not None
        and (SMOKE_RELEASE / "model.safetensors").is_file()
        and SMOKE_TOKENIZER is not None
        and (SMOKE_TOKENIZER / "tokenizer.json").is_file()
        and _data_ready()
    )


@pytest.mark.skipif(not _smoke_ready(), reason="tiny smoke release, tokenizer or eval datasets not present")
def test_smoke_release_cpu_limit_20(tmp_path):
    out = tmp_path / "eval.json"
    rc = ed.main(
        [
            "--release", str(SMOKE_RELEASE),
            "--tokenizer-dir", str(SMOKE_TOKENIZER),
            "--limit", "20", "--device", "cpu", "--max-seq-len", "128",
            "--out", str(out),
        ]
    )
    assert rc == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert list(result["tasks"]) == list(ed.ALL_TASKS)
    for task, r in result["tasks"].items():
        assert r["n"] == 20
        assert 0.0 <= r["acc"] <= 1.0
    assert result["tasks"]["lambada_openai"]["perplexity"] > 1.0
    assert result["model"]["kind"] == "release" and result["eval"]["device"] == "cpu"
    assert all(len(d["revision"]) == 40 for d in result["datasets"].values())


@pytest.mark.skipif(
    not (_smoke_ready() and SMOKE_STATE is not None and SMOKE_STATE.is_file()), reason="smoke training state not present"
)
def test_smoke_state_matches_release_loader_shape(tmp_path):
    out = tmp_path / "eval_state.json"
    rc = ed.main(
        [
            "--state", str(SMOKE_STATE),
            "--tokenizer-dir", str(SMOKE_TOKENIZER),
            "--tasks", "piqa,lambada_openai", "--limit", "5", "--device", "cpu", "--max-seq-len", "128",
            "--out", str(out),
        ]
    )
    assert rc == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["model"]["kind"] == "state" and isinstance(result["model"]["step"], int)
    assert result["model"]["tokens"] > 0


# ---------------------------------------------------------------------------------------------------------------
# API-audit regressions (evalpy lane)
# ---------------------------------------------------------------------------------------------------------------
class NanModel(BigramModel):
    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        out = super().forward(input_ids)
        return SimpleNamespace(logits=torch.full_like(out.logits, float("nan")))


def test_nan_logliks_raise_instead_of_scoring_choice_zero():
    sc = scorer(NanModel())
    with pytest.raises(ed.NonFiniteScoreError, match="non-finite"):
        mc("piqa", ed.MCDoc("a", ("b", "cc"), 0), sc)
    with pytest.raises(ed.NonFiniteScoreError):
        ed.run_lambada("lambada_openai", [ed.LambadaDoc("a", "b")], fake_encode, sc)


def _state_payload(**extra):
    payload = {"model_state_dict": {}, "step": 1, "tokens_seen": 7,
               "extra": {"run_config": {"model_config": {"hidden_size": 64, "rope_theta": 10.0},
                                        "architecture": {"hidden_size": 64}}}}
    payload.update(extra)
    return payload


def _patch_state_loader(monkeypatch, payload, seen, config_from_pretrained=None):
    from orrery import checkpointing, configuration_orrery, modeling_orrery

    class FakeModel:
        def __init__(self, config): pass
        def eval(self): return self

    class FakeConfig(SimpleNamespace):
        @staticmethod
        def from_pretrained(path, **kwargs):
            return config_from_pretrained

    def fake_load(path, **kwargs):
        seen.append(kwargs)
        return payload

    monkeypatch.setattr(checkpointing, "load_state_file", fake_load)
    monkeypatch.setattr(checkpointing, "load_clean_model_state_dict", lambda *a, **k: None)
    monkeypatch.setattr(configuration_orrery, "OrreryConfig", FakeConfig)
    monkeypatch.setattr(modeling_orrery, "OrreryForCausalLM", FakeModel)


def test_state_load_is_memory_mapped_and_complete_config_is_flagged_complete(tmp_path, monkeypatch, recwarn):
    seen: list = []
    _patch_state_loader(monkeypatch, _state_payload(), seen)
    _, identity = ed.load_model(None, tmp_path / "s.pt", None)
    assert seen == [{"mmap": True}]
    assert identity["config_complete"] is True
    assert not [w for w in recwarn if "full recorded model_config" in str(w.message)]


def test_legacy_architecture_fallback_is_flagged_incomplete_with_a_warning(tmp_path, monkeypatch):
    payload = _state_payload()
    payload["extra"]["run_config"]["model_config"] = {"__recorded__": False}
    _patch_state_loader(monkeypatch, payload, [])
    with pytest.warns(UserWarning, match="full recorded model_config"):
        _, identity = ed.load_model(None, tmp_path / "s.pt", None)
    assert identity["config_complete"] is False


def test_config_dir_override_that_differs_from_the_recorded_config_is_reported(tmp_path, monkeypatch):
    other = SimpleNamespace(hidden_size=64, rope_theta=500000.0)
    _patch_state_loader(monkeypatch, _state_payload(), [], config_from_pretrained=other)
    with pytest.warns(UserWarning, match="rope_theta"):
        _, identity = ed.load_model(None, tmp_path / "s.pt", tmp_path)
    assert identity["config_complete"] is False
    assert identity["config_dir_differs_from_recorded"] == ["rope_theta"]


def _write_tokenizer(directory: Path, vocab: dict[str, int]) -> Path:
    from tokenizers import Tokenizer, models

    directory.mkdir(parents=True, exist_ok=True)
    Tokenizer(models.WordLevel(vocab, unk_token="<unk>")).save(str(directory / "tokenizer.json"))
    return directory


def test_bind_tokenizer_accepts_the_recorded_hash_and_refuses_a_different_tokenizer(tmp_path):
    good = _write_tokenizer(tmp_path / "good", {"<unk>": 0, "a": 1})
    bad = _write_tokenizer(tmp_path / "bad", {"<unk>": 0, "b": 1})
    recorded = hashlib.sha256((good / "tokenizer.json").read_bytes()).hexdigest()
    identity = {"kind": "state", "tokenizer_sha256": recorded}
    ed.bind_tokenizer(identity, SimpleNamespace(), good)
    assert identity["tokenizer_match"] is True and identity["tokenizer_json_sha256"] == recorded
    identity = {"kind": "state", "tokenizer_sha256": recorded}
    with pytest.raises(ed.TokenizerMismatchError, match="tokenizer mismatch"):
        ed.bind_tokenizer(identity, SimpleNamespace(), bad)
    ed.bind_tokenizer(identity, SimpleNamespace(), bad, allow_mismatch=True)
    assert identity["tokenizer_match"] is False


def test_bind_tokenizer_checks_a_release_against_its_own_tokenizer_json(tmp_path):
    release = _write_tokenizer(tmp_path / "release", {"<unk>": 0, "a": 1})
    other = _write_tokenizer(tmp_path / "other", {"<unk>": 0, "z": 1})
    identity = {"kind": "release", "path": str(release)}
    ed.bind_tokenizer(identity, SimpleNamespace(), release)
    assert identity["tokenizer_match"] is True
    with pytest.raises(ed.TokenizerMismatchError):
        ed.bind_tokenizer({"kind": "release", "path": str(release)}, SimpleNamespace(), other)
    unknown = {"kind": "state", "tokenizer_sha256": None}
    ed.bind_tokenizer(unknown, SimpleNamespace(), other)
    assert unknown["tokenizer_match"] is None


def test_main_refuses_a_mismatched_tokenizer_before_evaluating(tmp_path, monkeypatch):
    data = make_data_dir(tmp_path / "evals")
    bad = _write_tokenizer(tmp_path / "bad", {"<unk>": 0, "b": 1})
    identity = {"kind": "state", "path": "s.pt", "tokenizer_sha256": "0" * 64}
    monkeypatch.setattr(ed, "load_model", lambda *a: (BigramModel(), dict(identity)))
    monkeypatch.setattr(ed, "load_tokenizer", lambda d: SimpleNamespace())

    def _no_eval(*a, **k):
        raise AssertionError("evaluated with the wrong tokenizer")

    monkeypatch.setattr(ed, "evaluate", _no_eval)
    argv = ["--state", str(tmp_path / "s.pt"), "--tokenizer-dir", str(bad), "--data-dir", str(data), "--device", "cpu"]
    with pytest.raises(SystemExit):
        ed.main(argv)
    captured = {}
    monkeypatch.setattr(ed, "evaluate", lambda model, ident, *a, **k: captured.setdefault("identity", ident) and {"tasks": {}})
    monkeypatch.setattr(ed, "format_table", lambda result: "")
    assert ed.main(argv + ["--allow-tokenizer-mismatch"]) == 0
    assert captured["identity"]["tokenizer_match"] is False
