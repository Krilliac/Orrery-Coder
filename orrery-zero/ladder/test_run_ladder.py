"""CPU tests for the ladder runner: tiny model, tiny synthetic shards, the real tokenizer (skipped when absent)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402

TOKENIZER_DIR = L.DEFAULT_TOKENIZER_DIR
needs_tok = pytest.mark.skipif(not (TOKENIZER_DIR / "tokenizer.json").is_file(), reason="tok32k_code_v2 not available")

SEQ = 64
BATCH = 2
TINY_OVERRIDES = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_trunk_layers": 2,
    "trunk_layer_types": ["gqa", "gqa"],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "deltanet_heads": 4,
    "deltanet_head_dim": 16,
    "max_position_embeddings": 128,
}


# --------------------------------------------------------------------------------------------------------------
# synthetic data
# --------------------------------------------------------------------------------------------------------------
def _write_tokens(path: Path, n_docs: int, doc_len: int, seed: int) -> int:
    rng = np.random.RandomState(seed)
    parts = []
    for _ in range(n_docs):
        body = rng.randint(40, 32768, size=doc_len - 2).astype("<u2")
        parts.append(np.concatenate([np.array([1], "<u2"), body, np.array([2], "<u2")]))
    arr = np.concatenate(parts).astype("<u2")
    arr.tofile(path)
    return int(arr.size)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_data_dir(root: Path) -> Path:
    from orrery.data_pipeline import compute_tokenizer_sha256

    d = root / "shards"
    d.mkdir()
    n_val = _write_tokens(d / "val.bin", 12, 300, seed=1)
    n_tr = _write_tokens(d / "train_000.bin", 30, 300, seed=2)
    manifest = {
        "format_version": 2,
        "dtype": "uint16",
        "dataset": "synthetic",
        "tokenizer_json_sha256": compute_tokenizer_sha256(TOKENIZER_DIR),
        "vocab_size": 32768,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 12], "train": [12, 42]},
        "token_counts": {"val": n_val, "train": n_tr},
        "complete": True,
        "shards": {
            "val": {"filename": "val.bin", "num_tokens": n_val, "num_bytes": 2 * n_val, "sha256": _sha(d / "val.bin")},
            "train_shards": [
                {
                    "filename": "train_000.bin",
                    "num_tokens": n_tr,
                    "num_bytes": 2 * n_tr,
                    "sha256": _sha(d / "train_000.bin"),
                    "doc_range": [12, 42],
                }
            ],
        },
    }
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    code = "def f(a, b):\n    total = a + b\n    return total * 2\n\n" * 40
    with (d / "heldout_repo_split.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(2):
            fh.write(json.dumps({"id": f"doc{i}", "text": code + f"# doc {i}\n"}) + "\n")
    return d


def tiny_rungs_doc(extra_run: dict | None = None) -> dict:
    run = {
        "preset": "zero-core-smoke-60m",
        "config_overrides": dict(TINY_OVERRIDES),
        "seq_len": SEQ,
        "batch_size": BATCH,
        "grad_accum": 1,
        "tokens": SEQ * BATCH * 12,  # 12 steps
        "compile_mode": "none",
        "tf32": False,
        "attn_backend": "auto",
        "warmup_steps": 2,
        "eval_points": 2,
        "val_tokens": 2000,
        "val_tokens_mid": 500,
        "heldout_docs_mid": 1,
    }
    run.update(extra_run or {})
    return {
        "schema": L.RUNGS_SCHEMA,
        "baseline": "A",
        "defaults": {"seeds": [1]},
        "rungs": [{"id": "A", "kind": "quality", "run": run}],
    }


def cli(tmp_path: Path, rungs_doc: dict, data_dir: Path, out_dir: Path, *extra: str) -> int:
    rungs = tmp_path / "rungs.json"
    rungs.write_text(json.dumps(rungs_doc), encoding="utf-8")
    return L.main(
        [
            "--rungs", str(rungs),
            "--out-dir", str(out_dir),
            "--data-dir", str(data_dir),
            "--tokenizer-dir", str(TOKENIZER_DIR),
            "--device", "cpu",
            *extra,
        ]
    )


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    if not (TOKENIZER_DIR / "tokenizer.json").is_file():
        pytest.skip("tok32k_code_v2 not available")
    return make_data_dir(tmp_path_factory.mktemp("ladder_data"))


@pytest.fixture(scope="module")
def e2e(tmp_path_factory, data_dir):
    """One real end-to-end run (seed 1) shared by several assertions."""
    tmp = tmp_path_factory.mktemp("ladder_e2e")
    out = tmp / "runs"
    rc = cli(tmp, tiny_rungs_doc(), data_dir, out)
    assert rc == 0
    path = L.receipt_path(out, "A", 1)
    return SimpleNamespace(tmp=tmp, out=out, path=path, rec=json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------------------------------------------
# end to end, resume, determinism
# --------------------------------------------------------------------------------------------------------------
@needs_tok
def test_end_to_end_writes_measured_receipt(e2e):
    rec = e2e.rec
    assert e2e.path.name == "A__s1.json"
    assert rec["status"] == "MEASURED" and rec["error"] is None
    for key in ("spec", "spec_hash", "data", "env", "git", "model", "train", "curve", "final"):
        assert key in rec, key
    spec = rec["spec"]
    for key in ("rung", "preset", "config_overrides", "loader_opts", "muon_lr", "adam_lr", "weight_decay", "seq_len",
                "batch_size", "grad_accum", "tokens", "seed", "compile_mode", "tf32", "attn_backend"):
        assert key in spec, key
    assert spec["seed"] == 1 and spec["loader_opts"]["doc_shuffle"] is False
    m, t = rec["model"], rec["train"]
    assert 0 < m["params_non_embedding"] < m["params_total"]
    assert m["params_total"] - m["params_non_embedding"] == m["params_embedding"] == 32768 * 64
    assert t["steps"] == 12 and t["tokens"] == 12 * SEQ * BATCH and t["tokens_per_step"] == SEQ * BATCH
    assert t["warmup_steps"] == 2 and t["steady_steps"] == 10
    assert t["warm_tok_s"] > 0 and t["compile_seconds_est"] >= 0 and t["wall_seconds"] >= t["train_seconds_total"] + t["eval_seconds"]
    assert t["compiled"] is False and t["peak_vram_alloc_mb"] is None  # CPU
    assert isinstance(t["resolved_deltanet_backends"], dict)
    env = rec["env"]
    assert env["torch"] == torch.__version__ and "triton" in env and "fla" in env and "runner_sha256" in env
    assert set(rec["git"]) >= {"commit", "dirty", "diff_stat", "untracked_files"}
    assert rec["git"]["commit"] is None or len(rec["git"]["commit"]) == 40
    assert isinstance(rec["git"]["dirty"], (bool, type(None)))


@needs_tok
def test_curve_has_mid_and_final_points_and_final_metrics(e2e):
    curve = e2e.rec["curve"]
    assert [p["step"] for p in curve] == [4, 8, 12]  # 12 * 1/3, 12 * 2/3, end
    assert [p["full"] for p in curve] == [False, False, True]
    fin = e2e.rec["final"]
    for key in ("val_bpb", "val_ce_nats", "val_tokens_scored", "unigram_ce_nats", "unigram_bpb", "train_ce_last50",
                "heldout_primary_bpb", "gap_val_minus_train_ce"):
        assert math.isfinite(fin[key]), key
    assert fin["val_tokens_scored"] >= 2000 and fin["train_ce_window"] == 12
    assert fin["heldout_primary_name"] == "repo_split" and set(fin["heldout"]) == {"repo_split"}
    # the in-sample unigram floor of ~2000 random tokens is far below the uniform CE ln(32768)
    assert 0 < fin["unigram_ce_nats"] < math.log(32768)
    assert fin["gap_val_minus_train_ce"] == pytest.approx(fin["val_ce_nats"] - fin["train_ce_last50"])


@needs_tok
def test_eval_window_equals_trained_seq_len(e2e):
    fin = e2e.rec["final"]
    ho = fin["heldout"]["repo_split"]
    assert ho["max_seq_len"] == SEQ and ho["max_input_len_used"] == SEQ and ho["window_clamped"] is False
    assert fin["eval_window"] == SEQ and fin["heldout_window_ok"] is True
    for point in e2e.rec["curve"]:
        assert point["window"] == SEQ
        assert all(v["max_input_len_used"] == SEQ for v in point["heldout"].values())
    assert e2e.rec["curve"][-1]["val_windows"] * SEQ <= 12 * 300  # windows come from the val shard, seq_len wide


@needs_tok
def test_reinvoking_skips_a_measured_receipt(e2e, data_dir, monkeypatch, capsys):
    before = e2e.path.read_bytes()
    monkeypatch.setattr(L, "DataContext", lambda *a, **k: pytest.fail("a MEASURED run must be skipped before any data load"))
    rc = cli(e2e.tmp, tiny_rungs_doc(), data_dir, e2e.out)
    assert rc == 0
    assert "1 already MEASURED (skipped), 0 to run" in capsys.readouterr().out
    assert e2e.path.read_bytes() == before
    rc = cli(e2e.tmp, tiny_rungs_doc(), data_dir, e2e.out, "--list")
    assert rc == 0 and "MEASURED" in capsys.readouterr().out


@needs_tok
def test_changed_spec_makes_the_receipt_stale_and_blocks_reuse(e2e, data_dir, capsys):
    changed = tiny_rungs_doc({"muon_lr": 0.0031})
    rc = cli(e2e.tmp, changed, data_dir, e2e.out)
    assert rc == 2
    assert "STALE" in capsys.readouterr().err
    assert json.loads(e2e.path.read_text(encoding="utf-8"))["spec"]["muon_lr"] == 2e-3


@needs_tok
def test_same_seed_reproduces_and_a_different_seed_gives_a_different_run(e2e, data_dir, tmp_path):
    out2 = tmp_path / "runs2"
    assert cli(tmp_path, tiny_rungs_doc(), data_dir, out2) == 0
    again = json.loads(L.receipt_path(out2, "A", 1).read_text(encoding="utf-8"))
    for key in ("train_ce_last50",):
        assert again["final"][key] == e2e.rec["final"][key]
    assert again["final"]["val_bpb"] == e2e.rec["final"]["val_bpb"]
    out3 = tmp_path / "runs3"
    assert cli(tmp_path, tiny_rungs_doc(), data_dir, out3, "--seeds", "2") == 0
    other = json.loads(L.receipt_path(out3, "A", 2).read_text(encoding="utf-8"))
    assert other["final"]["train_ce_last50"] != e2e.rec["final"]["train_ce_last50"]


@needs_tok
def test_failed_run_leaves_a_failed_receipt_and_is_retried(data_dir, tmp_path, capsys):
    out = tmp_path / "runs"
    bad = tiny_rungs_doc({"preset": "no-such-preset"})
    assert cli(tmp_path, bad, data_dir, out) == 1
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "FAILED" and rec["error"]["type"] == "ValueError" and "no-such-preset" in rec["error"]["message"]
    assert L.receipt_state(L.receipt_path(out, "A", 1), rec["spec_hash"]) == "FAILED"
    assert cli(tmp_path, bad, data_dir, out, "--list") == 0
    assert "FAILED" in capsys.readouterr().out


@needs_tok
def test_misspelt_config_override_fails_instead_of_running_the_baseline(data_dir, tmp_path):
    out = tmp_path / "runs"
    bad = tiny_rungs_doc({"config_overrides": {**TINY_OVERRIDES, "attn_outputt_gate": "headwise"}})
    assert cli(tmp_path, bad, data_dir, out) == 1
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "FAILED" and "attn_outputt_gate" in rec["error"]["message"]


HOST_READS = ("item", "__float__", "__int__", "__bool__", "tolist", "cpu", "numpy")


@needs_tok
def test_no_per_step_host_sync_in_training(data_dir, tmp_path, monkeypatch):
    """No host read of a tensor (item/float/int/bool/tolist/cpu/numpy) may grow with the number of steps (eval off)."""
    counts: dict[int, int] = {}
    for steps in (6, 18):
        n = {"c": 0}
        reals = {name: getattr(torch.Tensor, name) for name in HOST_READS}

        def make(real, _n=n):
            def counting(self, *a, **k):
                _n["c"] += 1
                return real(self, *a, **k)

            return counting

        for name, real in reals.items():
            monkeypatch.setattr(torch.Tensor, name, make(real))
        doc = tiny_rungs_doc({"eval": "none", "tokens": SEQ * BATCH * steps, "eval_points": 0})
        out = tmp_path / f"runs{steps}"
        try:
            assert cli(tmp_path, doc, data_dir, out) == 0
        finally:
            for name, real in reals.items():
                monkeypatch.setattr(torch.Tensor, name, real)
        rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
        assert rec["status"] == "MEASURED" and rec["train"]["steps"] == steps
        assert rec["curve"] == [] and "val_bpb" not in rec["final"]
        counts[steps] = n["c"]
    assert counts[6] > 0 and counts[18] == counts[6], counts


@needs_tok
def test_eval_time_is_excluded_from_steady_seconds_and_warm_tok_s(data_dir, tmp_path, monkeypatch):
    import time as _time

    real = L.eval_val_shard

    def slow_eval(*a, **k):
        _time.sleep(1.5)
        return real(*a, **k)

    monkeypatch.setattr(L, "eval_val_shard", slow_eval)
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc(), data_dir, out) == 0
    t = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))["train"]
    assert t["eval_seconds"] >= 3 * 1.5  # two mid evals + the final one
    assert t["steady_seconds"] < 1.5 and t["warmup_seconds"] < 1.5  # the sleeps sit between training segments
    assert t["wall_seconds"] >= t["train_seconds_total"] + t["eval_seconds"]
    assert t["warm_tok_s"] == pytest.approx(t["steady_steps"] * t["tokens_per_step"] / t["steady_seconds"])


def test_segment_timer_resets_peak_memory_after_warmup_and_reads_it_before_eval(monkeypatch):
    events: list[str] = []
    peaks = iter([111, 222, 333])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d=None: events.append("reset"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: (events.append("read"), next(peaks))[1])
    timer = L._SegmentTimer(SimpleNamespace(type="cuda"), warmup_steps=2)
    for step in range(6):
        timer.before_step(step)
        events.append(f"step{step}")
        timer.after_step()
        if step == 3:  # a mid eval: the segment is closed (peak read) before it, and re-opened (peak reset) after it
            timer.close()
            events.append("EVAL")
    timer.close()
    assert events.count("reset") == 2 and events.count("read") == 2
    first_reset = events.index("reset")
    assert first_reset > events.index("step1") and first_reset < events.index("step2")  # not in warm-up, before steady
    assert events.index("read") < events.index("EVAL") < events.index("reset", first_reset + 1)
    assert timer.peak_bytes == 222 and timer.steps == {"warm": 2, "steady": 4}


@needs_tok
def test_val_windows_do_not_depend_on_the_training_batch_size(e2e, data_dir, tmp_path):
    doc = tiny_rungs_doc({"batch_size": 4, "tokens": SEQ * 4 * 6, "eval_points": 0})
    out = tmp_path / "runs_b4"
    assert cli(tmp_path, doc, data_dir, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["train"]["tokens_per_step"] == 4 * SEQ
    assert rec["final"]["val_tokens_scored"] == e2e.rec["final"]["val_tokens_scored"]
    assert rec["curve"][-1]["val_windows"] == e2e.rec["curve"][-1]["val_windows"] == 4 * L.EVAL_BATCH_SIZE
    assert rec["final"]["val_bytes"] == e2e.rec["final"]["val_bytes"]  # same tokens scored, whatever the train batch


@needs_tok
def test_deltanet_backends_are_snapshotted_before_the_first_eval(e2e):
    t = e2e.rec["train"]
    assert "resolved_deltanet_backends_after_eval" in t and isinstance(t["resolved_deltanet_backends"], dict)
    assert "_snapshot" not in t["resolved_deltanet_backends"]


@needs_tok
def test_receipt_records_code_hashes_and_git_is_not_cached(e2e, monkeypatch):
    code = e2e.rec["git"]["code_sha256"]
    for rel in ("orrery/modeling_orrery.py", "orrery/data_pipeline.py", "orrery/muon.py", "orrery/train_lm.py",
                "orrery-zero/eval/run_e1_harness.py"):
        assert isinstance(code[rel], str) and len(code[rel]) == 64, rel
    assert code["orrery/muon.py"] == hashlib.sha256((L.REPO_ROOT / "orrery/muon.py").read_bytes()).hexdigest()
    seen = []
    monkeypatch.setattr(L, "code_hashes", lambda: seen.append(1) or {})
    L.git_info()
    L.git_info()
    assert len(seen) == 2  # recomputed on every call


def test_auto_device_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="--device cpu explicitly"):
        L.resolve_device("auto")
    assert L.resolve_device("cpu").type == "cpu"
    assert L.resolve_device("auto", for_listing=True).type == "cuda"


def test_fim_sentinels_must_be_reserved_tokens():
    class Tok:
        def convert_ids_to_tokens(self, ids):
            return [f"<|reserved_{i}|>" if i in (10, 11, 12) else "Ġthe" for i in ids]

    L.check_fim_sentinels(Tok(), None)
    L.check_fim_sentinels(Tok(), [10, 11, 12])
    with pytest.raises(ValueError, match="reserved"):
        L.check_fim_sentinels(Tok(), [10, 11, 99])


def test_spec_hash_includes_the_device_type():
    spec, fp = {"a": 1}, {"manifest_sha256": "m", "tokenizer_json_sha256": "t"}
    assert L.spec_hash(spec, fp, "cuda") != L.spec_hash(spec, fp, "cpu")
    assert L.spec_hash(spec, fp, "cuda") == L.spec_hash(spec, fp, "cuda")


@needs_tok
def test_loader_options_reach_the_train_loader_and_the_seed_sets_the_epoch_seed(data_dir, tmp_path, monkeypatch):
    import orrery.data_pipeline as dp

    calls: list[dict] = []
    real = dp.PinnedShardLoader

    def recording(*args, **kwargs):
        calls.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(dp, "PinnedShardLoader", recording)
    doc = tiny_rungs_doc(
        {
            "eval": "none",
            "loader_opts": {"doc_shuffle": True, "fim_rate": 0.5},
            "config_overrides": {**TINY_OVERRIDES, "intra_doc_mask": True},
        }
    )
    assert cli(tmp_path, doc, data_dir, tmp_path / "runs", "--seeds", "7") == 0
    rec = json.loads(L.receipt_path(tmp_path / "runs", "A", 7).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED" and rec["model"]["config"]["intra_doc_mask"] is True
    (train,) = calls
    assert train["randomize_first_epoch"] is True and train["epoch_seed"] == 7 and train["allow_epochs"] is True
    assert train["doc_shuffle"] is True and train["fim_rate"] == 0.5 and train["bos_id"] == 1
    calls.clear()
    assert cli(tmp_path, tiny_rungs_doc({"eval": "none"}), data_dir, tmp_path / "runs_default") == 0
    (train,) = calls
    assert train["randomize_first_epoch"] is True and train["doc_shuffle"] is False and train["fim_rate"] == 0.0


# --------------------------------------------------------------------------------------------------------------
# byte-length table, val bpb, unigram floor
# --------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tok():
    if not (TOKENIZER_DIR / "tokenizer.json").is_file():
        pytest.skip("tok32k_code_v2 not available")
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)


@needs_tok
def test_byte_length_table_on_known_tokens(tok):
    table = L.build_byte_length_table(tok)
    assert table.numel() == len(tok) == 32768
    assert int(table[:40].sum()) == 0  # <pad> <bos> <eos> <unk> and every added special token carry 0 bytes
    vocab = tok.get_vocab()
    checked = 0
    for token, expected in (("Ġreturn", 7), ("Ġ", 1), ("Ã©", 2), ("def", 3), ("Ċ", 1)):
        if token in vocab:
            assert int(table[vocab[token]]) == expected, token
            checked += 1
    assert checked >= 3
    # every text round-trips to its exact UTF-8 length, including multi-byte and 4-byte characters
    for text in ("def foo(x):\n    return x + 1\n", "café 世界 \U0001f600 \t\r\n", "    # über\n"):
        ids = tok.encode(text, add_special_tokens=False)
        assert int(sum(int(table[i]) for i in ids)) == len(text.encode("utf-8")), text
    L.check_byte_length_table(tok, table)


@needs_tok
def test_byte_length_table_check_catches_a_wrong_table(tok):
    table = L.build_byte_length_table(tok)
    bad = table.clone()
    bad[tok.encode("def", add_special_tokens=False)[0]] += 1
    with pytest.raises(ValueError, match="byte-length table mismatch"):
        L.check_byte_length_table(tok, bad, texts=("def f():\n    pass\n",))


def test_unigram_entropy_matches_hand_value():
    counts = torch.tensor([2, 1, 1, 0])
    expected = -(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25))
    assert L.unigram_entropy_nats(counts) == pytest.approx(expected)
    assert L.unigram_entropy_nats(torch.tensor([5, 0, 0])) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        L.unigram_entropy_nats(torch.zeros(3, dtype=torch.int64))


@needs_tok
def test_val_bpb_matches_a_manual_computation(data_dir):
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import PRESETS

    ctx = L.DataContext(data_dir, TOKENIZER_DIR)
    kw = dict(PRESETS["zero-core-smoke-60m"])
    kw.update(TINY_OVERRIDES, vocab_size=len(ctx.tok), bos_token_id=1, eos_token_id=2, pad_token_id=0)
    torch.manual_seed(0)
    model = OrreryForCausalLM(OrreryConfig(**kw)).eval()
    seq, bs = 32, 2
    res = L.eval_val_shard(model, ctx, seq_len=seq, batch_size=bs, min_tokens=5 * bs * (seq - 1), device=torch.device("cpu"),
                           want_unigram=True)
    n_batches = 5
    assert res["val_tokens_scored"] == n_batches * bs * (seq - 1) and res["window"] == seq
    toks = torch.from_numpy(np.fromfile(ctx.val_shard, dtype="<u2")[: n_batches * bs * seq].astype(np.int64)).view(-1, seq)
    with torch.no_grad():
        logits = model(input_ids=toks, use_cache=False).logits.float()
    ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), toks[:, 1:].reshape(-1), reduction="sum")
    table = ctx.byte_table
    n_bytes = int(table[toks[:, 1:]].sum())
    assert res["val_bytes"] == n_bytes
    assert res["val_bpb"] == pytest.approx(float(ce) / (n_bytes * math.log(2)), rel=1e-4)
    assert res["val_ce_nats"] == pytest.approx(float(ce) / res["val_tokens_scored"], rel=1e-4)
    counts = torch.bincount(toks[:, 1:].reshape(-1), minlength=len(ctx.tok))
    assert res["unigram_ce_nats"] == pytest.approx(L.unigram_entropy_nats(counts))
    assert res["unigram_bpb"] == pytest.approx(res["unigram_ce_nats"] * res["val_tokens_scored"] / (n_bytes * math.log(2)))


@needs_tok
def test_val_eval_refuses_a_shard_that_is_too_small(data_dir):
    ctx = L.DataContext(data_dir, TOKENIZER_DIR)
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import PRESETS

    kw = dict(PRESETS["zero-core-smoke-60m"])
    kw.update(TINY_OVERRIDES, vocab_size=len(ctx.tok), bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = OrreryForCausalLM(OrreryConfig(**kw)).eval()
    with pytest.raises(ValueError, match="val shard has"):
        L.eval_val_shard(model, ctx, seq_len=64, batch_size=2, min_tokens=10_000_000, device=torch.device("cpu"), want_unigram=False)


# --------------------------------------------------------------------------------------------------------------
# held-out discovery
# --------------------------------------------------------------------------------------------------------------
def test_discover_heldout_prefers_clean_and_ignores_a_foreign_split(tmp_path):
    data = tmp_path / "shards"
    data.mkdir()
    (data / "heldout_repo_split.jsonl").write_text("{}\n", encoding="utf-8")
    assert L.discover_heldout(data) == ({"repo_split": data / "heldout_repo_split.jsonl"}, "repo_split")
    split = tmp_path / "heldout_split"
    split.mkdir()
    (split / "heldout_clean.jsonl").write_text("{}\n", encoding="utf-8")
    (split / "heldout_overlap.jsonl").write_text("{}\n", encoding="utf-8")
    # no summary: the sibling split is not known to belong to these shards
    assert L.discover_heldout(data)[1] == "repo_split"
    (split / "heldout_overlap_summary.json").write_text(
        json.dumps({"heldout_jsonl": str(tmp_path / "other" / "heldout_repo_split.jsonl")}), encoding="utf-8"
    )
    assert L.discover_heldout(data)[1] == "repo_split"
    (split / "heldout_overlap_summary.json").write_text(
        json.dumps({"heldout_jsonl": str(data / "heldout_repo_split.jsonl")}), encoding="utf-8"
    )
    sets, primary = L.discover_heldout(data)
    assert primary == "clean" and list(sets) == ["clean", "overlap"]
    assert L.discover_heldout(data, heldout_dir=split)[1] == "clean"
    (data / "heldout_clean.jsonl").write_text("{}\n", encoding="utf-8")
    assert L.discover_heldout(data)[0]["clean"] == data / "heldout_clean.jsonl"  # next to the shards wins
    assert L.discover_heldout(tmp_path / "empty") == ({}, None)


# --------------------------------------------------------------------------------------------------------------
# decision rule and summarize
# --------------------------------------------------------------------------------------------------------------
def test_decide_keep_tie_drop_and_insufficient():
    base = {1: 2.00, 2: 2.02}
    assert L.decide(base, {1: 1.90, 2: 1.93})["decision"] == "KEEP"
    d = L.decide(base, {1: 1.995, 2: 2.030})
    assert d["decision"] == "TIE" and d["spread"] == pytest.approx(0.035)  # the candidate's own seed range
    d = L.decide(base, {1: 2.10, 2: 2.13})
    assert d["decision"] == "DROP" and d["mean_gain"] < 0
    d = L.decide(base, {1: 1.90})
    assert d["decision"] == "INSUFFICIENT" and "2 seeds" in d["reason"]
    assert L.decide(base, {3: 1.9, 4: 1.8})["decision"] == "INSUFFICIENT"  # no seed shared with the baseline


def test_decide_spread_is_the_max_of_both_sides_and_uses_every_baseline_seed():
    d = L.decide({1: 2.00, 2: 2.00}, {1: 1.90, 2: 1.90})
    assert d["spread"] == 0.0 and d["decision"] == "KEEP"
    # a noisy candidate raises the bar even when the baseline pair agrees
    d = L.decide({1: 2.00, 2: 2.00}, {1: 1.90, 2: 1.99})
    assert d["spread"] == pytest.approx(0.09) and d["decision"] == "TIE"
    # the third baseline seed widens the noise floor beyond |s1 - s2|
    d = L.decide({1: 2.00, 2: 2.00, 3: 2.10}, {1: 1.95, 2: 1.95})
    assert d["spread"] == pytest.approx(0.10) and d["decision"] == "TIE"
    assert d["seeds_paired"] == [1, 2]


def test_decide_doubles_the_bar_for_export_cost_and_toks_cost():
    base, cand = {1: 2.00, 2: 2.02}, {1: 1.97, 2: 1.985}  # mean gain 0.0325, spread 0.02
    assert L.decide(base, cand)["decision"] == "KEEP"
    d = L.decide(base, cand, export_cost=True)
    assert d["decision"] == "TIE" and d["bar"] == pytest.approx(0.04) and d["costly"] and "2x" in d["reason"]
    assert L.decide(base, cand, toks_cost=0.05)["decision"] == "KEEP"
    assert L.decide(base, cand, toks_cost=0.11)["decision"] == "TIE"
    assert L.decide(base, {1: 1.90, 2: 1.93}, export_cost=True)["decision"] == "KEEP"  # 0.095 > 0.04


def test_decide_requires_every_paired_seed_to_agree():
    # mean gain 0.667 clears the spread 0.5, but seed 3 gained nothing
    d = L.decide({1: 2.5, 2: 2.5, 3: 2.0}, {1: 1.5, 2: 1.5, 3: 2.0})
    assert d["spread"] == pytest.approx(0.5) and d["mean_gain"] == pytest.approx(2 / 3)
    assert d["decision"] == "TIE" and "disagree" in d["reason"]
    d = L.decide({1: 2.5, 2: 2.5, 3: 2.0}, {1: 1.5, 2: 1.5, 3: 1.9})
    assert d["decision"] == "KEEP"


def _doc(overrides: dict | None = None) -> dict:
    """Rungs doc for the summarize tests; ``overrides`` maps rung id -> run-field overrides (a real spec change)."""
    doc = {
        "baseline": "Q0",
        "rungs": [
            {"id": "Q0"}, {"id": "Qa"}, {"id": "Qb", "export_cost": True}, {"id": "Qc"}, {"id": "Qd"},
            {"id": "T_eager", "kind": "throughput", "compare_to": None, "run": {"compile_mode": "none"}},
            {"id": "T_comp", "kind": "throughput", "compare_to": "T_eager"},
        ],
    }
    for rung in doc["rungs"]:
        if overrides and rung["id"] in overrides:
            rung["run"] = {**rung.get("run", {}), **overrides[rung["id"]]}
    return doc


def _write_receipt(out: Path, rung: str, seed: int, val: float, held: float, tps: float, *, name: str = "clean",
                   kind: str = "quality", ce: float = 3.0, doc: dict | None = None, manifest: str = "m-v1",
                   device: str = "cuda:0", held_sha: str = "held-A", code: str = "code-1", val_sha: str = "val-1",
                   precision: str | None = None) -> None:
    """A complete synthetic receipt: its spec/spec_hash are those of ``doc`` (so it is current unless ``doc`` changes)."""
    spec = next(sp for sp, _m in L.expand_runs(doc or _doc(), [rung], [seed]) if sp["rung"] == rung)
    fp = {"manifest_sha256": manifest, "tokenizer_json_sha256": "tok-1"}
    dev_type = device.split(":")[0]
    rec = {
        "schema": L.RECEIPT_SCHEMA, "status": "MEASURED", "rung": rung, "seed": seed, "spec": spec,
        "spec_hash": L.spec_hash(spec, fp, dev_type),
        "data": {**fp, "val_sha256": val_sha, "val_shard": "val.bin", "train_sha256": ["tr-1"],
                 "heldout_sets": {name: {"path": "x", "sha256": held_sha}}},
        "env": {"device": device, "torch": "2.x", "triton": None, "fla": None, "device_name": "gpu" if dev_type == "cuda" else None,
                "runner_sha256": "runner-1"},
        "git": {"commit": "abc", "code_sha256": {rel: code for rel in L.CODE_FILES}},
        "model": {"params_total": 62_000_000},
        "train": {"warm_tok_s": tps, "peak_vram_alloc_mb": 9000.0, "compile_seconds_est": 30.0,
                  "precision": precision or ("bf16-autocast" if dev_type == "cuda" else "fp32 (cpu)")},
        "curve": [{"val_windows": 496}],
        "final": {"val_bpb": val, "heldout_primary_bpb": held, "heldout_primary_name": name, "train_ce_last50": ce,
                  "val_tokens_scored": 1_000_000,
                  "heldout": {name: {"bpb": held, "tokens_scored": 123456, "docs_scored": 100, "max_seq_len": 2048}}},
    }
    L.write_json_atomic(L.receipt_path(out, rung, seed), rec)


def test_summarize_applies_the_rule_per_rung(tmp_path):
    out = tmp_path / "runs"
    for s, v, h in ((1, 2.20, 2.00), (2, 2.22, 2.02), (3, 2.21, 2.03)):
        _write_receipt(out, "Q0", s, v, h, 50_000.0)
    for s, h in ((1, 1.90), (2, 1.93)):  # clearly better, same speed
        _write_receipt(out, "Qa", s, 2.1, h, 49_000.0)
    for s, h in ((1, 1.97), (2, 1.985)):  # better than the spread but export_cost needs 2x
        _write_receipt(out, "Qb", s, 2.1, h, 50_000.0)
    for s, h in ((1, 1.97), (2, 1.985)):  # same gain but 20% slower
        _write_receipt(out, "Qc", s, 2.1, h, 40_000.0)
    _write_receipt(out, "Qd", 1, 2.1, 1.90, 50_000.0)  # one seed only
    _write_receipt(out, "T_eager", 1, 0, 0, 30_000.0, ce=3.50)
    _write_receipt(out, "T_comp", 1, 0, 0, 42_000.0, ce=3.51)
    rows = {r["rung"]: r for r in L.summarize(_doc(), out)}
    assert rows["Q0"]["decision"] is None
    assert rows["Qa"]["decision"]["decision"] == "KEEP" and rows["Qa"]["decision"]["metric"] == "heldout"
    assert rows["Qa"]["decision"]["spread"] == pytest.approx(0.03)  # baseline range over its three seeds
    assert rows["Qb"]["decision"]["decision"] == "TIE" and rows["Qb"]["decision"]["costly"]
    assert rows["Qc"]["decision"]["decision"] == "TIE" and rows["Qc"]["decision"]["toks_cost"] == pytest.approx(0.2)
    assert rows["Qd"]["decision"]["decision"] == "INSUFFICIENT"
    assert rows["T_eager"]["decision"] is None
    assert rows["T_comp"]["decision"]["decision"] == "ADOPT" and rows["T_comp"]["decision"]["tps_gain"] == pytest.approx(0.4)
    text = L.format_summary(list(rows.values()))
    for needle in ("== Qa", "KEEP", "INSUFFICIENT", "s1=1.9000", "ADOPT"):
        assert needle in text, needle


def test_summarize_falls_back_to_val_when_heldout_sets_differ(tmp_path):
    out = tmp_path / "runs"
    for s, v in ((1, 2.20), (2, 2.22)):
        _write_receipt(out, "Q0", s, v, 2.0, 50_000.0, name="repo_split")
    for s, v in ((1, 2.00), (2, 2.02)):
        _write_receipt(out, "Qa", s, v, 1.0, 50_000.0, name="clean")
    rows = {r["rung"]: r for r in L.summarize(_doc(), out)}
    assert rows["Qa"]["decision"]["metric"] == "val" and rows["Qa"]["decision"]["decision"] == "KEEP"
    assert rows["Qa"]["decision"]["metric_gain"]["heldout"] is None  # different sets: no delta shown
    forced = {r["rung"]: r for r in L.summarize(_doc(), out, metric="heldout")}
    assert forced["Qa"]["decision"]["decision"] == "INCOMPARABLE" and forced["Qa"]["decision"]["metric"] == "heldout"
    assert "final.heldout_primary_name" in forced["Qa"]["decision"]["reason"]


def test_throughput_decision_rejects_a_loss_mismatch():
    assert L.decide_throughput(30_000, 42_000, 3.50, 3.51, 0.20, 0.02)["decision"] == "ADOPT"
    assert L.decide_throughput(30_000, 42_000, 3.50, 3.60, 0.20, 0.02)["decision"] == "REJECT"
    assert L.decide_throughput(30_000, 33_000, 3.50, 3.50, 0.20, 0.02)["decision"] == "TIE"
    assert L.decide_throughput(None, 33_000, 3.5, 3.5, 0.2, 0.02)["decision"] == "INSUFFICIENT"


def test_summarize_cli_prints_the_table(tmp_path, capsys):
    out = tmp_path / "runs"
    for s, h in ((1, 2.0), (2, 2.02)):
        _write_receipt(out, "Q0", s, 2.2, h, 50_000.0)
    for s, h in ((1, 1.9), (2, 1.93)):
        _write_receipt(out, "Qa", s, 2.1, h, 50_000.0)
    rungs = tmp_path / "rungs.json"
    rungs.write_text(json.dumps({"schema": L.RUNGS_SCHEMA, **_doc()}), encoding="utf-8")
    assert L.main(["--rungs", str(rungs), "--out-dir", str(out), "--summarize"]) == 0
    text = capsys.readouterr().out
    assert "== Qa" in text and "decision: KEEP" in text
    assert L.main(["--rungs", str(rungs), "--out-dir", str(out), "--summarize", "--json", "--only", "Qa"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["rung"] for r in rows] == ["Qa"] and rows[0]["decision"]["decision"] == "KEEP"


# --------------------------------------------------------------------------------------------------------------
# comparability / staleness guards in summarize
# --------------------------------------------------------------------------------------------------------------
def _pair(out: Path, doc: dict | None = None, *, cand: dict | None = None, base: dict | None = None) -> None:
    """Q0 (seeds 1, 2) and Qa (seeds 1, 2, clearly better); ``cand`` / ``base`` override _write_receipt kwargs per arm."""
    for s_, v, h in ((1, 2.20, 2.00), (2, 2.22, 2.02)):
        _write_receipt(out, "Q0", s_, v, h, 50_000.0, doc=doc, **(base or {}))
    for s_, v, h in ((1, 2.00, 1.80), (2, 2.02, 1.82)):
        _write_receipt(out, "Qa", s_, v, h, 50_000.0, doc=doc, **(cand or {}))


def _qa(rows: list[dict]) -> dict:
    return next(r for r in rows if r["rung"] == "Qa")["decision"]


def test_matching_receipts_are_judged(tmp_path):
    _pair(tmp_path / "runs")
    dec = _qa(L.summarize(_doc(), tmp_path / "runs"))
    assert dec["decision"] == "KEEP" and dec["metric"] == "heldout"
    assert dec["metric_gain"]["val"] == pytest.approx(0.20) and dec["metric_gain"]["heldout"] == pytest.approx(0.20)


@pytest.mark.parametrize(
    "cand,base,doc_over,field",
    [
        ({"manifest": "m-v2"}, None, None, "data.manifest_sha256"),
        ({"held_sha": "held-B"}, None, None, "held-out set 'clean' sha256"),
        ({"val_sha": "val-2"}, None, None, "data.val_sha256"),
        ({"device": "cpu"}, None, None, "device type"),
        ({"device": "cpu", "precision": "bf16-autocast"}, None, None, "device type"),
        ({"precision": "fp32 (cpu)"}, None, None, "train.precision"),
        ({"code": "code-2"}, None, None, "git.code_sha256"),
        (None, {"manifest": "m-v2"}, None, "data.manifest_sha256"),  # the BASELINE is the odd one out
        (None, None, {"Qa": {"tokens": 1_000_000}}, "spec.tokens"),
        (None, None, {"Qa": {"val_tokens": 500_000}}, "spec.val_tokens"),
        (None, None, {"Qa": {"seq_len": 1024}}, "spec.seq_len"),
    ],
)
def test_summarize_never_decides_across_incomparable_receipts(tmp_path, cand, base, doc_over, field):
    out = tmp_path / "runs"
    doc = _doc(doc_over)
    _pair(out, doc, cand=cand, base=base)
    rows = L.summarize(doc, out)
    dec = _qa(rows)
    assert dec["decision"] == "INCOMPARABLE", dec
    assert dec["decision"] not in ("KEEP", "DROP", "TIE") and dec["mean_gain"] is None
    assert any(field in m for m in dec["mismatches"]), (field, dec["mismatches"])
    assert "INCOMPARABLE" in L.format_summary(rows) and field in L.format_summary(rows)
    # the metric forced to val gives the same refusal when the mismatch is in shared data, not in the held-out set
    if field not in ("held-out set 'clean' sha256",):
        assert _qa(L.summarize(doc, out, metric="val"))["decision"] == "INCOMPARABLE"


def test_the_reviewers_probe_scenario_is_refused(tmp_path):
    """Q0 on v1 / cuda / 50M tokens vs Qa on v2 / cpu / 1M tokens used to print KEEP."""
    out = tmp_path / "runs"
    doc = _doc({"Qa": {"tokens": 1_000_000}})
    for s_ in (1, 2):
        _write_receipt(out, "Q0", s_, 2.2, 2.0, 50_000.0, doc=_doc(), manifest="v1", device="cuda:0")
        _write_receipt(out, "Qa", s_, 2.0, 1.0, 50_000.0, doc=doc, manifest="v2", device="cpu")
    fields = " ".join(_qa(L.summarize(doc, out))["mismatches"])
    assert _qa(L.summarize(doc, out))["decision"] == "INCOMPARABLE"
    for field in ("data.manifest_sha256", "device type", "train.precision", "spec.tokens"):
        assert field in fields


def test_a_baseline_seed_measured_on_other_data_blocks_the_comparison(tmp_path):
    out = tmp_path / "runs"
    _write_receipt(out, "Q0", 1, 2.20, 2.00, 50_000.0)
    _write_receipt(out, "Q0", 2, 2.22, 2.02, 50_000.0, manifest="m-v2")
    for s_, v, h in ((1, 2.00, 1.80), (2, 2.02, 1.82)):
        _write_receipt(out, "Qa", s_, v, h, 50_000.0)
    dec = _qa(L.summarize(_doc(), out))
    assert dec["decision"] == "INCOMPARABLE" and any("Q0 s2" in m or "Q0 s1" in m for m in dec["mismatches"])


def test_ignore_code_drift_allows_the_comparison_but_nothing_else(tmp_path):
    out = tmp_path / "runs"
    _pair(out, cand={"code": "code-2"})
    assert _qa(L.summarize(_doc(), out))["decision"] == "INCOMPARABLE"
    assert _qa(L.summarize(_doc(), out, ignore_code_drift=True))["decision"] == "KEEP"
    _pair(out, cand={"code": "code-2", "manifest": "m-v2"})
    assert _qa(L.summarize(_doc(), out, ignore_code_drift=True))["decision"] == "INCOMPARABLE"


def test_receipts_of_a_changed_rungs_json_are_stale_not_judged(tmp_path):
    out = tmp_path / "runs"
    _pair(out)
    changed = _doc({"Qa": {"muon_lr": 0.0031}})  # Qa's receipts were measured with the old muon_lr
    rows = L.summarize(changed, out)
    dec = _qa(rows)
    assert dec["decision"] == "STALE" and "muon_lr" in dec["reason"] and dec["mean_gain"] is None
    assert any("muon_lr" in w for w in next(r for r in rows if r["rung"] == "Qa")["stale"])
    assert "STALE" in L.format_summary(rows)
    # a stale BASELINE blocks every candidate as well
    rows = L.summarize(_doc({"Q0": {"adam_lr": 0.001}}), out)
    assert _qa(rows)["decision"] == "STALE" and "Q0" in _qa(rows)["reason"]
    # a changed device type in the receipt (cpu receipt, but hash made for cuda) is stale too
    rec_path = L.receipt_path(out, "Qa", 1)
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["env"]["device"] = "cpu"
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    assert _qa(L.summarize(_doc(), out))["decision"] == "STALE"


def test_throughput_decision_requires_the_same_data_and_device(tmp_path):
    out = tmp_path / "runs"
    _write_receipt(out, "T_eager", 1, 0, 0, 30_000.0, ce=3.50)
    _write_receipt(out, "T_comp", 1, 0, 0, 42_000.0, ce=3.51)
    ok = {r["rung"]: r for r in L.summarize(_doc(), out)}
    assert ok["T_comp"]["decision"]["decision"] == "ADOPT"
    _write_receipt(out, "T_comp", 1, 0, 0, 42_000.0, ce=3.51, device="cpu")
    bad = {r["rung"]: r for r in L.summarize(_doc(), out)}
    assert bad["T_comp"]["decision"]["decision"] == "INCOMPARABLE"
    assert "device type" in bad["T_comp"]["decision"]["reason"]


# --------------------------------------------------------------------------------------------------------------
# rungs.json
# --------------------------------------------------------------------------------------------------------------
class _FakeTok:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __len__(self) -> int:
        return 32768


def test_rungs_json_expands_and_every_config_builds():
    from orrery.modeling_orrery import OrreryForCausalLM

    doc = L.load_rungs(L.DEFAULT_RUNGS)
    runs = L.expand_runs(doc)
    ids = [s["rung"] for s, _ in runs]
    for must in ("Q0", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11", "T0_62m_eager", "T0_62m_compiled",
                 "T0_150m_eager", "T0_150m_compiled"):
        assert must in ids, must
    assert sum(1 for i in ids if i.startswith("Q1_")) == 5
    assert sorted(s["seed"] for s, _ in runs if s["rung"] == "Q0") == [1337, 2027, 3407]
    meta = {m["rung"]: m for _, m in runs}
    assert {r for r, m in meta.items() if m["export_cost"]} == {"Q5", "Q6", "Q7", "Q11"}
    assert meta["Q0"]["compare_to"] is None and meta["Q4"]["compare_to"] == "Q0"
    assert meta["T0_62m_compiled"]["compare_to"] == "T0_62m_eager" and meta["T0_62m_eager"]["compare_to"] is None
    ctx = SimpleNamespace(tok=_FakeTok())
    seen: set[str] = set()
    for spec, _ in runs:
        if spec["rung"] in seen:
            continue
        seen.add(spec["rung"])
        assert spec["seq_len"] == 2048 and spec["loader_opts"].get("fim_rate") is not None
        assert spec["batch_size"] * spec["grad_accum"] * spec["seq_len"] == 32768
        cfg = L.build_config(spec, ctx)
        with torch.device("meta"):
            model = OrreryForCausalLM(cfg)
        total = sum(p.numel() for p in model.parameters())
        assert 25_000_000 < total < 160_000_000, (spec["rung"], total)
    q = {s["rung"]: s for s, _ in runs}
    assert q["Q4"]["config_overrides"] == {"kv_short_conv": 4}
    assert q["Q9"]["loader_opts"]["fim_rate"] == 0.5 and q["Q10"]["loader_opts"]["doc_shuffle"] is True
    assert q["Q10"]["config_overrides"]["intra_doc_mask"] is True
    assert q["T0_62m_eager"]["compile_mode"] == "none" and q["T0_62m_compiled"]["compile_mode"] == "model"
    assert q["T0_62m_eager"]["eval"] == "none"
    assert all(s["tf32"] is True and s["tokens"] > 0 for s in q.values())


def test_rung_validation_and_selection_errors(tmp_path):
    doc = L.load_rungs(L.DEFAULT_RUNGS)
    with pytest.raises(ValueError, match="unknown rung"):
        L.expand_runs(doc, only=["Q99"])
    assert {s["rung"] for s, _ in L.expand_runs(doc, only=["Q1"])} == {r["id"] for r in doc["rungs"] if r.get("group") == "Q1"}
    assert [s["seed"] for s, _ in L.expand_runs(doc, only=["Q4"], seeds=[7, 8])] == [7, 8]
    bad = json.loads(json.dumps(tiny_rungs_doc({"loader_opts": {"randomize_first_epoch": False}})))
    with pytest.raises(ValueError, match="randomize_first_epoch"):
        L.expand_runs(bad)
    bad = tiny_rungs_doc({"compile_mode": "full"})
    with pytest.raises(ValueError, match="compile_mode"):
        L.expand_runs(bad)
    bad = tiny_rungs_doc()
    bad["rungs"][0]["run"]["bogus_field"] = 1
    path = tmp_path / "bad_rungs.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown run fields"):
        L.load_rungs(path)


def test_intermediate_eval_steps():
    assert L.intermediate_eval_steps(1526, 4) == [305, 610, 916, 1221]
    assert L.intermediate_eval_steps(12, 2) == [4, 8]
    assert L.intermediate_eval_steps(1, 4) == [] and L.intermediate_eval_steps(100, 0) == []
    assert all(1 <= s < 3 for s in L.intermediate_eval_steps(3, 4))


# --------------------------------------------------------------------------------------------------------------
# optim lane: ``optim_opts`` run key and the O rungs fragment
# --------------------------------------------------------------------------------------------------------------
OPTIM_FRAGMENT = HERE / "rungs_lane_optim.json"


def _merged_with_optim_fragment() -> dict:
    doc = L.load_rungs(L.DEFAULT_RUNGS)
    frag = json.loads(OPTIM_FRAGMENT.read_text(encoding="utf-8"))
    assert frag["schema"] == "orrery-ladder-rung-fragment-v1" and frag["lane"] == "optim"
    doc["rungs"] = doc["rungs"] + frag["rungs"]
    return doc


def test_optim_opt_keys_match_the_optimizer_and_trainer_signatures():
    import inspect

    from orrery.muon import HybridMuonAdamW

    params = set(inspect.signature(HybridMuonAdamW.from_model).parameters)
    assert set(L.OPTIM_OPT_KEYS) - {"z_loss_coef"} <= params
    assert L.OPTIM_OPT_DEFAULTS["z_loss_coef"] == 0.0 and "optim_opts" in L.RUN_KEYS
    for key, default in L.OPTIM_OPT_DEFAULTS.items():
        if key != "z_loss_coef":
            assert inspect.signature(HybridMuonAdamW.from_model).parameters[key].default == default, key


def test_optim_fragment_merges_loads_expands_and_validates(tmp_path):
    doc = _merged_with_optim_fragment()
    path = tmp_path / "rungs_merged.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = L.load_rungs(path)  # unknown run fields / duplicate ids would raise here
    runs = L.expand_runs(loaded)
    by_rung = {s["rung"]: (s, m) for s, m in runs}
    ids = ["O1_normuon", "O2_polar", "O3_cautious_wd", "O4_zloss_1e-4", "O5_normuon+polar+cautious"]
    assert all(i in by_rung for i in ids)
    for rid in ids:
        spec, meta = by_rung[rid]
        L.validate_spec(spec)
        assert meta["export_cost"] is False and meta["group"] == "O" and meta["compare_to"] == "Q0"
        assert spec["preset"] == "zero-core-62m-gqa" and spec["tokens"] == 50_000_000
        assert set(spec["optim_opts"]) <= set(L.OPTIM_OPT_KEYS) and spec["optim_opts"]
    assert by_rung["O1_normuon"][0]["optim_opts"] == {"normuon": True, "normuon_beta2": 0.95}
    assert by_rung["O2_polar"][0]["optim_opts"] == {"ns_coeffs": "polar_express"}
    assert by_rung["O3_cautious_wd"][0]["optim_opts"] == {"cautious_wd": True}
    assert by_rung["O4_zloss_1e-4"][0]["optim_opts"] == {"z_loss_coef": 1e-4}
    assert by_rung["O5_normuon+polar+cautious"][0]["optim_opts"] == {
        "normuon": True, "normuon_beta2": 0.95, "ns_coeffs": "polar_express", "cautious_wd": True,
    }
    assert [s["rung"] for s, _ in L.expand_runs(loaded, only=["O"])] == [
        r for r in ids for _ in range(2)
    ]  # group "O", two default seeds each
    # the baseline and every pre-existing rung keep an empty optim_opts
    assert by_rung["Q0"][0]["optim_opts"] == {}
    # rungs.json itself is untouched by the fragment
    assert not any(r["id"].startswith("O") for r in L.load_rungs(L.DEFAULT_RUNGS)["rungs"])


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"normuno": True}, "unknown optim_opts"),
        ({"normuon": 1}, "boolean"),
        ({"ns_coeffs": "newton"}, "ns_coeffs"),
        ({"normuon_beta2": 1.0}, "normuon_beta2"),
        ({"z_loss_coef": -1e-4}, "z_loss_coef"),
        ({"embed_lr_mult": 0}, "embed_lr_mult"),
        ({"z_loss_coef": "1e-4"}, "number"),
    ],
)
def test_validate_spec_rejects_bad_optim_opts(bad, match):
    with pytest.raises(ValueError, match=match):
        L.expand_runs(tiny_rungs_doc({"optim_opts": bad}))
    with pytest.raises(ValueError, match="optim_opts must be an object"):
        L.expand_runs(tiny_rungs_doc({"optim_opts": [1]}))
    assert L.expand_runs(tiny_rungs_doc({"optim_opts": {"normuon": True, "z_loss_coef": 0.0001}}))


def test_empty_optim_opts_keeps_the_spec_hash_of_receipts_measured_before_the_key_existed():
    spec, _ = L.expand_runs(tiny_rungs_doc())[0]
    legacy = {k: v for k, v in spec.items() if k != "optim_opts"}
    fp = {"manifest_sha256": "a", "tokenizer_json_sha256": "b"}
    assert L.spec_hash(spec, fp, "cpu") == L.spec_hash(legacy, fp, "cpu")
    with_opts = dict(spec, optim_opts={"normuon": True})
    assert L.spec_hash(with_opts, fp, "cpu") != L.spec_hash(spec, fp, "cpu")


def _find_tokenizer_dir() -> Path | None:
    """The real tokenizer lives beside the main checkout's orrery-zero, not inside a lane worktree: search upward."""
    for parent in HERE.parents:
        cand = parent / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
        if (cand / "tokenizer.json").is_file():
            return cand
    return None


@pytest.fixture()
def _ladder_tokenizer(monkeypatch):
    found = _find_tokenizer_dir()
    if found is None:
        pytest.skip("tok32k_code_v2 not available")
    monkeypatch.setitem(globals(), "TOKENIZER_DIR", found)
    return found


def test_optim_opts_reach_the_optimizer_and_model_in_a_real_run(_ladder_tokenizer, tmp_path, monkeypatch):
    """All options on, CPU, 12 steps: the run completes, the logged curve is pure CE, and the options were applied."""
    from orrery import muon as muon_mod
    from orrery.modeling_orrery import OrreryForCausalLM

    seen: dict = {}
    real_from_model = muon_mod.HybridMuonAdamW.from_model.__func__

    def spy(cls, model, **kw):
        seen["kw"] = dict(kw)
        seen["z"] = float(model.z_loss_coef)
        opt = real_from_model(cls, model, **kw)
        seen["opt"] = opt
        return opt

    monkeypatch.setattr(muon_mod.HybridMuonAdamW, "from_model", classmethod(spy))
    ce_seen: list[float] = []
    real_forward = OrreryForCausalLM.forward

    def fwd(self, *a, **k):
        out = real_forward(self, *a, **k)
        if self.training and out.z_loss is not None:
            assert torch.isfinite(out.z_loss) and out.loss.item() > out.ce_loss.item()
            ce_seen.append(float(out.ce_loss.detach()))
        return out

    monkeypatch.setattr(OrreryForCausalLM, "forward", fwd)
    opts = {"normuon": True, "ns_coeffs": "polar_express", "cautious_wd": True, "z_loss_coef": 1e-3,
            "embed_lr_mult": 0.5}
    data = make_data_dir(tmp_path)
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc({"optim_opts": opts}), data, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED" and rec["spec"]["optim_opts"] == opts
    assert seen["z"] == 1e-3 and "z_loss_coef" not in seen["kw"]
    assert seen["kw"]["normuon"] is True and seen["kw"]["ns_coeffs"] == "polar_express"
    assert seen["opt"].normuon and seen["opt"].cautious_wd and seen["opt"].ns_coeffs == "polar_express"
    assert any("normuon_v" in st for st in seen["opt"].state.values())
    assert len(ce_seen) == 12  # the z-loss was active on every training micro-batch
    # logged train CE is the mean of the pure CE, not CE + z
    assert abs(rec["final"]["train_ce_last50"] - sum(ce_seen) / len(ce_seen)) < 1e-4
