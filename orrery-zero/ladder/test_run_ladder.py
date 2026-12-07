"""CPU tests for the ladder runner: tiny model, tiny synthetic shards, the real tokenizer (skipped when absent)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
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
from fragment_check import merged_doc  # noqa: E402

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


def make_data_dir(root: Path, tokenizer_dir: Path | None = None) -> Path:
    from orrery.data_pipeline import compute_tokenizer_sha256

    d = root / "shards"
    d.mkdir()
    n_val = _write_tokens(d / "val.bin", 12, 300, seed=1)
    n_tr = _write_tokens(d / "train_000.bin", 30, 300, seed=2)
    manifest = {
        "format_version": 2,
        "dtype": "uint16",
        "dataset": "synthetic",
        "tokenizer_json_sha256": compute_tokenizer_sha256(tokenizer_dir or TOKENIZER_DIR),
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


def cli(tmp_path: Path, rungs_doc: dict, data_dir: Path, out_dir: Path, *extra: str, tokenizer_dir: Path | None = None) -> int:
    rungs = tmp_path / "rungs.json"
    rungs.write_text(json.dumps(rungs_doc), encoding="utf-8")
    return L.main(
        [
            "--rungs", str(rungs),
            "--out-dir", str(out_dir),
            "--data-dir", str(data_dir),
            "--tokenizer-dir", str(tokenizer_dir or TOKENIZER_DIR),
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
def ml_data_dir(tmp_path_factory) -> Path:
    """Synthetic shards pinned to the multi-language tokenizer (the only pairing a per-language held-out run accepts)."""
    ml = L.WORK_ROOT / "orrery-zero" / "tokenizer" / "tok32k_ml_v2"
    if not (ml / "tokenizer.json").is_file():
        pytest.skip("tok32k_ml_v2 not available")
    return make_data_dir(tmp_path_factory.mktemp("ladder_ml_data"), ml)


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
    real = L.eval_val_shard
    clock = {"now": 0.0}

    class FakeTime:
        """Deterministic stand-in for the ``time`` module the ladder uses: each read ticks 1 ms, an eval adds 1.5 s."""

        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def perf_counter():
            clock["now"] += 0.001
            return clock["now"]

    def slow_eval(*a, **k):
        clock["now"] += 1.5
        return real(*a, **k)

    monkeypatch.setattr(L, "time", FakeTime())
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
    assert L.decide(base, {1: 1.90, 2: 1.93})["decision"] == "KEEP(provisional n=2)"
    d = L.decide(base, {1: 1.995, 2: 2.030})
    assert d["decision"] == "TIE" and d["spread"] == pytest.approx(0.015)  # spread of the paired gains (0.005, -0.01)
    d = L.decide(base, {1: 2.10, 2: 2.13})
    assert d["decision"] == "DROP(provisional n=2)" and d["mean_gain"] < 0
    d = L.decide(base, {1: 1.90})
    assert d["decision"] == "INSUFFICIENT" and "2 seeds" in d["reason"]
    assert L.decide(base, {3: 1.9, 4: 1.8})["decision"] == "INSUFFICIENT"  # no seed shared with the baseline


def test_decide_bar_is_the_paired_spread_with_a_floor_and_ignores_unshared_seeds():
    d = L.decide({1: 2.00, 2: 2.00}, {1: 1.90, 2: 1.90})
    assert d["spread"] == 0.0 and d["bar"] == L.DEFAULT_NOISE_FLOOR and d["decision"] == "KEEP(provisional n=2)"
    # paired gains 0.10 and 0.01: the candidate's own seed spread raises the bar
    d = L.decide({1: 2.00, 2: 2.00}, {1: 1.90, 2: 1.99})
    assert d["spread"] == pytest.approx(0.09) and d["decision"] == "TIE"
    # the unpaired third baseline seed no longer widens the bar
    d = L.decide({1: 2.00, 2: 2.00, 3: 2.10}, {1: 1.95, 2: 1.95})
    assert d["spread"] == 0.0 and d["seeds_paired"] == [1, 2] and d["unshared_seeds"]["baseline"] == [3]
    assert d["decision"] == "KEEP(provisional n=2)"


def test_decide_doubles_the_bar_for_export_cost_and_toks_cost():
    base, cand = {1: 2.00, 2: 2.02}, {1: 1.97, 2: 1.985}  # gains 0.03, 0.035: mean 0.0325, paired spread 0.005
    assert L.decide(base, cand)["decision"] == "KEEP(provisional n=2)"
    d = L.decide({1: 2.00, 2: 2.00}, {1: 1.99, 2: 1.99})  # gain 0.01 clears the 0.003 floor
    assert d["decision"] == "KEEP(provisional n=2)"
    d = L.decide({1: 2.00, 2: 2.00}, {1: 1.99, 2: 1.99}, noise_floor=0.006, export_cost=True)
    assert d["decision"] == "TIE" and d["bar"] == pytest.approx(0.012) and d["costly"] and "2x" in d["reason"]
    assert L.decide({1: 2.00, 2: 2.00}, {1: 1.99, 2: 1.99}, noise_floor=0.006, toks_cost=0.05)["decision"] == "KEEP(provisional n=2)"
    assert L.decide({1: 2.00, 2: 2.00}, {1: 1.99, 2: 1.99}, noise_floor=0.006, toks_cost=0.11)["decision"] == "TIE"
    assert L.decide(base, {1: 1.90, 2: 1.93}, export_cost=True)["decision"] == "KEEP(provisional n=2)"


def test_decide_requires_every_paired_seed_to_agree():
    # mean gain 0.667 clears the spread 0.5 at n=3, but seed 3 gained nothing
    d = L.decide({1: 2.5, 2: 2.5, 3: 2.0}, {1: 1.5, 2: 1.5, 3: 2.0})
    assert d["mean_gain"] == pytest.approx(2 / 3)
    assert d["decision"] == "TIE"
    d = L.decide({1: 2.5, 2: 2.5, 3: 2.0}, {1: 1.5, 2: 1.5, 3: 1.0})
    assert d["decision"] == "KEEP"  # n=3: plain, no provisional label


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
                   precision: str | None = None, tok: str = "tok-1") -> None:
    """A complete synthetic receipt: its spec/spec_hash are those of ``doc`` (so it is current unless ``doc`` changes)."""
    spec = next(sp for sp, _m in L.expand_runs(doc or _doc(), [rung], [seed]) if sp["rung"] == rung)
    fp = {"manifest_sha256": manifest, "tokenizer_json_sha256": tok}
    dev_type = device.split(":")[0]
    identity = L.evaluation_identity(spec)
    rec = {
        "schema": L.RECEIPT_SCHEMA, "status": "MEASURED", "rung": rung, "seed": seed, "spec": spec,
        "spec_hash": L.spec_hash(spec, fp, dev_type, identity),
        "reuse_identity": identity,
        "data": {**fp, "val_sha256": val_sha, "val_shard": "val.bin", "train_sha256": ["tr-1"],
                 "heldout_sets": {name: {"path": "x", "sha256": held_sha}}},
        "env": {"device": device, "torch": "2.x", "triton": None, "fla": None, "device_name": "gpu" if dev_type == "cuda" else None,
                "runner_sha256": "runner-1"},
        "git": {"commit": "abc", "code_sha256": {rel: code for rel in identity["code_sha256"]}},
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
    for s, h in ((1, 1.996), (2, 2.015)):  # gains 0.004 / 0.005: above the plain bar 0.00316 but not the export_cost bar 2 x floor = 0.006
        _write_receipt(out, "Qb", s, 2.1, h, 50_000.0)
    for s, h in ((1, 1.996), (2, 2.015)):  # same gain but 20% slower
        _write_receipt(out, "Qc", s, 2.1, h, 40_000.0)
    _write_receipt(out, "Qd", 1, 2.1, 1.90, 50_000.0)  # one seed only
    _write_receipt(out, "T_eager", 1, 0, 0, 30_000.0, ce=3.50)
    _write_receipt(out, "T_comp", 1, 0, 0, 42_000.0, ce=3.51)
    rows = {r["rung"]: r for r in L.summarize(_doc(), out)}
    assert rows["Q0"]["decision"] is None
    assert rows["Qa"]["decision"]["decision"].startswith("KEEP") and rows["Qa"]["decision"]["metric"] == "heldout"
    assert rows["Qa"]["decision"]["spread"] == pytest.approx(0.01)  # range of the paired gains (0.10, 0.09); the third baseline seed is unshared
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
    assert rows["Qa"]["decision"]["metric"] == "val" and rows["Qa"]["decision"]["decision"].startswith("KEEP")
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
    assert [r["rung"] for r in rows] == ["Qa"] and rows[0]["decision"]["decision"].startswith("KEEP")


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
    assert dec["decision"].startswith("KEEP") and dec["metric"] == "heldout"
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
    assert _qa(L.summarize(_doc(), out, ignore_code_drift=True))["decision"].startswith("KEEP")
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
    assert {r for r, m in meta.items() if m["export_cost"] and r[0] == "Q"} == {"Q4", "Q5", "Q6", "Q7", "Q11"}
    assert meta["Q0"]["compare_to"] is None and meta["Q4"]["compare_to"] == "Q0"
    # lane integration: Q0L is Q0 + per-language eval; every lane rung sets the same dir and compares to Q0L
    assert meta["Q0L"]["compare_to"] is None and "Q0L" in ids
    assert sorted(s["seed"] for s, _ in runs if s["rung"] == "Q0L") == [1337, 2027, 3407]
    lang_dirs = {s["rung"]: s["heldout_lang_dir"] for s, _ in runs}
    lane = [r for r in meta if r[0] in "LOMAB" and r[1].isdigit()]
    assert len(lane) == 25 and all(meta[r]["compare_to"] == "Q0L" for r in lane)
    # hashed and stored as written (relative: portable across checkouts); resolved against the data root at use
    assert {lang_dirs[r] for r in [*lane, "Q0L"]} == {"orrery-zero/pretrain_shards_ml_v2"}
    assert L.resolve_lang_dir("orrery-zero/pretrain_shards_ml_v2") == (L.WORK_ROOT / "orrery-zero" / "pretrain_shards_ml_v2").resolve()
    # combination group C: tuned-LR baseline C0 vs Q0L, the rest vs C0; same per-language scoring as the lane
    combo = [r for r in meta if r[0] == "C" and r[1].isdigit()]
    assert meta["C0_lr1e-3"]["compare_to"] == "Q0L"
    assert sorted(s["seed"] for s, _ in runs if s["rung"] == "C0_lr1e-3") == [1337, 2027, 3407]
    assert all(meta[r]["compare_to"] == "C0_lr1e-3" for r in combo if r != "C0_lr1e-3") and len(combo) >= 2
    assert {lang_dirs[r] for r in combo} == {"orrery-zero/pretrain_shards_ml_v2"}
    assert all(s["muon_lr"] == 0.001 for s, _ in runs if s["rung"] in combo)
    # 150M confirmation group D: D1 (the C1 recipe) vs D0 (old defaults), same preset and token budget
    confirm = [r for r in meta if r[0] == "D" and r[1].isdigit()]
    assert meta["D0_150m_base"]["compare_to"] is None and meta["D1_150m_combo"]["compare_to"] == "D0_150m_base"
    d_specs = {s["rung"]: s for s, _ in runs if s["rung"] in confirm}
    assert {s["preset"] for s in d_specs.values()} == {"zero-core-150m-gqa"}
    assert len({s["tokens"] for s in d_specs.values()}) == 1
    assert d_specs["D0_150m_base"]["muon_lr"] == 0.002 and d_specs["D1_150m_combo"]["muon_lr"] == 0.001
    assert {lang_dirs[r] for r in confirm} == {"orrery-zero/pretrain_shards_ml_v2"}
    assert all(lang_dirs[r] is None for r in meta if r not in lane and r not in combo and r not in confirm and r != "Q0L")
    assert meta["T0_62m_compiled"]["compare_to"] == "T0_62m_eager" and meta["T0_62m_eager"]["compare_to"] is None
    ctx = SimpleNamespace(tok=_FakeTok())
    seen: set[str] = set()
    for spec, _ in runs:
        if spec["rung"] in seen:
            continue
        seen.add(spec["rung"])
        assert spec["seq_len"] == {"L3_seq1024": 1024, "L4_seq4096": 4096}.get(spec["rung"], 2048)
        assert spec["loader_opts"].get("fim_rate") is not None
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


# ==============================================================================================================
# lane ladder_eval: per-language held-out bpb, lang_macro summary, multi-language document starts, L-rungs
# ==============================================================================================================
FRAGMENT = HERE / "rungs_lane_ladder_eval.json"
ML_TOKENIZER_DIR = L.WORK_ROOT / "orrery-zero" / "tokenizer" / "tok32k_ml_v2"
needs_ml_tok = pytest.mark.skipif(not (ML_TOKENIZER_DIR / "tokenizer.json").is_file(), reason="tok32k_ml_v2 not available")


def _mean(vals) -> float:
    vals = list(vals)
    return sum(vals) / len(vals)


def _lang_rows(lang: str, n: int, *, start: int = 0) -> list[dict]:
    rows = []
    for i in range(start, start + n):
        body = "".join(f"def {lang}_fn_{i}_{j}(a, b):\n    return a * {j} + b - {i}\n\n" for j in range(1 + i % 3))
        rows.append({"text": body, "lang": lang, "repo": f"org/repo{i % 5}", "path": f"src/{lang}/mod{i}.txt"})
    return rows


def write_lang_dir(root: Path, langs: dict[str, list[dict]], *, combined: bool = True) -> Path:
    d = root / "lang_heldout"
    d.mkdir(parents=True, exist_ok=True)
    for lang, rows in langs.items():
        (d / f"{lang}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps({"languages": sorted(langs)}), encoding="utf-8")
    if combined:  # the interleaved combined set the shard builder writes next to the per-language files
        allrows = [r for rows in langs.values() for r in rows]
        (d / "heldout_clean.jsonl").write_text("".join(json.dumps(r) + "\n" for r in allrows), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def tiny_ctx(data_dir):
    return L.DataContext(data_dir, TOKENIZER_DIR, verify=False)


def _tiny_model(ctx, extra: dict | None = None):
    from orrery.modeling_orrery import OrreryForCausalLM

    run = {} if extra is None else {"config_overrides": {**TINY_OVERRIDES, **extra}}
    spec = L.expand_runs(tiny_rungs_doc(run), seeds=[1])[0][0]
    cfg = L.build_config(spec, ctx)
    torch.manual_seed(0)
    return OrreryForCausalLM(cfg).eval()


@pytest.mark.parametrize("n,win", [(2, 4), (3, 4), (5, 4), (9, 4), (64, 64), (65, 64), (200, 64), (1000, 64), (7, 8)])
def test_lang_doc_window_plan_predicts_every_position_exactly_once(n, win):
    plan = L.lang_doc_window_plan(n, win)
    predicted: list[int] = []
    for begin, end, pos in plan:
        assert 0 <= begin < end <= n and end - begin <= win and begin < pos <= end
        predicted.extend(range(pos, end))
        if pos > 1:
            assert pos - begin >= win - max(1, win // 2)  # every later window keeps at least half a window of context
    assert predicted == list(range(1, n))
    assert L.lang_doc_window_plan(1, win) == []
    with pytest.raises(ValueError):
        L.lang_doc_window_plan(10, 3)


def test_discover_lang_heldout_skips_the_combined_sets(tmp_path):
    d = write_lang_dir(tmp_path, {"python": _lang_rows("python", 2), "go": _lang_rows("go", 2)})
    for name in ("heldout_overlap.jsonl", "heldout_repo_split.jsonl", "notes.txt"):
        (d / name).write_text("{}\n", encoding="utf-8")
    assert list(L.discover_lang_heldout(d)) == ["go", "python"]
    (d / "heldout_rust.jsonl").write_text("{}\n", encoding="utf-8")  # the shard dir's own naming of a language file
    assert list(L.discover_lang_heldout(d)) == ["go", "python"]  # stale undeclared language is ignored
    with pytest.raises(FileNotFoundError):
        L.discover_lang_heldout(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no <lang>.jsonl"):
        L.discover_lang_heldout(empty)


@needs_tok
def test_doc_selection_is_deterministic_independent_of_file_order_and_uses_the_shard_encoder(tmp_path, tiny_ctx):
    from orrery import formats

    rows = _lang_rows("python", 40)
    a = write_lang_dir(tmp_path / "a", {"python": rows})
    b = write_lang_dir(tmp_path / "b", {"python": list(reversed(rows))})
    sa = L.select_lang_docs(tiny_ctx, a / "python.jsonl", 600)
    sb = L.select_lang_docs(tiny_ctx, b / "python.jsonl", 600)
    assert [x.tolist() for x in sa["docs"]] == [x.tolist() for x in sb["docs"]]
    assert sa["scored_tokens"] >= 600 and sa["budget_reached"] and len(sa["docs"]) < 40
    assert sa["scored_tokens"] == sum(int(x.size) - 1 for x in sa["docs"])
    # code tokenizer without <|file_sep|>: the header is literal bytes, the document ends in <eos> (id 2), no BOS
    assert sa["file_sep_encoding"] == "literal-bytes"
    tok = tiny_ctx.tok
    for arr in sa["docs"]:
        text = tok.decode(arr[:-1].tolist(), skip_special_tokens=False)
        assert arr[-1] == formats.EOS_ID and arr[0] != tok.bos_token_id
        assert text.startswith(formats.FILE_SEP + "src/python/mod") and "\n" in text
    everything = L.select_lang_docs(tiny_ctx, a / "python.jsonl", 10**9)  # budget above the file: every document, not reached
    assert len(everything["docs"]) == 40 and everything["budget_reached"] is False


@needs_tok
def test_doc_selection_skips_a_document_that_is_most_of_the_budget(tmp_path, tiny_ctx):
    rows = _lang_rows("go", 6) + [{"text": "x = 1\n" * 400, "lang": "go", "repo": "big/repo", "path": "big.go"}]
    d = write_lang_dir(tmp_path, {"go": rows})
    sel = L.select_lang_docs(tiny_ctx, d / "go.jsonl", 400)
    assert sel["docs_skipped_long"] == 1 and all(int(x.size) - 1 <= 100 for x in sel["docs"])


@needs_ml_tok
def test_doc_selection_uses_the_file_sep_token_id_when_the_tokenizer_has_one(tmp_path):
    from transformers import PreTrainedTokenizerFast

    from orrery import formats

    tok = PreTrainedTokenizerFast.from_pretrained(str(ML_TOKENIZER_DIR), local_files_only=True)
    sep = tok.get_vocab()[formats.FILE_SEP]
    d = write_lang_dir(tmp_path, {"python": _lang_rows("python", 8)})
    sel = L.select_lang_docs(SimpleNamespace(tok=tok), d / "python.jsonl", 10**9)
    assert sel["file_sep_encoding"] == "special-token-id"
    assert all(int(a[0]) == sep and int(a[-1]) == formats.EOS_ID for a in sel["docs"])
    assert sep not in sel["docs"][0][1:].tolist()


@needs_tok
def test_lang_eval_matches_a_manual_computation_and_is_deterministic(tmp_path, tiny_ctx):
    from orrery import formats

    code = "x = 1\nprint(x)\n"
    d = write_lang_dir(tmp_path, {"a": [{"text": code, "lang": "a", "repo": "r", "path": "a/b.py"}]})
    model = _tiny_model(tiny_ctx)
    res = L.eval_lang_heldout(model, tiny_ctx, lang_dir=d, seq_len=SEQ, tokens_per_lang=1000, device=torch.device("cpu"))
    again = L.eval_lang_heldout(model, tiny_ctx, lang_dir=d, seq_len=SEQ, tokens_per_lang=1000, device=torch.device("cpu"))
    assert res["langs"]["a"] == again["langs"]["a"] and res["macro_bpb"] == again["macro_bpb"]

    tok = tiny_ctx.tok
    ids = tok.encode(formats.build_file_document("a/b.py", code), add_special_tokens=False) + [formats.EOS_ID]
    assert len(ids) <= SEQ  # one window
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, :-1].float()
    nll = float(torch.nn.functional.cross_entropy(logits, torch.tensor(ids[1:]), reduction="sum"))
    nbytes = sum(len(tok.decode([t]).encode("utf-8")) for t in ids[1:] if t != formats.EOS_ID)
    want = nll / (nbytes * math.log(2.0))
    got = res["langs"]["a"]
    assert got["tokens_scored"] == len(ids) - 1 and got["utf8_bytes"] == nbytes and got["docs_scored"] == 1
    assert got["bpb"] == pytest.approx(want, rel=1e-4)
    assert res["macro_bpb"] == pytest.approx(want, rel=1e-4) and res["micro_bpb"] == pytest.approx(want, rel=1e-4)
    assert res["window"] == SEQ and res["format"] == L.LANG_DOC_FORMAT and got["sha256"] == L._sha256_file(d / "a.jsonl")


@needs_tok
def test_lang_eval_long_documents_cover_every_token_once_and_macro_is_the_mean(tmp_path, tiny_ctx):
    long_rows = [
        {"text": "".join(f"v{j} = {j} * 3\n" for j in range(60 + 20 * i)), "lang": "b", "repo": f"r{i}", "path": f"b/{i}.py"}
        for i in range(4)
    ]
    d = write_lang_dir(tmp_path, {"a": _lang_rows("a", 12), "b": long_rows})
    model = _tiny_model(tiny_ctx)
    kw = dict(lang_dir=d, seq_len=SEQ, tokens_per_lang=10**6, device=torch.device("cpu"))
    res = L.eval_lang_heldout(model, tiny_ctx, batch_size=3, **kw)
    sel = L.select_lang_docs(tiny_ctx, d / "b.jsonl", 10**6)
    assert max(int(x.size) for x in sel["docs"]) > 2 * SEQ  # really multi-window
    assert res["langs"]["b"]["tokens_scored"] == sum(int(x.size) - 1 for x in sel["docs"])
    assert res["langs"]["b"]["windows"] > len(sel["docs"])
    assert res["macro_bpb"] == pytest.approx((res["langs"]["a"]["bpb"] + res["langs"]["b"]["bpb"]) / 2)
    one = L.eval_lang_heldout(model, tiny_ctx, batch_size=1, **kw)  # the batch size is a speed knob only
    assert one["macro_bpb"] == pytest.approx(res["macro_bpb"], rel=1e-4)
    assert all(math.isfinite(v["bpb"]) and v["bpb"] > 0 for v in res["langs"].values())


@needs_ml_tok
def test_lang_eval_end_to_end_and_receipt_identity(tmp_path, ml_data_dir):
    data_dir = ml_data_dir
    d = write_lang_dir(tmp_path, {"go": _lang_rows("go", 16), "python": _lang_rows("python", 16)})
    extra = {"heldout_lang_dir": str(d), "heldout_lang_tokens": 300}
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc(extra), data_dir, out, tokenizer_dir=ML_TOKENIZER_DIR) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    hl = rec["final"]["heldout_lang"]
    assert rec["status"] == "MEASURED" and set(hl["langs"]) == {"go", "python"} and hl["window"] == SEQ
    assert rec["final"]["heldout_lang_macro_bpb"] == hl["macro_bpb"] == pytest.approx(_mean(v["bpb"] for v in hl["langs"].values()))
    assert all(v["tokens_scored"] >= 300 and v["budget_reached"] for v in hl["langs"].values())
    assert all("heldout_lang" not in p for p in rec["curve"][:-1]) and "heldout_lang" in rec["curve"][-1]
    portable_dir = L.portable_value(str(d.resolve()), L.WORK_ROOT)
    assert portable_dir.startswith("<WORK>/")
    assert rec["spec"]["heldout_lang_dir"] == portable_dir and rec["spec"]["heldout_lang_tokens"] == 300
    assert rec["heldout_lang_dir_resolved"] == portable_dir
    # re-invoking with the same option skips; dropping the option is a different run (stale), not a silent reuse
    assert cli(tmp_path, tiny_rungs_doc(extra), data_dir, out, tokenizer_dir=ML_TOKENIZER_DIR) == 0
    assert cli(tmp_path, tiny_rungs_doc(), data_dir, out, tokenizer_dir=ML_TOKENIZER_DIR) == 2
    # the same effect from the command line: the option folds into the spec of the quality rung
    out2 = tmp_path / "runs_cli"
    assert cli(tmp_path, tiny_rungs_doc(), data_dir, out2, "--heldout-lang-dir", str(d), "--heldout-lang-tokens", "300", tokenizer_dir=ML_TOKENIZER_DIR) == 0
    rec2 = json.loads(L.receipt_path(out2, "A", 1).read_text(encoding="utf-8"))
    assert rec2["spec"]["heldout_lang_dir"] == portable_dir and rec2["final"]["heldout_lang"]["langs"].keys() == hl["langs"].keys()
    assert rec2["final"]["heldout_lang_macro_bpb"] == pytest.approx(rec["final"]["heldout_lang_macro_bpb"])  # same seed, same docs
    # the CLI-enabled receipt is not STALE for a rungs.json that does not name the option, but a real change still is
    assert L.stale_reasons(tiny_rungs_doc(), rec2) == []
    assert L.stale_reasons(tiny_rungs_doc({"tokens": SEQ * BATCH * 4}), rec2) != []


@needs_tok
def test_default_runs_have_no_language_eval_and_keep_their_hash(e2e):
    rec = e2e.rec
    assert "heldout_lang" not in rec["final"] and "heldout_lang_macro_bpb" not in rec["final"]
    assert rec["spec"].get("heldout_lang_dir") is None
    fp = {"a": "b"}
    # a receipt written before the option existed (no keys in its spec) still matches today's expansion
    old_spec = {k: v for k, v in rec["spec"].items() if k not in L.LANG_EVAL_KEYS}
    assert L.spec_hash(old_spec, fp, "cpu") == L.spec_hash(rec["spec"], fp, "cpu")
    on = {**rec["spec"], "heldout_lang_dir": "x"}
    assert L.spec_hash(on, fp, "cpu") != L.spec_hash(rec["spec"], fp, "cpu")
    assert L.spec_hash({**on, "heldout_lang_tokens": 5}, fp, "cpu") != L.spec_hash(on, fp, "cpu")


def test_lang_eval_options_are_validated():
    with pytest.raises(ValueError, match="needs eval='full'"):
        L.expand_runs(tiny_rungs_doc({"eval": "none", "heldout_lang_dir": "x"}))
    with pytest.raises(ValueError, match="heldout_lang_tokens"):
        L.expand_runs(tiny_rungs_doc({"heldout_lang_dir": "x", "heldout_lang_tokens": 0}))
    with pytest.raises(ValueError, match="non-empty path"):
        L.expand_runs(tiny_rungs_doc({"heldout_lang_dir": ""}))
    doc = tiny_rungs_doc()
    doc["rungs"].append({"id": "T", "kind": "throughput", "compare_to": None, "run": {"eval": "none"}})
    runs = L.expand_runs(doc)
    out = L.apply_lang_cli(runs, Path("some/dir"), 123)
    by = {s["rung"]: s for s, _ in out}
    assert by["A"]["heldout_lang_dir"] == str(Path("some/dir").resolve()) and by["A"]["heldout_lang_tokens"] == 123
    assert by["T"]["heldout_lang_dir"] is None  # throughput rungs run no eval: left alone
    assert L.apply_lang_cli(runs, None, None) is runs


# --------------------------------------------------------------------------------------------------------------
# summarize: lang_macro
# --------------------------------------------------------------------------------------------------------------
def _add_lang(out: Path, rung: str, seed: int, bpbs: dict[str, float], *, sha: str = "h", tokens: int = 200_000,
              window: int = 2048, tokens_per_lang: int = 200_000) -> None:
    path = L.receipt_path(out, rung, seed)
    rec = json.loads(path.read_text(encoding="utf-8"))
    macro = sum(bpbs.values()) / len(bpbs)
    rec["final"]["heldout_lang_macro_bpb"] = macro
    rec["final"]["heldout_lang"] = {
        "dir": "d", "format": L.LANG_DOC_FORMAT, "window": window, "tokens_per_lang": tokens_per_lang, "macro_bpb": macro,
        "langs": {
            lang: {"bpb": b, "tokens_scored": tokens, "docs_scored": 50, "utf8_bytes": 700_000, "sha256": f"{sha}-{lang}"}
            for lang, b in bpbs.items()
        },
    }
    L.write_json_atomic(path, rec)


def _lang_pair(out: Path, doc: dict | None = None, **cand_kw) -> None:
    _pair(out, doc)
    base = {"go": 1.20, "markdown": 2.00, "python": 1.00, "rust": 1.40}
    cand = {"go": 1.10, "markdown": 2.05, "python": 0.90, "rust": 1.30}  # 3 of 4 languages better, markdown worse
    for s_, bump in ((1, 0.0), (2, 0.02)):
        _add_lang(out, "Q0", s_, {k: v + bump for k, v in base.items()})
        _add_lang(out, "Qa", s_, {k: v + bump for k, v in cand.items()}, **cand_kw)


def test_summarize_lang_macro_decides_and_prints_per_language_deltas(tmp_path):
    out = tmp_path / "runs"
    _lang_pair(out)
    rows = {r["rung"]: r for r in L.summarize(_doc(), out, metric="lang_macro")}
    assert rows["Q0"]["lang_macro_bpb"] == {1: pytest.approx(1.4), 2: pytest.approx(1.42)}
    dec = rows["Qa"]["decision"]
    assert dec["metric"] == "lang_macro" and dec["decision"].startswith("KEEP")
    assert dec["mean_gain"] == pytest.approx(0.0625) and dec["spread"] == pytest.approx(0.0)  # paired-gain spread (equal gains on both seeds)
    ld = dec["lang_deltas"]
    assert ld["languages"] == 4 and ld["n_improved"] == 3 and ld["improved"] == ["go", "python", "rust"]
    assert ld["gains"]["python"] == pytest.approx(0.10) and ld["gains"]["markdown"] == pytest.approx(-0.05)
    assert ld["per_seed"]["go"] == {1: pytest.approx(0.10), 2: pytest.approx(0.10)}
    assert dec["metric_gain"]["lang_macro"] == pytest.approx(0.0625) and dec["metric_gain"]["val"] == pytest.approx(0.20)
    text = L.format_summary(list(rows.values()))
    for needle in ("lang_macro bpb mean=", "3/4 languages improved", "python=+0.1000", "markdown=-0.0500", "[lang_macro]"):
        assert needle in text, needle


def test_summarize_default_metric_is_unchanged_when_receipts_carry_languages(tmp_path):
    out = tmp_path / "runs"
    _lang_pair(out)
    dec = _qa(L.summarize(_doc(), out))  # auto: held-out primary set, exactly as before
    assert dec["metric"] == "heldout" and dec["decision"].startswith("KEEP") and dec["mean_gain"] == pytest.approx(0.20)
    assert dec["metric_gain"]["lang_macro"] == pytest.approx(0.0625) and dec["lang_deltas"]["n_improved"] == 3
    plain = tmp_path / "plain"
    _pair(plain)
    dec0 = _qa(L.summarize(_doc(), plain))
    assert "lang_macro" not in dec0["metric_gain"] and "lang_deltas" not in dec0
    assert "lang_macro" not in L.format_summary(L.summarize(_doc(), plain))
    nolang = _qa(L.summarize(_doc(), plain, metric="lang_macro"))  # no per-language data: identity unknown, never judged
    assert nolang["decision"] == "INCOMPARABLE" and "heldout_lang" in nolang["reason"]


@pytest.mark.parametrize(
    "cand_kw,field",
    [({"sha": "other"}, "sha256"), ({"tokens": 190_000}, "tokens_scored"), ({"tokens_per_lang": 100_000}, "tokens_per_lang"),
     ({"window": 1024}, "heldout_lang.window")],
)
def test_summarize_lang_macro_refuses_a_different_language_set_or_budget(tmp_path, cand_kw, field):
    out = tmp_path / "runs"
    _lang_pair(out, **cand_kw)
    dec = _qa(L.summarize(_doc(), out, metric="lang_macro"))
    assert dec["decision"] == "INCOMPARABLE" and any(field in m for m in dec["mismatches"]), dec
    auto = _qa(L.summarize(_doc(), out))  # the existing metrics are still judged ...
    if field == "sha256":  # ... except that F139 requires an identical data identity: other per-language files never pair
        assert auto["decision"] == "INCOMPARABLE" and any("per-language sha256" in m for m in auto["mismatches"])
        return
    assert auto["decision"].startswith("KEEP") and auto["metric_gain"]["lang_macro"] is None and "lang_deltas" not in auto


def test_summarize_lang_macro_refuses_a_missing_or_different_language_list(tmp_path):
    out = tmp_path / "runs"
    _lang_pair(out)
    for s_ in (1, 2):
        _add_lang(out, "Qa", s_, {"go": 1.0, "python": 0.9, "rust": 1.3})  # markdown dropped
    dec = _qa(L.summarize(_doc(), out, metric="lang_macro"))
    assert dec["decision"] == "INCOMPARABLE" and "languages" in dec["reason"]
    out2 = tmp_path / "runs2"
    _pair(out2)  # no language data at all
    assert _qa(L.summarize(_doc(), out2, metric="lang_macro"))["decision"] == "INCOMPARABLE"


def test_a_window_changing_rung_is_comparable_on_heldout_and_languages_but_not_on_the_val_shard(tmp_path):
    out = tmp_path / "runs"
    doc = _doc({"Qa": {"seq_len": 1024, "batch_size": 16}})
    _lang_pair(out, doc, window=1024)
    for s_ in (1, 2):  # Qa's held-out set was scored at its own window
        path = L.receipt_path(out, "Qa", s_)
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["final"]["heldout"]["clean"]["max_seq_len"] = 1024
        rec["final"]["val_tokens_scored"] = 1_031_000
        L.write_json_atomic(path, rec)
    plain = _qa(L.summarize(doc, out, metric="lang_macro"))
    assert plain["decision"] == "INCOMPARABLE" and any("spec.seq_len" in m for m in plain["mismatches"])
    doc["rungs"] = [({**r, "allow_window_change": True} if r["id"] == "Qa" else r) for r in doc["rungs"]]
    rows = L.summarize(doc, out, metric="lang_macro")
    assert _qa(rows)["decision"].startswith("KEEP") and _qa(rows)["lang_deltas"]["n_improved"] == 3
    assert _qa(L.summarize(doc, out, metric="heldout"))["decision"].startswith("KEEP")
    val = _qa(L.summarize(doc, out, metric="val"))
    assert val["decision"] == "INCOMPARABLE" and any("val_tokens_scored" in m for m in val["mismatches"])


def test_summarize_cli_json_and_text_carry_the_language_metric(tmp_path, capsys):
    out = tmp_path / "runs"
    _lang_pair(out)
    rungs = tmp_path / "rungs.json"
    rungs.write_text(json.dumps({"schema": L.RUNGS_SCHEMA, **_doc()}), encoding="utf-8")
    assert L.main(["--rungs", str(rungs), "--out-dir", str(out), "--summarize", "--metric", "lang_macro", "--only", "Qa"]) == 0
    text = capsys.readouterr().out
    assert "[lang_macro]" in text and "3/4 languages improved" in text
    assert L.main(["--rungs", str(rungs), "--out-dir", str(out), "--summarize", "--metric", "lang_macro", "--json", "--only", "Qa"]) == 0
    row = json.loads(capsys.readouterr().out)[0]
    assert row["decision"]["lang_deltas"]["n_improved"] == 3 and row["lang_macro_bpb"]["1"] == pytest.approx(1.3375)


# --------------------------------------------------------------------------------------------------------------
# multi-language shards: document starts, FIM sentinels
# --------------------------------------------------------------------------------------------------------------
def test_resolve_doc_start():
    tok = SimpleNamespace(bos_token_id=1)
    assert L.resolve_doc_start({}, tok) == (1, "bos")
    assert L.resolve_doc_start({"document_format": "<bos>{text}<eos>"}, tok) == (1, "bos")
    ml = {"document_format": "<|file_sep|>{path}\\n{code}<eos>", "file_sep_token_id": 15}
    assert L.resolve_doc_start(ml, tok) == (15, "file_sep")
    assert L.resolve_doc_start({**ml, "file_sep_token_id": None}, tok) == (None, "file_sep-literal")
    assert L.resolve_doc_start({}, SimpleNamespace(bos_token_id=None)) == (None, "none")


def test_build_config_opens_documents_at_the_shard_document_start():
    spec = L.expand_runs(tiny_rungs_doc({"config_overrides": {**TINY_OVERRIDES, "intra_doc_mask": True}}), seeds=[1])[0][0]
    assert L.build_config(spec, SimpleNamespace(tok=_FakeTok(), doc_start_id=15)).bos_token_id == 15
    assert L.build_config(spec, SimpleNamespace(tok=_FakeTok())).bos_token_id == 1  # code shards: <bos>
    with pytest.raises(ValueError, match="document-start token"):
        L.build_config(spec, SimpleNamespace(tok=_FakeTok(), doc_start_id=None))
    plain = L.expand_runs(tiny_rungs_doc(), seeds=[1])[0][0]
    assert L.build_config(plain, SimpleNamespace(tok=_FakeTok(), doc_start_id=15)).bos_token_id == 1  # no mask: unread


def test_fim_sentinels_accept_the_runtime_fim_tokens():
    names = {10: "<|fim_prefix|>", 11: "<|fim_suffix|>", 12: "<|fim_middle|>"}

    class Tok:
        def convert_ids_to_tokens(self, ids):
            return [names.get(i, "Ġthe") for i in ids]

    L.check_fim_sentinels(Tok(), None)  # the multi-language tokenizers keep FIM at 10..12
    with pytest.raises(ValueError, match="reserved"):
        L.check_fim_sentinels(Tok(), [10, 12, 11])  # order matters: prefix, suffix, middle
    with pytest.raises(ValueError, match="reserved"):
        L.check_fim_sentinels(Tok(), [10, 11, 99])


@needs_ml_tok
def test_fim_sentinels_pass_on_the_real_tokenizers():
    from transformers import PreTrainedTokenizerFast

    for d in (TOKENIZER_DIR, ML_TOKENIZER_DIR):
        L.check_fim_sentinels(PreTrainedTokenizerFast.from_pretrained(str(d), local_files_only=True), None)


def _ml_data_dir(root: Path, src: Path, *, sep_id) -> Path:
    d = root / f"ml_shards_{sep_id}"
    d.mkdir()
    for f in src.iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    man["document_format"] = "<|file_sep|>{path}\\n{code}<eos>"
    man["file_sep_token_id"] = sep_id
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d


@needs_tok
def test_file_sep_shards_use_the_file_sep_id_as_the_loader_document_start(data_dir, tmp_path, monkeypatch):
    import orrery.data_pipeline as dp

    calls: list[dict] = []
    real = dp.PinnedShardLoader

    def recording(*args, **kwargs):
        calls.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(dp, "PinnedShardLoader", recording)
    ml = _ml_data_dir(tmp_path, data_dir, sep_id=15)
    cfg = {**TINY_OVERRIDES, "intra_doc_mask": True}
    doc = tiny_rungs_doc({"eval": "none", "loader_opts": {"doc_shuffle": True, "fim_rate": 0.5}, "config_overrides": cfg})
    assert cli(tmp_path, doc, ml, tmp_path / "runs") == 0
    rec = json.loads(L.receipt_path(tmp_path / "runs", "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED" and rec["data"]["doc_start_id"] == 15 and rec["data"]["doc_start_kind"] == "file_sep"
    assert rec["model"]["config"]["bos_token_id"] == 15 and calls[0]["bos_id"] == 15


@needs_tok
def test_shards_without_a_document_start_refuse_fim_and_doc_shuffle(data_dir, tmp_path):
    lit = _ml_data_dir(tmp_path, data_dir, sep_id=None)
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc({"eval": "none", "loader_opts": {"fim_rate": 0.5}}), lit, out) == 1
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "FAILED" and "start token" in rec["error"]["message"]
    assert cli(tmp_path, tiny_rungs_doc({"eval": "none"}), lit, tmp_path / "runs_plain") == 0  # plain LM training is fine


# --------------------------------------------------------------------------------------------------------------
# the L rungs (rungs_lane_ladder_eval.json)
# --------------------------------------------------------------------------------------------------------------
L_IDS = ["L1_fim0.5", "L2_fim0.9", "L3_seq1024", "L4_seq4096", "L5_intra_doc", "L6_pkm", "L7_moe4x_top1", "L7_moe4x_top2"]


def _merged_doc() -> dict:
    # the lane's rungs are part of rungs.json since the integration (compare_to Q0L + per-language held-out dir)
    return merged_doc(L.DEFAULT_RUNGS, FRAGMENT, "ladder_eval")


def test_fragment_merges_into_rungs_json_and_expands(tmp_path):
    frag = json.loads(FRAGMENT.read_text(encoding="utf-8"))
    assert [r["id"] for r in frag["rungs"]] == L_IDS
    for rung in frag["rungs"]:
        assert set(rung) >= {"id", "group", "run", "hypothesis", "export_cost"} and isinstance(rung["export_cost"], bool)
        assert set(rung["run"]) <= set(L.RUN_KEYS)
    path = tmp_path / "merged.json"
    path.write_text(json.dumps(_merged_doc()), encoding="utf-8")
    doc = L.load_rungs(path)  # unique ids, known run keys, baseline present
    runs = L.expand_runs(doc, only=["L1", "L2", "L3", "L4", "L5", "L6", "L7"])
    assert sorted({s["rung"] for s, _ in runs}) == sorted(L_IDS)
    for spec, meta in runs:
        L.validate_spec(spec)
        assert meta["compare_to"] == "Q0L" and meta["kind"] == "quality"
        assert spec["batch_size"] * spec["grad_accum"] * spec["seq_len"] == 32768 and spec["tokens"] == 50_000_000
    assert {m["rung"] for _, m in runs if m["export_cost"]} == {"L6_pkm", "L7_moe4x_top1", "L7_moe4x_top2"}
    q = {s["rung"]: s for s, _ in runs}
    assert q["L1_fim0.5"]["loader_opts"] == {"doc_shuffle": False, "fim_rate": 0.5}
    assert q["L2_fim0.9"]["loader_opts"]["fim_rate"] == 0.9
    assert (q["L3_seq1024"]["seq_len"], q["L3_seq1024"]["batch_size"]) == (1024, 16)
    assert (q["L4_seq4096"]["seq_len"], q["L4_seq4096"]["batch_size"]) == (4096, 4)
    assert q["L5_intra_doc"]["loader_opts"]["doc_shuffle"] is True and q["L5_intra_doc"]["config_overrides"] == {"intra_doc_mask": True}
    assert {r["id"] for r in frag["rungs"] if r.get("allow_window_change")} == {"L3_seq1024", "L4_seq4096"}
    ids = [r["id"] for r in json.loads(L.DEFAULT_RUNGS.read_text(encoding="utf-8"))["rungs"]]
    assert len(ids) == len(set(ids)) and set(L_IDS) <= set(ids)  # merged into rungs.json, no id collision


@pytest.mark.parametrize("rung", L_IDS)
def test_every_l_rung_constructs_a_model_on_cpu_and_runs_a_forward(rung):
    from orrery.modeling_orrery import OrreryForCausalLM

    spec = L.expand_runs(_merged_doc(), only=[rung], seeds=[1])[0][0]
    cfg = L.build_config(spec, SimpleNamespace(tok=_FakeTok(), doc_start_id=15))
    torch.manual_seed(0)
    model = OrreryForCausalLM(cfg)  # real 62M-class sizes on the CPU
    assert next(model.parameters()).device.type == "cpu"
    x = torch.randint(16, 32768, (1, 24))
    model.train()
    out = model(input_ids=x, labels=x, use_cache=False, return_pure_ce=True)
    assert math.isfinite(float(out.loss))
    dense = 61_884_928
    ps = model.parameter_summary()
    if rung.startswith("L7"):
        assert abs(ps["active_params_per_token"] - dense) / dense < 0.001  # equal ACTIVE params (only the routers are extra)
        assert L.moe_aux_in_loss(cfg, model) is True and out.aux_loss is not None
        assert sum(p.numel() for p in model.parameters()) > 1.2 * dense
    else:
        assert L.moe_aux_in_loss(cfg, model) is False
    if rung == "L6_pkm":
        assert model.model.pkm is not None and model.model.pkm.num_slots == 128 * 128
        assert 0.0 < (ps["active_params_per_token"] - dense) / dense < 0.01
    if rung == "L5_intra_doc":
        assert cfg.intra_doc_mask is True and cfg.bos_token_id == 15


def test_export_cost_rungs_are_exactly_the_ones_the_exporters_refuse(tmp_path):
    from orrery.export_gguf import check_exportable_config
    from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3

    merged = _merged_doc()
    for rung in L_IDS:
        spec = L.expand_runs(merged, only=[rung], seeds=[1])[0][0]
        cfg = {"num_recursions": 1, "logit_softcap": 0.0, **spec["config_overrides"]}
        ckpt = tmp_path / rung
        ckpt.mkdir()
        (ckpt / "config.json").write_text(json.dumps({"model_type": "orrery", **cfg}), encoding="utf-8")
        cost = bool(next(r for r in merged["rungs"] if r["id"] == rung)["export_cost"])
        if cost:
            with pytest.raises(ValueError, match="counterpart|dense"):  # refused before any tensor is read
                export_orrery_to_hf_qwen3(ckpt, tmp_path / f"{rung}_out")
        else:
            check_exportable_config(cfg)  # raises if the exporter would refuse
            assert int(cfg.get("num_experts", 1)) == 1
    with pytest.raises(ValueError, match="counterpart"):
        check_exportable_config({"num_recursions": 1, "use_pkm_memory": True})


@needs_ml_tok
@pytest.mark.parametrize(
    "extra,aux",
    [
        ({"num_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 64, "shared_expert_intermediate_size": 64}, True),
        ({"use_pkm_memory": True, "pkm_subkeys": 16, "pkm_top_k": 4, "pkm_dim": 32, "pkm_device": "cuda"}, False),
    ],
)
def test_moe_and_pkm_rungs_train_evaluate_and_score_languages_end_to_end(tmp_path, ml_data_dir, extra, aux):
    data_dir = ml_data_dir
    d = write_lang_dir(tmp_path, {"go": _lang_rows("go", 10), "rust": _lang_rows("rust", 10)})
    run = {"config_overrides": {**TINY_OVERRIDES, **extra}, "heldout_lang_dir": str(d), "heldout_lang_tokens": 200}
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc(run), data_dir, out, tokenizer_dir=ML_TOKENIZER_DIR) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED" and rec["model"]["moe_aux_in_loss"] is aux
    assert rec["model"]["params_active_per_token"] < rec["model"]["params_total"]
    assert math.isfinite(rec["final"]["heldout_lang_macro_bpb"]) and rec["final"]["train_ce_last50"] > 0
    assert set(rec["final"]["heldout_lang"]["langs"]) == {"go", "rust"}


@needs_tok
def test_the_moe_balance_loss_reaches_the_optimiser_but_not_the_reported_train_ce(tmp_path, data_dir, monkeypatch):
    import orrery.modeling_orrery as mo

    seen: list[tuple[float, float]] = []
    real = mo.OrreryForCausalLM.forward

    def spy(self, *a, **k):
        out = real(self, *a, **k)
        if self.training and out.aux_loss is not None:
            seen.append((float(out.loss), float(out.aux_loss)))
        return out

    monkeypatch.setattr(mo.OrreryForCausalLM, "forward", spy)
    cfg = {**TINY_OVERRIDES, "num_experts": 4, "num_experts_per_tok": 1, "router_aux_loss_coef": 0.5}
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc({"eval": "none", "config_overrides": cfg}), data_dir, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert len(seen) == 12 and all(a > 0 for _c, a in seen)
    assert rec["final"]["train_ce_last50"] == pytest.approx(_mean(c for c, _a in seen), rel=1e-3)  # excludes the balance term
    # the coefficient only scales the auxiliary term: runs that differ in it can differ only if that term is in the objective
    out2 = tmp_path / "runs_small_coef"
    small = {**cfg, "router_aux_loss_coef": 1e-9}
    assert cli(tmp_path, tiny_rungs_doc({"eval": "none", "config_overrides": small}), data_dir, out2) == 0
    rec2 = json.loads(L.receipt_path(out2, "A", 1).read_text(encoding="utf-8"))
    assert rec2["final"]["train_ce_last50"] != rec["final"]["train_ce_last50"]


def test_ladder_still_refuses_aux_loss_heads_it_would_drop():
    # mtp_steps > 0 is supported since the mtp lane (trained on CE + w * MTP, scored on the main head); adaptive loop is not
    spec = L.expand_runs(tiny_rungs_doc({"config_overrides": {**TINY_OVERRIDES, "use_adaptive_loop": True}}), seeds=[1])[0][0]
    with pytest.raises(ValueError, match="use_adaptive_loop must be False"):
        L.build_config(spec, SimpleNamespace(tok=_FakeTok()))
    spec = L.expand_runs(tiny_rungs_doc({"config_overrides": {**TINY_OVERRIDES, "mtp_loss_weight": -0.1}}), seeds=[1])[0][0]
    with pytest.raises(ValueError, match="mtp_loss_weight >= 0"):
        L.build_config(spec, SimpleNamespace(tok=_FakeTok()))


# --------------------------------------------------------------------------------------------------------------
# optim lane: ``optim_opts`` run key and the O rungs fragment
# --------------------------------------------------------------------------------------------------------------
OPTIM_FRAGMENT = HERE / "rungs_lane_optim.json"


def _merged_with_optim_fragment() -> dict:
    # the lane's rungs are part of rungs.json since the integration (compare_to Q0L + per-language held-out dir)
    merged_doc(L.DEFAULT_RUNGS, OPTIM_FRAGMENT, "optim")
    return L.load_rungs(L.DEFAULT_RUNGS)


def test_optim_opt_keys_match_the_optimizer_and_trainer_signatures():
    import inspect

    from orrery.muon import HybridMuonAdamW

    params = set(inspect.signature(HybridMuonAdamW.from_model).parameters)
    assert set(L.OPTIM_OPT_KEYS) - set(L.NON_OPTIMIZER_OPT_KEYS) <= params
    assert L.OPTIM_OPT_DEFAULTS["z_loss_coef"] == 0.0 and "optim_opts" in L.RUN_KEYS
    for key, default in L.OPTIM_OPT_DEFAULTS.items():
        if key not in L.NON_OPTIMIZER_OPT_KEYS:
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
        assert meta["export_cost"] is False and meta["group"] == "O" and meta["compare_to"] == "Q0L"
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
    # the pre-existing rungs are untouched by the merge: Q-rungs and the baseline keep the baseline optimizer
    assert by_rung["Q4"][0]["optim_opts"] == {}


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
    from orrery.artifact_paths import default_work_root

    try:
        work_root = default_work_root()
    except ValueError:
        return None
    candidate = work_root / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
    return candidate if (candidate / "tokenizer.json").is_file() else None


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


# --------------------------------------------------------------------------------------------------------------
# C5-MU: optim_opts.mu_centering / mu_loss_coef (embedding-mean controls)
# --------------------------------------------------------------------------------------------------------------
_PIN_FP = {"manifest_sha256": "a", "tokenizer_json_sha256": "b"}
_PIN_IDENTITY = {"code_sha256": {}, "runner_sha256": "x", "heldout_lang_sha256": None}
# Pinned from the shipped rungs.json with the pre-C5-MU runner: these must never move.
_PIN_Q0 = "0d579a38d85b0ee6b36a915e45fc82333feeede87f722de211a7503d1ebb26f5"
_PIN_O1 = "67c5794bbcc1c0aa9e25ccec293e6af578b950dfefd104087dd258c73405de9a"


def _shipped_spec(rung: str) -> dict:
    return next(s for s, _ in L.expand_runs(L.load_rungs(L.DEFAULT_RUNGS)) if s["rung"] == rung)


def _pin_hash(spec: dict) -> str:
    return L.spec_hash(spec, _PIN_FP, "cpu", _PIN_IDENTITY)


def test_mu_defaults_keep_existing_spec_hashes_pinned():
    assert _pin_hash(_shipped_spec("Q0")) == _PIN_Q0
    assert _pin_hash(_shipped_spec("O1_normuon")) == _PIN_O1
    # spelling the defaults out is the same run: neutral for the empty and the non-empty optim_opts alike
    q0 = _shipped_spec("Q0")
    assert _pin_hash(dict(q0, optim_opts={"mu_centering": False, "mu_loss_coef": 0.0})) == _PIN_Q0
    o1 = _shipped_spec("O1_normuon")
    assert _pin_hash(dict(o1, optim_opts={**o1["optim_opts"], "mu_centering": False, "mu_loss_coef": 0})) == _PIN_O1
    assert "mu_centering" not in L._hash_view(dict(o1, optim_opts={**o1["optim_opts"], "mu_centering": False}))["optim_opts"]


def test_mu_settings_change_the_spec_hash_when_on():
    q0 = _shipped_spec("Q0")
    on_c = _pin_hash(dict(q0, optim_opts={"mu_centering": True}))
    on_l = _pin_hash(dict(q0, optim_opts={"mu_loss_coef": 1e-4}))
    on_l2 = _pin_hash(dict(q0, optim_opts={"mu_loss_coef": 2e-4}))
    assert len({_PIN_Q0, on_c, on_l, on_l2}) == 4
    assert L._hash_view(dict(q0, optim_opts={"mu_centering": True}))["optim_opts"] == {"mu_centering": True}


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"mu_centering": 1}, "boolean"),
        ({"mu_centering": "true"}, "boolean"),
        ({"mu_loss_coef": -1e-4}, "mu_loss_coef"),
        ({"mu_loss_coef": float("nan")}, "mu_loss_coef"),
        ({"mu_loss_coef": float("inf")}, "mu_loss_coef"),
        ({"mu_loss_coef": "1e-4"}, "number"),
        ({"mu_loss_coef": True}, "number"),
    ],
)
def test_validate_spec_rejects_bad_mu_opts(bad, match):
    with pytest.raises(ValueError, match=match):
        L.expand_runs(tiny_rungs_doc({"optim_opts": bad}))
    assert L.expand_runs(tiny_rungs_doc({"optim_opts": {"mu_centering": True, "mu_loss_coef": 1e-4}}))
    assert L.expand_runs(tiny_rungs_doc({"optim_opts": {"mu_centering": False, "mu_loss_coef": 0}}))


def _spy_mu(monkeypatch):
    """Record every apply_mu_centering / mu_loss call and the loss handed to backward()."""
    from orrery import optim_extras as X

    calls = {"center": [], "mu": [], "backward": [], "forward": []}
    real_center, real_mu = X.apply_mu_centering, X.mu_loss

    def center(emb):
        before = emb.detach().mean(dim=0).abs().max().item()
        out = real_center(emb)
        calls["center"].append((before, emb.detach().mean(dim=0).abs().max().item()))
        return out

    def mu(emb, coef):
        out = real_mu(emb, coef)
        expect = coef * emb.detach().float().mean(dim=0).pow(2).sum()
        calls["mu"].append((float(out.detach()), float(expect), coef))
        return out

    monkeypatch.setattr(X, "apply_mu_centering", center)
    monkeypatch.setattr(X, "mu_loss", mu)
    real_backward = torch.Tensor.backward

    def backward(self, *a, **k):
        calls["backward"].append(float(self.detach()))
        return real_backward(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "backward", backward)
    from orrery.modeling_orrery import OrreryForCausalLM

    real_forward = OrreryForCausalLM.forward

    def fwd(self, *a, **k):
        out = real_forward(self, *a, **k)
        if self.training:
            calls["forward"].append(float(out.loss.detach()))
        return out

    monkeypatch.setattr(OrreryForCausalLM, "forward", fwd)
    return calls


def test_mu_centering_centres_the_embedding_after_every_step_and_is_recorded(_ladder_tokenizer, tmp_path, monkeypatch):
    calls = _spy_mu(monkeypatch)
    data = make_data_dir(tmp_path)
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc({"optim_opts": {"mu_centering": True}}), data, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED"
    assert len(calls["center"]) == 12 and not calls["mu"]
    assert all(after < 1e-6 for _, after in calls["center"])
    assert any(before > 1e-6 for before, _ in calls["center"])  # the hook did real work, it was not already centred
    assert rec["spec"]["optim_opts"] == {"mu_centering": True}
    assert rec["train"]["mu_centering"] is True and rec["train"]["mu_loss_coef"] == 0.0


def test_mu_loss_adds_the_expected_term_before_backward_and_is_recorded(_ladder_tokenizer, tmp_path, monkeypatch):
    calls = _spy_mu(monkeypatch)
    data = make_data_dir(tmp_path)
    out = tmp_path / "runs"
    coef = 1e7  # the fresh-init embedding mean is ~1e-4 per unit, so a large coef makes the term ~0.01-1 (visible)
    assert cli(tmp_path, tiny_rungs_doc({"optim_opts": {"mu_loss_coef": coef}}), data, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED" and not calls["center"]
    assert len(calls["mu"]) == len(calls["backward"]) == len(calls["forward"]) == 12  # grad_accum 1
    for (got, expect, c), fwd_loss, bwd_loss in zip(calls["mu"], calls["forward"], calls["backward"]):
        assert c == coef and got > 1e-3 and abs(got - expect) <= 1e-4 * expect
        assert abs(bwd_loss - (fwd_loss + got)) <= 1e-4 * max(1.0, abs(bwd_loss))
    assert rec["train"]["mu_loss_coef"] == coef and rec["train"]["mu_centering"] is False
    # the reported train CE stays the pure main-head CE: it must not carry the mu term
    assert abs(rec["final"]["train_ce_last50"] - sum(calls["forward"]) / 12) < 1e-4


def test_mu_loss_is_scaled_by_grad_accum(_ladder_tokenizer, tmp_path, monkeypatch):
    """With grad_accum 2 each micro-batch backprops (CE + mu) / 2, so the mu term is coef * ||mean||^2 / accum."""
    calls = _spy_mu(monkeypatch)
    data = make_data_dir(tmp_path)
    out = tmp_path / "runs"
    coef = 1e7  # the fresh-init embedding mean is ~1e-4 per unit, so a large coef makes the term ~0.01-1 (visible)
    extra = {"optim_opts": {"mu_loss_coef": coef}, "grad_accum": 2, "tokens": SEQ * BATCH * 2 * 12}
    assert cli(tmp_path, tiny_rungs_doc(extra), data, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED"
    assert len(calls["mu"]) == len(calls["backward"]) == len(calls["forward"]) == 24  # 12 steps x 2 micro-batches
    for (got, expect, c), fwd_loss, bwd_loss in zip(calls["mu"], calls["forward"], calls["backward"]):
        assert c == coef and got > 1e-3 and abs(got - expect) <= 1e-4 * expect
        assert abs(bwd_loss - (fwd_loss + got) / 2.0) <= 1e-4 * max(1.0, abs(bwd_loss))


def test_mu_defaults_leave_the_run_untouched(_ladder_tokenizer, tmp_path, monkeypatch):
    calls = _spy_mu(monkeypatch)
    data = make_data_dir(tmp_path)
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc(), data, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert not calls["center"] and not calls["mu"]
    assert rec["train"]["mu_centering"] is False and rec["train"]["mu_loss_coef"] == 0.0
    assert rec["spec"]["optim_opts"] == {}


@pytest.mark.parametrize("opts", [{"mu_centering": True}, {"mu_loss_coef": 1e-4}])
def test_mu_refuses_untied_embeddings(_ladder_tokenizer, tmp_path, opts):
    data = make_data_dir(tmp_path)
    out = tmp_path / "runs"
    doc = tiny_rungs_doc({"optim_opts": opts})
    doc["rungs"][0]["run"]["config_overrides"]["tie_word_embeddings"] = False
    cli(tmp_path, doc, data, out)
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "FAILED"
    assert rec["error"]["type"] == "ValueError" and "untied embeddings" in rec["error"]["message"]


# --------------------------------------------------------------------------------------------------------------
# lane fragment: MTP rungs (training-only auxiliary heads; the ladder scores the main head only)
# --------------------------------------------------------------------------------------------------------------
def test_mtp_lane_fragment_merges_into_rungs_json_and_every_rung_builds():
    from orrery.modeling_orrery import OrreryForCausalLM

    frag_path = HERE / "rungs_lane_mtp.json"
    frag = json.loads(frag_path.read_text(encoding="utf-8"))
    assert frag["schema"] == "orrery-ladder-rung-fragment-v1" and frag["lane"] == "mtp"
    assert [r["id"] for r in frag["rungs"]] == ["M1_mtp1_w0.3", "M2_mtp2_w0.3", "M3_mtp1_w0.1"]
    for rung in frag["rungs"]:
        assert set(rung["run"]) <= set(L.RUN_KEYS), rung["id"]
        assert rung["export_cost"] is False and rung["hypothesis"] and rung["group"] == "M"

    # the lane's rungs are part of rungs.json since the integration (compare_to Q0L + per-language held-out dir)
    doc = merged_doc(L.DEFAULT_RUNGS, frag_path, "mtp")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        merged = Path(tmp) / "rungs.json"
        merged.write_text(json.dumps(doc), encoding="utf-8")
        loaded = L.load_rungs(merged)
    runs = L.expand_runs(loaded, only=["M"])
    meta = {m["rung"]: m for _, m in runs}
    assert set(meta) == {"M1_mtp1_w0.3", "M2_mtp2_w0.3", "M3_mtp1_w0.1"}
    assert all(m["compare_to"] == "Q0L" and not m["export_cost"] for m in meta.values())
    assert sorted(s["seed"] for s, _ in runs if s["rung"] == "M1_mtp1_w0.3") == [1337, 2027]
    assert sorted(s["seed"] for s, _ in runs if s["rung"] == "M3_mtp1_w0.1") == [1337, 2027]
    ctx = SimpleNamespace(tok=_FakeTok())
    expect = {"M1_mtp1_w0.3": (1, 0.3), "M2_mtp2_w0.3": (2, 0.3), "M3_mtp1_w0.1": (1, 0.1)}
    for spec, _ in runs:
        L.validate_spec(spec)
        assert spec["preset"] == "zero-core-62m-gqa" and spec["tokens"] == 50_000_000
        cfg = L.build_config(spec, ctx)
        assert (cfg.mtp_steps, cfg.mtp_loss_weight) == expect[spec["rung"]]
        with torch.device("meta"):
            model = OrreryForCausalLM(cfg)
        assert len(model.mtp_heads) == cfg.mtp_steps


@needs_tok
def test_mtp_run_logs_main_ce_and_mtp_separately_and_scores_the_main_head_only(data_dir, tmp_path):
    out = tmp_path / "runs"
    doc = tiny_rungs_doc({"config_overrides": {**TINY_OVERRIDES, "mtp_steps": 2, "mtp_loss_weight": 0.3}})
    assert cli(tmp_path, doc, data_dir, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED"
    assert rec["model"]["config"]["mtp_steps"] == 2 and rec["model"]["config"]["mtp_loss_weight"] == 0.3
    fin = rec["final"]
    assert fin["mtp_steps"] == 2 and fin["mtp_loss_weight"] == 0.3
    assert math.isfinite(fin["train_mtp_last50"]) and fin["train_mtp_last50"] > 0.0
    assert math.isfinite(fin["train_ce_last50"]) and fin["train_ce_last50"] != fin["train_mtp_last50"]
    assert all("train_mtp_recent" in p for p in rec["curve"])
    assert math.isfinite(fin["val_bpb"]) and math.isfinite(fin["heldout_primary_bpb"])
    # a run without MTP carries none of the MTP fields
    out0 = tmp_path / "runs0"
    assert cli(tmp_path, tiny_rungs_doc(), data_dir, out0) == 0
    rec0 = json.loads(L.receipt_path(out0, "A", 1).read_text(encoding="utf-8"))
    assert "train_mtp_last50" not in rec0["final"] and all("train_mtp_recent" not in p for p in rec0["curve"])


@needs_tok
def test_val_bpb_and_heldout_ignore_the_mtp_heads(data_dir):
    """Val-shard bpb and the held-out scorer must read the main head only, with MTP heads present and non-trivial."""
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import PRESETS

    ctx = L.DataContext(data_dir, TOKENIZER_DIR)
    kw = dict(PRESETS["zero-core-smoke-60m"])
    kw.update(TINY_OVERRIDES, vocab_size=len(ctx.tok), bos_token_id=1, eos_token_id=2, pad_token_id=0, mtp_steps=2,
              mtp_loss_weight=5.0)
    torch.manual_seed(0)
    model = OrreryForCausalLM(OrreryConfig(**kw)).eval()
    with torch.no_grad():
        for p in model.mtp_heads.parameters():
            p.add_(0.5 * torch.randn_like(p))
    seq, bs, n_batches = 32, 2, 5
    res = L.eval_val_shard(model, ctx, seq_len=seq, batch_size=bs, min_tokens=n_batches * bs * (seq - 1),
                           device=torch.device("cpu"), want_unigram=False)
    toks = torch.from_numpy(np.fromfile(ctx.val_shard, dtype="<u2")[: n_batches * bs * seq].astype(np.int64)).view(-1, seq)
    with torch.no_grad():
        logits = model(input_ids=toks, use_cache=False).logits.float()
        full = model(input_ids=toks, labels=toks, use_cache=False)
    ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), toks[:, 1:].reshape(-1), reduction="sum")
    assert res["val_ce_nats"] == pytest.approx(float(ce) / res["val_tokens_scored"], rel=1e-4)
    # the unscored path would have been polluted: the full training loss differs from the main-head CE
    assert full.mtp_loss is not None and abs(float(full.loss) - float(full.ce_loss)) > 0.1
    assert float(full.ce_loss) == pytest.approx(res["val_ce_nats"], rel=1e-4)
    # the held-out scorer calls the model without labels, so it can only ever see main-head logits
    seen: list[dict] = []
    orig_forward = model.forward

    def spy(*args, **kwargs):
        seen.append(dict(kwargs))
        return orig_forward(*args, **kwargs)

    model.forward = spy  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            L.eval_heldout(model, ctx, seq_len=seq, device=torch.device("cpu"), names=list(ctx.heldout), max_docs=1)
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]
    assert seen and all("labels" not in k for k in seen)


# --------------------------------------------------------------------------------------------------------------
# per-language held-out preflight, relative-path hashing, value_embeds parameter counting
# --------------------------------------------------------------------------------------------------------------
def _lang_run_doc(lang_dir: str) -> dict:
    return tiny_rungs_doc({"heldout_lang_dir": lang_dir, "heldout_lang_tokens": 300})


@needs_ml_tok
def test_missing_lang_heldout_dir_fails_before_any_training_and_list_reports_it(tmp_path, ml_data_dir, capsys):
    out = tmp_path / "runs"
    missing = "no_such_dir_for_preflight"
    assert cli(tmp_path, _lang_run_doc(missing), ml_data_dir, out, tokenizer_dir=ML_TOKENIZER_DIR) == 2
    err = capsys.readouterr().err
    assert "preflight failed" in err and "['A']" in err and "no_such_dir_for_preflight" in err
    assert not out.exists() or list(out.iterdir()) == []  # no receipt, no step ever ran
    # an existing directory without any <lang>.jsonl is the same failure
    empty = tmp_path / "empty_lang_dir"
    empty.mkdir()
    assert cli(tmp_path, _lang_run_doc(str(empty)), ml_data_dir, out, tokenizer_dir=ML_TOKENIZER_DIR) == 2
    assert not out.exists() or list(out.iterdir()) == []
    capsys.readouterr()
    assert cli(tmp_path, _lang_run_doc(missing), ml_data_dir, out, "--list", tokenizer_dir=ML_TOKENIZER_DIR) == 0
    assert "PREFLIGHT FAIL" in capsys.readouterr().out


@needs_tok
def test_lang_heldout_refuses_a_tokenizer_without_a_single_file_sep_token(tmp_path, data_dir, capsys):
    d = write_lang_dir(tmp_path, {"go": _lang_rows("go", 4)})
    out = tmp_path / "runs"
    assert cli(tmp_path, _lang_run_doc(str(d)), data_dir, out) == 2  # code-only tok32k_code_v2: no <|file_sep|> token
    err = capsys.readouterr().err
    assert "<|file_sep|>" in err and "single" in err
    assert not out.exists() or list(out.iterdir()) == []
    assert L.lang_heldout_problems(L.expand_runs(tiny_rungs_doc()), TOKENIZER_DIR) == []  # option off: nothing to check


@needs_ml_tok
def test_lang_heldout_preflight_accepts_the_multilanguage_tokenizer(tmp_path):
    d = write_lang_dir(tmp_path, {"go": _lang_rows("go", 4)})
    runs = L.expand_runs(_lang_run_doc(str(d)))
    assert L.lang_heldout_problems(runs, ML_TOKENIZER_DIR) == []


def test_spec_hash_uses_the_relative_lang_dir_as_written():
    fp = {"manifest_sha256": "a", "tokenizer_json_sha256": "b"}
    spec = L.expand_runs(_lang_run_doc("some/rel/dir"))[0][0]
    assert spec["heldout_lang_dir"] == "some/rel/dir"
    assert L.spec_hash(spec, fp, "cpu") != L.spec_hash(L.expand_runs(tiny_rungs_doc())[0][0], fp, "cpu")
    # the machine-resolved location does not enter the hash: a different data root gives the same identity
    resolved = L.resolve_lang_dir("some/rel/dir")
    assert resolved.is_absolute() and resolved.name == "dir"
    assert L.spec_hash(spec, fp, "cpu") == L.spec_hash({**spec, "heldout_lang_dir": "some/rel/dir"}, fp, "cpu")


def test_count_params_counts_value_embeds_as_embedding_parameters():
    import torch.nn as nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(10, 4)
            self.model.value_embeds = nn.ModuleList([nn.Embedding(10, 2), nn.Embedding(10, 2)])
            self.model.layer = nn.Linear(4, 4, bias=False)
            self.lm_head = nn.Linear(4, 10, bias=False)

    c = L.count_params(M())
    assert c["embedding"] == 40 + 20 + 20 + 40 and c["non_embedding"] == 16 and c["total"] == 136


def test_export_cost_matches_the_exporter():
    """A rung whose config the GGUF / Qwen3 exporter refuses must carry export_cost: it doubles the KEEP bar.

    Q4 (kv_short_conv) was missing the flag and was judged KEEP against the 1x bar.
    """
    from orrery.export_gguf import check_exportable_config

    runs = L.expand_runs(L.load_rungs(L.DEFAULT_RUNGS))
    ctx = SimpleNamespace(tok=_FakeTok())
    unflagged: dict[str, str] = {}
    seen: set[str] = set()
    for spec, meta in runs:
        if spec["rung"] in seen:
            continue
        seen.add(spec["rung"])
        try:
            check_exportable_config(L.build_config(spec, ctx).to_dict())
        except ValueError as exc:
            if not meta["export_cost"]:
                unflagged[spec["rung"]] = str(exc)[:90]
    assert not unflagged, unflagged


def test_runner_sha256_is_the_code_that_was_imported(monkeypatch):
    """A receipt's runner hash names the runner that is executing, not the file on disk when it is written.

    A ladder edit mid-run once stamped every later receipt with a hash of code the process never loaded.
    """
    on_disk_at_import = hashlib.sha256(Path(L.__file__).read_bytes()).hexdigest()
    assert L.RUNNER_SHA256 == on_disk_at_import
    # Simulate the runner file changing on disk after import: env_info must keep reporting the imported code.
    monkeypatch.setattr(L, "_sha256_file", lambda path: "edited-after-import")
    assert L.env_info(torch.device("cpu"))["runner_sha256"] == on_disk_at_import
