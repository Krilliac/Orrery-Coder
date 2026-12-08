"""C13-A1 tests: CPU, tiny models, no GPU / network."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mtp_speculative_bench as B  # noqa: E402
from orrery.tests.test_mtp_lane import _greedy_reference, _make_sensitive_model, _OracleHead, _tiny_cfg  # noqa: E402
from orrery.v3_core import speculative_mtp_step  # noqa: E402

NEW = 10


def _prompts(n: int = 2, length: int = 7) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(11)
    return [torch.randint(3, 120, (1, length), generator=g) for _ in range(n)]


def _oracle_step(model, oracle, prompts, *, wrong: bool):
    refs = {tuple(p[0].tolist()): _greedy_reference(model, p, NEW + 3) for p in prompts}
    vocab = model.config.vocab_size

    def step(m, ids, cache, return_cache=False):
        ref = next(r for k, r in refs.items() if tuple(ids[0, : len(k)].tolist()) == k)
        true_tok2 = int(ref[0, ids.shape[1] + 1].item())
        oracle.target = (true_tok2 + 1) % vocab if wrong else true_tok2
        return speculative_mtp_step(m, ids, cache, return_cache=return_cache)

    return step


def _oracle_model():
    model = _make_sensitive_model(_tiny_cfg())
    oracle = _OracleHead(model.lm_head.weight)
    model.mtp_heads[0] = oracle
    return model, oracle


def test_trained_shape_head_is_lossless_and_reports_everything():
    model = _make_sensitive_model(_tiny_cfg())
    rep = B.run_bench(model, _prompts(), NEW, repeats=2)
    assert rep["lossless"] is True and rep["n_prompts"] == 2 and rep["repeats"] == 2
    assert 0.0 <= rep["acceptance_rate"] <= 1.0
    assert rep["tokens_per_step"] == pytest.approx(1.0 + rep["acceptance_rate"])
    assert rep["trunk_forwards_per_step"] >= 2.0  # draft pass + verify pass per step
    assert rep["plain_trunk_forwards"] == 2 * NEW
    for key in ("plain_tok_s", "spec_tok_s"):
        s = rep[key]
        assert s["min"] <= s["median"] <= s["max"] and s["median"] > 0
    assert rep["speedup"] > 0
    json.dumps(rep)


def test_forced_perfect_draft_accepts_everything_with_identical_stream():
    prompts = _prompts()
    model, oracle = _oracle_model()
    rep = B.run_bench(model, prompts, NEW, repeats=1, step_fn=_oracle_step(model, oracle, prompts, wrong=False))
    assert rep["acceptance_rate"] == 1.0 and rep["lossless"] is True
    assert rep["tokens_per_step"] == 2.0


def test_forced_wrong_draft_accepts_nothing_and_stream_stays_identical():
    prompts = _prompts()
    model, oracle = _oracle_model()
    rep = B.run_bench(model, prompts, NEW, repeats=1, step_fn=_oracle_step(model, oracle, prompts, wrong=True))
    assert rep["acceptance_rate"] == 0.0 and rep["lossless"] is True
    assert rep["tokens_per_step"] == 1.0


def test_bench_refuses_when_the_speculative_stream_diverges():
    model = _make_sensitive_model(_tiny_cfg())

    def corrupt(m, ids, cache, return_cache=False):
        out_ids, acc, c = speculative_mtp_step(m, ids, cache, return_cache=True)
        out_ids = out_ids.clone()
        out_ids[0, -1] = (out_ids[0, -1] + 1) % m.config.vocab_size
        return out_ids, acc, c

    with pytest.raises(B.LosslessnessError, match="differs"):
        B.run_bench(model, _prompts(1), NEW, repeats=1, step_fn=corrupt)


def test_bench_rejects_a_model_without_mtp_head():
    model = _make_sensitive_model(_tiny_cfg(mtp_steps=0))
    with pytest.raises(ValueError, match="no MTP head"):
        B.run_bench(model, _prompts(1), NEW, repeats=1)


def test_cli_end_to_end_on_a_saved_checkpoint_and_a_token_shard(tmp_path):
    model = _make_sensitive_model(_tiny_cfg())
    model.save_pretrained(tmp_path / "ckpt", safe_serialization=True)
    shard = tmp_path / "val.bin"
    shard.write_bytes(np.random.default_rng(0).integers(3, 120, 200, dtype=np.uint16).tobytes())
    out = tmp_path / "report.json"
    rep = B.main(
        [
            "--checkpoint", str(tmp_path / "ckpt"), "--shard", str(shard), "--prompts", "2", "--prompt-len", "8",
            "--new-tokens", "6", "--repeats", "1", "--device", "cpu", "--dtype", "float32", "--out", str(out),
        ]
    )
    assert json.loads(out.read_text(encoding="utf-8"))["lossless"] is True
    assert rep["n_prompts"] == 2
    assert rep["checkpoint"] == "ckpt"  # name, not a local path
    assert str(tmp_path).lower() not in json.dumps(rep).replace("\\\\", "\\").lower()
