"""C13-A2 tests: CPU, tiny fixture, no GPU / network."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE), str(HERE.parent / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_mtp_head_posthoc as P  # noqa: E402
from orrery.tests.test_mtp_lane import _make_sensitive_model, _tiny_cfg  # noqa: E402


def _periodic(n: int) -> np.ndarray:
    return (np.arange(n) * 7 % 100 + 3).astype(np.uint16)  # token t+2 is a function of token t+1: learnable


def _batcher(seq: int = 24, bsz: int = 4):
    data = torch.from_numpy(_periodic(4096).astype(np.int64))
    state = {"i": 0}

    def nxt() -> torch.Tensor:
        rows = []
        for _ in range(bsz):
            s = (state["i"] * 13) % (len(data) - seq)
            rows.append(data[s : s + seq])
            state["i"] += 1
        return torch.stack(rows)

    return nxt


def _trunk() -> object:
    return _make_sensitive_model(_tiny_cfg(mtp_steps=0))


def _trunk_state(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("mtp_heads.")}


def test_trunk_is_bit_identical_main_logits_unchanged_and_mtp_loss_falls():
    model = _trunk()
    assert model.mtp_heads is None
    ids = torch.randint(3, 120, (2, 20), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits_before = model(input_ids=ids, use_cache=False).logits.clone()
    digest_before, state_before = P.trunk_digest(model), _trunk_state(model)

    P.attach_fresh_head(model, seed=3)
    assert model.config.mtp_steps == 1 and len(model.mtp_heads) == 1
    losses = P.train_head(model, _batcher(), steps=40, lr=1e-2)

    assert P.trunk_digest(model) == digest_before
    after = _trunk_state(model)
    assert after.keys() == state_before.keys() and all(torch.equal(state_before[k], after[k]) for k in after)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids, use_cache=False).logits, logits_before)
    assert np.mean(losses[-5:]) < 0.8 * np.mean(losses[:5]), losses
    assert all(np.isfinite(losses))


def test_only_head_parameters_require_grad():
    model = _trunk()
    P.attach_fresh_head(model, seed=0)
    head_params = P.freeze_all_but_head(model)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("mtp_heads.") for n in trainable)
    assert sum(p.numel() for p in head_params) == sum(p.numel() for p in model.mtp_heads.parameters())


def test_existing_head_is_replaced_and_multi_head_checkpoints_are_refused():
    one = _make_sensitive_model(_tiny_cfg(mtp_steps=1))
    old = one.mtp_heads[0]
    P.attach_fresh_head(one, seed=5)
    assert one.mtp_heads[0] is not old and len(one.mtp_heads) == 1
    two = _make_sensitive_model(_tiny_cfg(mtp_steps=2))
    with pytest.raises(ValueError, match="single-step"):
        P.attach_fresh_head(two, seed=5)


def test_head_init_is_seeded():
    a, b = _trunk(), _trunk()
    P.attach_fresh_head(a, seed=9)
    P.attach_fresh_head(b, seed=9)
    assert all(torch.equal(x, y) for x, y in zip(a.mtp_heads.parameters(), b.mtp_heads.parameters()))


def test_budget_and_step_planning():
    assert P.plan_steps(1000, 10, 5, 2) == 10
    assert P.plan_steps(1001, 10, 5, 2) == 11
    ns = P.parse_args(["--trunk-checkpoint", "x", "--out", "y", "--trunk-tokens", "1000000"])
    assert P.token_budget(ns) == 100_000
    with pytest.raises(SystemExit):
        P.token_budget(P.parse_args(["--trunk-checkpoint", "x", "--out", "y"]))
    with pytest.raises(SystemExit):
        P.token_budget(P.parse_args(["--trunk-checkpoint", "x", "--out", "y", "--tokens", "5", "--trunk-tokens", "9"]))
    assert P.head_lr(0, 100, 1.0, 0.1) < 1.0 and P.head_lr(99, 100, 1.0, 0.1) == pytest.approx(0.1, abs=0.02)


def test_cli_end_to_end_writes_loadable_checkpoint_and_receipt_then_bench_runs_on_it(tmp_path):
    from orrery.modeling_orrery import OrreryForCausalLM

    model = _trunk()
    model.save_pretrained(tmp_path / "trunk", safe_serialization=True)
    shard = tmp_path / "train.bin"
    shard.write_bytes(_periodic(2048).tobytes())
    rec = P.main(
        [
            "--trunk-checkpoint", str(tmp_path / "trunk"), "--out", str(tmp_path / "out"), "--shard", str(shard),
            "--tokens", "1920", "--seq-len", "24", "--batch-size", "4", "--lr", "1e-2", "--device", "cpu", "--seed", "4",
        ]
    )
    assert rec["steps"] == 20 and rec["trunk_unchanged"] is True and rec["trunk_sha256_before"] == rec["trunk_sha256_after"]
    assert rec["mtp_loss_last"] < rec["mtp_loss_first"]
    text = (tmp_path / "out" / "posthoc_receipt.json").read_text(encoding="utf-8")
    assert json.loads(text)["steps"] == 20
    assert rec["trunk_checkpoint"] == "trunk" and rec["shards"] == ["train.bin"]  # names, not local paths
    assert str(tmp_path).lower() not in json.dumps(rec).replace("\\\\", "\\").lower()
    reloaded = OrreryForCausalLM.from_pretrained(tmp_path / "out", dtype=torch.float32).eval()
    assert reloaded.config.mtp_steps == 1 and len(reloaded.mtp_heads) == 1
    assert P.trunk_digest(reloaded) == rec["trunk_sha256_before"]

    import mtp_speculative_bench as B

    g = torch.Generator().manual_seed(2)
    report = B.run_bench(reloaded, [torch.randint(3, 120, (1, 8), generator=g)], 8, repeats=1)
    assert report["lossless"] is True


def _mean_kl_to_trunk(model, ids: torch.Tensor) -> float:
    import torch.nn.functional as F

    with torch.no_grad():
        h = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        cur_h = h[:, :-2, :]
        teacher_h = h[:, 1:-1, :]
        next_emb = model.model.embed_tokens(ids[:, 1:-1])
        mtp_h = model.mtp_heads[0](cur_h, next_emb)
        t_logits = F.linear(teacher_h, model.lm_head.weight).float()
        s_logits = F.linear(mtp_h, model.lm_head.weight).float()
        kl = F.kl_div(F.log_softmax(s_logits, dim=-1), F.softmax(t_logits, dim=-1), reduction="batchmean")
        return float(kl)


def test_self_distill_kl_reduces_kl_to_frozen_trunk_and_keeps_trunk_bit_identical():
    model = _trunk()
    ids = torch.randint(3, 120, (2, 24), generator=torch.Generator().manual_seed(7))
    digest_before, state_before = P.trunk_digest(model), _trunk_state(model)

    P.attach_fresh_head(model, seed=11)
    kl_before = _mean_kl_to_trunk(model, ids)
    losses = P.train_head(
        model,
        _batcher(),
        steps=35,
        lr=1e-2,
        self_distill_alpha=0.5,
        self_distill_temp=1.0,
    )
    kl_after = _mean_kl_to_trunk(model, ids)

    assert P.trunk_digest(model) == digest_before
    after = _trunk_state(model)
    assert after.keys() == state_before.keys() and all(torch.equal(state_before[k], after[k]) for k in after)
    assert all(np.isfinite(losses))
    assert np.mean(losses[-5:]) < 0.85 * np.mean(losses[:5]), losses
    assert kl_after < kl_before, (kl_before, kl_after)


def test_self_distill_pure_kl_and_validation_guards():
    model = _trunk()
    P.attach_fresh_head(model, seed=2)
    with pytest.raises(ValueError, match="self_distill_alpha"):
        P.train_head(model, _batcher(), steps=1, lr=1e-3, self_distill_alpha=-0.1)
    with pytest.raises(ValueError, match="self_distill_alpha"):
        P.train_head(model, _batcher(), steps=1, lr=1e-3, self_distill_alpha=1.2)
    with pytest.raises(ValueError, match="self_distill_temp"):
        P.train_head(model, _batcher(), steps=1, lr=1e-3, self_distill_alpha=0.5, self_distill_temp=0.0)
    losses = P.train_head(model, _batcher(), steps=10, lr=1e-2, self_distill_alpha=1.0, self_distill_temp=1.5)
    assert len(losses) == 10 and all(np.isfinite(losses))


def test_self_distill_cli_records_receipt_and_passes_speculative_bench(tmp_path):
    from orrery.modeling_orrery import OrreryForCausalLM
    import mtp_speculative_bench as B

    model = _trunk()
    model.save_pretrained(tmp_path / "trunk", safe_serialization=True)
    shard = tmp_path / "train.bin"
    shard.write_bytes(_periodic(2048).tobytes())
    rec = P.main(
        [
            "--trunk-checkpoint", str(tmp_path / "trunk"),
            "--out", str(tmp_path / "out"),
            "--shard", str(shard),
            "--tokens", "1920",
            "--seq-len", "24",
            "--batch-size", "4",
            "--lr", "1e-2",
            "--device", "cpu",
            "--seed", "4",
            "--self-distill-alpha", "0.5",
            "--self-distill-temp", "1.2",
        ]
    )
    assert rec["trunk_unchanged"] is True
    assert rec["self_distill_alpha"] == pytest.approx(0.5)
    assert rec["self_distill_temp"] == pytest.approx(1.2)
    assert rec["mtp_loss_last"] < rec["mtp_loss_first"]
    reloaded = OrreryForCausalLM.from_pretrained(tmp_path / "out", dtype=torch.float32).eval()
    report = B.run_bench(reloaded, [torch.randint(3, 120, (1, 8), generator=torch.Generator().manual_seed(3))], 8, repeats=1)
    assert report["lossless"] is True
