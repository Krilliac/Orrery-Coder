"""CPU checks for periodic validation diagnostics. The headline evaluation stays unchanged."""
from __future__ import annotations

import hashlib
import json
import math
import struct

import pytest
import torch

from orrery import train_lm
from orrery.tests.test_audit_train import _events
from orrery.tests.test_bpb import CPU, _model, _reference_nll
from orrery.tests.test_training_fixes import run_env  # noqa: F401


def _digest(batches):
    encoded = bytearray()
    for x in batches:
        encoded.extend(struct.pack("<QQ", *x.shape))
        for token in x.flatten().tolist():
            encoded.extend(struct.pack("<q", token))
    return hashlib.sha256(encoded).hexdigest()


def _sample():
    x = torch.arange(27).reshape(9, 3).t()
    return [x[:2], x[2:]]


def test_batch_trace_matches_direct_loss_and_preserves_summary_and_forward_count():
    model = _model(128)
    batches = _sample()
    table = torch.arange(128) % 5
    plain = train_lm.evaluate_val(model, batches, CPU, byte_table=table)
    trace = {}
    seen = []
    model.train()
    hook = model.register_forward_hook(lambda *args: seen.append(1))
    try:
        actual = train_lm.evaluate_val(model, batches, CPU, byte_table=table, batch_trace=trace)
    finally:
        hook.remove()
    assert model.training and len(seen) == len(batches)
    assert actual == plain
    assert set(trace) == {"sha256", "batches"} and trace["sha256"] == _digest(batches)
    assert len(trace["batches"]) == 2
    model.eval()
    for (n, width, size, nll), x in zip(trace["batches"], batches, strict=True):
        assert (n, width) == tuple(x.shape)
        assert size == int(table[x[:, 1:]].sum())
        assert nll == pytest.approx(_reference_nll(model, [x]), rel=1e-5)
    total = math.fsum(row[3] for row in trace["batches"])
    assert actual["val_bpb"] == pytest.approx(total / actual["val_bytes"] / math.log(2), rel=1e-6)


def test_trace_digest_covers_input_only_columns_and_grouping_with_missing_byte_table():
    model = _model(128)
    batches = _sample()
    changed = [b.clone() for b in batches]
    changed[0][0, 0] += 1
    digests = set()
    for group in (batches, changed, [torch.cat(batches)], list(reversed(batches))):
        trace = {}
        train_lm.evaluate_val(model, group, CPU, batch_trace=trace)
        assert all(row[2] is None for row in trace["batches"])
        assert trace["sha256"] == _digest(group)
        digests.add(trace["sha256"])
    assert len(digests) == 4


def test_multi_family_trace_keeps_separate_slices_and_original_weighting():
    model = _model(128)
    batches = _sample()
    table = torch.ones(128, dtype=torch.long)
    groups = [("first", 1.0, batches), ("second", 4.0, batches[-1:])]
    original = train_lm.evaluate_val_families(model, groups, CPU, table)
    trace = {}
    result = train_lm.evaluate_val_families(model, groups, CPU, table, batch_trace=trace)
    assert result == original
    assert set(trace) == {"first", "second"}
    for key, _, rows in groups:
        assert trace[key]["sha256"] == _digest(rows)
        assert len(trace[key]["batches"]) == len(rows)


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_batch_trace_is_only_in_periodic_eval_events(run_env, enabled):
    extra = ["--val-batch-trace"] if enabled else []
    args = run_env["argv"]("--steps", "3", "--eval-every", "1", "--save-state-every", "0",
                           "--val-batches", "2", "--eval-batch-size", "3", *extra)
    result = train_lm.main(args)
    records = _events(run_env["out"], "eval")
    assert records
    assert "val_batch_trace" not in json.dumps(result["history"])
    assert "val_batch_trace" not in json.dumps(result["final_val"])
    for event in records:
        assert ("val_batch_trace" in event) == enabled
        if enabled:
            trace = event["val_batch_trace"]
            assert len(trace["sha256"]) == 64
            batches = trace["batches"]
            assert [row[:2] for row in batches] == [[3, 16], [1, 16]]
            assert sum(n * (width - 1) for n, width, _, _ in batches) == event["val_tokens"]
            assert sum(row[2] for row in batches) == event["val_bytes"]
            bpb = math.fsum(row[3] for row in batches) / math.log(2) / event["val_bytes"]
            assert bpb == pytest.approx(event["val_bpb"], rel=1e-6)
