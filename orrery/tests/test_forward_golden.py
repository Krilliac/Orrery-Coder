"""forward stays bitwise what it was before the pipeline seams (817982e): loss and every gradient, by hash.

See golden_forward_cases.py for the cases, how the fixture was made and how to regenerate it. The hashes are specific to
CPU kernels and the torch version, so the test skips on any other torch version.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.tests.golden_forward_cases import CASES, deterministic_cpu, run_case  # noqa: E402

GOLDEN = json.loads(Path(__file__).with_name("golden_forward_hashes.json").read_text(encoding="utf-8"))


def test_fixture_covers_every_case():
    assert set(GOLDEN["cases"]) == set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_forward_matches_pre_seam_golden_bitwise(name):
    if torch.__version__ != GOLDEN["torch_version"]:
        pytest.skip(f"golden hashes were recorded on torch {GOLDEN['torch_version']}, this is {torch.__version__}")
    with deterministic_cpu():
        got = run_case(name, OrreryConfig, OrreryForCausalLM)
    want = GOLDEN["cases"][name]
    assert got["loss_sha256"] == want["loss_sha256"], (got["loss"], want["loss"])
    assert set(got["grad_sha256"]) == set(want["grad_sha256"])
    differing = sorted(n for n, h in want["grad_sha256"].items() if got["grad_sha256"][n] != h)
    assert not differing, differing
