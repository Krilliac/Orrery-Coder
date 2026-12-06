"""C5-U2: ``posttrain_code --reinit-control-rows mean`` (default none)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import formats  # noqa: E402
from orrery import posttrain_code as pc  # noqa: E402

VOCAB, DIM = 80, 8


class _Tiny(torch.nn.Module):
    def __init__(self, tie: bool):
        super().__init__()
        torch.manual_seed(3)
        self.embed = torch.nn.Embedding(VOCAB, DIM)
        self.head = torch.nn.Linear(DIM, VOCAB, bias=False)
        if tie:
            self.head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def test_control_ids_are_the_chat_and_tool_markers():
    assert pc.CONTROL_ROW_IDS == (4, 5, 16, 17, 18, 19, 20, 21)
    assert all(i < formats.NUM_SPECIAL_TOKENS for i in pc.CONTROL_ROW_IDS)


@pytest.mark.parametrize("tie", [True, False])
def test_mean_mode_sets_exactly_the_control_rows_in_every_table(tie):
    model = _Tiny(tie)
    before_in, before_out = model.embed.weight.clone(), model.head.weight.clone()
    ordinary_mean = before_in[formats.NUM_SPECIAL_TOKENS:].mean(dim=0)
    info = pc.reinit_control_rows(model, "mean")
    assert info["tables"] == (1 if tie else 2)
    rows = list(pc.CONTROL_ROW_IDS)
    assert torch.allclose(model.embed.weight[rows], ordinary_mean.expand(len(rows), DIM), atol=1e-6)
    others = [i for i in range(VOCAB) if i not in rows]
    assert torch.equal(model.embed.weight[others], before_in[others])
    if not tie:
        assert torch.equal(model.head.weight[others], before_out[others])
        assert torch.allclose(model.head.weight[rows], before_out[formats.NUM_SPECIAL_TOKENS:].mean(dim=0).expand(len(rows), DIM), atol=1e-6)


def test_none_mode_changes_nothing_and_unknown_or_tiny_vocab_is_refused():
    model = _Tiny(False)
    before = model.embed.weight.clone()
    assert pc.reinit_control_rows(model, "none")["ids"] == []
    assert torch.equal(model.embed.weight, before)
    with pytest.raises(ValueError, match="unknown"):
        pc.reinit_control_rows(model, "zero")
    small = _Tiny(False)
    small.embed = torch.nn.Embedding(30, DIM)
    with pytest.raises(ValueError, match="too small"):
        pc.reinit_control_rows(small, "mean")


def test_cli_default_is_off():
    args = pc.build_parser().parse_args(["--model", "m", "--train", "t", "--validation", "v", "--out", "o", "--steps", "1"])
    assert args.reinit_control_rows == "none" and args.whole_dialogue is False
