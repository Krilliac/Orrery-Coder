"""O07-10: ``evaluate_val`` scores packed val rows with the doc mask when the model was configured with intra_doc_mask."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.tests.test_audit_train import _gqa_cfg  # noqa: E402

CPU = torch.device("cpu")


def _model(intra: bool) -> train_lm.OrreryForCausalLM:
    torch.manual_seed(0)
    return train_lm.OrreryForCausalLM(OrreryConfig(**_gqa_cfg(vocab_size=64, intra_doc_mask=intra))).eval()


def _packed_batches() -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(5)
    x = torch.randint(3, 64, (2, 24), generator=g)
    x[:, ::6] = 1  # BOS (config bos_token_id=1) every 6 tokens: four packed documents per row
    return [x]


def _spy(model):
    seen: list[object] = []
    real = model.forward

    def forward(*args, **kwargs):
        seen.append(kwargs.get("packed_doc_mask"))
        return real(*args, **kwargs)

    model.forward = forward  # type: ignore[method-assign]
    return seen


@pytest.mark.parametrize("intra", [True, False])
def test_evaluate_val_passes_packed_doc_mask_from_the_config(intra):
    model = _model(intra)
    seen = _spy(model)
    res = train_lm.evaluate_val(model, _packed_batches(), CPU)
    assert seen and all((s is True) == intra for s in seen), seen
    assert res["val_packed_doc_mask"] is intra


def test_evaluate_val_doc_masked_loss_differs_from_the_plain_causal_loss():
    model = _model(True)
    batches = _packed_batches()
    masked = train_lm.evaluate_val(model, batches, CPU, with_raw=True)["_raw_val_loss"]
    with torch.no_grad():
        plain = model(input_ids=batches[0], labels=batches[0], return_pure_ce=True, packed_doc_mask=False).ce_loss
    assert masked != pytest.approx(float(plain), abs=1e-6)


def test_family_val_reports_the_doc_mask_flag():
    model = _model(True)
    res = train_lm.evaluate_val_families(model, [("a", 1.0, _packed_batches())], CPU)
    assert res["val_packed_doc_mask"] is True
