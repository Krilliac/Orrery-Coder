"""C5-CK: tail evals and checkpoints from the ladder runner (CPU, tiny model)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402
from test_run_ladder import SEQ, TINY_OVERRIDES, cli, data_dir, needs_tok, tiny_rungs_doc  # noqa: E402,F401

FP = {"manifest_sha256": "m", "tokenizer_json_sha256": "t"}


def _spec(extra: dict | None = None) -> dict:
    (spec, _meta), = L.expand_runs(tiny_rungs_doc(extra))
    return spec


def test_off_is_hash_neutral_and_on_is_hashed():
    spec = _spec()
    assert spec["tail_evals"] is None and spec["save_checkpoints"] is None
    legacy = {k: v for k, v in spec.items() if k not in L.CKPT_SPEC_KEYS}
    assert L.spec_hash(spec, FP, "cpu") == L.spec_hash(legacy, FP, "cpu")
    on = _spec({"tail_evals": {"count": 3, "every_steps": 2}})
    assert L.spec_hash(on, FP, "cpu") != L.spec_hash(spec, FP, "cpu")
    saved = _spec({"save_checkpoints": {"final": True}})
    assert L.spec_hash(saved, FP, "cpu") != L.spec_hash(spec, FP, "cpu")
    assert L.spec_hash(_spec({"save_checkpoints": {"final": True, "tail": False}}), FP, "cpu") != L.spec_hash(saved, FP, "cpu")


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"tail_evals": {"count": 3}}, "exactly"),
        ({"tail_evals": {"count": 0, "every_steps": 2}}, "integer >= 1"),
        ({"tail_evals": {"count": 2, "every_steps": True}}, "integer >= 1"),
        ({"tail_evals": {"count": 2, "every_steps": 2}, "eval": "none"}, "needs eval='full'"),
        ({"save_checkpoints": {}}, "non-empty object"),
        ({"save_checkpoints": {"finl": True}}, "non-empty object"),
        ({"save_checkpoints": {"final": 1}}, "must be a boolean"),
        ({"save_checkpoints": {"tail": True}}, "needs tail_evals"),
    ],
)
def test_options_are_validated(bad, match):
    with pytest.raises(ValueError, match=match):
        L.expand_runs(tiny_rungs_doc(bad))


def test_tail_eval_steps():
    assert L.tail_eval_steps(12, 3, 2) == [8, 10, 12]
    assert L.tail_eval_steps(12, 1, 5) == [12]
    assert L.tail_eval_steps(10, 5, 2) == [2, 4, 6, 8, 10]
    with pytest.raises(ValueError, match="starts at step"):
        L.tail_eval_steps(10, 6, 2)


def test_run_one_refuses_to_save_without_a_directory():
    spec = _spec({"save_checkpoints": {"final": True}})
    with pytest.raises(ValueError, match="no ckpt_dir"):
        L.run_one(spec, None, torch.device("cpu"))


def _tiny_model():
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import PRESETS

    cfg = OrreryConfig(**{**PRESETS["zero-core-smoke-60m"]["config"], **TINY_OVERRIDES} if "config" in PRESETS["zero-core-smoke-60m"]
                       else {**PRESETS["zero-core-smoke-60m"], **TINY_OVERRIDES})
    torch.manual_seed(0)
    return OrreryForCausalLM(cfg).eval()


def test_save_run_checkpoint_reloads_with_logit_parity_even_with_compile_style_wrappers(tmp_path):
    from orrery.modeling_orrery import OrreryForCausalLM

    model = _tiny_model()

    class Wrapper(torch.nn.Module):  # what torch.compile(block) looks like to the state dict: an `_orig_mod` child
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

        def forward(self, *a, **k):
            return self._orig_mod(*a, **k)

    model.model.trunk[0] = Wrapper(model.model.trunk[0])
    ids = torch.randint(40, 500, (2, 17))
    with torch.no_grad():
        want = model(input_ids=ids, use_cache=False).logits
    rec = L.save_run_checkpoint(model, tmp_path / "ck")
    assert isinstance(model.model.trunk[0], Wrapper), "the wrapper is put back after the save"
    weights = tmp_path / "ck" / "model.safetensors"
    assert rec["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest() and rec["weights_bytes"] == weights.stat().st_size
    reloaded = OrreryForCausalLM.from_pretrained(str(tmp_path / "ck"), local_files_only=True).eval()
    assert not any("_orig_mod" in k for k in reloaded.state_dict())
    with torch.no_grad():
        got = reloaded(input_ids=ids, use_cache=False).logits
    assert torch.equal(got, want)


@needs_tok
def test_tail_evals_and_checkpoints_end_to_end(tmp_path, data_dir):
    from orrery.modeling_orrery import OrreryForCausalLM

    extra = {"tail_evals": {"count": 3, "every_steps": 2}, "save_checkpoints": {"final": True, "tail": True}}
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc(extra), data_dir, out) == 0
    rec = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED", rec["error"]
    curve = rec["curve"]
    assert [(p["step"], p["full"], bool(p.get("tail"))) for p in curve] == [(4, False, False), (8, True, True), (10, True, True), (12, True, True)]
    tail = rec["final"]["tail_evals"]
    assert [t["step"] for t in tail] == [8, 10, 12]
    assert all(math.isfinite(t["val_bpb"]) and t["heldout_primary_bpb"] is not None for t in tail)
    assert tail[-1]["val_bpb"] == rec["final"]["val_bpb"]
    ck = rec["final"]["checkpoints"]
    assert [(c["step"], c["kind"]) for c in ck] == [(8, "tail"), (10, "tail"), (12, "final")]
    for c in ck:
        d = out / c["path"]
        assert (d / "model.safetensors").is_file() and c["weights_sha256"] == hashlib.sha256((d / "model.safetensors").read_bytes()).hexdigest()
    assert ck[-1]["path"] == "ckpt/A__s1/final" and ck[0]["path"] == "ckpt/A__s1/step_00000008"
    reloaded = OrreryForCausalLM.from_pretrained(str(out / ck[-1]["path"]), local_files_only=True).eval()
    with torch.no_grad():
        logits = reloaded(input_ids=torch.randint(40, 500, (1, 9)), use_cache=False).logits
    assert torch.isfinite(logits).all()
    # a run with both options off writes neither tail data nor a ckpt directory
    out2 = tmp_path / "runs_off"
    assert cli(tmp_path, tiny_rungs_doc(), data_dir, out2) == 0
    rec2 = json.loads(L.receipt_path(out2, "A", 1).read_text(encoding="utf-8"))
    assert "tail_evals" not in rec2["final"] and "checkpoints" not in rec2["final"] and not (out2 / "ckpt").exists()
    assert not any(p.get("tail") for p in rec2["curve"])


@needs_tok
def test_tail_only_saves_the_last_point_as_a_step_directory(tmp_path, data_dir):
    extra = {"tail_evals": {"count": 2, "every_steps": 3}, "save_checkpoints": {"tail": True}}
    out = tmp_path / "runs"
    assert cli(tmp_path, tiny_rungs_doc(extra), data_dir, out) == 0
    ck = json.loads(L.receipt_path(out, "A", 1).read_text(encoding="utf-8"))["final"]["checkpoints"]
    assert [(c["step"], c["kind"], c["path"].rsplit("/", 1)[1]) for c in ck] == [(9, "tail", "step_00000009"), (12, "tail", "step_00000012")]
