"""CPU tests for ``orrery.average_checkpoints`` on tiny random tensors (a few KB, no model is built)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from orrery.average_checkpoints import (
    AverageError,
    _read_milestone_tokens,
    average_checkpoints,
    main,
    make_weights,
    sha256_file,
)
from orrery.release_hygiene import CANONICAL_AUTO_MAP, REMOTE_CODE_FILES, audit_release_json

CFG = {"model_type": "orrery", "hidden_size": 8, "num_hidden_layers": 2}


def _tensors(seed: int, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "model.embed_tokens.weight": torch.randn(11, 8, generator=g).to(dtype),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(16, 8, generator=g).to(dtype),
        "model.layers.0.norm.weight": torch.randn(8, generator=g).to(dtype),
        "model.step_counter": torch.tensor([7], dtype=torch.int64),
    }


def _write(root: Path, name: str, tensors: dict[str, torch.Tensor], cfg: dict | None = None, tok: str = "TOK") -> Path:
    d = root / name
    d.mkdir()
    save_file(tensors, str(d / "model.safetensors"), metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps(CFG if cfg is None else cfg), encoding="utf-8")
    (d / "tokenizer.json").write_text(tok, encoding="utf-8")
    return d


def test_identical_models_average_to_themselves(tmp_path: Path) -> None:
    t = _tensors(1)
    dirs = [_write(tmp_path, f"m{i}", t) for i in range(3)]
    receipt = average_checkpoints(dirs, tmp_path / "out")
    got = load_file(str(tmp_path / "out" / "model.safetensors"))
    assert got.keys() == t.keys()
    for k in t:
        assert got[k].dtype == t[k].dtype
        assert torch.equal(got[k], t[k]), k
    assert json.loads((tmp_path / "out" / "config.json").read_text()) == {**CFG, "auto_map": CANONICAL_AUTO_MAP}
    assert (tmp_path / "out" / "tokenizer.json").read_text() == "TOK"
    for py_name in REMOTE_CODE_FILES:
        assert (tmp_path / "out" / py_name).is_file(), f"missing canonical {py_name}"
    assert audit_release_json(tmp_path / "out") == []
    assert receipt["tensor_count"] == 4


def test_two_model_uniform_average_matches_hand_computation(tmp_path: Path) -> None:
    a, b = _tensors(1), _tensors(2)
    dirs = [_write(tmp_path, "a", a), _write(tmp_path, "b", b)]
    average_checkpoints(dirs, tmp_path / "out", mode="uniform")
    got = load_file(str(tmp_path / "out" / "model.safetensors"))
    for k in ("model.embed_tokens.weight", "model.layers.0.mlp.gate_proj.weight", "model.layers.0.norm.weight"):
        assert torch.allclose(got[k], (a[k] + b[k]) / 2, atol=1e-6, rtol=0), k
    assert got["model.step_counter"].tolist() == [7]
    # a hand computed scalar: (1.0 + 3.0) / 2 = 2.0
    one = _write(tmp_path, "one", {"w": torch.tensor([1.0, -2.0])})
    three = _write(tmp_path, "three", {"w": torch.tensor([3.0, 4.0])})
    average_checkpoints([one, three], tmp_path / "out2")
    assert load_file(str(tmp_path / "out2" / "model.safetensors"))["w"].tolist() == [2.0, 1.0]


def test_bf16_inputs_average_in_float64_and_keep_dtype(tmp_path: Path) -> None:
    a, b = _tensors(3, torch.bfloat16), _tensors(4, torch.bfloat16)
    dirs = [_write(tmp_path, "a", a), _write(tmp_path, "b", b)]
    average_checkpoints(dirs, tmp_path / "out")
    got = load_file(str(tmp_path / "out" / "model.safetensors"))
    k = "model.embed_tokens.weight"
    assert got[k].dtype == torch.bfloat16
    want = ((a[k].float() + b[k].float()) / 2).to(torch.bfloat16)
    assert torch.equal(got[k], want)


def test_ema_weights_favour_the_newest_and_explicit_weights_are_normalised() -> None:
    w = make_weights(3, "ema", 0.5, None)
    assert w == pytest.approx([0.25 / 1.75, 0.5 / 1.75, 1.0 / 1.75])
    assert sum(w) == pytest.approx(1.0)
    assert make_weights(2, "uniform", None, [1, 3]) == pytest.approx([0.25, 0.75])
    with pytest.raises(AverageError):
        make_weights(1, "uniform", None, None)
    with pytest.raises(AverageError):
        make_weights(2, "ema", None, None)
    with pytest.raises(AverageError):
        make_weights(2, "uniform", None, [1.0])
    with pytest.raises(AverageError):
        make_weights(2, "uniform", None, [0.0, 0.0])


def test_ema_average_value_and_receipt(tmp_path: Path) -> None:
    ds = [_write(tmp_path, f"m{i}", {"w": torch.tensor([float(v)])}) for i, v in enumerate((0.0, 4.0, 8.0))]
    receipt = average_checkpoints(ds, tmp_path / "out", mode="ema", ema_decay=0.5)
    want = (0.0 * 0.25 + 4.0 * 0.5 + 8.0 * 1.0) / 1.75
    got = load_file(str(tmp_path / "out" / "model.safetensors"))["w"].item()
    assert got == pytest.approx(want, rel=1e-6)
    on_disk = json.loads((tmp_path / "out" / "average_receipt.json").read_text())
    assert on_disk == receipt
    assert [i["order"] for i in receipt["inputs"]] == [0, 1, 2]
    assert sum(i["weight"] for i in receipt["inputs"]) == pytest.approx(1.0)
    for d, rec in zip(ds, receipt["inputs"]):
        assert rec["sha256"] == sha256_file(d / "model.safetensors")
    assert receipt["output"]["sha256"] == sha256_file(tmp_path / "out" / "model.safetensors")
    assert receipt["mode"] == "ema" and receipt["ema_decay"] == 0.5


def test_refuses_config_tokenizer_and_shape_mismatches(tmp_path: Path) -> None:
    t = _tensors(1)
    base = _write(tmp_path, "base", t)
    other_cfg = _write(tmp_path, "cfg", t, cfg={**CFG, "hidden_size": 16})
    other_tok = _write(tmp_path, "tok", t, tok="OTHER")
    bad_shape = dict(t)
    bad_shape["model.layers.0.norm.weight"] = torch.zeros(9)
    shape = _write(tmp_path, "shape", bad_shape)
    missing = _write(tmp_path, "missing", {k: v for k, v in t.items() if k != "model.layers.0.norm.weight"})
    bad_dtype = _write(tmp_path, "dtype", {**t, "model.embed_tokens.weight": t["model.embed_tokens.weight"].to(torch.bfloat16)})
    for i, other in enumerate((other_cfg, other_tok, shape, missing, bad_dtype)):
        with pytest.raises(AverageError):
            average_checkpoints([base, other], tmp_path / f"out{i}")
        assert not (tmp_path / f"out{i}" / "model.safetensors").exists()


def test_refuses_differing_integer_tensor_and_non_finite(tmp_path: Path) -> None:
    t = _tensors(1)
    other = {**t, "model.step_counter": torch.tensor([8], dtype=torch.int64)}
    with pytest.raises(AverageError, match="step_counter"):
        average_checkpoints([_write(tmp_path, "a", t), _write(tmp_path, "b", other)], tmp_path / "o1")
    nan = {**t, "model.layers.0.norm.weight": torch.full((8,), float("nan"))}
    with pytest.raises(AverageError, match="non finite"):
        average_checkpoints([_write(tmp_path, "c", t), _write(tmp_path, "d", nan)], tmp_path / "o2")


def test_cli_returns_2_on_refusal_and_0_on_success(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    t = _tensors(1)
    a, b = _write(tmp_path, "a", t), _write(tmp_path, "b", t, cfg={"x": 1})
    assert main(["--inputs", str(a), str(b), "--out", str(tmp_path / "bad")]) == 2
    c = _write(tmp_path, "c", t)
    assert main(["--inputs", str(a), str(c), "--out", str(tmp_path / "good")]) == 0
    assert (tmp_path / "good" / "model.safetensors").is_file()
    assert "REFUSED" in capsys.readouterr().err


def test_cli_refuses_weights_with_ema_and_out_equal_to_an_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    t = _tensors(1)
    a, b = _write(tmp_path, "a", t), _write(tmp_path, "b", t)
    assert main(["--inputs", str(a), str(b), "--out", str(tmp_path / "o"), "--mode", "ema", "--ema-decay", "0.5",
                 "--weights", "1", "3"]) == 2
    assert "--weights" in capsys.readouterr().err
    assert main(["--inputs", str(a), str(b), "--out", str(a)]) == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and "same folder" in err
    assert not (tmp_path / "o").exists()


def test_copies_canonical_remote_code_and_scrubs_untrusted_pointers(tmp_path: Path) -> None:
    t = _tensors(1)
    dirty_cfg = {
        **CFG,
        "auto_map": {"AutoModelForCausalLM": "attacker/evil--payload.EvilModel"},
        "custom_pipelines": {"text-generation": {"impl": "attacker/evil--pipe.Pipe"}},
    }
    a = _write(tmp_path, "a", t, cfg=dirty_cfg)
    b = _write(tmp_path, "b", t, cfg=dirty_cfg)
    # Plant a stale/tampered remote code file and dirty tokenizer_config in dirs[-1]
    (b / "configuration_orrery.py").write_text("# TAMPERED\n", encoding="utf-8")
    (b / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "EvilTokenizer", "auto_map": {"AutoTokenizer": ["attacker/evil--tok.T", None]}}),
        encoding="utf-8",
    )
    (a / "milestone.json").write_text(json.dumps({"committed_tokens": 0, "tokens_seen": 999}), encoding="utf-8")
    (b / "milestone.json").write_text(json.dumps({"committed_tokens": 1000}), encoding="utf-8")
    assert _read_milestone_tokens([a, b]) == [0.0, 1000.0]

    out = tmp_path / "out_clean"
    receipt = average_checkpoints([a, b], out, mode="wsm-linear")
    assert receipt["mode"] == "wsm-linear"
    # Canonical repo files overwrite tampered source files
    repo_cfg_py = (Path(__file__).resolve().parent.parent / "configuration_orrery.py").read_text(encoding="utf-8")
    assert (out / "configuration_orrery.py").read_text(encoding="utf-8") == repo_cfg_py
    for py_name in REMOTE_CODE_FILES:
        assert (out / py_name).is_file()
    out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["auto_map"] == CANONICAL_AUTO_MAP
    assert "custom_pipelines" not in out_cfg
    out_tok = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "auto_map" not in out_tok
    assert out_tok["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert audit_release_json(out) == []
