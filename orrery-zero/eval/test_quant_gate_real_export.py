"""C13-B dry run on CPU: a real tiny Orrery checkpoint -> export_gguf.py (bf16) -> llama-quantize Q8_0 -> real llama-server
-> quant_release_gate (arithmetic arm + HF-vs-GGUF sanity pass) -> a receipt that push_to_hf accepts.

The export, GGUF header verification and the gate's refusals always run. The llama-quantize / llama-server leg runs when both
binaries are found (``ORRERY_LLAMA_BIN_DIR``, PATH, or the install locations export_gguf.find_llama_quantize knows); otherwise
that single test skips with the exact missing piece.

Limits, stated so the PASS is not over-read: the fixture weights are random, so exact-match arithmetic is 0/N on every arm.
The leg therefore proves the plumbing (export, quantize, server launch, token-id prompts, anti-cache ``timings.prompt_n``
check, HF sanity pass, receipt, push gate) but not quantization quality; the McNemar and drop-point statistics are exercised
in test_quant_release_gate.py. Only the arithmetic arm runs here (code suites would execute model output, which needs an
isolation backend). The binary is whatever is installed, not necessarily the Sonder-Inference pin.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parents[1]), str(HERE), str(HERE / "multilang")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quant_release_gate as G  # noqa: E402
from orrery import export_gguf, push_to_hf  # noqa: E402
from orrery.tests.test_gguf_export import _save_small_model  # noqa: E402

EXE = ".exe" if sys.platform == "win32" else ""


def _find_binaries() -> tuple[Path | None, Path | None]:
    import os

    def pick(name: str, dirs: list[Path]) -> Path | None:
        for d in dirs:
            cand = d / (name + EXE)
            if cand.is_file():
                return cand
        found = shutil.which(name)
        return Path(found) if found else None

    env = os.environ.get("ORRERY_LLAMA_BIN_DIR")
    dirs = [Path(env)] if env else []
    quant = pick("llama-quantize", dirs) or export_gguf.find_llama_quantize()
    if quant is not None:
        dirs.append(quant.parent)
    return quant, pick("llama-server", dirs)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("quant_gate_dry")
    ckpt = root / "ckpt"
    _save_small_model(ckpt)
    info = export_gguf.export_orrery_to_gguf(ckpt, root / "model-bf16.gguf", outtype="bf16", write_modelfile=False)
    return root, ckpt, Path(info["output_path"])


def _args(ckpt: Path, ref: Path, quant: Path, server: Path, out: Path) -> list[str]:
    return ["--reference-gguf", str(ref), "--quant", f"Q8_0={quant}", "--llama-server", str(server), "--tokenizer-dir", str(ckpt),
            "--checkpoint-config", str(ckpt / "config.json"), "--hf-checkpoint", str(ckpt), "--hf-device", "cpu",
            "--hf-dtype", "float32", "--limit", "8", "--workers", "1", "--max-new-tokens", "16", "--ctx-size", "512",
            "--startup-timeout", "120", "--out", str(out)]


@pytest.fixture
def arithmetic_only(monkeypatch):
    orig = G.parse_args

    def parse(argv=None):
        a = orig(argv)
        a.suites = []
        return a

    monkeypatch.setattr(G, "parse_args", parse)


def test_real_export_is_an_unquantized_gguf_tied_to_the_checkpoint(exported):
    _, ckpt, ref = exported
    info = push_to_hf.verify_gguf_artifact(ref, ckpt / "config.json")
    assert info["quantized"] is False


def test_gate_refuses_an_unquantized_export_posing_as_a_quant(exported, tmp_path, arithmetic_only):
    _, ckpt, ref = exported
    fake_server = tmp_path / "llama-server"
    fake_server.write_bytes(b"never started")
    with pytest.raises(SystemExit, match="not quantized"):
        G.main(_args(ckpt, ref, ref, fake_server, tmp_path / "g.json"))


def test_real_quantize_and_real_server_gate_dry_run(exported, tmp_path, arithmetic_only):
    quant_bin, server_bin = _find_binaries()
    if quant_bin is None or server_bin is None:
        pytest.skip(f"missing llama.cpp binaries: llama-quantize={quant_bin} llama-server={server_bin}; set ORRERY_LLAMA_BIN_DIR "
                    "to a directory holding both (the pinned Sonder-Inference build)")
    _, ckpt, ref = exported
    q8 = tmp_path / "model-q8_0.gguf"
    info = export_gguf.export_orrery_to_gguf(ckpt, q8, outtype="bf16", quantize="Q8_0", quantize_bin=quant_bin, write_modelfile=False)
    assert info["file_size_bytes"] < info["unquantized_size_bytes"]
    assert push_to_hf.verify_gguf_artifact(q8, ckpt / "config.json")["quantized"] is True

    out = tmp_path / "gate" / "quant_gate.json"
    receipt = G.main(_args(ckpt, ref, q8, server_bin, out))

    assert json.loads(out.read_text(encoding="utf-8")) == receipt
    assert receipt["status"] == "complete", receipt["void_reasons"]  # not VOID: anti-cache and HF-vs-GGUF sanity held
    assert receipt["dry_run"] is True and receipt["sanity"]["ok"] is True
    assert receipt["quants"]["Q8_0"]["verdict"] == "PASS" and receipt["publishable"] == ["Q8_0"]
    assert receipt["arms"]["reference"]["arithmetic"]["n"] == receipt["arms"]["Q8_0"]["arithmetic"]["n"] == 8
    assert receipt["quants"]["Q8_0"]["gguf_sha256"] == push_to_hf.sha256_file(q8)
    assert receipt["reference"]["gguf_sha256"] == push_to_hf.sha256_file(ref)
    assert str(tmp_path) not in json.dumps(receipt)
    # a --limit receipt is a dry run: push_to_hf must refuse it for a quantized GGUF
    gguf_info = push_to_hf.verify_gguf_artifact(q8, ckpt / "config.json")
    with pytest.raises(ValueError, match="dry-run"):
        push_to_hf.check_quant_gate(q8, gguf_info, out)
