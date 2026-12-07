"""C13-B dry run on CPU: a real tiny Orrery checkpoint -> export_gguf.py (bf16) -> llama-quantize Q8_0 -> real llama-server
-> quant_release_gate (arithmetic arm + HF-vs-GGUF sanity pass) -> a dry-run receipt that push_to_hf REFUSES (an item
limit, 8 arithmetic items, no code suites and no isolation backend: not release-grade).

The export, GGUF header verification and the gate's refusals always run. The llama-quantize / llama-server tests run when
both binaries are found (``ORRERY_LLAMA_BIN_DIR``, else PATH or the install locations export_gguf.find_llama_quantize knows);
otherwise they skip with the exact missing piece. A set ``ORRERY_LLAMA_BIN_DIR`` that lacks either binary is an error,
never a fallback to another install.

Limits, stated so the result is not over-read: the fixture weights are random, so exact-match arithmetic is 0/N on every
arm and the gate's PASS says nothing about quantization quality. What does check the export numerically is
``test_server_next_token_logprobs_match_pytorch``: llama-server's top-5 next-token log-probabilities for the bf16 and Q8_0
GGUFs must match the float32 PyTorch model within a per-type tolerance, and a negative control (the PyTorch model with its
two trunk layers swapped, i.e. a layer-order export bug) must fall outside it. Top-1 agreement alone would not catch that
bug on random weights (when this was measured, the swapped model kept the same top-1 on every prompt), so the
log-probabilities are compared. Only the arithmetic arm runs through the gate here: the code suites execute model output,
which needs a real isolation backend. The binary is whatever is installed, not necessarily the Sonder-Inference pin.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parents[1]), str(HERE), str(HERE / "multilang")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quant_release_gate as G  # noqa: E402
import run_multilang_eval as rme  # noqa: E402
from orrery import export_gguf, push_to_hf  # noqa: E402
from orrery.tests.test_gguf_export import _save_small_model  # noqa: E402
from test_quant_release_gate import local_path_leaks  # noqa: E402

EXE = ".exe" if sys.platform == "win32" else ""
NUMERIC_PROMPTS = ("def add(a, b):\n    return", "assert 347 + 589 == ", "for i in range(10):", "The quick brown fox",
                   "import os\nimport sys\n")
# Max |llama-server logprob - PyTorch float32 logprob| over the server's top-5 next tokens, per GGUF type. Measured on this
# fixture (2026-12-06, installed Ollama llama-server, commit 52f6e0247): bf16 <= 0.0033, Q8_0 <= 0.0052 (f32/f16 ~1e-4);
# the trunk-layer-swap control was off by 0.07-0.89 per prompt. The tolerances leave ~6x headroom over the measurement.
LOGPROB_TOL = {"bf16": 0.02, "Q8_0": 0.03}


def _find_binaries() -> tuple[Path | None, Path | None]:
    """(llama-quantize, llama-server). ``ORRERY_LLAMA_BIN_DIR``, when set, must hold both: anything else raises."""
    env = os.environ.get("ORRERY_LLAMA_BIN_DIR")
    if env:
        quant, server = Path(env) / ("llama-quantize" + EXE), Path(env) / ("llama-server" + EXE)
        missing = [p.name for p in (quant, server) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"ORRERY_LLAMA_BIN_DIR={env} does not contain {missing}")
        return quant, server
    quant = export_gguf.find_llama_quantize()
    server = None
    if quant is not None and (quant.parent / ("llama-server" + EXE)).is_file():
        server = quant.parent / ("llama-server" + EXE)  # the server built alongside the quantizer
    elif shutil.which("llama-server"):
        server = Path(shutil.which("llama-server"))
    return quant, server


@pytest.fixture(scope="module")
def binaries():
    quant_bin, server_bin = _find_binaries()
    if quant_bin is None or server_bin is None:
        pytest.skip(f"missing llama.cpp binaries: llama-quantize={quant_bin} llama-server={server_bin}; set ORRERY_LLAMA_BIN_DIR "
                    "to a directory holding both (the pinned Sonder-Inference build)")
    return quant_bin, server_bin


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("quant_gate_dry")
    ckpt = root / "ckpt"
    model = _save_small_model(ckpt).eval()
    info = export_gguf.export_orrery_to_gguf(ckpt, root / "model-bf16.gguf", outtype="bf16", write_modelfile=False)
    return root, ckpt, Path(info["output_path"]), model


@pytest.fixture(scope="module")
def q8_export(exported, binaries):
    root, ckpt, _, _ = exported
    q8 = root / "model-q8_0.gguf"
    info = export_gguf.export_orrery_to_gguf(ckpt, q8, outtype="bf16", quantize="Q8_0", quantize_bin=binaries[0],
                                             write_modelfile=False)
    assert info["file_size_bytes"] < info["unquantized_size_bytes"]
    return q8


def _args(ckpt: Path, ref: Path, quant: Path, server: Path, out: Path, *extra: str) -> list[str]:
    return ["--reference-gguf", str(ref), "--quant", f"Q8_0={quant}", "--llama-server", str(server), "--tokenizer-dir", str(ckpt),
            "--checkpoint-config", str(ckpt / "config.json"), "--hf-checkpoint", str(ckpt), "--hf-device", "cpu",
            "--hf-dtype", "float32", "--limit", "8", "--suites", "--workers", "1", "--max-new-tokens", "16",
            "--ctx-size", "512", "--startup-timeout", "120", "--out", str(out), *extra]


def test_a_set_bin_dir_without_the_binaries_is_an_error_not_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRERY_LLAMA_BIN_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="ORRERY_LLAMA_BIN_DIR"):
        _find_binaries()
    (tmp_path / ("llama-server" + EXE)).write_bytes(b"x")
    monkeypatch.setenv("ORRERY_LLAMA_BIN_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="llama-quantize"):
        _find_binaries()


def test_real_export_is_an_unquantized_gguf_tied_to_the_checkpoint(exported):
    _, ckpt, ref, _ = exported
    info = push_to_hf.verify_gguf_artifact(ref, ckpt / "config.json")
    assert info["quantized"] is False


def test_gate_refuses_an_unquantized_export_posing_as_a_quant(exported, tmp_path):
    _, ckpt, ref, _ = exported
    fake_server = tmp_path / "llama-server"
    fake_server.write_bytes(b"never started")
    with pytest.raises(SystemExit, match="not quantized"):
        G.main(_args(ckpt, ref, ref, fake_server, tmp_path / "g.json"))


def test_real_quantize_and_real_server_gate_dry_run(exported, binaries, q8_export, tmp_path):
    quant_bin, server_bin = binaries
    _, ckpt, ref, _ = exported
    q8 = q8_export
    assert push_to_hf.verify_gguf_artifact(q8, ckpt / "config.json")["quantized"] is True

    out = tmp_path / "gate" / "quant_gate.json"
    receipt = G.main(_args(ckpt, ref, q8, server_bin, out, "--llama-quantize", str(quant_bin)))

    assert json.loads(out.read_text(encoding="utf-8")) == receipt
    assert receipt["status"] == "complete", receipt["void_reasons"]  # not VOID: anti-cache and HF-vs-GGUF sanity held
    assert receipt["sanity"]["ok"] is True
    assert receipt["quants"]["Q8_0"]["verdict"] == "PASS" and receipt["publishable"] == ["Q8_0"]
    assert receipt["arms"]["reference"]["arithmetic"]["n"] == receipt["arms"]["Q8_0"]["arithmetic"]["n"] == 8
    assert receipt["quants"]["Q8_0"]["gguf_sha256"] == push_to_hf.sha256_file(q8)
    assert receipt["reference"]["gguf_sha256"] == push_to_hf.sha256_file(ref)
    # not release-grade on four counts, so a dry run
    gaps = receipt["release_shortfalls"]
    assert receipt["dry_run"] is True and len(gaps) == 4, gaps
    assert "item limit" in gaps[0] and "8 arithmetic items" in gaps[1] and "missing code suites" in gaps[2] and "isolation" in gaps[3]

    # runtime: binary hashes, --version output, and every shared library beside each binary
    for key, binary in (("llama_server", server_bin), ("llama_quantize", quant_bin)):
        entry = receipt["runtime"][key]
        assert entry["name"] == binary.name and entry["sha256"] == push_to_hf.sha256_file(binary)
        folder = binary.resolve().parent
        libs = {f.name: push_to_hf.sha256_file(f) for f in folder.iterdir() if f.is_file() and G._is_shared_library(f.name)}
        assert entry["libraries"] == libs
        assert entry["version"].get("returncode") is not None and entry["version"].get("output")
        if (folder / "libllama-server-impl.dll").is_file():  # the Ollama layout: the exe is a stub over these DLLs
            assert {"libllama-server-impl.dll", "libllama.dll", "ggml-base.dll"} <= set(entry["libraries"])
    assert receipt["runtime"]["llama_server"]["version"]["returncode"] == 0
    assert "version" in receipt["runtime"]["llama_server"]["version"]["output"].lower()

    # no local paths anywhere in the receipt: the test dir, the home directory, the binaries' directory
    roots = [tmp_path, Path.home(), server_bin.resolve().parent, quant_bin.resolve().parent]
    assert local_path_leaks(receipt, roots) == []

    # push_to_hf must refuse this dry-run receipt for the quantized GGUF, and again if dry_run is forged to false
    gguf_info = push_to_hf.verify_gguf_artifact(q8, ckpt / "config.json")
    with pytest.raises(ValueError, match="dry-run"):
        push_to_hf.check_quant_gate(q8, gguf_info, out)
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(dict(receipt, dry_run=False)), encoding="utf-8")
    with pytest.raises(ValueError, match="not a release-grade run"):
        push_to_hf.check_quant_gate(q8, gguf_info, forged)


def _server_top_logprobs(url: str, ids: list[int], k: int = 5) -> list[tuple[int, float]]:
    """Next-token (id, logprob) pairs, best first, from one llama-server ``/completion`` with ``n_probs``."""
    resp = rme.LlamaServerClient(url, timeout=120).post(
        "/completion", {"prompt": ids, "n_predict": 1, "n_probs": k, "temperature": 0.0, "cache_prompt": False})
    assert rme.reported_prompt_tokens(resp) == len(ids)  # every prompt token evaluated, nothing cached
    return [(int(t["id"]), float(t["logprob"])) for t in resp["completion_probabilities"][0]["top_logprobs"]]


def _gaps(url: str, models: dict, tok) -> dict[str, dict[str, list]]:
    """Per model and prompt: max |server logprob - model logprob| over the server's top-k, and top-1 agreement."""
    import torch

    out = {name: {"gap": [], "top1": []} for name in models}
    for prompt in NUMERIC_PROMPTS:
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        server = _server_top_logprobs(url, ids)
        for name, model in models.items():
            with torch.no_grad():
                ref = torch.log_softmax(model(torch.tensor([ids])).logits[0, -1].float(), dim=-1)
            out[name]["gap"].append(max(abs(lp - float(ref[i])) for i, lp in server))
            out[name]["top1"].append(server[0][0] == int(ref.argmax()))
    return out


def _swap_trunk_layers(model):
    """A copy of ``model`` with trunk layers 0 and 1 exchanged: what a layer-order bug in the exporter would serve."""
    import torch

    bad = copy.deepcopy(model)
    sd = bad.state_dict()
    with torch.no_grad():
        for key in [k for k in sd if k.startswith("model.trunk.0.")]:
            other = "model.trunk.1." + key[len("model.trunk.0."):]
            tmp = sd[key].clone()
            sd[key].copy_(sd[other])
            sd[other].copy_(tmp)
    return bad


def test_server_next_token_logprobs_match_pytorch(exported, binaries, q8_export):
    import torch
    from transformers import PreTrainedTokenizerFast

    _, server_bin = binaries
    _, ckpt, ref, model = exported
    assert model.dtype == torch.float32
    tok = PreTrainedTokenizerFast.from_pretrained(str(ckpt), local_files_only=True)
    swapped = _swap_trunk_layers(model)
    for kind, gguf in (("bf16", ref), ("Q8_0", q8_export)):
        with G.serve_gguf(server_bin, gguf, ctx_size=512, n_gpu_layers=0, startup_timeout=120) as url:
            res = _gaps(url, {"export": model, "swapped": swapped}, tok)
        tol = LOGPROB_TOL[kind]
        assert max(res["export"]["gap"]) <= tol, (kind, res["export"]["gap"])
        assert all(res["export"]["top1"]), (kind, res["export"]["top1"])
        # negative control: the same bar must reject a layer-order export bug
        assert max(res["swapped"]["gap"]) > tol, (kind, res["swapped"]["gap"])
