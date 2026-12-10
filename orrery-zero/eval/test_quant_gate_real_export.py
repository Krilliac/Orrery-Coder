"""C13-B dry run on CPU: a real tiny Orrery checkpoint -> export_gguf.py (bf16) -> llama-quantize Q8_0 -> real llama-server
-> quant_release_gate (arithmetic arm, HF-vs-GGUF sanity pass, numeric check, checkpoint fingerprint) -> a receipt that
push_to_hf REFUSES.

The export, GGUF header verification and the gate's refusals always run. The llama-quantize / llama-server tests run when
both binaries are found (``ORRERY_LLAMA_BIN_DIR``, else PATH; no install location is guessed);
otherwise they skip with the exact missing piece. A set ``ORRERY_LLAMA_BIN_DIR`` that lacks either binary is an error,
never a fallback to another install.

Limits, stated so the result is not over-read: the fixture weights are random, so exact-match arithmetic is 0/N on every
arm. The gate therefore voids the run (a reference below ``REFERENCE_FLOOR`` on every probe is vacuous), and the receipt is
also a dry run (item limit, short decode, small context, no code suites, no isolation backend). What does check the
export numerically is the gate's own numeric check (``quant_release_gate.numeric_check``): llama-server's top-5 next-token
log-probabilities must match the float32 PyTorch model (weights rounded per tensor to the types the GGUF stores) within
``quant_gate_protocol.NUMERIC_NORMALIZED_TOLERANCE`` after dividing each prompt's gap by its PyTorch logit std, on the
pinned prompt set (5 short prompts and 4 of ~400-480 tokens). ``test_numeric_check_passes_the_export_and_catches_export_bugs``
shows the same bar rejecting a trunk-layer swap and a wrong RoPE base (x2, and x1.1 for bf16), and
``test_numeric_check_at_trained_logit_scale`` repeats it with the final norm scaled so the logits spread like a trained
model's (std ~2 and ~4), where the earlier absolute band refused every correct export. Top-1 agreement alone would not
catch either bug on random weights. Only the arithmetic arm runs through the gate here: the code suites execute model
output, which needs a real isolation backend. The binary is whatever is installed, not necessarily the Sonder-Inference pin.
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
from orrery import export_gguf, push_to_hf  # noqa: E402
from orrery import quant_gate_protocol as QP  # noqa: E402
from orrery.tests.test_gguf_export import _save_small_model  # noqa: E402
from orrery.tests.test_push_quant_gate import release_dir, release_protocol  # noqa: E402
from calibrate_quant_numeric import measure, provenance, scaled_checkpoint, swap_trunk_layers  # noqa: E402
from test_quant_release_gate import local_path_leaks  # noqa: E402

EXE = ".exe" if sys.platform == "win32" else ""
# Q8_0 is judged against the (unrounded) float32 model only in this test (the gate's numeric check runs on the
# unquantized reference). Normalized gap measured 2026-12-07 on this fixture with the installed Ollama llama-server on
# CPU, the 9 prompts of the set: Q8_0 0.0316; RoPE base x2 0.127; trunk-layer swap 3.85. 0.0634 is the geometric mean
# of 2x the noise and half the RoPE x2 gap.
Q8_0_NORMALIZED_TOLERANCE = 0.0634


def _find_binaries() -> tuple[Path | None, Path | None]:
    """(llama-quantize, llama-server). ``ORRERY_LLAMA_BIN_DIR``, when set, must hold both: anything else raises."""
    env = os.environ.get("ORRERY_LLAMA_BIN_DIR")
    if env:
        quant, server = Path(env) / ("llama-quantize" + EXE), Path(env) / ("llama-server" + EXE)
        missing = [p.name for p in (quant, server) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"ORRERY_LLAMA_BIN_DIR={env} does not contain {missing}")
        return quant, server
    quant, server = shutil.which("llama-quantize"), shutil.which("llama-server")  # no install path is guessed
    return (Path(quant) if quant else None), (Path(server) if server else None)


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


def test_real_quantize_and_real_server_gate_run_is_void_and_refused(exported, binaries, q8_export, tmp_path):
    quant_bin, server_bin = binaries
    _, ckpt, ref, _ = exported
    q8 = q8_export
    assert push_to_hf.verify_gguf_artifact(q8, ckpt / "config.json")["quantized"] is True

    out = tmp_path / "gate" / "quant_gate.json"
    receipt = G.main(_args(ckpt, ref, q8, server_bin, out, "--llama-quantize", str(quant_bin)))

    assert json.loads(out.read_text(encoding="utf-8")) == receipt
    # random weights: 0/8 arithmetic on the reference, so the run is void for exactly that reason and no other
    # (anti-cache, the HF-vs-GGUF sanity pass and the numeric check all held)
    assert receipt["status"] == "void" and len(receipt["void_reasons"]) == 1, receipt["void_reasons"]
    assert receipt["void_reasons"][0].startswith("vacuous reference: below 0.05")
    assert receipt["sanity"]["ok"] is True
    num = receipt["numeric_check"]
    assert num["ok"] is True and num["weight_kind"] == "bf16" and num["tolerance"] == QP.NUMERIC_NORMALIZED_TOLERANCE["bf16"]
    assert num["reference_weights_rounded_to"] == "bf16" and num["reference_device"] == "cpu"
    assert num["reference_rounding"] == QP.NUMERIC_REFERENCE_ROUNDING
    assert num["reference_precision"]["kind_counts"]["f32"] > 0  # the F32-stored norms were not BF16-rounded
    assert num["hf_dtype"] == "float32" and num["n_gpu_layers"] == 0
    assert num["prompt_set"] == QP.NUMERIC_PROMPT_SET and num["prompts_sha256"] == QP.NUMERIC_PROMPTS_SHA256
    assert len(num["prompts"]) == len(G.NUMERIC_PROMPTS) and QP.numeric_check_gaps(num) == []
    assert receipt["warnings"] == [] and receipt["datasets"] == {}
    assert receipt["checkpoint"] == QP.checkpoint_fingerprint(ckpt)
    assert receipt["quants"]["Q8_0"]["verdict"] == "VOID" and receipt["publishable"] == []
    assert receipt["arms"]["reference"]["arithmetic"] == {"n": 8, "rate": 0.0}
    assert receipt["arms"]["Q8_0"]["arithmetic"]["n"] == 8
    assert receipt["quants"]["Q8_0"]["gguf_sha256"] == push_to_hf.sha256_file(q8)
    assert receipt["reference"]["gguf_sha256"] == push_to_hf.sha256_file(ref)
    # and a dry run: every deviation from RELEASE_PROTOCOL is listed by key
    assert receipt["dry_run"] is True
    keys = {s.split(":", 1)[0] for s in receipt["release_shortfalls"]}
    assert keys == {"limit", "arith_items", "suites", "max_new_tokens", "ctx_size", "isolation"}, receipt["release_shortfalls"]
    assert set(receipt["protocol"]) == set(QP.RELEASE_PROTOCOL)
    assert receipt["protocol"]["sanity_pass"] is True and receipt["protocol"]["numeric_check"] == QP.NUMERIC_PROMPT_SET

    # runtime: binary hashes, --version output, and every shared library beside each binary (no GPU layers: top level only)
    assert receipt["runtime"]["n_gpu_layers"] == 0
    for key, binary in (("llama_server", server_bin), ("llama_quantize", quant_bin)):
        entry = receipt["runtime"][key]
        assert entry["name"] == binary.name and entry["sha256"] == push_to_hf.sha256_file(binary)
        folder = binary.resolve().parent
        libs = {f.name: push_to_hf.sha256_file(f) for f in folder.iterdir() if f.is_file() and G._is_shared_library(f.name)}
        assert entry["libraries"] == libs and entry["libraries_scope"] == "binary directory"
        assert entry["version"].get("returncode") is not None and entry["version"].get("output")
        if (folder / "libllama-server-impl.dll").is_file():  # the Ollama layout: the exe is a stub over these DLLs
            assert {"libllama-server-impl.dll", "libllama.dll", "ggml-base.dll"} <= set(entry["libraries"])
    assert receipt["runtime"]["llama_server"]["version"]["returncode"] == 0
    assert "version" in receipt["runtime"]["llama_server"]["version"]["output"].lower()

    # no local paths anywhere in the receipt: the test dir, the home directory, the binaries' directory, the repo
    roots = [tmp_path, Path.home(), server_bin.resolve().parent, quant_bin.resolve().parent, G.REPO_ROOT, ckpt]
    assert local_path_leaks(receipt, roots) == []

    # push_to_hf refuses the void receipt, then each forged step: complete, not a dry run, the release protocol
    rel = release_dir(tmp_path / "unused")  # replaced below by the real checkpoint folder
    gguf_info = push_to_hf.verify_gguf_artifact(q8, ckpt / "config.json")
    with pytest.raises(ValueError, match="not complete"):
        push_to_hf.check_quant_gate(q8, gguf_info, out, release_dir=ckpt)
    forged = tmp_path / "forged.json"
    step = dict(receipt, status="complete", void_reasons=[], dry_run=False)
    step["quants"] = {"Q8_0": dict(receipt["quants"]["Q8_0"], verdict="PASS")}
    forged.write_text(json.dumps(step), encoding="utf-8")
    with pytest.raises(ValueError, match="not a release-grade run"):
        push_to_hf.check_quant_gate(q8, gguf_info, forged, release_dir=ckpt)
    step["protocol"] = release_protocol()
    forged.write_text(json.dumps(step), encoding="utf-8")
    with pytest.raises(ValueError, match="not run on the checkpoint"):  # the receipt names ckpt, not another folder
        push_to_hf.check_quant_gate(q8, gguf_info, forged, release_dir=rel)
    with pytest.raises(ValueError, match=r"comparisons cover \['arithmetic'\]"):  # the evidence: no code suites...
        push_to_hf.check_quant_gate(q8, gguf_info, forged, release_dir=ckpt)
    cmp = step["quants"]["Q8_0"]["comparisons"]
    for s in QP.REQUIRED_SUITES:  # ...and with code-suite comparisons forged in too, 8 arithmetic items is not 300
        cmp[s] = dict(n=QP.SUITE_SIZES[s], ref_pass=50, other_pass=50, ref_only_pass=0, other_only_pass=0, fails=False)
    forged.write_text(json.dumps(step), encoding="utf-8")
    with pytest.raises(ValueError, match="arithmetic: judged on n=8"):
        push_to_hf.check_quant_gate(q8, gguf_info, forged, release_dir=ckpt)


def test_numeric_prompt_lengths_exercise_long_range_positions(exported):
    from transformers import PreTrainedTokenizerFast

    _, ckpt, _, _ = exported
    tok = PreTrainedTokenizerFast.from_pretrained(str(ckpt), local_files_only=True)
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in G.NUMERIC_PROMPTS]
    assert sum(300 <= n < 512 for n in lengths) == 4 and max(lengths) < 512, lengths  # 512 = the test's --ctx-size


def _figures(rec):
    return [(round(p["normalized_gap"], 5), p["top1_agree"]) for p in rec["prompts"]]


def test_numeric_check_passes_the_export_and_catches_export_bugs(exported, binaries, q8_export):
    """The gate's numeric check on real llama-server output: the export passes; a layer-order bug (trunk layers swapped)
    and a wrong RoPE base served by the same binary must fail the same bar."""
    import torch
    from transformers import PreTrainedTokenizerFast

    _, server_bin = binaries
    _, ckpt, ref, model = exported
    assert model.dtype == torch.float32
    tok = PreTrainedTokenizerFast.from_pretrained(str(ckpt), local_files_only=True)
    rounded = copy.deepcopy(model)
    assert G.round_weights_to_gguf(rounded, ref)["rounded_to"] == "bf16"  # what the gate's numeric() compares against
    rounded.eval()
    theta = float(model.config.rope_theta)
    cases = [("bf16", ref, rounded, QP.NUMERIC_NORMALIZED_TOLERANCE["bf16"], (2.0, 1.1)),
             ("Q8_0", q8_export, model, Q8_0_NORMALIZED_TOLERANCE, (2.0,))]
    for kind, gguf, reference, tol, rope_factors in cases:
        with G.serve_gguf(server_bin, gguf, ctx_size=512, n_gpu_layers=0, startup_timeout=120) as url:
            good = G.numeric_check(url, reference, tok, tolerance=tol)
            bad = G.numeric_check(url, swap_trunk_layers(reference), tok, tolerance=tol)
        assert good["ok"] is True, (kind, _figures(good))
        assert bad["ok"] is False and bad["max_normalized_gap"] > tol, (kind, _figures(bad))
        for factor in rope_factors:
            with G.serve_gguf(server_bin, gguf, ctx_size=512, n_gpu_layers=0, startup_timeout=120,
                              extra_args=["--rope-freq-base", str(theta * factor)]) as url:
                rope = G.numeric_check(url, reference, tok, tolerance=tol)
            assert rope["ok"] is False and rope["max_normalized_gap"] > tol, (kind, factor, _figures(rope))


@pytest.fixture(scope="module")
def scaled(tmp_path_factory):
    """{scale: (checkpoint folder, float32 model)} with the final norm scaled so logit std is ~2 (s=8) and ~4 (s=16)."""
    root = tmp_path_factory.mktemp("quant_gate_scaled")
    return {s: (root / f"s{s:g}", scaled_checkpoint(root / f"s{s:g}", s)) for s in (8.0, 16.0)}


@pytest.mark.parametrize("kind", ["bf16", "f16"])
@pytest.mark.parametrize("scale", [8.0, 16.0])
def test_numeric_check_at_trained_logit_scale(scaled, binaries, scale, kind):
    """At a trained-like logit spread a correct export passes the release band and a RoPE base x1.1 or a trunk-layer swap
    fails it (real export, real llama-server on CPU, the gate's numeric_check with the reference rounded to ``kind``)."""
    _, server_bin = binaries
    folder, model = scaled[scale]
    stds = []
    recs = measure(server_bin, folder, model, kind, tolerance=QP.NUMERIC_NORMALIZED_TOLERANCE[kind])
    for probe, rec in recs.items():
        stds += [p["logit_std"] for p in rec["prompts"]]
        assert rec["ok"] is (probe == "honest"), (scale, kind, probe, rec["max_normalized_gap"], _figures(rec))
    assert set(recs) == {"honest", "rope_x1.1", "layer_swap"}
    assert min(stds) > 1.5 * scale / 8  # the spread really is trained-like (random weights: ~0.25)
    if kind == "bf16":  # the earlier absolute bf16 band (0.006) would have refused this correct export
        assert recs["honest"]["max_gap"] > 0.006


def test_calibration_provenance_records_the_binaries_ctx_and_offload(tmp_path, monkeypatch):
    """calibrate_quant_numeric's JSON names the build the band was measured with (a stand-in binary: no server is run)."""
    import hashlib

    server = tmp_path / ("llama-server" + EXE)
    quant = tmp_path / ("llama-quantize" + EXE)
    server.write_bytes(b"server bytes")
    quant.write_bytes(b"quantize bytes")
    rec = provenance(server)
    assert rec["llama_server"]["sha256"] == hashlib.sha256(b"server bytes").hexdigest()
    assert rec["llama_server"]["name"] == server.name and "version" in rec["llama_server"]  # --version output or its error
    assert rec["llama_quantize"] == {"name": quant.name, "sha256": hashlib.sha256(b"quantize bytes").hexdigest()}
    assert rec["ctx_size"] == QP.NUMERIC_CALIBRATION["ctx_size"] == 512 and rec["n_gpu_layers"] == 0
    quant.unlink()
    solo = tmp_path / "solo" / ("llama-server" + EXE)
    solo.parent.mkdir()
    solo.write_bytes(b"s")
    monkeypatch.delenv("ORRERY_LLAMA_BIN_DIR", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert provenance(solo)["llama_quantize"] is None  # none beside the server, in the env dir or on PATH
