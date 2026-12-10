"""Calibrate ``quant_gate_protocol.NUMERIC_NORMALIZED_TOLERANCE``: the numeric check's band per GGUF weight type.

For each logit scale ``s`` the small random-weight test checkpoint (``orrery.tests.test_gguf_export._save_small_model``)
gets its final norm weight multiplied by ``s`` (s=1: logit std ~0.25, like random weights; s=8 / 16: ~2 / ~4, like a
trained model), is saved, exported with ``export_gguf.py`` to each unquantized type, and served by the real llama-server
on CPU. The gate's own ``numeric_check`` (reference weights rounded, per tensor, to the types the exported GGUF stores
them as, by ``round_weights_to_gguf``) measures:

- ``honest``: the correct export;
- ``rope_x1.1``: the same GGUF served with ``--rope-freq-base`` x1.1 (a RoPE-base export bug);
- ``layer_swap``: the correct export against a PyTorch model with trunk layers 0 and 1 exchanged (a layer-order bug).

Rule for a weight type: tolerance >= 2x the worst honest normalized gap and <= 0.5x the smallest bug normalized gap,
over every scale; the tolerance chosen is the geometric mean of those two bounds. When the bounds cross, no tolerance
is reported for that type (``feasible: false``): there is no band that separates noise from these bugs.

Run on CPU only (``CUDA_VISIBLE_DEVICES=-1``; the server gets ``-ngl 0``) at ctx 512. Writes the table as JSON to
``--out`` and prints it. The JSON's ``provenance`` records what the band was measured with: the llama-server binary's
sha256 and ``--version`` output, the llama-quantize sha256 (when one sits beside the server, in ``ORRERY_LLAMA_BIN_DIR``
or on PATH), ``ctx_size`` and ``n_gpu_layers``. Uses no network. Ownership: one llama-server child at a time (``serve_gguf`` always terminates it); the
work directory is a fresh temporary directory under ``--workdir`` (default: the system temp dir), removed at the end
unless ``--keep``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE), str(HERE / "multilang")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import quant_release_gate as G  # noqa: E402
from orrery import export_gguf  # noqa: E402
from orrery import quant_gate_protocol as QP  # noqa: E402

EXE = ".exe" if sys.platform == "win32" else ""
PROBES = ("honest", "rope_x1.1", "layer_swap")
BUGS = ("rope_x1.1", "layer_swap")
HONEST_MARGIN = 2.0  # tolerance >= HONEST_MARGIN x worst honest normalized gap
BUG_MARGIN = 0.5  # tolerance <= BUG_MARGIN x smallest bug normalized gap
CALIBRATION_CTX = int(QP.NUMERIC_CALIBRATION["ctx_size"])  # the ctx every probe is served at
CALIBRATION_NGL = int(QP.NUMERIC_CALIBRATION["n_gpu_layers"])  # CPU only


def find_llama_server() -> Optional[Path]:
    """``ORRERY_LLAMA_BIN_DIR``/llama-server, else PATH; None when neither has one (no install path is guessed)."""
    env = os.environ.get("ORRERY_LLAMA_BIN_DIR")
    if env:
        path = Path(env) / ("llama-server" + EXE)
        if not path.is_file():
            raise FileNotFoundError(f"ORRERY_LLAMA_BIN_DIR={env} does not contain {path.name}")
        return path
    found = shutil.which("llama-server")
    return Path(found) if found else None


def find_llama_quantize(server: Path) -> Optional[Path]:
    """The llama-quantize beside ``server``, else in ``ORRERY_LLAMA_BIN_DIR``, else on PATH; None when absent."""
    beside = Path(server).parent / ("llama-quantize" + EXE)
    if beside.is_file():
        return beside
    env = os.environ.get("ORRERY_LLAMA_BIN_DIR")
    if env and (Path(env) / ("llama-quantize" + EXE)).is_file():
        return Path(env) / ("llama-quantize" + EXE)
    found = shutil.which("llama-quantize")
    return Path(found) if found else None


def provenance(server: Path) -> dict[str, Any]:
    """What the band is measured with: server sha256 + ``--version``, llama-quantize sha256, ctx and n_gpu_layers."""
    quant = find_llama_quantize(server)
    return {"llama_server": {"name": Path(server).name, "sha256": G.sha256_file(Path(server)),
                             "version": G.binary_version(Path(server))},
            "llama_quantize": ({"name": quant.name, "sha256": G.sha256_file(quant)} if quant is not None else None),
            "ctx_size": CALIBRATION_CTX, "n_gpu_layers": CALIBRATION_NGL}


def swap_trunk_layers(model: Any) -> Any:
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


def scaled_checkpoint(folder: Path, scale: float) -> Any:
    """Save the small test checkpoint with its final norm weight multiplied by ``scale``; return the float32 model."""
    import torch
    from orrery.tests.test_gguf_export import _save_small_model

    model = _save_small_model(folder).eval()
    with torch.no_grad():
        model.model.norm.weight.mul_(scale)
    model.save_pretrained(folder, safe_serialization=True)
    return model


def measure(server: Path, folder: Path, model: Any, kind: str, *, tolerance: float = math.inf,
            probes: Sequence[str] = PROBES, startup_timeout: float = 120.0) -> dict[str, dict[str, Any]]:
    """Export ``folder`` to ``kind`` and run the gate's numeric check for each probe; {probe: numeric record}.

    ``model`` is the float32 model saved in ``folder`` (not modified: a rounded copy is used)."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(folder), local_files_only=True)
    gguf = Path(export_gguf.export_orrery_to_gguf(folder, folder / f"model-{kind}.gguf", outtype=kind,
                                                  write_modelfile=False)["output_path"])
    reference = copy.deepcopy(model)
    G.round_weights_to_gguf(reference, gguf)
    reference.eval()
    theta = float(model.config.rope_theta)
    out: dict[str, dict[str, Any]] = {}
    if "honest" in probes or "layer_swap" in probes:
        with G.serve_gguf(server, gguf, ctx_size=CALIBRATION_CTX, n_gpu_layers=CALIBRATION_NGL, startup_timeout=startup_timeout) as url:
            if "honest" in probes:
                out["honest"] = G.numeric_check(url, reference, tok, tolerance=tolerance)
            if "layer_swap" in probes:
                out["layer_swap"] = G.numeric_check(url, swap_trunk_layers(reference), tok, tolerance=tolerance)
    if "rope_x1.1" in probes:
        with G.serve_gguf(server, gguf, ctx_size=CALIBRATION_CTX, n_gpu_layers=CALIBRATION_NGL, startup_timeout=startup_timeout,
                          extra_args=["--rope-freq-base", str(theta * 1.1)]) as url:
            out["rope_x1.1"] = G.numeric_check(url, reference, tok, tolerance=tolerance)
    return {p: out[p] for p in probes if p in out}


def bounds(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The tolerance bounds for one weight type from its rows ({"probe", "max_normalized_gap", ...} per scale x probe)."""
    honest = max(r["max_normalized_gap"] for r in rows if r["probe"] == "honest")
    bug = min(r["max_normalized_gap"] for r in rows if r["probe"] in BUGS)
    lower, upper = HONEST_MARGIN * honest, BUG_MARGIN * bug
    feasible = lower <= upper
    return {"worst_honest": honest, "smallest_bug": bug, "lower": lower, "upper": upper, "feasible": feasible,
            "tolerance": math.sqrt(lower * upper) if feasible else None}


def calibrate(server: Path, workdir: Path, scales: Sequence[float], kinds: Sequence[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for scale in scales:
        folder = workdir / f"ckpt_s{scale:g}"
        model = scaled_checkpoint(folder, scale)
        for kind in kinds:
            for probe, rec in measure(server, folder, model, kind).items():
                stds = [p["logit_std"] for p in rec["prompts"]]
                rows.append({"kind": kind, "scale": scale, "probe": probe, "max_gap": rec["max_gap"],
                             "max_normalized_gap": rec["max_normalized_gap"],
                             "top1_agree": sum(p["top1_agree"] for p in rec["prompts"]),
                             "logit_std_min": min(stds), "logit_std_max": max(stds)})
                print(f"{kind:5s} s={scale:<4g} {probe:10s} max_gap={rec['max_gap']:.5f} "
                      f"max_normalized_gap={rec['max_normalized_gap']:.5f} top1={rows[-1]['top1_agree']}/{len(stds)} "
                      f"logit_std={min(stds):.3f}-{max(stds):.3f}", flush=True)
    summary = {kind: bounds([r for r in rows if r["kind"] == kind]) for kind in kinds}
    return {"metric": QP.NUMERIC_METRIC, "prompt_set": QP.NUMERIC_PROMPT_SET, "provenance": provenance(server),
            "scales": list(scales), "rows": rows,
            "summary": summary, "rule": {"honest_margin": HONEST_MARGIN, "bug_margin": BUG_MARGIN,
                                         "choice": "geometric mean of the bounds"}}


def main(argv: Optional[Sequence[str]] = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--llama-server", type=Path, default=None, help="default: ORRERY_LLAMA_BIN_DIR, export_gguf's install, PATH")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 8.0, 16.0])
    ap.add_argument("--kinds", nargs="+", default=["bf16", "f16", "f32"], choices=sorted(G.WEIGHT_KIND_TORCH_DTYPE))
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--keep", action="store_true", help="keep the checkpoints and GGUFs")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise SystemExit("set CUDA_VISIBLE_DEVICES=-1: the calibration runs on CPU only")
    server = args.llama_server or find_llama_server()
    if server is None or not Path(server).is_file():
        raise SystemExit("no llama-server found: pass --llama-server or set ORRERY_LLAMA_BIN_DIR")
    workdir = Path(tempfile.mkdtemp(prefix="quant_numeric_cal_", dir=args.workdir))
    try:
        table = calibrate(Path(server), workdir, args.scales, args.kinds)
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
    for kind, s in table["summary"].items():
        print(f"{kind}: worst honest {s['worst_honest']:.5f}, smallest bug {s['smallest_bug']:.5f} -> "
              f"[{s['lower']:.5f}, {s['upper']:.5f}] " + (f"tolerance {s['tolerance']:.5f}" if s["feasible"] else "INFEASIBLE"))
    if args.out:
        args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    return table


if __name__ == "__main__":
    main()
