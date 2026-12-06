"""Orrery-Zero ZeroGPU throughput bench (private Space).

Endpoints (Gradio API names):
  /info         - no GPU: versions, shipped files and the data sample; costs no ZeroGPU quota.
  /bench_large  - @spaces.GPU(size="large"): half an RTX Pro 6000 Blackwell, 1x quota.
  /bench_xlarge - @spaces.GPU(size="xlarge"): a full RTX Pro 6000 Blackwell, 2x quota.

Each bench call takes (config_json, duration_s). ``config_json`` is validated by ``bench_core.validate_config`` (fixed
train_lm knobs only); ``duration_s`` is the GPU lease the caller declared, clamped to [MIN, MAX]. train_lm's own
``--max-seconds`` is held at least ``LEASE_MARGIN_S`` under the lease so the call ends cleanly and still reports.

Only modules shipped in this Space are imported (``bench_core`` and the ``orrery/`` package copied from the
repository). Nothing is downloaded at runtime, no remote code is run, and the Space holds no secrets.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

try:
    import spaces  # type: ignore[import-not-found]  # must come before torch initialises CUDA on ZeroGPU

    HAS_SPACES = True
except ImportError:
    spaces = None
    HAS_SPACES = False

import bench_core  # noqa: E402  (stdlib only at import; train_lm is imported inside the GPU call, see below)

# train_lm pulls in torch._dynamo, triton, fla and torchao. Imported here, while ``spaces`` has torch.cuda patched
# with CPU stand-ins, they would capture those stand-ins at class-definition time (e.g. torch._dynamo's
# CudaInterface.synchronize = the no-op lambda, which breaks Triton/Inductor benchmarking with "Both events must be
# completed before calculating elapsed time"). So they are imported inside the GPU worker, after spaces unpatches.
DYNAMO_IMPORTED_AT_BOOT = "torch._dynamo" in sys.modules

HERE = Path(__file__).resolve().parent
SHIPPED_DATA = HERE / "data"
MIN_DURATION_S = 30
MAX_DURATION_S = 300
LEASE_MARGIN_S = 20


def _writable_data_copy() -> tuple[Path, Path]:
    """train_lm writes a verification sidecar into --data-dir, so run from a writable copy of the shipped sample."""
    root = Path(tempfile.mkdtemp(prefix="orrery-bench-data-"))
    shutil.copytree(SHIPPED_DATA / "shards", root / "shards")
    shutil.copytree(SHIPPED_DATA / "tokenizer", root / "tokenizer")
    return root / "shards", root / "tokenizer"


DATA_DIR, TOKENIZER_DIR = _writable_data_copy() if SHIPPED_DATA.is_dir() else (SHIPPED_DATA, SHIPPED_DATA)


def _clamp_duration(duration_s: Any) -> int:
    try:
        val = int(float(duration_s))
    except (TypeError, ValueError):
        val = MIN_DURATION_S
    return max(MIN_DURATION_S, min(MAX_DURATION_S, val))


def _lease(config_json: str, duration_s: Any) -> int:
    return _clamp_duration(duration_s)


def gpu(size: str):
    if HAS_SPACES and hasattr(spaces, "GPU"):
        return spaces.GPU(duration=_lease, size=size)

    def _decorator(fn):
        return fn

    return _decorator


def _restore_maybe_exchange_device() -> bool:
    """Undo a ``spaces`` unpatch slip that breaks torch.compile on ZeroGPU.

    ``spaces.zero.torch.patching.unpatch`` restores ``torch.cuda._maybe_exchange_device`` to the ORIGINAL
    ``_exchange_device`` builtin, so both names point at ``torch._C._cuda_exchangeDevice`` inside the GPU worker.
    Dynamo registers a handler per function and asserts ("Handler already registered for <built-in function
    _cuda_exchangeDevice>") on the first compile. Putting torch's own builtin back fixes it; nothing else changes.
    """
    import torch

    original = getattr(torch._C, "_cuda_maybeExchangeDevice", None)
    if original is not None and getattr(torch.cuda, "_maybe_exchange_device", None) is torch.cuda._exchange_device:
        torch.cuda._maybe_exchange_device = original
        return True
    return False


def _repair_dynamo_cuda_interface() -> list[str]:
    """If torch._dynamo was imported while torch.cuda was patched, re-point its captured CUDA functions."""
    if "torch._dynamo.device_interface" not in sys.modules:
        return []
    import torch
    from torch._dynamo import device_interface as di

    fixed = []
    names = {"current_device": "current_device", "device_count": "device_count", "synchronize": "synchronize",
             "get_device_properties": "get_device_properties", "exchange_device": "_exchange_device",
             "maybe_exchange_device": "_maybe_exchange_device"}
    for attr, cuda_name in names.items():
        live = getattr(torch.cuda, cuda_name, None)
        if live is not None and di.CudaInterface.__dict__.get(attr) is not None:
            if getattr(di.CudaInterface, attr) is not live:
                setattr(di.CudaInterface, attr, staticmethod(live))
                fixed.append(attr)
    di.caching_worker_device_properties.pop("cuda", None)
    return fixed


def _bench(config_json: str, duration_s: Any, size: str) -> str:
    shim = _restore_maybe_exchange_device()
    repaired = _repair_dynamo_cuda_interface()
    lease = _clamp_duration(duration_s)
    cfg = bench_core.validate_config(config_json)
    if cfg["max_seconds"] > lease - LEASE_MARGIN_S:
        cfg["max_seconds"] = float(max(10, lease - LEASE_MARGIN_S))
    result = bench_core.run_bench(cfg, data_dir=DATA_DIR, tokenizer_dir=TOKENIZER_DIR)
    result["zerogpu"] = {"size": size, "declared_duration_s": lease, "spaces_active": HAS_SPACES,
                         "maybe_exchange_device_restored": shim, "dynamo_imported_at_boot": DYNAMO_IMPORTED_AT_BOOT,
                         "dynamo_cuda_interface_repaired": repaired}
    return json.dumps(result)


@gpu("large")
def bench_large(config_json: str, duration_s: float) -> str:
    return _bench(config_json, duration_s, "large")


@gpu("xlarge")
def bench_xlarge(config_json: str, duration_s: float) -> str:
    return _bench(config_json, duration_s, "xlarge")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def info() -> str:
    import torch

    files = sorted(p for p in HERE.rglob("*.py") if ".cache" not in p.parts)
    return json.dumps(
        {
            "torch": torch.__version__,
            "spaces_active": HAS_SPACES,
            "python_files_sha256": {str(p.relative_to(HERE)).replace(os.sep, "/"): _sha256(p) for p in files},
            "data_files": sorted(str(p.relative_to(DATA_DIR.parent)).replace(os.sep, "/")
                                 for p in DATA_DIR.parent.rglob("*") if p.is_file()),
            "config_spec": {k: [v[0].__name__, v[1]] for k, v in bench_core.CONFIG_SPEC.items()},
            "duration_bounds_s": [MIN_DURATION_S, MAX_DURATION_S],
        }
    )


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Orrery-Zero ZeroGPU bench") as blocks:
        gr.Markdown("Private throughput bench. Use the API endpoints `/bench_large`, `/bench_xlarge`, `/info`.")
        cfg_box = gr.Textbox(label="config JSON", value="{}")
        dur_box = gr.Number(label="GPU lease seconds", value=120)
        out_box = gr.Textbox(label="result JSON")
        gr.Button("bench large").click(bench_large, [cfg_box, dur_box], out_box, api_name="bench_large")
        gr.Button("bench xlarge").click(bench_xlarge, [cfg_box, dur_box], out_box, api_name="bench_xlarge")
        gr.Button("info").click(info, [], out_box, api_name="info")
    return blocks


if __name__ == "__main__":
    build_demo().queue(default_concurrency_limit=1).launch()
