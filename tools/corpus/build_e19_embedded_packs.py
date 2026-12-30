#!/usr/bin/env python3
"""Stream reviewed E19 embedded, firmware, and hardware corpus records.

The shared engine admits only records with pinned provenance and reviewed
permissive file-license evidence. Source families mirror the Wave-3 E19 recipe.
No repository is downloaded or executed by this entry point.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Set before importing the engine, including when imported by a CPU-only caller.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

if __package__:
    from .corpus_pack_e19_e21 import run_cli
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from corpus_pack_e19_e21 import run_cli


FAMILIES = (
    {
        "id": "zephyrproject-rtos/zephyr",
        "license": "Apache-2.0",
        "include_globs": (
            "kernel/**",
            "drivers/**",
            "arch/arm/**",
            "arch/riscv/**",
            "doc/**",
        ),
    },
    {
        "id": "FreeRTOS/FreeRTOS-Kernel",
        "license": "MIT",
        "include_globs": (
            "tasks.c",
            "queue.c",
            "list.c",
            "timers.c",
            "event_groups.c",
            "stream_buffer.c",
            "include/**",
            "portable/**",
        ),
    },
    {
        "id": "lowRISC/opentitan",
        "license": "Apache-2.0",
        "include_globs": (
            "hw/ip/**",
            "sw/device/**",
            "doc/**",
        ),
    },
)


def main(argv: list[str] | None = None) -> int:
    """Run the common streaming packer using the E19 source allowlist."""
    return run_cli(
        expert="E19",
        families=FAMILIES,
        description="Build streaming E19 embedded, firmware, and hardware packs.",
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
