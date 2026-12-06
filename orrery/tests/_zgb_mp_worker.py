"""Spawn-safe worker for the two-process ZeroGPU ledger test (kept out of the pytest module so the child stays light)."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def charge_many(hf_cloud_dir: str, ledger_path: str, attempts: int, seconds: float, cap_s: float, barrier, out_queue) -> None:
    """Wait at ``barrier``, then try ``attempts`` times to charge ``seconds``; report how many were accepted."""
    sys.path.insert(0, hf_cloud_dir)
    import zerogpu_daily_harvest as zh

    accepted = 0
    barrier.wait(timeout=120)
    for _ in range(attempts):
        try:
            zh.charge_if_under_cap(seconds, 1.0, cap_s, ledger_path=Path(ledger_path))
            accepted += 1
        except zh.ZeroGPUQuotaExceeded:
            pass
    out_queue.put(accepted)


def charge_then_die(hf_cloud_dir: str, ledger_path: str, seconds: float, cap_s: float) -> None:
    """Charge ``seconds`` at factor 2.0 plus the lease overhead (as the bench does), then die before anything else:
    no submit, no finish stamp, no ``finally`` block."""
    sys.path.insert(0, hf_cloud_dir)
    import zerogpu_daily_harvest as zh

    zh.charge_if_under_cap(seconds + zh.LEASE_OVERHEAD_S, zh.ZEROGPU_MAX_SIZE_FACTOR, cap_s, ledger_path=Path(ledger_path))
    os._exit(1)
