"""Spawn-safe worker for the two-process ZeroGPU ledger test (kept out of the pytest module so the child stays light)."""
from __future__ import annotations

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
