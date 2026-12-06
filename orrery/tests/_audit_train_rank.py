"""Spawn target for the two-rank gloo test of ``train_lm._sync_stop_flag``; imports without pytest."""


def sync_stop_flag_rank(rank, port, flag, out_path):
    """One CPU rank: join a 2-rank gloo group, run the stop-flag sync with this rank's local decision, write the result."""
    import json
    import os
    import traceback
    from pathlib import Path

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    try:
        import torch
        import torch.distributed as dist

        from orrery import train_lm

        dist.init_process_group("gloo", rank=rank, world_size=2)
        try:
            got = train_lm._sync_stop_flag(bool(flag), ddp_active=True, device=torch.device("cpu"))
            # A second call with no local reason must also agree across ranks (rank 1 asks to stop here).
            second = train_lm._sync_stop_flag(rank == 1, ddp_active=True, device=torch.device("cpu"))
        finally:
            dist.destroy_process_group()
        Path(out_path).write_text(json.dumps({"first": got, "second": second}), encoding="utf-8")
    except BaseException:
        Path(str(out_path) + ".error").write_text(traceback.format_exc(), encoding="utf-8")
        raise
