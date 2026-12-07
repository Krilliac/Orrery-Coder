"""Standalone spawn targets for the B4 CPU DDP test; import without pytest."""


def _b4_rendezvous_port_in_use(exc):
    import re

    message = str(exc).lower()
    if "bind" not in message and "listen" not in message:
        return False
    if any(text in message for text in ("eaddrinuse", "address already in use", "only one usage of each socket address")):
        return True
    windows_error = r"(?:system error:\s*|winerror\s*|wsa(?:\s*error)?\s*[:=]?\s*)(?:10048|10013)\b"
    # Numeric POSIX EADDRINUSE (Linux 98, macOS/BSD 48) for locales where strerror is translated.
    posix_errno = r"errno:\s*(?:98|48)\b"
    return re.search(windows_error, message) is not None or re.search(posix_errno, message) is not None


def _b4_gloo_rank(rank, port, data_dir, tok_dir, out_dir, micro_preset, cancel_peer=None):
    """Run one CPU rank in its own spawned process and preserve its traceback."""
    import hashlib
    import os
    import threading
    import traceback

    connection_errors = (ConnectionError, TimeoutError)
    try:
        if cancel_peer is not None:
            def stop_on_collision():
                cancel_peer.acquire()
                os._exit(0)  # Distinguish parent-requested cancellation from an unrelated OS kill.

            threading.Thread(target=stop_on_collision, daemon=True).start()
        os.environ.update(
            WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank),
            MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0",
        )
        import torch
        from orrery import train_lm

        connection_errors += (torch.distributed.DistNetworkError,)
        train_lm.PRESETS["tiny"] = dict(micro_preset)
        hashes = []
        orig_nb = train_lm.PinnedShardLoader.next_batch

        def spy(self, dev):
            x, y = orig_nb(self, dev)
            hashes.append(hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest())
            return x, y

        train_lm.PinnedShardLoader.next_batch = spy
        saved_weights = {}
        orig_eval = train_lm.evaluate_val

        def spy_eval(model, vb, dev, **kw):
            saved_weights["sd"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return orig_eval(model, vb, dev, **kw)

        train_lm.evaluate_val = spy_eval
        res = train_lm.main([
            "--preset", "tiny", "--device", "cpu", "--ddp", "--data-dir", str(data_dir), "--tokenizer-dir", str(tok_dir),
            "--out", str(out_dir), "--optimizer", "muon", "--steps", "3", "--seq-len", "16", "--batch-size", "2",
            "--grad-accum", "2", "--warmup", "1", "--eval-every", "0", "--log-every", "1", "--save-state-every", "3",
            "--skip-samples", "--seed", "1337",
        ])
        torch.save(
            {"weights": saved_weights["sd"], "tokens_seen": res["tokens_seen"], "steps": res["steps_completed"], "hashes": hashes},
            out_dir / f"rank_{rank}.pt",
        )
    except BaseException as exc:
        error_name = f"rank_{rank}.error"
        in_rendezvous = any(
            frame.f_globals.get("__name__") == "torch.distributed.rendezvous"
            for frame, _ in traceback.walk_tb(exc.__traceback__)
        )
        if in_rendezvous and rank == 0 and isinstance(exc, Exception) and _b4_rendezvous_port_in_use(exc):
            error_name = "port_in_use.error"
        elif in_rendezvous and rank == 1 and isinstance(exc, connection_errors):
            error_name = "rank_1_connect.error"
        (out_dir / error_name).write_text(traceback.format_exc(), encoding="utf-8")
        raise
