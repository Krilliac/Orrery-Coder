"""Portable HF Jobs Stage 1 Cloud Relay launcher & fail-closed sequential burst supervisor.

Dry-run by default unless ``--execute`` is passed. Enforces a hard cumulative USD spend
cap via ``orrery_cloud_train.py`` (never passes ``--override-cumulative-cap``), derives
flavor pricing and safe caps from ``hf_jobs_burst.resolve_flavor``, verifies remote
``latest.json`` progress between bursts, and updates ``<run_dir>/cloud_relay/active_relay.json``
so the Command Center (:8788) and 3D Live Neural Map (:8789) stream HF Cloud progress live.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CLOUD_DIR = REPO_ROOT / "orrery-zero" / "hf_cloud"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HF_CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(HF_CLOUD_DIR))

import hf_jobs_burst  # noqa: E402
import orrery_cloud_train as oct_mod  # noqa: E402

STAGE1_TRAIN_FLAGS: tuple[str, ...] = (
    "--normuon",
    "--normuon-beta2=0.95",
    "--doc-shuffle",
    "--mu-centering",
    "--compile-mode=blocks",
    "--compile-ns",
    "--combine-step-stats",
    "--fused-projections",
    "--muon-ns-mode=turbo4",
    "--sr-bf16-weights",
    "--ocp-fp8-linear",
    "--ocp-fp8-recipe=tensorwise",
    "--attn-backend=cudnn",
    "--intra-doc-backend=flex",
)


def update_active_relay_manifest(
    *,
    run_dir: Path,
    launch_result: dict[str, Any],
    burst_index: int,
    max_minutes: int,
    budget_cap_usd: float,
    handoff_tokens: int,
    handoff_step: int,
    staging_repo: str,
    staging_family: str | None,
    checkpoint_repo: str,
    flavor: str,
    hourly_usd: float,
    tokens_per_step: int,
    spend_ledger_path: Path | None,
) -> Path:
    relay_dir = run_dir / "cloud_relay"
    relay_dir.mkdir(parents=True, exist_ok=True)
    active_path = relay_dir / "active_relay.json"
    prior_cfg = json.loads(active_path.read_text(encoding="utf-8")) if active_path.is_file() else {}
    history = list(prior_cfg.get("burst_history") or [])
    history.append({
        "burst_index": burst_index,
        "job_id": launch_result["job_id"],
        "job_url": launch_result.get("job_url"),
        "max_minutes": max_minutes,
        "estimated_cost_usd": launch_result.get("estimated_cost_usd"),
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    })
    ns = checkpoint_repo.split("/", 1)[0] if "/" in checkpoint_repo else ""
    cfg = {
        "active": True,
        "pin_view": True,
        "label": f"Orrery 1B Stage 1 Cloud Relay ({flavor})",
        "hf_namespace": ns,
        "job_id": launch_result["job_id"],
        "job_url": launch_result.get("job_url"),
        "burst_index": burst_index,
        "flavor": flavor,
        "hourly_usd": hourly_usd,
        "budget_cap_usd": budget_cap_usd,
        "max_minutes": max_minutes,
        "tokens_per_step": tokens_per_step,
        "handoff_tokens": handoff_tokens,
        "handoff_step": handoff_step,
        "prior_cloud_tokens": 0,
        "tokens_are_cumulative": True,
        "prior_spend_usd": float(launch_result.get("recorded_spend_usd") or 0.0),
        "checkpoint_repo": checkpoint_repo,
        "staging_repo": staging_repo,
        "staging_family": staging_family,
        "spend_ledger_path": str(spend_ledger_path) if spend_ledger_path else None,
        "auto_pull_neural_snapshots": True,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "burst_history": history,
    }
    tmp = active_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, active_path)
    return active_path


def launch_single_burst(args: argparse.Namespace) -> dict[str, Any]:
    if int(args.max_minutes) < 1:
        raise ValueError(f"--max-minutes must be >= 1, got {args.max_minutes}")
    flavor_name, flavor_info = hf_jobs_burst.resolve_flavor(args.flavor)
    hourly_usd = float(flavor_info["hourly_usd_est"])
    safe_cap_min = int(flavor_info["safe_max_minutes"])

    run_dir = Path(args.run_dir)
    handoff_path = run_dir / "cloud_relay" / "handoff_receipt.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8")) if handoff_path.is_file() else {}
    handoff_tokens = int(args.handoff_tokens if args.handoff_tokens is not None else (handoff.get("global_tokens") or 0))
    handoff_step = int(args.handoff_step if args.handoff_step is not None else (handoff.get("step") or 0))

    is_first = args.burst_index == 1
    save_every = args.save_every_minutes if args.save_every_minutes is not None else (4.0 if is_first else 30.0)
    upload_every = args.upload_every_minutes if args.upload_every_minutes is not None else (2.0 if is_first else 5.0)
    res = oct_mod.launch_cloud_training(
        staging_repo=args.staging_repo,
        staging_family=args.staging_family,
        checkpoint_repo=args.checkpoint_repo,
        init_hf_repo=args.init_hf_repo,
        init_hf_subdir=args.init_hf_subdir,
        profile="core-1b-gqa",
        preset="zero-core-1b-gqa",
        flavor=flavor_name,
        max_minutes=int(args.max_minutes),
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        optimizer="muon",
        muon_lr=args.muon_lr,
        lr=args.adam_lr,
        warmup=args.warmup,
        total_tokens=args.total_tokens,
        schedule="wsd",
        decay_frac=0.0,
        allow_epochs=True,
        compile=True,
        train_flags=STAGE1_TRAIN_FLAGS,
        save_every_minutes=save_every,
        upload_every_minutes=upload_every,
        safety_margin_minutes=5.0,
        credit_cap_usd=args.budget_cap_usd,
        force_high_cost=int(args.max_minutes) > safe_cap_min,
        fresh_run=is_first,
        job_token_env=args.job_token_env,
        allow_owner_token_in_job=args.allow_owner_token_in_job,
        spend_ledger_path=args.spend_ledger,
        name=f"orrery-1b-s1-relay-b{args.burst_index}",
        execute=args.execute,
    )
    if args.execute and res.get("executed") and res.get("job_id"):
        ledger_p = Path(res["spend_ledger_path"]) if res.get("spend_ledger_path") else None
        update_active_relay_manifest(
            run_dir=run_dir,
            launch_result=res,
            burst_index=args.burst_index,
            max_minutes=int(args.max_minutes),
            budget_cap_usd=args.budget_cap_usd,
            handoff_tokens=handoff_tokens,
            handoff_step=handoff_step,
            staging_repo=args.staging_repo,
            staging_family=args.staging_family,
            checkpoint_repo=args.checkpoint_repo,
            flavor=flavor_name,
            hourly_usd=hourly_usd,
            tokens_per_step=int(args.batch_size) * int(args.grad_accum) * int(args.seq_len),
            spend_ledger_path=ledger_p,
        )
        try:
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            op.open(args.dashboard_status_url, timeout=3).read()
        except Exception:
            pass
    return res


def _poll_job_terminal(
    api: Any,
    job_id: str,
    *,
    namespace: str | None,
    poll_seconds: int,
    max_consecutive_errors: int = 6,
) -> str:
    consecutive_errors = 0
    while True:
        time.sleep(max(1, poll_seconds))
        try:
            jinfo = api.inspect_job(job_id=job_id, namespace=namespace)
            consecutive_errors = 0
            stage = str(getattr(getattr(jinfo, "status", None), "stage", None) or "UNKNOWN").upper()
            if stage in ("COMPLETED", "ERROR", "CANCELED", "CANCELLED", "FAILED", "TIMEOUT", "DELETED"):
                return stage
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors >= max_consecutive_errors:
                raise RuntimeError(
                    f"Polling {job_id} failed {consecutive_errors} consecutive times: {type(exc).__name__}: {exc}"
                ) from exc
            time.sleep(min(60, 2 ** consecutive_errors))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, default=Path(os.environ.get("ORRERY_RUN_DIR") or Path.cwd()))
    ap.add_argument("--staging-repo", required=True)
    ap.add_argument("--staging-family", default="pretrain_v4_fim")
    ap.add_argument("--checkpoint-repo", required=True)
    ap.add_argument("--init-hf-repo", required=True)
    ap.add_argument("--init-hf-subdir", required=True)
    ap.add_argument("--burst-index", type=int, default=1)
    ap.add_argument("--end-burst", type=int, default=None, help="If set > burst-index, chains bursts sequentially with fail-closed gates")
    ap.add_argument("--flavor", default="rtx-pro-6000")
    ap.add_argument("--max-minutes", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--muon-lr", type=float, default=1e-3)
    ap.add_argument("--adam-lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--total-tokens", type=int, default=6_000_000_000)
    ap.add_argument("--save-every-minutes", type=float, default=None)
    ap.add_argument("--upload-every-minutes", type=float, default=None)
    ap.add_argument("--budget-cap-usd", type=float, default=49.80)
    ap.add_argument("--spend-ledger", type=Path, default=None)
    ap.add_argument("--handoff-tokens", type=int, default=None)
    ap.add_argument("--handoff-step", type=int, default=None)
    ap.add_argument("--job-token-env", default=None)
    ap.add_argument("--allow-owner-token-in-job", action="store_true")
    ap.add_argument("--dashboard-status-url", default="http://127.0.0.1:8788/api/status")
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)

    if args.max_minutes < 1:
        raise ValueError(f"--max-minutes must be >= 1, got {args.max_minutes}")
    flavor_name, flavor_info = hf_jobs_burst.resolve_flavor(args.flavor)
    hourly_usd = float(flavor_info["hourly_usd_est"])
    if not (math.isfinite(hourly_usd) and hourly_usd > 0):
        raise ValueError(f"Invalid hourly rate for flavor {flavor_name!r}: {hourly_usd}")

    if args.end_burst is None or args.end_burst <= args.burst_index:
        res = launch_single_burst(args)
        print(json.dumps(res, indent=2, default=str))
        return 0

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    ns = args.checkpoint_repo.split("/", 1)[0] if "/" in args.checkpoint_repo else None
    min_viable_min = min(20, int(args.max_minutes))

    for b in range(args.burst_index, args.end_burst + 1):
        prev_step = 0
        if b > 1:
            tmp_meta = Path(args.run_dir) / "cloud_relay" / "_chain_meta"
            tmp_meta.mkdir(parents=True, exist_ok=True)
            lp = hf_hub_download(
                repo_id=args.checkpoint_repo,
                repo_type="model",
                filename="latest.json",
                local_dir=str(tmp_meta),
                force_download=True,
            )
            prev_step = int(json.loads(Path(lp).read_text(encoding="utf-8")).get("step") or 0)
            if prev_step <= 0:
                raise RuntimeError(f"Refusing burst {b}: no remote latest.json step in {args.checkpoint_repo}")

        recorded = oct_mod.recorded_spend_usd(args.spend_ledger)
        rem_usd = round(args.budget_cap_usd - recorded, 4)
        max_affordable_min = int(math.floor((rem_usd / hourly_usd) * 60.0))
        burst_min = min(int(args.max_minutes), max_affordable_min)
        if burst_min < min_viable_min:
            print(
                json.dumps({"event": "budget_complete", "burst": b, "recorded_usd": recorded, "remaining_usd": rem_usd}),
                flush=True,
            )
            return 0

        b_args = argparse.Namespace(**vars(args))
        b_args.burst_index = b
        b_args.max_minutes = burst_min
        res = launch_single_burst(b_args)
        print(json.dumps({"event": "launched", "burst": b, "job_id": res.get("job_id"), "est_usd": res.get("estimated_cost_usd")}), flush=True)
        if not args.execute:
            return 0

        job_id = str(res["job_id"])
        final_stage = _poll_job_terminal(api, job_id, namespace=ns, poll_seconds=args.poll_seconds)
        if final_stage != "COMPLETED":
            raise RuntimeError(f"Burst {b} ({job_id}) stopped with non-COMPLETED stage: {final_stage}")
        if b > 1:
            tmp_meta = Path(args.run_dir) / "cloud_relay" / "_chain_meta"
            lp = hf_hub_download(
                repo_id=args.checkpoint_repo,
                repo_type="model",
                filename="latest.json",
                local_dir=str(tmp_meta),
                force_download=True,
            )
            new_step = int(json.loads(Path(lp).read_text(encoding="utf-8")).get("step") or 0)
            if new_step <= prev_step:
                raise RuntimeError(f"Burst {b} made zero checkpoint progress ({prev_step} -> {new_step})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
