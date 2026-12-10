"""One-command HF export of a cloud-relay snapshot for the quality baseline.

    python orrery-zero/ops/gcp/export_cloud_snapshot.py --run-dir <run dir> --tok-dir <tokenizer dir> \
        --cloud-step 7841                       # or --snapshot hf_step_0020441, or --state <training_state.pt>

What it does (CPU only; it reads nothing but the snapshot meta, the state file and the Hugging Face repo, and writes only a
NEW directory ``<run dir>/exports/1b-stage-<X.XX>B-cloud``; it refuses an existing one and never touches ``latest.json``,
the training state or the logs):

1. Reads ``<run dir>/cloud_relay/active_relay.json`` (handoff tokens, tokens per step, checkpoint repo) and, when a
   snapshot is named, its ``meta.json``. Global tokens = handoff_tokens + cloud_step * tokens_per_step, and must equal
   ``meta.json``'s ``global_tokens`` when there is one.
2. Finds the state file: ``--state``, else ``<snapshot>/state/step_NNNNNN/training_state.pt`` when it is still on disk,
   else downloads it from the checkpoint repo (read only; the commit whose title is
   ``Upload Orrery-Zero training state step=N``) into ``--work-dir`` and checks its size and sha256 against the LFS
   record. Run with ``HF_HUB_DISABLE_XET=1`` if the xet transfer stalls.
3. Exports the HF directory with ``checkpoint_pipeline.export_state_to_hf_and_gguf(with_gguf=False)`` (the repo's own
   exporter: BF16 matrices, float32 for the precision-protected tensors, remote code copied, tokenizer saved).
4. Runs the exporter's faithful CPU smoke (finite logits and a short greedy decode) and writes ``stage_receipt.json``
   next to ``hf/`` with the safetensors sha256, the step and the global tokens, in the shape ``quality_baseline`` reads.

Ownership: single threaded, one process; the model is dropped before the receipt is written. Peak memory is the mmap'd
6 GB state plus about 4 GB of float32 weights for the smoke.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "orrery-zero" / "ops"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SCHEMA = "orrery-stage1-cloud-relay-snapshot-v1"
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
COMMIT_TITLE = "Upload Orrery-Zero training state step={step}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def global_tokens_for(relay: dict[str, Any], cloud_step: int) -> int:
    """handoff tokens + cloud_step x tokens per step (``tokens_are_cumulative`` relays count from the hand-off)."""
    return int(relay["handoff_tokens"]) + int(cloud_step) * int(relay["tokens_per_step"])


def resolve_snapshot(relay_dir: Path, relay: dict[str, Any], args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    """``(cloud_step, meta)``: the snapshot's ``meta.json`` when one is named, else only the cloud step."""
    meta: dict[str, Any] | None = None
    if args.snapshot:
        meta = read_json(relay_dir / "checkpoints" / args.snapshot / "meta.json")
        cloud_step = int(meta["cloud_step"])
        if args.cloud_step is not None and int(args.cloud_step) != cloud_step:
            raise SystemExit(f"--cloud-step {args.cloud_step} disagrees with {args.snapshot} (cloud_step {cloud_step})")
    elif args.cloud_step is not None:
        cloud_step = int(args.cloud_step)
        for cand in sorted((relay_dir / "checkpoints").glob("hf_step_*/meta.json")):
            m = read_json(cand)
            if int(m.get("cloud_step", -1)) == cloud_step:
                meta = m
    else:
        raise SystemExit("name the snapshot: --snapshot hf_step_NNNNNNN or --cloud-step N")
    want = global_tokens_for(relay, cloud_step)
    if meta is not None and int(meta["global_tokens"]) != want:
        raise SystemExit(f"meta.json global_tokens {meta['global_tokens']} != handoff + step x tokens_per_step = {want}")
    return cloud_step, meta


def fetch_state(repo: str, cloud_step: int, work_dir: Path) -> tuple[Path, str]:
    """Download ``state/step_NNNNNN/training_state.pt`` at the commit that uploaded it; verify against the LFS sha256."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    rel = f"state/step_{cloud_step:06d}/training_state.pt"
    title = COMMIT_TITLE.format(step=cloud_step)
    commits = [c for c in api.list_repo_commits(repo) if c.title == title]
    if not commits:
        raise SystemExit(f"no commit titled {title!r} in the checkpoint repo; the state was never uploaded or was squashed away")
    rev = commits[-1].commit_id  # oldest commit with that title
    info = api.get_paths_info(repo, [rel], revision=rev)
    if not info or info[0].lfs is None:
        raise SystemExit(f"{rel} is not an LFS file at {rev[:10]}")
    want_sha, want_size = info[0].lfs.sha256, int(info[0].size)
    path = Path(hf_hub_download(repo, rel, revision=rev, local_dir=str(work_dir)))
    if path.stat().st_size != want_size:
        raise SystemExit(f"downloaded {path.stat().st_size} bytes, the repo says {want_size}")
    got = sha256_file(path)
    if got != want_sha:
        raise SystemExit(f"state sha256 {got} != repo LFS sha256 {want_sha}")
    return path, got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="the training run directory (holds cloud_relay/ and exports/)")
    ap.add_argument("--tok-dir", type=Path, required=True, help="the run's tokenizer directory")
    ap.add_argument("--snapshot", help="snapshot id under cloud_relay/checkpoints, e.g. hf_step_0020441")
    ap.add_argument("--cloud-step", type=int, help="cloud optimizer step; a matching local meta.json is used when present")
    ap.add_argument("--state", type=Path, help="training_state.pt to export (default: the snapshot's, else download)")
    ap.add_argument("--work-dir", type=Path, help="scratch directory for a downloaded state (required when the state is not on disk; not under the run directory)")
    ap.add_argument("--label", help="export directory name (default: 1b-stage-<global tokens in B, 2 decimals>B-cloud)")
    ap.add_argument("--smoke-tokens", type=int, default=24)
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args(argv)

    run_dir = args.run_dir.resolve()
    relay_dir = run_dir / "cloud_relay"
    relay = read_json(relay_dir / "active_relay.json")
    cloud_step, meta = resolve_snapshot(relay_dir, relay, args)
    gtok = global_tokens_for(relay, cloud_step)
    stage_label = f"stage-{gtok / 1e9:.2f}B-cloud"
    label = args.label or f"1b-{stage_label}"
    if not LABEL_RE.fullmatch(label) or ".." in label:
        raise SystemExit(f"label {label!r} must be one safe path component matching {LABEL_RE.pattern}")
    if args.work_dir is not None:
        work_resolved = args.work_dir.resolve()
        if work_resolved == run_dir or run_dir in work_resolved.parents:
            raise SystemExit(f"--work-dir {work_resolved} is inside the run directory; use a scratch directory elsewhere")
    export_dir = run_dir / "exports" / label
    if export_dir.exists():
        raise SystemExit(f"{export_dir} exists; refusing to overwrite an export")

    state = args.state
    if state is None and args.snapshot:
        cand = relay_dir / "checkpoints" / args.snapshot / "state" / f"step_{cloud_step:06d}" / "training_state.pt"
        state = cand if cand.is_file() else None
    state_sha = None
    if state is None:
        if args.work_dir is None:
            raise SystemExit("the state is not on disk: pass --work-dir (a scratch directory with about 7 GB free) to download it")
        work = args.work_dir.resolve()
        work.mkdir(parents=True, exist_ok=True)
        print(f"[export] state not on disk; downloading cloud step {cloud_step} into {work}", flush=True)
        state, state_sha = fetch_state(str(relay["checkpoint_repo"]), cloud_step, work)
    if not state.is_file():
        raise SystemExit(f"no state file: {state}")

    from checkpoint_pipeline import export_state_to_hf_and_gguf, test_faithful_cpu_pytorch  # noqa: E402

    t0 = time.perf_counter()
    info, model, tok = export_state_to_hf_and_gguf(state, args.tok_dir, export_dir, stage_label, with_gguf=False)
    smoke: dict[str, Any] = {"skipped": True}
    if not args.skip_smoke:
        smoke = test_faithful_cpu_pytorch(model, tok, max_new_tokens=args.smoke_tokens)
    del model
    if not args.skip_smoke and not smoke.get("ok"):
        raise SystemExit(f"CPU smoke failed (export kept for inspection in {export_dir}): {json.dumps(smoke)[:400]}")

    weights = export_dir / "hf" / "model.safetensors"
    if not weights.is_file():
        raise SystemExit(f"the exporter wrote no model.safetensors under {export_dir / 'hf'}")
    receipt = {
        "schema": SCHEMA,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "state_file": state.name,
        "state_sha256": state_sha or sha256_file(state),
        "cloud_step": cloud_step,
        "step": int(meta["step"]) if meta else info["step"],
        "payload_step": info["step"],
        "main_tokens": info["main_tokens"],
        "global_tokens": gtok,
        "global_tokens_rule": "handoff_tokens + cloud_step x tokens_per_step",
        "handoff_tokens": int(relay["handoff_tokens"]),
        "tokens_per_step": int(relay["tokens_per_step"]),
        "last_eval": ({"tokens": meta.get("cloud_tokens"), "val_loss": meta.get("val_loss"), "val_bpb": meta.get("val_bpb"),
                       "source": "cloud snapshot meta.json (the cloud validation slice, not the baseline anchor)"}
                      if meta else None),
        "safetensors_bytes": weights.stat().st_size,
        "safetensors_sha256": sha256_file(weights),
        "params": info["params"],
        "precision_policy": info["precision"]["policy"],
        "cpu_smoke_finite": None if smoke.get("skipped") else bool(smoke.get("all_finite")),
        "cpu_smoke_sample": None if smoke.get("skipped") else (smoke["prompts"][0]["sample"] if smoke.get("prompts") else None),
        "export_seconds": round(time.perf_counter() - t0, 1),
    }
    (export_dir / "stage_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("EXPORT_OK:", json.dumps({"label": label, "global_tokens": gtok, "safetensors_sha256": receipt["safetensors_sha256"],
                                    "dir": str(export_dir)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
