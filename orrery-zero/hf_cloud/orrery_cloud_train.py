"""Turnkey local controller & remote GPU container worker for Orrery-Zero HF Jobs.

Subcommands (local controller):
  - ``preflight``: Inspect HF auth/Pro/hf_xet and verify ``DECONTAMINATION-PROOF-ZERO.json``.
  - ``stage``: Dry-run-by-default (``--execute`` to upload) staging of clean code,
    tokenizer, sizing plan, and decontamination-verified data into a private HF repo.
  - ``launch``: Dry-run-by-default (``--execute`` to submit) launch of an HF Jobs
    GPU burst running ``orrery_cloud_train.py --remote-worker ...``.
  - ``status`` / ``logs`` / ``cancel`` / ``pull``: Inspect, tail logs, cancel jobs,
    or download trained checkpoints to ``WORK/orrery-zero/checkpoints/<run>/`` (outside REPO).

Remote container worker (``--remote-worker``):
  - Downloads staged bundle via ``snapshot_download``, re-verifies ``blocked_hits == 0``,
    auto-spawns ``torchrun`` when ``torch.cuda.device_count() > 1``, trains
    ``Orrery-Zero`` ``3:1`` hybrid (``orrery_fused`` on CUDA), saves pre-timeout
    checkpoint at ``max_minutes - safety_margin_minutes``, and uploads ``.safetensors``
    + ``CLOUD-TRAIN-RECEIPT.json`` to the private checkpoint repo.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
WORK_ROOT = REPO_ROOT.parents[1] if REPO_ROOT.parent.name == "publish-orrery" else REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hf_jobs_burst import (  # noqa: E402
    BURST_PROFILES,
    DEFAULT_CREDIT_CAP_USD,
    DEFAULT_FLAVOR,
    GPU_BURST_CATALOG,
    PRO_MONTHLY_CREDITS_USD,
    build_burst_job_spec,
    pricing_table,
    resolve_flavor,
    submit_hf_burst_job,
)
from orrery.hf_pro_stream import (  # noqa: E402
    DATASET_UPLOAD_EXACT_NAMES,
    DATASET_UPLOAD_EXTENSIONS,
    _verify_decontamination_proof,
    probe_hf_pro_status,
)

DEFAULT_PROOF_PATH = REPO_ROOT / "orrery-zero" / "factory" / "DECONTAMINATION-PROOF-ZERO.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "orrery-zero" / "factory" / "FACTORY-MANIFEST.json"
DEFAULT_SIZING_PLAN_PATH = REPO_ROOT / "orrery-zero" / "sizing" / "DUAL-NODE-SIZING-PLAN.json"
DEFAULT_CHECKPOINT_OUT_ROOT = WORK_ROOT / "orrery-zero" / "checkpoints"

WORKER_DEPENDENCIES = (
    "torch>=2.5",
    "transformers>=5.24",
    "safetensors>=0.4",
    "huggingface_hub>=2.5",
    "tokenizers>=0.20",
    "pyarrow>=18.0",
    "triton>=3.0",
)

_TOKEN_REDACT_RE = re.compile(r"hf_[A-Za-z0-9]{6,}")


def _redact(text: str) -> str:
    return _TOKEN_REDACT_RE.sub("[REDACTED]", text)


def _make_hf_api(token: str | None = None, api: Any | None = None) -> Any:
    if api is not None:
        return api
    from huggingface_hub import HfApi

    if token is not None:
        try:
            return HfApi(token=token)
        except TypeError:
            return HfApi()
    return HfApi()


def _verify_proof_or_report(proof_path: Path) -> tuple[bool, dict[str, Any]]:
    p = Path(proof_path)
    if not p.is_file():
        return False, {"error": f"Missing decontamination proof: {p}", "blocked_hits": None}
    try:
        proof = _verify_decontamination_proof(p)
    except Exception as exc:
        return False, {"error": str(exc), "blocked_hits": None}
    return True, {
        "proof_path": str(p),
        "blocked_hits": int(proof["blocked_hits"]),
        "eval_sources_checked_count": proof.get("eval_sources_checked_count"),
        "schema": proof.get("schema"),
    }


def run_preflight(
    *,
    proof_path: Path | None = None,
    credit_cap_usd: float = DEFAULT_CREDIT_CAP_USD,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Check HF auth/Pro/hf_xet and decontamination proof readiness without exposing tokens."""
    auth_status = probe_hf_pro_status(token=token, api=api)
    target_proof = Path(proof_path) if proof_path is not None else DEFAULT_PROOF_PATH
    proof_ok, proof_info = _verify_proof_or_report(target_proof)
    table = pricing_table(credit_cap_usd=credit_cap_usd)
    return {
        "ready": bool(auth_status.get("authenticated")) and proof_ok,
        "authenticated": bool(auth_status.get("authenticated")),
        "is_pro": bool(auth_status.get("is_pro")),
        "account": auth_status.get("account"),
        "hf_xet_available": bool(auth_status.get("hf_xet_available")),
        "xet_enabled": bool(auth_status.get("xet_enabled")),
        "token_source": auth_status.get("token_source"),
        "guidance": auth_status.get("guidance"),
        "next_steps": auth_status.get("next_steps"),
        "proof_verified": proof_ok,
        "proof": proof_info,
        "credit_cap_usd": float(credit_cap_usd),
        "pro_monthly_credits_usd": PRO_MONTHLY_CREDITS_USD,
        "recommended_flavor": DEFAULT_FLAVOR,
        "recommended_flavor_info": GPU_BURST_CATALOG[DEFAULT_FLAVOR],
        "free_credit_smoke_profile": dict(BURST_PROFILES["free-credit-smoke"]),
        "pricing_table": table,
    }


def _collect_staging_files(
    *,
    repo_root: Path,
    proof_path: Path,
    manifest_path: Path | None,
    tokenizer_path: Path | None,
    data_dir: Path | None,
) -> dict[str, Path]:
    files: dict[str, Path] = {}

    orrery_dir = repo_root / "orrery"
    if not orrery_dir.is_dir():
        raise FileNotFoundError(f"Missing orrery package directory: {orrery_dir}")
    for p in sorted(orrery_dir.glob("*.py")):
        if p.is_file() and not p.name.startswith("."):
            files[f"orrery/{p.name}"] = p

    sizing_json = repo_root / "orrery-zero" / "sizing" / "DUAL-NODE-SIZING-PLAN.json"
    if sizing_json.is_file():
        files["orrery-zero/sizing/DUAL-NODE-SIZING-PLAN.json"] = sizing_json

    hf_cloud_dir = repo_root / "orrery-zero" / "hf_cloud"
    for fname in ("__init__.py", "hf_jobs_burst.py", "orrery_cloud_train.py"):
        fp = hf_cloud_dir / fname
        if fp.is_file():
            files[f"orrery-zero/hf_cloud/{fname}"] = fp

    files["DECONTAMINATION-PROOF-ZERO.json"] = proof_path
    if manifest_path is not None and manifest_path.is_file():
        files["FACTORY-MANIFEST.json"] = manifest_path

    if tokenizer_path is not None:
        tp = Path(tokenizer_path)
        if tp.is_dir():
            for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                cand = tp / fname
                if cand.is_file():
                    files[f"tokenizer/{fname}"] = cand
        elif tp.is_file():
            files[f"tokenizer/{tp.name}"] = tp
        else:
            raise FileNotFoundError(f"Tokenizer path does not exist: {tp}")

    if data_dir is not None:
        dd = Path(data_dir)
        if not dd.is_dir():
            raise FileNotFoundError(f"Staging data_dir does not exist: {dd}")
        for p in sorted(dd.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(dd)
            if any(part.startswith(".") or part == "__pycache__" or part.startswith(("tmp", "work-")) for part in rel.parts):
                continue
            if rel.name in DATASET_UPLOAD_EXACT_NAMES or p.suffix.lower() in DATASET_UPLOAD_EXTENSIONS:
                files[f"data/{rel.as_posix()}"] = p

    return files


def stage_training_bundle(
    *,
    staging_repo: str,
    checkpoint_repo: str | None = None,
    data_dir: Path | None = None,
    proof_path: Path | None = None,
    manifest_path: Path | None = None,
    tokenizer_path: Path | None = None,
    private: bool = True,
    dry_run: bool = True,
    token: str | None = None,
    api: Any | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate decontamination proof and stage clean Orrery-Zero bundle to private HF repo."""
    if not isinstance(staging_repo, str) or not staging_repo.strip():
        raise ValueError("staging_repo must be a non-empty Hub repo id like 'user/orrery-zero-staging'")
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    eff_proof = Path(proof_path) if proof_path is not None else (root / "orrery-zero" / "factory" / "DECONTAMINATION-PROOF-ZERO.json")
    if not eff_proof.is_file():
        raise FileNotFoundError(f"Missing decontamination proof: {eff_proof}")
    proof = _verify_decontamination_proof(eff_proof)

    eff_manifest: Path | None
    if manifest_path is not None:
        eff_manifest = Path(manifest_path)
        if not eff_manifest.is_file():
            raise FileNotFoundError(f"Missing factory manifest: {eff_manifest}")
    else:
        cand = root / "orrery-zero" / "factory" / "FACTORY-MANIFEST.json"
        eff_manifest = cand if cand.is_file() else None

    file_map = _collect_staging_files(
        repo_root=root,
        proof_path=eff_proof,
        manifest_path=eff_manifest,
        tokenizer_path=tokenizer_path,
        data_dir=data_dir,
    )
    ordered_names = sorted(file_map)
    total_bytes = sum(file_map[k].stat().st_size for k in ordered_names)

    result: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "executed": False,
        "staging_repo": staging_repo,
        "checkpoint_repo": checkpoint_repo,
        "private": bool(private),
        "blocked_hits": int(proof["blocked_hits"]),
        "eval_sources_checked_count": proof.get("eval_sources_checked_count"),
        "file_count": len(ordered_names),
        "files": ordered_names,
        "total_bytes": total_bytes,
        "commit_url": None,
    }
    if dry_run:
        return result

    from huggingface_hub import CommitOperationAdd

    api_obj = _make_hf_api(token=token, api=api)
    repo_kw: dict[str, Any] = {
        "repo_id": staging_repo,
        "repo_type": "dataset",
        "private": bool(private),
        "exist_ok": True,
    }
    if token is not None:
        repo_kw["token"] = token
    api_obj.create_repo(**repo_kw)

    if checkpoint_repo:
        ckpt_kw: dict[str, Any] = {
            "repo_id": checkpoint_repo,
            "repo_type": "model",
            "private": bool(private),
            "exist_ok": True,
        }
        if token is not None:
            ckpt_kw["token"] = token
        api_obj.create_repo(**ckpt_kw)

    operations = [
        CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(file_map[rel]))
        for rel in ordered_names
    ]
    commit_kw: dict[str, Any] = {
        "repo_id": staging_repo,
        "repo_type": "dataset",
        "operations": operations,
        "commit_message": "Stage Orrery-Zero cloud training bundle",
    }
    if token is not None:
        commit_kw["token"] = token
    info = api_obj.create_commit(**commit_kw)

    result["executed"] = True
    result["commit_url"] = getattr(info, "commit_url", info)
    return result


def launch_cloud_training(
    *,
    staging_repo: str | None = None,
    checkpoint_repo: str | None = None,
    profile: str = "free-credit-smoke",
    flavor: str | None = None,
    max_minutes: int | None = None,
    steps: int = 200,
    seq_len: int = 2048,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 3e-4,
    sizing_preset: str | None = None,
    safety_margin_minutes: int = 3,
    credit_cap_usd: float = DEFAULT_CREDIT_CAP_USD,
    force_high_cost: bool = False,
    name: str | None = None,
    namespace: str | None = None,
    execute: bool = False,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Build and optionally submit an HF Jobs GPU burst running ``--remote-worker``."""
    if staging_repo is not None and (not isinstance(staging_repo, str) or not staging_repo.strip()):
        raise ValueError("staging_repo must be non-empty")
    if checkpoint_repo is not None and (not isinstance(checkpoint_repo, str) or not checkpoint_repo.strip()):
        raise ValueError("checkpoint_repo must be non-empty")
    if execute and (staging_repo is None or checkpoint_repo is None):
        raise ValueError("--staging-repo and --checkpoint-repo are required when execute=True / --execute")
    if profile not in BURST_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; valid choices: {sorted(BURST_PROFILES)}")

    dry_ns = namespace.strip() if isinstance(namespace, str) and namespace.strip() else "YOUR_HF_USERNAME"
    eff_staging = staging_repo if staging_repo is not None else f"{dry_ns}/orrery-zero-staging"
    eff_checkpoint = checkpoint_repo if checkpoint_repo is not None else f"{dry_ns}/orrery-zero-checkpoints"

    prof = BURST_PROFILES[profile]
    chosen_flavor = flavor or str(prof.get("recommended_flavor", DEFAULT_FLAVOR))
    chosen_minutes = max_minutes if max_minutes is not None else int(prof.get("default_max_minutes", 35))
    chosen_sizing = sizing_preset if sizing_preset is not None else prof.get("sizing_preset")

    worker_args = [
        "--remote-worker",
        "--staging-repo",
        eff_staging,
        "--checkpoint-repo",
        eff_checkpoint,
        "--profile",
        profile,
        "--max-minutes",
        str(int(chosen_minutes)),
        "--safety-margin-minutes",
        str(int(safety_margin_minutes)),
        "--steps",
        str(int(steps)),
        "--seq-len",
        str(int(seq_len)),
        "--batch-size",
        str(int(batch_size)),
        "--grad-accum",
        str(int(grad_accum)),
        "--lr",
        str(float(lr)),
    ]
    if chosen_sizing:
        worker_args.extend(["--sizing-preset", str(chosen_sizing)])

    spec = build_burst_job_spec(
        flavor=chosen_flavor,
        max_minutes=int(chosen_minutes),
        script=str(Path(__file__).resolve()),
        script_args=worker_args,
        dependencies=WORKER_DEPENDENCIES,
        env={"ORRERY_CLOUD_PROFILE": profile},
        secret_names=(),  # HF_TOKEN passed transiently via secrets dict at execute time
        name=name,
        namespace=namespace,
        credit_cap_usd=credit_cap_usd,
        force_high_cost=force_high_cost,
        profile=profile,
    )

    if not execute:
        dry = submit_hf_burst_job(spec, execute=False, mode="uv")
        dry["profile"] = profile
        dry["sizing_preset"] = chosen_sizing
        dry["staging_repo"] = eff_staging
        dry["checkpoint_repo"] = eff_checkpoint
        dry["run_uv_job_kwargs"] = spec["run_uv_job_kwargs"]
        return dry

    from huggingface_hub import get_token

    eff_token = token if token is not None else get_token()
    if not eff_token:
        raise RuntimeError(
            "Authentication required to launch HF Job (`--execute`). Set HF_TOKEN or run `hf auth login`."
        )

    api_obj = _make_hf_api(token=eff_token, api=api)
    kw = dict(spec["run_uv_job_kwargs"])
    kw["secrets"] = {"HF_TOKEN": eff_token}
    kw["token"] = eff_token
    job_info = api_obj.run_uv_job(**kw)
    return {
        "executed": True,
        "dry_run": False,
        "mode": "uv",
        "profile": profile,
        "sizing_preset": chosen_sizing,
        "staging_repo": eff_staging,
        "checkpoint_repo": eff_checkpoint,
        "flavor": spec["hf_flavor"],
        "max_minutes": spec["max_minutes"],
        "estimated_cost_usd": spec["estimated_cost_usd"],
        "credit_cap_usd": spec["credit_cap_usd"],
        "pro_monthly_credits_usd": spec["pro_monthly_credits_usd"],
        "exceeds_credit_cap": spec["exceeds_credit_cap"],
        "exceeds_pro_credits": spec["exceeds_pro_credits"],
        "warnings": list(spec.get("warnings") or ()),
        "job_id": getattr(job_info, "id", None),
        "job_url": getattr(job_info, "url", None),
    }


def job_status(
    *,
    job_id: str | None = None,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Inspect a specific HF Job or list active/recent ``project=orrery-zero`` jobs."""
    api_obj = _make_hf_api(token=token, api=api)

    def _summarize(job: Any) -> dict[str, Any]:
        status = getattr(job, "status", None)
        return {
            "id": getattr(job, "id", None),
            "url": getattr(job, "url", None),
            "flavor": getattr(job, "flavor", None),
            "stage": getattr(status, "stage", str(status) if status is not None else None),
            "message": getattr(status, "message", None),
            "created_at": str(getattr(job, "created_at", "")),
        }

    if job_id:
        info = api_obj.inspect_job(job_id=job_id, namespace=namespace)
        return {"job": _summarize(info)}

    jobs = list(api_obj.list_jobs(labels={"project": "orrery-zero"}, namespace=namespace))
    return {"jobs": [_summarize(j) for j in jobs]}


def job_logs(
    *,
    job_id: str,
    tail: int | None = None,
    follow: bool = False,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> list[str]:
    """Fetch job log lines safely with secret token redaction."""
    api_obj = _make_hf_api(token=token, api=api)
    kw: dict[str, Any] = {"job_id": job_id, "namespace": namespace, "follow": follow}
    if tail is not None:
        kw["tail"] = int(tail)
    lines = [_redact(str(line)) for line in api_obj.fetch_job_logs(**kw)]
    return lines


def cancel_cloud_job(
    *,
    job_id: str,
    namespace: str | None = None,
    token: str | None = None,
    api: Any | None = None,
) -> dict[str, Any]:
    """Cancel a running HF Job."""
    api_obj = _make_hf_api(token=token, api=api)
    api_obj.cancel_job(job_id=job_id, namespace=namespace)
    return {"canceled": True, "job_id": job_id}


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def pull_cloud_checkpoint(
    *,
    checkpoint_repo: str,
    run_name: str = "latest",
    out_root: Path | None = None,
    token: str | None = None,
    downloader: Any | None = None,
) -> dict[str, Any]:
    """Download checkpoint weights/receipt into ``WORK/orrery-zero/checkpoints/<run>`` (never inside REPO)."""
    if not isinstance(checkpoint_repo, str) or not checkpoint_repo.strip():
        raise ValueError("checkpoint_repo must be non-empty")
    clean_run = Path(run_name).name
    if not clean_run or clean_run in (".", ".."):
        raise ValueError(f"Invalid run_name: {run_name!r}")

    base = Path(out_root) if out_root is not None else DEFAULT_CHECKPOINT_OUT_ROOT
    target = base / clean_run
    if _is_within(target, REPO_ROOT):
        raise ValueError(
            f"Refusing to pull checkpoint into REPO ({target}); store downloaded weights outside REPO under WORK."
        )
    target.mkdir(parents=True, exist_ok=True)

    if downloader is None:
        from huggingface_hub import snapshot_download as _snap

        downloader = _snap

    downloaded_path = downloader(
        repo_id=checkpoint_repo,
        repo_type="model",
        local_dir=str(target),
        token=token,
    )
    files = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    return {
        "checkpoint_repo": checkpoint_repo,
        "local_dir": str(downloaded_path or target),
        "files": files,
    }


def _load_staged_training_texts(staged_dir: Path, max_samples: int = 512) -> list[str]:
    texts: list[str] = []
    data_dir = staged_dir / "data"
    if data_dir.is_dir():
        for fp in sorted(data_dir.rglob("*.jsonl")):
            with fp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        if isinstance(obj.get("messages"), list):
                            joined = "\n".join(
                                f"{m.get('role', 'user')}: {m.get('content', '')}"
                                for m in obj["messages"]
                                if isinstance(m, dict)
                            )
                            if obj.get("response"):
                                joined += f"\nassistant: {obj['response']}"
                            texts.append(joined)
                        else:
                            txt = obj.get("text") or obj.get("prompt") or obj.get("input") or ""
                            if txt:
                                texts.append(str(txt))
                    if len(texts) >= max_samples:
                        return texts
    if not texts:
        texts = [
            "def fix_off_by_one(xs):\n    return xs[:len(xs)]\n",
            "def normalize_name(s):\n    return s.strip().lower()\n",
        ]
    return texts


def _encode_batch(texts: Sequence[str], *, seq_len: int, vocab_size: int, tokenizer: Any | None) -> Any:
    import torch

    rows: list[list[int]] = []
    for txt in texts:
        if tokenizer is not None:
            ids = tokenizer.encode(txt).ids
        else:
            ids = [3 + (b % max(4, vocab_size - 4)) for b in txt.encode("utf-8")]
        if len(ids) < 2:
            ids = [1, 3, 2]
        if len(ids) >= seq_len:
            ids = ids[:seq_len]
        else:
            ids = ids + [0] * (seq_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


def _select_worker_config(
    *,
    staged_dir: Path,
    sizing_preset: str | None,
    tiny_smoke: bool,
    seq_len: int,
    vocab_size: int,
):
    from orrery.configuration_orrery import OrreryConfig
    from orrery.v3_core import build_v3_hybrid_layer_types

    if tiny_smoke:
        return OrreryConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            intermediate_size=640,
            num_trunk_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            deltanet_heads=4,
            deltanet_head_dim=64,
            deltanet_chunk_size=16,
            trunk_layer_types=build_v3_hybrid_layer_types(4, ratio=3),
            use_span_delta=True,
            use_boundary_deliberation=True,
            use_line_critic=True,
            use_key_ridge_vault=True,
            pkm_subkeys=32,
            pkm_dim=64,
            pkm_device="cpu",
            mtp_steps=2,
            max_position_embeddings=max(256, seq_len),
        )

    plan_file = staged_dir / "orrery-zero" / "sizing" / "DUAL-NODE-SIZING-PLAN.json"
    if sizing_preset and plan_file.is_file():
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        entry = plan.get("presets", {}).get(sizing_preset)
        if entry and isinstance(entry.get("config"), dict):
            cfg_dict = dict(entry["config"])
            for drop_k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
                cfg_dict.pop(drop_k, None)
            cfg_dict["max_position_embeddings"] = max(int(cfg_dict.get("max_position_embeddings", seq_len)), seq_len)
            return OrreryConfig(**cfg_dict)

    # Default 1B-class 3:1 hybrid Orrery-v3 worker config
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=1024,
        intermediate_size=2816,
        num_trunk_layers=16,
        num_attention_heads=16,
        num_key_value_heads=4,
        deltanet_heads=16,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        trunk_layer_types=build_v3_hybrid_layer_types(16, ratio=3),
        use_span_delta=True,
        use_boundary_deliberation=True,
        use_line_critic=True,
        use_key_ridge_vault=True,
        pkm_device="cpu",
        mtp_steps=2,
        max_position_embeddings=max(2048, seq_len),
    )


def run_remote_worker(
    *,
    staging_repo: str,
    checkpoint_repo: str,
    profile: str = "free-credit-smoke",
    max_minutes: int = 35,
    safety_margin_minutes: float = 3.0,
    steps: int = 200,
    seq_len: int = 2048,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 3e-4,
    sizing_preset: str | None = None,
    tiny_smoke: bool = False,
    ddp_child: bool = False,
    work_dir: Path | None = None,
    token: str | None = None,
    api: Any | None = None,
    downloader: Any | None = None,
    force_single_process: bool = False,
) -> dict[str, Any]:
    """Container entrypoint: download staged bundle, train (1x..8x DDP), save pre-timeout, push."""
    import torch

    start_mono = time.monotonic()
    eff_token = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    eff_work = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="orrery_cloud_"))
    staged_dir = eff_work / "staged"
    staged_dir.mkdir(parents=True, exist_ok=True)

    if downloader is None:
        from huggingface_hub import snapshot_download as _snap

        downloader = _snap

    downloader(
        repo_id=staging_repo,
        repo_type="dataset",
        local_dir=str(staged_dir),
        token=eff_token,
    )

    if str(staged_dir) not in sys.path:
        sys.path.insert(0, str(staged_dir))

    proof_file = staged_dir / "DECONTAMINATION-PROOF-ZERO.json"
    if not proof_file.is_file():
        raise FileNotFoundError(f"Staged bundle missing decontamination proof: {proof_file}")
    proof = _verify_decontamination_proof(proof_file)

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if gpu_count > 1 and not ddp_child and not force_single_process and "LOCAL_RANK" not in os.environ:
        cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={gpu_count}",
            str(Path(__file__).resolve()),
            "--remote-worker",
            "--ddp-child",
            "--staging-repo",
            staging_repo,
            "--checkpoint-repo",
            checkpoint_repo,
            "--profile",
            profile,
            "--max-minutes",
            str(max_minutes),
            "--safety-margin-minutes",
            str(safety_margin_minutes),
            "--steps",
            str(steps),
            "--seq-len",
            str(seq_len),
            "--batch-size",
            str(batch_size),
            "--grad-accum",
            str(grad_accum),
            "--lr",
            str(lr),
        ]
        if sizing_preset:
            cmd.extend(["--sizing-preset", sizing_preset])
        if tiny_smoke:
            cmd.append("--tiny-smoke")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"torchrun DDP worker exited with code {proc.returncode}")
        return {"ddp_spawned": True, "gpu_count": gpu_count, "returncode": proc.returncode}

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp and torch.distributed.is_available() and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)
    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")

        from orrery.modeling_orrery import OrreryForCausalLM, set_deltanet_backend

        tok_file = staged_dir / "tokenizer" / "tokenizer.json"
        tok = None
        vocab_size = 512 if tiny_smoke else 32768
        if tok_file.is_file():
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_file))
            vocab_size = int(tok.get_vocab_size())

        cfg = _select_worker_config(
            staged_dir=staged_dir,
            sizing_preset=sizing_preset,
            tiny_smoke=tiny_smoke,
            seq_len=seq_len,
            vocab_size=vocab_size,
        )
        model = OrreryForCausalLM(cfg)
        train_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = model.to(device=device, dtype=train_dtype)
        inner = getattr(model, "model", None)
        if inner is not None:
            for attr in ("pkm", "engram"):
                submod = getattr(inner, attr, None)
                if submod is not None and hasattr(submod, "place_table_on_cpu"):
                    submod.place_table_on_cpu()

        backend_used = "orrery_fused" if device.type == "cuda" else "auto"
        set_deltanet_backend(model, backend_used)
        if is_ddp:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
            )

        texts = _load_staged_training_texts(staged_dir)
        batch_ids = _encode_batch(texts[: max(1, batch_size)], seq_len=seq_len, vocab_size=vocab_size, tokenizer=tok).to(device)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

        eff_margin_sec = max(0.0, float(safety_margin_minutes) * 60.0)
        if max_minutes * 60.0 <= eff_margin_sec:
            eff_margin_sec = max(1.0, (max_minutes * 60.0) * 0.25)
        deadline_mono = start_mono + max(1.0, max_minutes * 60.0 - eff_margin_sec)

        model.train()
        losses: list[float] = []
        stopped_early = False
        tokens_seen = 0
        steps_done = 0

        for step in range(1, max(1, int(steps)) + 1):
            if step > 1 and time.monotonic() >= deadline_mono:
                stopped_early = True
                break
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(max(1, int(grad_accum))):
                out = model(input_ids=batch_ids, labels=batch_ids, use_cache=False)
                loss = out.loss / max(1, int(grad_accum))
                loss.backward()
                step_loss += float(loss.detach().item())
                tokens_seen += int(batch_ids.numel()) * world_size
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)
            steps_done = step

        receipt: dict[str, Any] = {
            "schema": "orrery-zero-cloud-train-receipt-v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "staging_repo": staging_repo,
            "checkpoint_repo": checkpoint_repo,
            "profile": profile,
            "gpu_count": gpu_count,
            "world_size": world_size,
            "device": str(device),
            "deltanet_backend": backend_used,
            "steps_requested": int(steps),
            "steps_completed": steps_done,
            "stopped_early_for_deadline": stopped_early,
            "safety_margin_minutes": safety_margin_minutes,
            "loss_start": losses[0] if losses else None,
            "loss_end": losses[-1] if losses else None,
            "tokens_seen": tokens_seen,
            "staged_proof_blocked_hits": int(proof["blocked_hits"]),
            "uploaded": False,
            "commit_url": None,
        }

        if local_rank == 0:
            ckpt_dir = eff_work / "checkpoint_out"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            raw_model = model.module if hasattr(model, "module") else model
            raw_model.save_pretrained(ckpt_dir, safe_serialization=True)
            if tok_file.is_file():
                (ckpt_dir / "tokenizer.json").write_bytes(tok_file.read_bytes())

            receipt_path = ckpt_dir / "CLOUD-TRAIN-RECEIPT.json"
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

            from huggingface_hub import CommitOperationAdd

            api_obj = _make_hf_api(token=eff_token, api=api)
            create_kw: dict[str, Any] = {
                "repo_id": checkpoint_repo,
                "repo_type": "model",
                "private": True,
                "exist_ok": True,
            }
            if eff_token is not None:
                create_kw["token"] = eff_token
            api_obj.create_repo(**create_kw)

            upload_candidates = [
                p for p in sorted(ckpt_dir.iterdir())
                if p.is_file() and (
                    p.suffix in (".safetensors", ".json", ".py", ".pt", ".md")
                    or p.name == "LICENSE"
                )
            ]
            ops = [
                CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p))
                for p in upload_candidates
            ]
            commit_kw: dict[str, Any] = {
                "repo_id": checkpoint_repo,
                "repo_type": "model",
                "operations": ops,
                "commit_message": f"Upload Orrery-Zero cloud checkpoint (step={steps_done})",
            }
            if eff_token is not None:
                commit_kw["token"] = eff_token
            info = api_obj.create_commit(**commit_kw)
            receipt["uploaded"] = True
            receipt["uploaded_files"] = [p.name for p in upload_candidates]
            receipt["commit_url"] = getattr(info, "commit_url", info)
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        return receipt
    finally:
        if is_ddp and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main(argv: list[str] | None = None) -> Any:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--remote-worker" in raw_argv:
        wp = argparse.ArgumentParser(description="Orrery-Zero HF Jobs remote GPU worker")
        wp.add_argument("--remote-worker", action="store_true")
        wp.add_argument("--ddp-child", action="store_true")
        wp.add_argument("--staging-repo", type=str, required=True)
        wp.add_argument("--checkpoint-repo", type=str, required=True)
        wp.add_argument("--profile", type=str, default="free-credit-smoke")
        wp.add_argument("--max-minutes", type=int, default=35)
        wp.add_argument("--safety-margin-minutes", type=float, default=3.0)
        wp.add_argument("--steps", type=int, default=200)
        wp.add_argument("--seq-len", type=int, default=2048)
        wp.add_argument("--batch-size", type=int, default=1)
        wp.add_argument("--grad-accum", type=int, default=4)
        wp.add_argument("--lr", type=float, default=3e-4)
        wp.add_argument("--sizing-preset", type=str, default=None)
        wp.add_argument("--tiny-smoke", action="store_true")
        wargs = wp.parse_args(raw_argv)
        res = run_remote_worker(
            staging_repo=wargs.staging_repo,
            checkpoint_repo=wargs.checkpoint_repo,
            profile=wargs.profile,
            max_minutes=wargs.max_minutes,
            safety_margin_minutes=wargs.safety_margin_minutes,
            steps=wargs.steps,
            seq_len=wargs.seq_len,
            batch_size=wargs.batch_size,
            grad_accum=wargs.grad_accum,
            lr=wargs.lr,
            sizing_preset=wargs.sizing_preset,
            tiny_smoke=wargs.tiny_smoke,
            ddp_child=wargs.ddp_child,
        )
        print(json.dumps(res, indent=2))
        return res

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sp_pre = sub.add_parser("preflight", help="Inspect HF auth, hf_xet, proof, and pricing")
    sp_pre.add_argument("--proof", type=Path, default=None)
    sp_pre.add_argument("--credit-cap-usd", type=float, default=DEFAULT_CREDIT_CAP_USD)
    sp_pre.add_argument("--strict", action="store_true")

    sp_stage = sub.add_parser("stage", help="Stage clean code, tokenizer, and verified data")
    sp_stage.add_argument("--staging-repo", type=str, required=True)
    sp_stage.add_argument("--checkpoint-repo", type=str, default=None)
    sp_stage.add_argument("--data-dir", type=Path, default=None)
    sp_stage.add_argument("--proof", type=Path, default=None)
    sp_stage.add_argument("--manifest", type=Path, default=None)
    sp_stage.add_argument("--tokenizer", type=Path, default=None)
    sp_stage.add_argument("--public", action="store_true")
    sp_stage.add_argument("--execute", action="store_true", help="Upload staged bundle (dry-run by default)")

    sp_launch = sub.add_parser("launch", help="Build and optionally submit an HF Jobs GPU training burst")
    sp_launch.add_argument("--staging-repo", type=str, default=None, help="Private staged data/code repo (required with --execute)")
    sp_launch.add_argument("--checkpoint-repo", type=str, default=None, help="Private output checkpoint repo (required with --execute)")
    sp_launch.add_argument("--profile", type=str, choices=tuple(BURST_PROFILES), default="free-credit-smoke")
    sp_launch.add_argument("--flavor", type=str, default=None)
    sp_launch.add_argument("--max-minutes", type=int, default=None)
    sp_launch.add_argument("--steps", type=int, default=200)
    sp_launch.add_argument("--seq-len", type=int, default=2048)
    sp_launch.add_argument("--batch-size", type=int, default=1)
    sp_launch.add_argument("--grad-accum", type=int, default=4)
    sp_launch.add_argument("--lr", type=float, default=3e-4)
    sp_launch.add_argument("--sizing-preset", type=str, default=None)
    sp_launch.add_argument("--safety-margin-minutes", type=int, default=3)
    sp_launch.add_argument(
        "--credit-cap-usd",
        type=float,
        default=DEFAULT_CREDIT_CAP_USD,
        help=f"Active credit cap in USD (default: {DEFAULT_CREDIT_CAP_USD:.2f} remaining of ${PRO_MONTHLY_CREDITS_USD:.2f}/mo Pro credit)",
    )
    sp_launch.add_argument("--force-high-cost", action="store_true")
    sp_launch.add_argument("--name", type=str, default=None)
    sp_launch.add_argument("--namespace", type=str, default=None)
    sp_launch.add_argument("--execute", action="store_true", help="Submit HF Job (dry-run by default)")

    sp_status = sub.add_parser("status", help="Inspect job or list orrery-zero jobs")
    sp_status.add_argument("--job-id", type=str, default=None)
    sp_status.add_argument("--namespace", type=str, default=None)

    sp_logs = sub.add_parser("logs", help="Fetch job logs")
    sp_logs.add_argument("--job-id", type=str, required=True)
    sp_logs.add_argument("--tail", type=int, default=None)
    sp_logs.add_argument("--follow", action="store_true")
    sp_logs.add_argument("--namespace", type=str, default=None)

    sp_cancel = sub.add_parser("cancel", help="Cancel an HF Job")
    sp_cancel.add_argument("--job-id", type=str, required=True)
    sp_cancel.add_argument("--namespace", type=str, default=None)

    sp_pull = sub.add_parser("pull", help="Pull trained checkpoint to WORK/orrery-zero/checkpoints/<run>/")
    sp_pull.add_argument("--checkpoint-repo", type=str, required=True)
    sp_pull.add_argument("--run-name", type=str, default="latest")
    sp_pull.add_argument("--out-root", type=Path, default=None)

    args = parser.parse_args(raw_argv)

    if args.command == "preflight":
        res = run_preflight(proof_path=args.proof, credit_cap_usd=args.credit_cap_usd)
        print(json.dumps(res, indent=2))
        if args.strict and not res["ready"]:
            raise SystemExit(1)
        return res

    if args.command == "stage":
        res = stage_training_bundle(
            staging_repo=args.staging_repo,
            checkpoint_repo=args.checkpoint_repo,
            data_dir=args.data_dir,
            proof_path=args.proof,
            manifest_path=args.manifest,
            tokenizer_path=args.tokenizer,
            private=not args.public,
            dry_run=not args.execute,
        )
        print(json.dumps(res, indent=2))
        return res

    if args.command == "launch":
        res = launch_cloud_training(
            staging_repo=args.staging_repo,
            checkpoint_repo=args.checkpoint_repo,
            profile=args.profile,
            flavor=args.flavor,
            max_minutes=args.max_minutes,
            steps=args.steps,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            sizing_preset=args.sizing_preset,
            safety_margin_minutes=args.safety_margin_minutes,
            credit_cap_usd=args.credit_cap_usd,
            force_high_cost=args.force_high_cost,
            name=args.name,
            namespace=args.namespace,
            execute=args.execute,
        )
        print(json.dumps(res, indent=2))
        return res

    if args.command == "status":
        res = job_status(job_id=args.job_id, namespace=args.namespace)
        print(json.dumps(res, indent=2))
        return res

    if args.command == "logs":
        lines = job_logs(job_id=args.job_id, tail=args.tail, follow=args.follow, namespace=args.namespace)
        for line in lines:
            print(line)
        return lines

    if args.command == "cancel":
        res = cancel_cloud_job(job_id=args.job_id, namespace=args.namespace)
        print(json.dumps(res, indent=2))
        return res

    res = pull_cloud_checkpoint(
        checkpoint_repo=args.checkpoint_repo,
        run_name=args.run_name,
        out_root=args.out_root,
    )
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
