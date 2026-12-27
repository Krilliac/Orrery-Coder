"""Hugging Face Pro integration for Orrery-Zero.

Provides:
  - ``probe_hf_pro_status``: safe offline/online inspection of Hugging Face auth,
    Pro subscription tier, and ``hf_xet`` availability without exposing tokens.
  - ``stream_opencodeinstruct_shards``: bounded-memory ``pyarrow.parquet`` streaming
    of pinned ``nvidia/OpenCodeInstruct`` shards (excluding already-consumed shards
    ``{0, 1, 10, 20, 30, 40, 49}`` by default) with CC-BY-4.0 provenance metadata.
  - ``publish_factory_dataset_to_hf``: decontamination-gated (``blocked_hits == 0``)
    private dataset backup to Hugging Face Hub with an honest provenance README.

Never runs uploads automatically; supports ``dry_run=True`` and injectable local
paths for deterministic offline verification.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Mapping, Sequence
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OPENCODEINSTRUCT_REPO = "nvidia/OpenCodeInstruct"
OPENCODEINSTRUCT_REVISION = "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"
OPENCODEINSTRUCT_TOTAL_SHARDS = 50
OPENCODEINSTRUCT_CONSUMED_SHARDS = frozenset({0, 1, 10, 20, 30, 40, 49})
OPENCODEINSTRUCT_LICENSE = "CC-BY-4.0"

_SHARD_FILE_RE = re.compile(r"^train-(\d{5})-of-(\d{5})\.parquet$")

# Every extension here is bound to the decontamination proof (payload extensions and ``.json``). Free
# text (``.txt``/``.md``) is deliberately absent: the factory never emits it and nothing audits it, so
# it could carry benchmark text past the proof. LICENSE/NOTICE/ATTRIBUTION.md are the only exact names.
DATASET_UPLOAD_EXTENSIONS = frozenset({".jsonl", ".parquet", ".json", ".arrow", ".bin", ".csv", ".tsv"})
DATASET_UPLOAD_EXACT_NAMES = frozenset({"LICENSE", "NOTICE", "ATTRIBUTION.md"})
DATASET_PAYLOAD_EXTENSIONS = frozenset({".jsonl", ".parquet", ".arrow", ".bin", ".csv", ".tsv"})


def shard_filename(shard_idx: int) -> str:
    """Return canonical OpenCodeInstruct shard filename for index `0..49`."""
    if not isinstance(shard_idx, int) or isinstance(shard_idx, bool) or not (0 <= shard_idx < OPENCODEINSTRUCT_TOTAL_SHARDS):
        raise ValueError(f"OpenCodeInstruct shard index must be an int in 0..49, got {shard_idx!r}")
    return f"train-{shard_idx:05d}-of-{OPENCODEINSTRUCT_TOTAL_SHARDS:05d}.parquet"


def default_unseen_shard_indices() -> list[int]:
    """Return OpenCodeInstruct shard indices excluding already-consumed shards."""
    return [i for i in range(OPENCODEINSTRUCT_TOTAL_SHARDS) if i not in OPENCODEINSTRUCT_CONSUMED_SHARDS]


def _redact_secret(text: str, secret: str | None) -> str:
    if secret and len(secret) >= 4:
        text = text.replace(secret, "[REDACTED]")
    return re.sub(r"hf_[A-Za-z0-9]{6,}", "[REDACTED]", text)


def _detect_xet_status() -> dict[str, Any]:
    from huggingface_hub import constants as hf_constants
    from huggingface_hub.file_download import is_xet_available

    xet_disabled = bool(getattr(hf_constants, "HF_HUB_DISABLE_XET", False))
    xet_pkg_installed = False
    xet_version: str | None = None
    try:
        xet_version = importlib.metadata.version("hf_xet")
        xet_pkg_installed = True
    except importlib.metadata.PackageNotFoundError:
        try:
            import hf_xet  # noqa: F401

            xet_pkg_installed = True
            xet_version = getattr(hf_xet, "__version__", None)
        except ImportError:
            xet_pkg_installed = False

    return {
        "hf_xet_available": bool(xet_pkg_installed),
        "xet_enabled": bool(is_xet_available()),
        "hf_xet_disabled_by_env": xet_disabled,
        "hf_xet_version": xet_version,
    }


def _safe_account_summary(whoami_info: Mapping[str, Any]) -> dict[str, Any]:
    orgs: list[str] = []
    for org in whoami_info.get("orgs") or []:
        if isinstance(org, Mapping) and org.get("name"):
            orgs.append(str(org["name"]))
    is_pro = bool(whoami_info.get("isPro") or whoami_info.get("is_pro"))
    auth_meta = whoami_info.get("auth") if isinstance(whoami_info.get("auth"), Mapping) else {}
    access_token_meta = (
        auth_meta.get("accessToken") if isinstance(auth_meta.get("accessToken"), Mapping) else {}
    )
    return {
        "name": whoami_info.get("name"),
        "fullname": whoami_info.get("fullname"),
        "type": whoami_info.get("type"),
        "is_pro": is_pro,
        "orgs": orgs,
        "auth_type": auth_meta.get("type"),
        "token_role": access_token_meta.get("role"),
    }


def probe_hf_pro_status(token: str | None = None, *, api: Any | None = None) -> dict[str, Any]:
    """Inspect Hugging Face auth, Pro status, and ``hf_xet`` availability safely.

    Never prints, logs, or returns raw token strings. When unauthenticated,
    returns actionable next-step guidance without failing.
    """
    import huggingface_hub
    from huggingface_hub import constants as hf_constants
    from huggingface_hub.utils import LocalTokenNotFoundError

    xet_info = _detect_xet_status()
    token_path = Path(getattr(hf_constants, "HF_TOKEN_PATH", Path.home() / ".cache" / "huggingface" / "token"))
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token_file_exists = token_path.is_file()

    arg_token = token.strip() if isinstance(token, str) else None
    if arg_token == "":
        arg_token = None

    stored_token: str | None = None
    try:
        stored_token = huggingface_hub.get_token()
    except Exception:
        stored_token = None

    effective_token = arg_token if arg_token is not None else stored_token
    if arg_token is not None:
        token_source = "argument"
    elif env_token:
        token_source = "env"
    elif token_file_exists:
        token_source = "cache_file"
    elif stored_token:
        token_source = "stored"
    else:
        token_source = "none"

    token_present = bool(effective_token)
    unauth_guidance = [
        "Set the HF_TOKEN environment variable or run `hf auth login` (`huggingface-cli login`) to store a token at ~/.cache/huggingface/token.",
        "Ensure the token has `read` scope for OpenCodeInstruct streaming and `write` scope for private model/dataset backups.",
        "Pass `--dry-run` to validate releases and dataset backups offline without Hub credentials.",
    ]

    result: dict[str, Any] = {
        "authenticated": False,
        "is_pro": False,
        "account": None,
        "token_present": token_present,
        "token_source": token_source,
        "token_path": str(token_path),
        "token_file_exists": token_file_exists,
        "env_token_set": bool(env_token),
        **xet_info,
        "guidance": unauth_guidance[0],
        "next_steps": list(unauth_guidance),
        "error": None,
    }

    try:
        if api is not None:
            api_obj = api
        elif arg_token is not None:
            try:
                api_obj = huggingface_hub.HfApi(token=arg_token)
            except TypeError:
                api_obj = huggingface_hub.HfApi()
        else:
            api_obj = huggingface_hub.HfApi()
        info = api_obj.whoami()
    except LocalTokenNotFoundError:
        result["error"] = "unauthenticated"
        return result
    except Exception as exc:
        err_msg = _redact_secret(f"{type(exc).__name__}: {exc}", effective_token)
        result["error"] = err_msg
        return result

    if not isinstance(info, Mapping):
        result["error"] = f"Unexpected whoami payload type: {type(info).__name__}"
        return result

    account = _safe_account_summary(info)
    is_pro = bool(account["is_pro"])
    result["authenticated"] = True
    result["is_pro"] = is_pro
    result["account"] = account
    result["error"] = None
    if is_pro:
        xet_note = "hf_xet enabled" if result["xet_enabled"] else "hf_xet inactive"
        result["guidance"] = f"Authenticated as Hugging Face Pro user `{account.get('name')}` ({xet_note})."
        result["next_steps"] = []
    else:
        result["guidance"] = (
            f"Authenticated as `{account.get('name')}` (Pro not detected); standard Hub streaming and private repos are available."
        )
        result["next_steps"] = [
            "Verify your Hugging Face Pro subscription at https://huggingface.co/settings/billing if higher Pro transfer quotas are expected."
        ]
    return result


def _parse_shard_index_from_path(path: Path) -> int | None:
    m = _SHARD_FILE_RE.match(path.name)
    if not m:
        return None
    return int(m.group(1))


def _resolve_shard_plan(
    shard_indices: Iterable[int] | None,
    *,
    local_paths: Mapping[int, str | Path] | Sequence[str | Path] | None,
    local_dir: str | Path | None,
    exclude_consumed: bool | None,
) -> list[tuple[int, Path | None]]:
    should_exclude = (shard_indices is None) if exclude_consumed is None else bool(exclude_consumed)
    requested: list[int] | None = None
    if shard_indices is not None:
        requested = []
        for raw_idx in shard_indices:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(f"Shard index must be an int, got {raw_idx!r}")
            requested.append(raw_idx)

    if local_paths is not None and local_dir is not None:
        raise ValueError("Pass either local_paths or local_dir, not both.")

    if local_paths is not None:
        resolved_map: dict[int, Path] = {}
        if isinstance(local_paths, Mapping):
            for k, v in local_paths.items():
                idx = int(k)
                if idx < 0:
                    raise ValueError(f"Shard index must be >= 0, got {idx}")
                resolved_map[idx] = Path(v)
        elif isinstance(local_paths, Sequence) and not isinstance(local_paths, (str, bytes)):
            seq = [Path(p) for p in local_paths]
            parsed = [_parse_shard_index_from_path(p) for p in seq]
            if all(idx is not None for idx in parsed):
                for idx, p in zip(parsed, seq):
                    assert idx is not None
                    resolved_map[idx] = p
            elif requested is not None and len(requested) == len(seq):
                for idx, p in zip(requested, seq):
                    resolved_map[idx] = p
            else:
                raise ValueError(
                    "Sequence local_paths must use `train-XXXXX-of-00050.parquet` filenames or match `shard_indices` length."
                )
        else:
            raise TypeError("local_paths must be a mapping or sequence of paths.")

        target_indices = sorted(resolved_map) if requested is None else requested
        if should_exclude:
            target_indices = [i for i in target_indices if i not in OPENCODEINSTRUCT_CONSUMED_SHARDS]
        plan: list[tuple[int, Path | None]] = []
        for idx in target_indices:
            if idx not in resolved_map:
                raise FileNotFoundError(f"Requested shard {idx} not present in local_paths.")
            p = resolved_map[idx]
            if not p.is_file():
                raise FileNotFoundError(f"Local parquet shard does not exist: {p}")
            plan.append((idx, p))
        return plan

    if local_dir is not None:
        root = Path(local_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Local shard directory does not exist: {root}")
        discovered: dict[int, Path] = {}
        for candidate_dir in (root, root / "data"):
            if not candidate_dir.is_dir():
                continue
            for p in sorted(candidate_dir.iterdir()):
                if not p.is_file():
                    continue
                idx = _parse_shard_index_from_path(p)
                if idx is not None and idx not in discovered:
                    discovered[idx] = p

        target_indices = sorted(discovered) if requested is None else requested
        if should_exclude:
            target_indices = [i for i in target_indices if i not in OPENCODEINSTRUCT_CONSUMED_SHARDS]
        plan = []
        for idx in target_indices:
            if idx not in discovered:
                raise FileNotFoundError(f"Shard {shard_filename(idx)} not found under {root}")
            plan.append((idx, discovered[idx]))
        return plan

    if requested is None and should_exclude:
        target_indices = default_unseen_shard_indices()
    else:
        target_indices = list(range(OPENCODEINSTRUCT_TOTAL_SHARDS)) if requested is None else requested
        for idx in target_indices:
            shard_filename(idx)
        if should_exclude:
            target_indices = [i for i in target_indices if i not in OPENCODEINSTRUCT_CONSUMED_SHARDS]
    return [(idx, None) for idx in target_indices]


def stream_opencodeinstruct_shards(
    shard_indices: Iterable[int] | None = None,
    *,
    revision: str = OPENCODEINSTRUCT_REVISION,
    max_rows: int | None = None,
    batch_size: int = 512,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    local_paths: Mapping[int, str | Path] | Sequence[str | Path] | None = None,
    local_dir: str | Path | None = None,
    exclude_consumed: bool | None = None,
    columns: Sequence[str] | None = None,
    repo_id: str = OPENCODEINSTRUCT_REPO,
    hub_prefix: str = "data/",
) -> Iterator[dict[str, Any]]:
    """Stream pinned ``nvidia/OpenCodeInstruct`` parquet shards with bounded memory.

    By default, when ``shard_indices is None``, streams unseen shards out of
    ``0..49`` excluding already-consumed shards ``{0, 1, 10, 20, 30, 40, 49}``.
    Yields dicts containing original columns plus CC-BY-4.0 provenance metadata:
    ``upstream_repo``, ``revision``, ``shard``, ``shard_index``, ``row_index``,
    ``code_sha256``, and ``license``.

    Supports ``local_paths`` or ``local_dir`` for deterministic offline tests.
    """
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty pinned commit hash")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if max_rows is not None:
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 0:
            raise ValueError(f"max_rows must be >= 0 or None, got {max_rows!r}")
        if max_rows == 0:
            return

    import pyarrow.parquet as pq

    plan = _resolve_shard_plan(
        shard_indices,
        local_paths=local_paths,
        local_dir=local_dir,
        exclude_consumed=exclude_consumed,
    )

    yielded = 0
    for shard_idx, local_path in plan:
        sname = shard_filename(shard_idx)
        if local_path is None:
            from huggingface_hub import hf_hub_download

            hub_filename = f"{hub_prefix.rstrip('/')}/{sname}" if hub_prefix else sname
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=hub_filename,
                revision=revision,
                repo_type="dataset",
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                token=token,
            )
            parquet_path = Path(downloaded)
        else:
            parquet_path = local_path

        with pq.ParquetFile(parquet_path) as pf:
            available_cols = set(pf.schema_arrow.names)
            read_cols: list[str] | None = None
            requested_cols: set[str] | None = None
            if columns is not None:
                requested_cols = set(columns)
                read_list = [c for c in columns if c in available_cols]
                for code_col in ("output", "code"):
                    if code_col in available_cols and code_col not in read_list:
                        read_list.append(code_col)
                read_cols = read_list

            row_index = 0
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                rows = batch.to_pylist()
                for raw in rows:
                    code_val = raw.get("output")
                    if code_val is None:
                        code_val = raw.get("code")
                    code_str = "" if code_val is None else str(code_val)
                    code_sha256 = hashlib.sha256(code_str.encode("utf-8")).hexdigest()

                    if requested_cols is not None:
                        rec = {k: v for k, v in raw.items() if k in requested_cols}
                    else:
                        rec = dict(raw)

                    rec["upstream_repo"] = repo_id
                    rec["revision"] = revision
                    rec["shard"] = sname
                    rec["shard_index"] = shard_idx
                    rec["row_index"] = row_index
                    rec["code_sha256"] = code_sha256
                    rec["license"] = OPENCODEINSTRUCT_LICENSE

                    yield rec
                    row_index += 1
                    yielded += 1
                    if max_rows is not None and yielded >= max_rows:
                        return


def _resolve_companion_file(data_dir: Path, explicit: Path | None, filename: str) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Required {filename} does not exist: {p}")
        return p

    direct = data_dir / filename
    if direct.is_file():
        return direct
    if data_dir.name == "data":
        sibling_factory = data_dir.parent / "factory" / filename
        if sibling_factory.is_file():
            return sibling_factory
    raise FileNotFoundError(f"Missing required {filename} (expected at {direct})")


def _verify_decontamination_proof(proof_file: Path, data: bytes | None = None) -> dict[str, Any]:
    """Verify the proof. With `data`, those bytes are parsed instead of re-reading `proof_file` (used for messages)."""
    try:
        proof = json.loads(data.decode("utf-8") if data is not None else proof_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # UnicodeDecodeError is a ValueError
        raise ValueError(f"Failed to parse decontamination proof {proof_file}: {exc}") from exc

    if not isinstance(proof, dict):
        raise ValueError(f"Decontamination proof {proof_file} must be a JSON object")
    if "blocked_hits" not in proof or isinstance(proof["blocked_hits"], bool):
        raise ValueError(f"Decontamination proof {proof_file} is missing integer `blocked_hits`")

    blocked_hits = int(proof["blocked_hits"])
    if blocked_hits != 0:
        raise ValueError(
            f"Refusing dataset upload: {proof_file} reports blocked_hits={blocked_hits} (must be 0)"
        )

    cpt_audit = proof.get("cpt_sample_audit")
    if isinstance(cpt_audit, dict) and "blocked_hits" in cpt_audit:
        cpt_hits = int(cpt_audit["blocked_hits"])
        if cpt_hits != 0:
            raise ValueError(
                f"Refusing dataset upload: {proof_file} cpt_sample_audit reports blocked_hits={cpt_hits}"
            )

    files_section = proof.get("files")
    if isinstance(files_section, dict):
        for fname, meta in files_section.items():
            if isinstance(meta, dict) and "blocked_hits" in meta and int(meta["blocked_hits"]) != 0:
                raise ValueError(
                    f"Refusing dataset upload: {proof_file} file {fname!r} reports blocked_hits={meta['blocked_hits']}"
                )
    return proof


# Payload files that the factory manifest (not the decontamination proof) records, because the
# decontamination audit does not cover them. They still need a matching manifest sha256.
MANIFEST_BOUND_PAYLOAD_NAMES = frozenset({"workspace_summary_receipts.jsonl"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_payload_rel(rel: str) -> bool:
    suffix = Path(rel).suffix.lower()
    return suffix in DATASET_PAYLOAD_EXTENSIONS or suffix == ".json"


def _file_sha256_and_rows(path: Path) -> tuple[str, int]:
    """sha256 of the file bytes and its count of non-blank lines, read in one pass."""
    digest = hashlib.sha256()
    rows = 0
    count_rows = path.suffix.lower() == ".jsonl"
    pending = False
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            if count_rows:
                # Newline-delimited, exactly like iterating the file; a line may span chunks.
                parts = chunk.split(b"\n")
                pending = pending or bool(parts[0].strip())
                for part in parts[1:]:
                    rows += pending
                    pending = bool(part.strip())
    if pending:
        rows += 1
    return digest.hexdigest(), rows


def _proof_key_matches(key: str, rel: str) -> bool:
    norm = str(key).replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    return norm == rel or norm.endswith("/" + rel)


def _verify_payload_bound_to_proof(
    payload: Mapping[str, Path],
    proof: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    """Refuse unless every payload file is the exact file the proof audited.

    Each payload file must appear in ``proof['files']`` (by relative path or path suffix) with a
    64-hex ``sha256`` equal to the file's bytes and, for JSONL, a ``rows`` count equal to its
    non-blank lines. Every proof entry must match exactly one payload file, so a stale, partial or
    foreign proof is refused. Only ``MANIFEST_BOUND_PAYLOAD_NAMES`` may instead be bound through
    ``manifest['files']`` by sha256.
    """
    proof_files = proof.get("files")
    if not isinstance(proof_files, dict) or not proof_files:
        raise ValueError("Refusing dataset upload: the decontamination proof has no per-file `files` section to bind to")
    manifest_files = manifest.get("files")
    manifest_files = manifest_files if isinstance(manifest_files, dict) else {}

    matched_keys: set[str] = set()
    problems: list[str] = []
    for rel, path in sorted(payload.items()):
        sha, rows = _file_sha256_and_rows(path)
        keys = [k for k in proof_files if _proof_key_matches(k, rel)]
        if len(keys) > 1:
            problems.append(f"{rel}: matches several proof entries {sorted(map(str, keys))}")
            continue
        if not keys:
            meta = manifest_files.get(rel)
            if (
                rel in MANIFEST_BOUND_PAYLOAD_NAMES
                and isinstance(meta, dict)
                and isinstance(meta.get("sha256"), str)
                and meta["sha256"].lower() == sha
            ):
                continue
            problems.append(f"{rel}: not listed in the decontamination proof")
            continue
        key = keys[0]
        if key in matched_keys:
            problems.append(f"{rel}: proof entry {key!r} already binds another file")
            continue
        matched_keys.add(key)
        meta = proof_files[key]
        recorded = meta.get("sha256") if isinstance(meta, dict) else None
        if not isinstance(recorded, str) or not _SHA256_RE.match(recorded.lower()):
            problems.append(f"{rel}: proof entry {key!r} has no valid sha256")
        elif recorded.lower() != sha:
            problems.append(f"{rel}: sha256 {sha[:12]} differs from the proof's {recorded[:12]}")
        elif Path(rel).suffix.lower() == ".jsonl":
            recorded_rows = meta.get("rows")
            if isinstance(recorded_rows, bool) or not isinstance(recorded_rows, int) or recorded_rows != rows:
                problems.append(f"{rel}: {rows} rows differ from the proof's {recorded_rows!r}")
    for key in proof_files:
        if key not in matched_keys:
            problems.append(f"proof lists {str(key)!r} but no such file is being published")
    if problems:
        raise ValueError("Refusing dataset upload: files are not bound to the decontamination proof: " + "; ".join(problems))


def _load_factory_manifest(manifest_file: Path, data: bytes | None = None) -> dict[str, Any]:
    """Load the manifest. With `data`, those bytes are parsed instead of re-reading `manifest_file`."""
    try:
        manifest = json.loads(data.decode("utf-8") if data is not None else manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to parse factory manifest {manifest_file}: {exc}") from exc
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError(f"Factory manifest {manifest_file} must be a non-empty JSON object")
    return manifest


def _is_excluded_dataset_part(part: str) -> bool:
    return part.startswith(".") or part == "__pycache__" or part.startswith(("tmp", "work-"))


def _is_allowlisted_dataset_file(rel_path: Path) -> bool:
    for part in rel_path.parts:
        if _is_excluded_dataset_part(part):
            return False
    if rel_path.name == "README.md":
        return False
    return rel_path.name in DATASET_UPLOAD_EXACT_NAMES or rel_path.suffix.lower() in DATASET_UPLOAD_EXTENSIONS


def build_factory_dataset_card(
    *,
    repo_id: str,
    proof: Mapping[str, Any],
    manifest: Mapping[str, Any],
    file_entries: Sequence[tuple[str, int]],
) -> str:
    """Build an honest provenance-preserving Hugging Face dataset card (README.md)."""
    eval_sources_count = proof.get("eval_sources_checked_count", "unrecorded")
    blocked_ep = proof.get("blocked_entry_points_count", "unrecorded")
    blocked_ast = proof.get("blocked_ast_hashes_count", "unrecorded")
    blocked_15g = proof.get("blocked_15grams_count", "unrecorded")

    manifest_rows = [
        f"- **Manifest schema:** `{manifest.get('schema', 'unrecorded')}`",
    ]
    for key in (
        "workspaces",
        "total_workspaces",
        "train_workspaces",
        "dev_workspaces",
        "train_rows",
        "dev_rows",
        "action_rows",
        "total_rows",
        "critic_rows",
    ):
        if key in manifest and manifest[key] is not None:
            manifest_rows.append(f"- **{key}:** `{manifest[key]}`")
    if isinstance(manifest.get("counts"), Mapping):
        for k, v in sorted(manifest["counts"].items()):
            manifest_rows.append(f"- **counts.{k}:** `{v}`")

    inv_lines = "\n".join(f"| `{name}` | {size:,} |" for name, size in file_entries)
    manifest_md = "\n".join(manifest_rows)

    return (
        "---\n"
        "license:\n"
        "- cc-by-4.0\n"
        "- mit\n"
        "language:\n"
        "- en\n"
        "task_categories:\n"
        "- text-generation\n"
        "tags:\n"
        "- code\n"
        "- orrery-zero\n"
        "- wasi-verified\n"
        "- software-engineering\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        "Private/decontaminated Orrery-Zero WASI-verified workspace repair and coding corpus.\n\n"
        "## Provenance and Licensing\n\n"
        "- **Upstream code instructions (`nvidia/OpenCodeInstruct`):** Derived items retain attribution to "
        f"**NVIDIA Corporation**, pinned revision `{OPENCODEINSTRUCT_REVISION}`, under **CC-BY-4.0** "
        "(https://creativecommons.org/licenses/by/4.0/legalcode.txt). Items were modified via filtering, "
        "AST/config defect injection, WASI sandbox execution replay, and multi-turn formatting.\n"
        "- **Orrery-Zero factory implementation & authored trajectories:** Repository code, AST mutators, "
        "and authored/synthetic workspace tasks are licensed under the **MIT** License.\n"
        "- **Verification scope caveat:** WASI execution checks confirm agreement with supplied unit tests "
        "inside the sandboxed CPython WASI runtime; they do not establish an independent semantic correctness oracle.\n\n"
        "## Decontamination Audit (`DECONTAMINATION-PROOF-ZERO.json`)\n\n"
        f"- **blocked_hits:** `{int(proof['blocked_hits'])}`\n"
        f"- **eval_sources_checked_count:** `{eval_sources_count}`\n"
        f"- **blocked_entry_points_count:** `{blocked_ep}`\n"
        f"- **blocked_ast_hashes_count:** `{blocked_ast}`\n"
        f"- **blocked_15grams_count:** `{blocked_15g}`\n\n"
        "Exact hashes, normalized AST fingerprints, and 15-gram overlap checks are bounded filters; they "
        "reduce direct overlap rather than proving complete semantic independence.\n\n"
        "## Factory Manifest (`FACTORY-MANIFEST.json`)\n\n"
        f"{manifest_md}\n\n"
        "## Uploaded Files\n\n"
        "| Path in repo | Size (bytes) |\n"
        "| --- | ---: |\n"
        f"{inv_lines}\n"
    )


def publish_factory_dataset_to_hf(
    data_dir: Path,
    repo_id: str,
    *,
    proof_path: Path | None = None,
    manifest_path: Path | None = None,
    private: bool = True,
    dry_run: bool = False,
    token: str | None = None,
    commit_message: str = "Upload Orrery-Zero WASI-verified dataset",
    snapshot_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate decontamination/manifest artifacts and upload or plan a Hub dataset backup.

    Refuses to upload if ``DECONTAMINATION-PROOF-ZERO.json`` is missing or has
    ``blocked_hits != 0``, or if ``FACTORY-MANIFEST.json`` is missing/invalid.

    The proof and manifest are read once from a verified descriptor; the bytes that were
    checked are the bytes uploaded. Other files are uploaded from verified snapshot copies
    made in ``snapshot_dir`` (default: a fresh sibling of ``data_dir``, removed afterwards).
    A dry run writes nothing.

    Upload safety: a linked or reparse-point ``data_dir`` or sub-directory, and any linked,
    hardlinked, outside-root or swapped upload file, is refused before any network call. Directories
    named like never-uploaded ones (``.x``, ``__pycache__``, ``tmp*``, ``work-*``) are not entered at
    all (links included) and are listed in ``skipped_files`` as ``name/``. The proof and manifest
    always upload under their canonical names from the bytes verified here; a different file in the
    folder with a canonical name (any letter case) refuses the publish, dry run included. A real
    upload needs about the dataset's size in free disk space next to ``data_dir`` (or in
    ``snapshot_dir``), because verified copies are uploaded; the copies, JSON audit included, are
    removed afterwards. The snapshot location must support private access lists (owner-only); on
    NTFS under an inheriting parent pass ``snapshot_dir`` if the default is refused.
    """
    from orrery import safe_upload

    data_root = Path(data_dir)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_root}")
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError("repo_id must be a non-empty string such as 'user/orrery-zero-data'")

    proof_file = _resolve_companion_file(data_root, proof_path, "DECONTAMINATION-PROOF-ZERO.json")
    manifest_file = _resolve_companion_file(data_root, manifest_path, "FACTORY-MANIFEST.json")

    def _root_for(p: Path) -> Path:
        return data_root if data_root in p.parents else p.parent

    proof_bytes = safe_upload.read_verified(proof_file, root=_root_for(proof_file))
    manifest_bytes = safe_upload.read_verified(manifest_file, root=_root_for(manifest_file))
    proof = _verify_decontamination_proof(proof_file, proof_bytes)
    manifest = _load_factory_manifest(manifest_file, manifest_bytes)

    from orrery.release_hygiene import audit_release_json

    json_problems = audit_release_json(data_root)
    if json_problems:
        raise ValueError(
            f"Refusing dataset upload {data_root}: remote-code pointers in JSON ({'; '.join(json_problems)})"
        )

    upload_map: dict[str, Path] = {}
    skipped_files: list[str] = []
    # A linked directory is refused. Always-excluded directories (".x", "__pycache__", "tmp*",
    # "work-*") are not entered at all: nothing under them is ever uploaded, links included.
    excluded_dirs: list[Path] = []
    for path in sorted(
        safe_upload.iter_contained_files(data_root, skip_dir=_is_excluded_dataset_part, skipped_dirs=excluded_dirs)
    ):
        if not path.is_file():
            continue
        rel = path.relative_to(data_root)
        rel_posix = rel.as_posix()
        if _is_allowlisted_dataset_file(rel):
            upload_map[rel_posix] = path
        elif rel.name != "README.md":
            skipped_files.append(rel_posix)

    skipped_files.extend(sorted(d.relative_to(data_root).as_posix() + "/" for d in excluded_dirs))

    has_payload = any(
        Path(rel).suffix.lower() in DATASET_PAYLOAD_EXTENSIONS
        or (
            Path(rel).suffix.lower() == ".json"
            and Path(rel).name not in ("DECONTAMINATION-PROOF-ZERO.json", "FACTORY-MANIFEST.json")
        )
        for rel in upload_map
    )
    if not has_payload:
        raise FileNotFoundError(f"No dataset payload files found under {data_root}")

    # The proof and manifest always go up under their canonical names as the exact bytes that were
    # verified above; they are never read again for the upload. A file in the folder that carries a
    # canonical name (any letter case) is read through the same checks as every other upload and must
    # hold those same bytes, otherwise the publish is refused. It is then dropped: the verified bytes
    # stand in for it. Matching is by content, so no path spelling, link or alias can stand in for it.
    blobs: dict[str, bytes] = {
        "DECONTAMINATION-PROOF-ZERO.json": proof_bytes,
        "FACTORY-MANIFEST.json": manifest_bytes,
    }
    canonical = {name.casefold(): name for name in blobs}
    for rel in list(upload_map):
        name = canonical.get(rel.casefold())
        if name is None:
            continue
        if safe_upload.read_verified(upload_map[rel], root=data_root) != blobs[name]:
            source = proof_file if name == "DECONTAMINATION-PROOF-ZERO.json" else manifest_file
            raise ValueError(
                f"Refusing dataset upload {data_root}: {rel} in the folder differs from the verified {name} "
                f"({source}). Remove it, or make it identical to the verified file."
            )
        del upload_map[rel]

    # Refuse links, hardlinks, reparse points and out-of-root files before sizing or any network call.
    verify_items = {rel: (p, _root_for(p)) for rel, p in upload_map.items()}
    safe_upload.snapshot_files(verify_items, None)

    # Bind the proof to what is actually published: every payload file must be one the proof audited.
    payload_files = {rel: p for rel, p in upload_map.items() if _is_payload_rel(rel)}
    _verify_payload_bound_to_proof(payload_files, proof, manifest)

    ordered_entries = sorted(
        [(rel, p.stat().st_size) for rel, p in upload_map.items()] + [(rel, len(b)) for rel, b in blobs.items()]
    )
    readme_text = build_factory_dataset_card(
        repo_id=repo_id,
        proof=proof,
        manifest=manifest,
        file_entries=[*ordered_entries, ("README.md", 0)],
    )
    readme_bytes = readme_text.encode("utf-8")
    readme_text = build_factory_dataset_card(
        repo_id=repo_id,
        proof=proof,
        manifest=manifest,
        file_entries=[*ordered_entries, ("README.md", len(readme_bytes))],
    )
    readme_bytes = readme_text.encode("utf-8")
    all_files = [*[rel for rel, _ in ordered_entries], "README.md"]
    total_bytes = sum(sz for _, sz in ordered_entries) + len(readme_bytes)

    plan: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "uploaded": False,
        "repo_id": repo_id,
        "repo_type": "dataset",
        "private": bool(private),
        "blocked_hits": int(proof["blocked_hits"]),
        "eval_sources_checked_count": proof.get("eval_sources_checked_count"),
        "proof_path": str(proof_file),
        "manifest_path": str(manifest_file),
        "files": all_files,
        "skipped_files": skipped_files,
        "total_bytes": total_bytes,
        "readme": readme_text,
        "commit_url": None,
    }
    if dry_run:
        return plan

    from huggingface_hub import CommitOperationAdd, HfApi

    if token is not None:
        try:
            api = HfApi(token=token)
        except TypeError:
            api = HfApi()
    else:
        api = HfApi()
    create_kw: dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "private": bool(private),
        "exist_ok": True,
    }
    if token is not None:
        create_kw["token"] = token
    with safe_upload.snapshot_directory(data_root, snapshot_dir) as snap_dir:
        # Upload verified snapshot copies; the original paths are never re-opened.
        snapshots = safe_upload.snapshot_files(verify_items, snap_dir, by_name=True)
        # Re-run the content audit on the exact bytes about to be uploaded.
        for rel, data in blobs.items():
            target = snap_dir / rel
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            safe_upload.write_private(target, data)
        snapshot_problems = audit_release_json(snap_dir)
        if snapshot_problems:
            raise ValueError(
                f"Refusing dataset upload {data_root}: remote-code pointers in JSON ({'; '.join(snapshot_problems)})"
            )
        changed = sorted(rel for rel, size in ordered_entries if rel in snapshots and snapshots[rel].stat().st_size != size)
        if changed:
            raise ValueError(f"Refusing dataset upload {data_root}: files changed size during the publish: {changed}")
        # The proof binding is re-checked on the verified snapshot copies, which are what gets uploaded.
        _verify_payload_bound_to_proof({rel: snapshots[rel] for rel in payload_files if rel in snapshots}, proof, manifest)
        api.create_repo(**create_kw)
        operations = [
            CommitOperationAdd(path_in_repo=rel, path_or_fileobj=blobs[rel] if rel in blobs else str(snapshots[rel]))
            for rel, _ in ordered_entries
        ]
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_bytes))

        commit_kw: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": "dataset",
            "operations": operations,
            "commit_message": commit_message,
        }
        if token is not None:
            commit_kw["token"] = token
        info = api.create_commit(**commit_kw)

    plan["uploaded"] = True
    plan["commit_url"] = getattr(info, "commit_url", info)
    return plan


def main(argv: list[str] | None = None) -> dict[str, Any] | list[dict[str, Any]]:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("probe", help="Inspect HF auth / Pro / hf_xet status safely")

    sp_stream = sub.add_parser("stream-preview", help="Preview rows from OpenCodeInstruct shards")
    sp_stream.add_argument("--shards", type=int, nargs="*", default=None)
    sp_stream.add_argument("--revision", type=str, default=OPENCODEINSTRUCT_REVISION)
    sp_stream.add_argument("--max-rows", type=int, default=5)
    sp_stream.add_argument("--batch-size", type=int, default=64)
    sp_stream.add_argument("--local-dir", type=Path, default=None)

    sp_pub = sub.add_parser("publish-dataset", help="Verify and optionally upload factory dataset")
    sp_pub.add_argument("--dir", type=Path, required=True)
    sp_pub.add_argument("--repo-id", type=str, required=True)
    sp_pub.add_argument("--proof", type=Path, default=None)
    sp_pub.add_argument("--manifest", type=Path, default=None)
    sp_pub.add_argument("--public", action="store_true")
    sp_pub.add_argument("--dry-run", action="store_true")
    sp_pub.add_argument("--snapshot-dir", type=Path, default=None, help="Fresh, nonexistent, private directory for verified upload copies (default: a new sibling of --dir, removed afterwards; pass this if the default location is refused as not private, e.g. on NTFS). Linked folders/files are refused, a different in-folder file with a canonical proof/manifest name refuses the publish, excluded dirs are listed as name/, and a real upload needs about the dataset size in free space there.")

    args = parser.parse_args(argv)
    if args.command == "probe":
        status = probe_hf_pro_status()
        print(json.dumps(status, indent=2))
        return status
    if args.command == "stream-preview":
        rows = list(
            stream_opencodeinstruct_shards(
                args.shards,
                revision=args.revision,
                max_rows=args.max_rows,
                batch_size=args.batch_size,
                local_dir=args.local_dir,
            )
        )
        summary = [
            {
                "id": r.get("id"),
                "shard": r["shard"],
                "row_index": r["row_index"],
                "code_sha256": r["code_sha256"],
                "license": r["license"],
            }
            for r in rows
        ]
        print(json.dumps(summary, indent=2))
        return summary

    res = publish_factory_dataset_to_hf(
        args.dir,
        args.repo_id,
        proof_path=args.proof,
        manifest_path=args.manifest,
        private=not args.public,
        dry_run=args.dry_run,
        snapshot_dir=args.snapshot_dir,
    )
    printable = {k: v for k, v in res.items() if k != "readme"}
    print(json.dumps(printable, indent=2))
    return res


if __name__ == "__main__":
    main()
