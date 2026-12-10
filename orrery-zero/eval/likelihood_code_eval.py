"""Likelihood / bits-per-byte code eval (plan C5-L1): gold-span NLL instead of pass@k.

Pass@k is nearly flat at 62M-1B scale; the likelihood of the *gold* completion is a much smoother signal
(2508.13144). For each gold item the document is ``<file_sep> path \\n context + gold`` (the training document
framing from ``orrery.document_prompts``, no end-of-document token) and only the gold span is scored:

    gold bpb = bpb(sum of gold-token NLL (nats), UTF-8 bytes of the scored gold tokens)

Gold sets (all offline):

* ``bash_suite`` / ``powershell_suite``  100 items each from ``eval/multilang/*.jsonl``: context = ``prompt``,
  gold = ``canonical`` (the reference function body).
* ``mbpp_sanitized_test``  257 rows (the local cache the E1 harness uses): context = the harness's ``# Task:`` header
  (plus test imports), gold = the reference ``code``.

MultiPL-E has no reference solutions, and HumanEval-X stays out until its licence and fields are verified.

Boundary token: the whole document is tokenized once (as training data is), so a BPE token can straddle the
context/gold boundary. Such a token belongs to neither side: it is excluded from the scored span and its bytes are not
counted (``boundary_excluded`` reports how many). Every other gold token and its byte length (from
``orrery.bpb.build_byte_length_table``) enter the metric exactly once.

Decontamination: ``decontamination_coverage`` asks a decontaminator whether a corpus document equal to
``context + gold`` would be dropped. The decontaminator is the one the active corpus uses: a ``DeconSuite`` built from
the frozen eval registry (``factory/import_external/config/eval_registry.json`` -> ``freeze_evals`` -> ``from_freeze``),
which includes the Bash and PowerShell suites. It is the same registry/freeze contract and suite class, but it is not the
corpus run's exact filter: this evaluator calls it without tree-sitter parsers (so no token-AST tier) and without row
metadata (language, path, tags), only on the raw ``context + gold`` text. The legacy ``OrreryZeroDecontaminator`` default list (37 files) names
neither suite and is no longer the evaluator's filter (recorded 2026-12-06: bash_suite 0/100 and powershell_suite 0/100
blocked by it). ``build_eval_contract`` fails closed: a gold set missing from the registry/freeze, a frozen digest that
differs from the file actually scored, or a freeze that cannot be built or verified leaves ``ok`` False, no filter is
run, and the report is marked non-comparable (``comparability``). A freeze carrying ``stand_in`` files is
non-canonical and a freeze with ``unavailable`` evals is non-comparable unless ``--ack-unavailable`` (mirroring the
corpus CLI); a ``--limit`` smoke run is always non-comparable. Plan C5-L1 requires the check before the numbers are
used, so it runs by default (``--no-decontamination-check`` opts out); the result carries ``uncovered_sets`` and
``numbers_usable`` (False while any set is not fully blocked). ``--decontamination-only`` runs just that check (CPU, no
model).

Identity: the report's ``identity`` block records the model weights sha256, config and tokenizer sha256, the sha256 of
every scored eval file and per-set item count, ``limit``, the rendering id (digests of this module,
``document_prompts.py``, the MBPP prompt builder and ``bpb.py``, plus doc-start), the source git
commit, dtype/device/backend and the command line. ``reports_comparable(a, b)`` refuses to compare reports whose
identity is incomplete or differs in anything that changes the number (weights, tokenizer, eval content, rendering,
registry/freeze digest, window).

Ownership / threading: pure functions; scoring only reads the model under ``torch.no_grad`` (caller owns
``model.eval()`` and any autocast passed as ``amp``). ``encode_gold_item`` toggles
``encode_special_tokens`` on the shared tokenizer backend for the duration of a call (restored on error): do not
encode from another thread with the same tokenizer at the same time. No GPU is needed for the tests.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.artifact_paths import portable_value  # noqa: E402
from orrery.bpb import bpb, build_byte_length_table  # noqa: E402
from orrery.document_prompts import document_prompt_body, resolve_doc_start  # noqa: E402

GOLD_SETS = ("bash_suite", "powershell_suite", "mbpp_sanitized_test")
FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
DEFAULT_REGISTRY = FACTORY_DIR / "import_external" / "config" / "eval_registry.json"
# Registry id of each gold set's eval file (the same ids the corpus decontamination freeze uses).
GOLD_SET_REGISTRY_IDS = {
    "bash_suite": "repo:orrery-zero/eval/multilang/bash_suite.jsonl",
    "powershell_suite": "repo:orrery-zero/eval/multilang/powershell_suite.jsonl",
    "mbpp_sanitized_test": "work:orrery-zero/eval_cache/mbpp_sanitized_test.jsonl",
    # gold sets scored by orrery.quality_baseline (the EvalPlus exports); not in GOLD_SETS: this CLI does not load them
    "humaneval_plus": "evalsets:humaneval_plus/problems.jsonl",
    "mbpp_plus": "evalsets:mbpp_plus/problems.jsonl",
}
RENDERING_ID = "likelihood-doc-v1"  # <doc_start> path \n context + gold, boundary token excluded (encode_gold_item)
CONTRACT_SCHEMA = "orrery-likelihood-eval-contract-v1"
IDENTITY_SCHEMA = "orrery-likelihood-eval-identity-v1"
_SUITE_FILES = {"bash_suite": ("bash_suite.jsonl", ".sh"), "powershell_suite": ("powershell_suite.jsonl", ".ps1")}
SCHEMA = "orrery-likelihood-code-eval-v1"


@dataclass(frozen=True)
class GoldItem:
    set_name: str
    name: str
    path: str  # the file path shown in the document header
    context: str
    gold: str


@dataclass(frozen=True)
class EncodedGold:
    ids: tuple[int, ...]
    scored: tuple[int, ...]  # positions in ``ids`` whose NLL counts (all >= 1)
    boundary_excluded: int


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_gold_items(set_name: str, *, path: Path | None = None, limit: int | None = None) -> list[GoldItem]:
    """Gold items of one set in file order. ``path`` overrides the default suite file / is required for MBPP."""
    if set_name not in GOLD_SETS:
        raise ValueError(f"unknown gold set {set_name!r}; known: {list(GOLD_SETS)}")
    items: list[GoldItem] = []
    if set_name in _SUITE_FILES:
        fname, ext = _SUITE_FILES[set_name]
        rows = _read_jsonl(Path(path) if path is not None else HERE / "multilang" / fname)
        for row in rows:
            gold = str(row["canonical"])
            if not gold.strip():
                raise ValueError(f"{set_name} item {row.get('name')!r} has an empty canonical solution")
            items.append(GoldItem(set_name, str(row["name"]), f"{row['name']}{ext}", str(row["prompt"]), gold))
    else:
        if path is None:
            raise ValueError("mbpp_sanitized_test needs an explicit path (the local mbpp_sanitized_test.jsonl cache)")
        eval_dir = str(HERE)
        if eval_dir not in sys.path:
            sys.path.insert(0, eval_dir)
        from run_e1_harness import _build_mbpp_prompt

        for row in _read_jsonl(Path(path)):
            _prompt, header, _entry = _build_mbpp_prompt(row)
            items.append(GoldItem(set_name, f"mbpp-sanitized-{row['task_id']}", f"mbpp-sanitized-{row['task_id']}.py",
                                  header, str(row["code"])))
    if not items:
        raise ValueError(f"gold set {set_name} is empty")
    return items[: int(limit)] if limit is not None else items


def encode_gold_item(tokenizer: Any, item: GoldItem, doc_start: tuple[int | None, str]) -> EncodedGold:
    """Tokenize the training-format document once and mark the gold-token positions (boundary token excluded)."""
    body = document_prompt_body(item.context + item.gold, doc_start, path=item.path)
    if not body.endswith(item.gold):
        raise ValueError(f"{item.name}: document framing does not end with the gold text")
    boundary = len(body) - len(item.gold)
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_special_tokens"):
        raise TypeError("encode_gold_item needs a fast tokenizer with encode_special_tokens (literal special-token text)")
    previous = bool(backend.encode_special_tokens)
    backend.encode_special_tokens = True
    try:
        enc = backend.encode_batch([body], add_special_tokens=False)[0]
    finally:
        backend.encode_special_tokens = previous
    start_id = doc_start[0]
    shift = 0 if start_id is None else 1
    ids = ([int(start_id)] if start_id is not None else []) + [int(t) for t in enc.ids]
    scored: list[int] = []
    excluded = 0
    for i, (lo, hi) in enumerate(enc.offsets):
        if hi <= lo:
            continue
        if lo >= boundary:
            scored.append(i + shift)
        elif hi > boundary:
            excluded += 1  # straddles context and gold: belongs to neither side
    if not scored:
        raise ValueError(f"{item.name}: no gold token survives the boundary exclusion")
    if scored[0] < 1:
        raise ValueError(f"{item.name}: the first gold token has no preceding context")
    return EncodedGold(tuple(ids), tuple(scored), excluded)


def score_gold_items(
    model: Any,
    tokenizer: Any,
    items: Sequence[GoldItem],
    *,
    device: Any,
    doc_start: tuple[int | None, str],
    window: int,
    batch_size: int = 4,
    amp: Callable[[], Any] | None = None,
    byte_table: Any = None,
) -> dict[str, Any]:
    """Per-set gold bpb of ``items``. An item longer than ``window`` raises (fails closed, never silently truncated)."""
    import torch

    if not items:
        raise ValueError("score_gold_items needs at least one item")
    table = byte_table if byte_table is not None else build_byte_length_table(tokenizer)
    encoded = [encode_gold_item(tokenizer, it, doc_start) for it in items]
    for it, enc in zip(items, encoded):
        if len(enc.ids) > int(window):
            raise ValueError(f"{it.name}: document of {len(enc.ids)} tokens is over the window {window}")
    order = sorted(range(len(items)), key=lambda i: len(encoded[i].ids))
    results: dict[int, tuple[float, int, int]] = {}
    ctx = amp if amp is not None else contextlib.nullcontext
    with torch.no_grad():
        for lo in range(0, len(order), int(batch_size)):
            chunk = order[lo: lo + int(batch_size)]
            width = max(len(encoded[i].ids) for i in chunk)
            x = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, i in enumerate(chunk):
                x[row, : len(encoded[i].ids)] = torch.tensor(encoded[i].ids, dtype=torch.long)
            with ctx():
                logits = model(input_ids=x.to(device), use_cache=False).logits
            for row, i in enumerate(chunk):
                enc = encoded[i]
                pos = torch.tensor(enc.scored, dtype=torch.long, device=logits.device)
                lp = torch.log_softmax(logits[row].index_select(0, pos - 1).float(), dim=-1)
                target = torch.tensor([enc.ids[p] for p in enc.scored], dtype=torch.long, device=lp.device)
                nll = float((-lp.gather(1, target[:, None]).squeeze(1)).sum().item())
                n_bytes = int(table[target.cpu()].sum().item())
                if not math.isfinite(nll):
                    raise ValueError(f"{items[i].name}: non-finite gold NLL")
                results[i] = (nll, n_bytes, len(enc.scored))
    by_set: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by_set.setdefault(it.set_name, []).append(i)
    sets: dict[str, Any] = {}
    for name, idx in by_set.items():
        nll = sum(results[i][0] for i in idx)
        n_bytes = sum(results[i][1] for i in idx)
        n_tok = sum(results[i][2] for i in idx)
        if n_bytes <= 0:
            raise ValueError(f"gold set {name} has no scored bytes")
        sets[name] = {
            "n_items": len(idx),
            "gold_tokens": n_tok,
            "gold_bytes": n_bytes,
            "nll_nats": nll,
            "mean_nll_per_token": nll / n_tok,
            "bpb": bpb(nll, n_bytes),
            "boundary_excluded": sum(encoded[i].boundary_excluded for i in idx),
            "per_item_bpb": {items[i].name: bpb(results[i][0], results[i][1]) for i in idx if results[i][1] > 0},
        }
    macro = sum(s["bpb"] for s in sets.values()) / len(sets)
    return {"schema": SCHEMA, "window": int(window), "doc_start": [doc_start[0], doc_start[1]], "sets": sets,
            "macro_bpb": macro}


def decontamination_coverage(items: Sequence[GoldItem], decontaminator: Any) -> dict[str, Any]:
    """Which gold documents the filter would drop. ``decontaminator.check_document(text)`` returns a reason string for a
    blocked document and ``None`` for a clean one (``OrreryZeroDecontaminator`` in production).

    A set whose gold is NOT blocked is not covered by the filter: the likelihood numbers on it could be contaminated.
    """
    out: dict[str, Any] = {}
    for it in items:
        row = out.setdefault(it.set_name, {"n_items": 0, "blocked": 0, "reasons": {}, "unblocked": []})
        row["n_items"] += 1
        reason = decontaminator.check_document(it.context + it.gold)
        if reason is None:
            row["unblocked"].append(it.name)
        else:
            row["blocked"] += 1
            row["reasons"][reason] = row["reasons"].get(reason, 0) + 1
    for row in out.values():
        row["blocked_fraction"] = row["blocked"] / row["n_items"]
        row["covered"] = row["blocked"] == row["n_items"]
        row["unblocked"] = row["unblocked"][:20]
    return out


def decontamination_verdict(coverage: dict[str, Any]) -> dict[str, Any]:
    """``{"sets": coverage, "uncovered_sets": [...], "numbers_usable": bool}``: usable only if every set is fully blocked."""
    uncovered = sorted(name for name, row in coverage.items() if not row["covered"])
    return {"sets": coverage, "uncovered_sets": uncovered, "numbers_usable": bool(coverage) and not uncovered}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gold_set_files(sets: Sequence[str], mbpp_path: Path | None = None) -> dict[str, Path]:
    """The eval file ``load_gold_items`` reads for each set (the file whose digest the report records)."""
    out: dict[str, Path] = {}
    for name in sets:
        if name in _SUITE_FILES:
            out[name] = HERE / "multilang" / _SUITE_FILES[name][0]
        elif mbpp_path is not None:
            out[name] = Path(mbpp_path)
    return out


class RegistryDecontaminator:
    """Adapter giving a ``DeconSuite`` (the corpus decontamination gate's suite) the ``check_document(text)`` shape
    ``decontamination_coverage`` expects. Owns nothing but the suite reference; not thread-safe (the suite is read-only)."""

    def __init__(self, suite: Any, row_type: Any) -> None:
        self._suite = suite
        self._row_type = row_type

    def check_document(self, text: str) -> str | None:
        return self._suite.check(self._row_type(row_id="likelihood-gold", source="likelihood-code-eval", text=text))


def build_eval_contract(gold_files: dict[str, Path], *, registry_path: Path | None = None,
                        freeze_path: Path | None = None, ack_unavailable: bool = False,
                        build_suite: bool = True) -> tuple[dict[str, Any], Any]:
    """``(record, decontaminator)`` from the frozen eval registry the active corpus uses; fails closed.

    ``record["ok"]`` is True only when every gold set is a registry entry whose frozen sha256 equals the digest of the
    file actually scored, and the freeze (built from the registry, or loaded from ``freeze_path``) verified and produced a
    decontamination suite. Any failure appends to ``record["errors"]`` and returns ``decontaminator`` None: the caller
    must then treat the numbers as non-comparable and unchecked, never as clean.

    ``stand_in`` and ``unavailable`` are copied from the freeze into the record (``comparability`` turns them into
    non-comparable reasons; ``ack_unavailable`` accepts the unavailable list, as ``--ack-unavailable`` does for the corpus
    CLI). ``build_suite=False`` (``--no-decontamination-check``) records only the registry/freeze digests: no suite is built
    and the decontaminator is None.
    """
    registry_path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY
    errors: list[str] = []
    record: dict[str, Any] = {
        "schema": CONTRACT_SCHEMA, "registry_path": str(registry_path), "registry_sha256": None,
        "eval_freeze_sha256": None, "stand_in": {}, "unavailable": {}, "unavailable_acknowledged": bool(ack_unavailable),
        "suite_built": False, "freeze_source": "file" if freeze_path is not None else "built-from-registry",
        "gold_sets": {}, "errors": errors, "ok": False}
    try:
        record["registry_sha256"] = _sha256_file(registry_path)
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        registered = {e["id"] for e in registry.get("entries") or []}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"eval registry unreadable: {type(exc).__name__}: {exc}")
        return record, None
    for name, path in gold_files.items():
        rid = GOLD_SET_REGISTRY_IDS.get(name)
        info: dict[str, Any] = {"registry_id": rid, "file": str(path), "file_sha256": None, "frozen_sha256": None,
                                "matches_freeze": False}
        record["gold_sets"][name] = info
        if rid is None or rid not in registered:
            errors.append(f"gold set {name} ({rid}) is not an entry of the eval registry")
        try:
            info["file_sha256"] = _sha256_file(path)
        except OSError as exc:
            errors.append(f"gold set {name}: eval file unreadable: {exc}")
    if str(FACTORY_DIR) not in sys.path:
        sys.path.insert(0, str(FACTORY_DIR))
    try:
        from import_external import decon
        from import_external.framework import Row
    except Exception as exc:  # noqa: BLE001 - an unusable gate must read as "not checked", never as clean
        errors.append(f"decontamination gate unavailable: {type(exc).__name__}: {exc}")
        return record, None
    freeze = None
    try:
        freeze = (json.loads(Path(freeze_path).read_text(encoding="utf-8")) if freeze_path is not None
                  else decon.freeze_evals(registry_path))
        record["eval_freeze_sha256"] = freeze.get("eval_freeze_sha256")
        record["stand_in"] = dict(freeze.get("stand_in") or {})
        record["unavailable"] = dict(freeze.get("unavailable") or {})
    except (decon.EvalFreezeError, OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"eval freeze unavailable: {type(exc).__name__}: {exc}")
    if freeze is not None:
        frozen = {e["id"]: e.get("sha256") for e in freeze.get("entries") or []}
        for name, info in record["gold_sets"].items():
            info["frozen_sha256"] = frozen.get(info["registry_id"])
            if info["frozen_sha256"] is None:
                errors.append(f"gold set {name} is missing from the frozen eval registry")
            elif info["frozen_sha256"] != info["file_sha256"]:
                errors.append(f"gold set {name}: scored file digest differs from the frozen digest (changed or other checkout)")
            else:
                info["matches_freeze"] = True
    suite = None
    if freeze is not None and not errors and not build_suite:
        try:  # digests only: still verify the freeze so a changed or missing frozen file is an error, not a clean record
            decon.verify_freeze(freeze, registry_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"eval freeze does not verify: {type(exc).__name__}: {exc}")
        record["ok"] = not errors
        return record, None
    if freeze is not None and not errors:
        try:
            suite = decon.DeconSuite.from_freeze(freeze, registry_path, parsers=None)
        except Exception as exc:  # noqa: BLE001 - EvalFreezeError, DeconAstTierError, parse errors: all fail closed
            errors.append(f"decontamination suite cannot be built from the freeze: {type(exc).__name__}: {exc}")
    record["ok"] = suite is not None and not errors
    record["suite_built"] = suite is not None
    return record, (RegistryDecontaminator(suite, Row) if record["ok"] else None)


def _weights_identity(model_spec: str) -> dict[str, Any]:
    """Weight identity of ``model_spec``. ``weights_fingerprint`` (primary) is ``quant_gate_protocol.checkpoint_fingerprint``
    for a release directory (config + per-file safetensors digests), the file digest for a ``training_state`` ``.pt``;
    None for a hub id or an incomplete directory. ``dir_weights_sha256`` is the digest ``orrery.modeling_orrery`` records
    for a directory (kept under its own label for comparison with those receipts)."""
    from orrery.quant_gate_protocol import checkpoint_fingerprint

    path = Path(model_spec)
    if path.is_dir():
        from orrery.modeling_orrery import _dir_weights_sha256

        files = sorted(path.glob("*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
        out: dict[str, Any] = {"weights_fingerprint": checkpoint_fingerprint(path),
                               "dir_weights_sha256": _dir_weights_sha256(path), "files": [f.name for f in files]}
        if out["weights_fingerprint"] is None:
            out["reason"] = "no config.json plus *.safetensors in the model directory"
        return out
    if path.is_file():
        digest = _sha256_file(path)
        return {"weights_fingerprint": {"weights_sha256": digest, "weights": {path.name: digest}},
                "dir_weights_sha256": None, "files": [path.name]}
    return {"weights_fingerprint": None, "dir_weights_sha256": None, "files": [],
            "reason": "not a local path (hub id): contents are not pinned"}


def _config_identity(model_spec: str, model: Any) -> dict[str, Any]:
    path = Path(model_spec)
    cfg = path / "config.json" if path.is_dir() else None
    if cfg is not None and cfg.is_file():
        return {"sha256": _sha256_file(cfg), "source": "file"}
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "to_dict"):
        text = json.dumps(config.to_dict(), sort_keys=True, default=str)
        return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "source": "serialized"}
    return {"sha256": None, "source": None}


def _git_revision() -> str | None:
    try:
        from orrery.eval_downstream import git_revision

        return git_revision()
    except Exception:  # noqa: BLE001 - identity helper must not abort an evaluation; None reads as non-comparable
        return None


def build_identity(*, model_spec: str, model: Any, tokenizer: Any, tokenizer_dir: Path | None, device: Any, dtype: Any,
                   doc_start: tuple[int | None, str], window: int, command: Sequence[str], contract: dict[str, Any],
                   gold_files: dict[str, Path], limit: int | None = None,
                   item_counts: dict[str, int] | None = None) -> dict[str, Any]:
    """Everything that decides whether two likelihood reports measure the same thing (see module docstring)."""
    import run_e1_harness as H

    rendering = {"id": RENDERING_ID, "doc_start": [doc_start[0], doc_start[1]], "window": int(window),
                 "module_sha256": _sha256_file(Path(__file__).resolve())}
    for key, rel in (("document_prompts_sha256", "document_prompts.py"), ("bpb_sha256", "bpb.py")):
        f = REPO_ROOT / "orrery" / rel
        rendering[key] = _sha256_file(f) if f.is_file() else None
    try:  # the MBPP context header comes from the E1 harness prompt builder
        import inspect

        rendering["mbpp_prompt_builder_sha256"] = hashlib.sha256(inspect.getsource(H._build_mbpp_prompt).encode("utf-8")).hexdigest()
    except (OSError, TypeError, AttributeError):
        rendering["mbpp_prompt_builder_sha256"] = None
    return {
        "schema": IDENTITY_SCHEMA,
        "model": {"spec": model_spec, "weights": _weights_identity(model_spec), "config": _config_identity(model_spec, model)},
        "tokenizer": H.tokenizer_provenance(tokenizer, tokenizer_dir=tokenizer_dir, model_spec=model_spec),
        "limit": limit,
        "items": dict(item_counts or {}),
        "eval_files": {name: {"path": str(p), "sha256": _sha256_file(p)} for name, p in gold_files.items()},
        "rendering": rendering,
        "source_git_commit": _git_revision(),
        "runtime": {"dtype": str(dtype), "device": str(device), "backend": "hf-eager-forward"},
        "command": list(command),
        "registry_sha256": contract.get("registry_sha256"),
        "eval_freeze_sha256": contract.get("eval_freeze_sha256"),
    }


def identity_gaps(identity: dict[str, Any]) -> list[str]:
    """Why an identity block cannot support a comparison: every missing content digest is named."""
    gaps: list[str] = []
    model = identity.get("model") or {}
    if not ((model.get("weights") or {}).get("weights_fingerprint") or {}).get("weights_sha256"):
        gaps.append("model weights fingerprint missing")
    if not (model.get("config") or {}).get("sha256"):
        gaps.append("model config sha256 missing")
    if not (identity.get("tokenizer") or {}).get("tokenizer_json_sha256"):
        gaps.append("tokenizer sha256 missing")
    if not identity.get("eval_files"):
        gaps.append("no eval file digests")
    if not identity.get("source_git_commit"):
        gaps.append("source git commit missing")
    if not identity.get("registry_sha256"):
        gaps.append("eval registry sha256 missing")
    if not identity.get("eval_freeze_sha256"):
        gaps.append("eval freeze sha256 missing")
    return gaps


def comparability(identity: dict[str, Any], contract: dict[str, Any], verdict: Any) -> dict[str, Any]:
    """``{"comparable": bool, "reasons": [...]}``: False on any identity gap, contract error or uncovered/unchecked gold."""
    reasons = identity_gaps(identity) + [f"contract: {e}" for e in contract.get("errors") or []]
    if not contract.get("ok"):
        reasons.append("eval contract not verified (registry/freeze)")
    if contract.get("stand_in"):
        reasons.append(f"non-canonical eval freeze: stand-in eval file(s) {sorted(contract['stand_in'])}")
    if contract.get("unavailable") and not contract.get("unavailable_acknowledged"):
        reasons.append(f"eval freeze lists unavailable eval(s) {sorted(contract['unavailable'])} (not acknowledged: --ack-unavailable)")
    if identity.get("limit") is not None:
        reasons.append(f"--limit {identity['limit']}: only a subset of the items was scored (smoke run)")
    if isinstance(verdict, dict):
        for name in verdict.get("uncovered_sets") or []:
            reasons.append(f"gold set {name} is not blocked by the decontamination filter")
        if not verdict.get("numbers_usable"):
            reasons.append("decontamination numbers_usable is False")
    else:
        reasons.append("decontamination not checked")
    return {"comparable": not reasons, "reasons": reasons}


def reports_comparable(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, list[str]]:
    """Whether two likelihood reports may be compared: both self-declared comparable and identical in every identity
    field that changes the measured number (weights are expected to differ between candidates; everything else not)."""
    reasons: list[str] = []
    for label, rep in (("first", a), ("second", b)):
        if not (rep.get("comparability") or {}).get("comparable"):
            reasons.append(f"{label} report is not comparable: {(rep.get('comparability') or {}).get('reasons') or 'no comparability block'}")
    ia, ib = a.get("identity") or {}, b.get("identity") or {}
    pairs = {
        "tokenizer sha256": lambda i: (i.get("tokenizer") or {}).get("tokenizer_json_sha256"),
        "limit": lambda i: i.get("limit"),
        "per-set item counts": lambda i: i.get("items"),
        "eval file digests": lambda i: {k: v.get("sha256") for k, v in (i.get("eval_files") or {}).items()},
        "rendering": lambda i: i.get("rendering"),
        "eval registry sha256": lambda i: i.get("registry_sha256"),
        "eval freeze sha256": lambda i: i.get("eval_freeze_sha256"),
        "dtype": lambda i: (i.get("runtime") or {}).get("dtype"),
        "window": lambda i: (i.get("rendering") or {}).get("window"),
    }
    for label, get in pairs.items():
        if get(ia) != get(ib):
            reasons.append(f"{label} differs")
    return not reasons, reasons


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=None, help="Orrery release dir or training_state .pt (see run_e1_harness)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--data-manifest", type=Path, default=None, help="shard manifest.json naming the document format")
    ap.add_argument("--sets", nargs="+", default=list(GOLD_SETS), choices=GOLD_SETS)
    ap.add_argument("--mbpp-path", type=Path, default=None, help="mbpp_sanitized_test.jsonl (needed for that set)")
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="smoke only: first N items of every set")
    ap.add_argument("--decontamination-check", action=argparse.BooleanOptionalAction, default=True,
                    help="run the corpus decontaminator over the gold documents and record coverage (default on)")
    ap.add_argument("--decontamination-only", action="store_true",
                    help="only run the decontamination check (CPU, no model); --model is not needed")
    ap.add_argument("--registry", type=Path, default=None,
                    help="eval registry json (default: the corpus decontamination gate's config/eval_registry.json)")
    ap.add_argument("--freeze", type=Path, default=None,
                    help="a written eval freeze to verify and use instead of freezing the registry now")
    ap.add_argument("--ack-unavailable", action="store_true",
                    help="accept a freeze that lists unavailable evals (still recorded; otherwise the report is non-comparable)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.model is None and not args.decontamination_only:
        ap.error("--model is required unless --decontamination-only is given")
    if args.decontamination_only and not args.decontamination_check:
        ap.error("--decontamination-only conflicts with --no-decontamination-check")
    return args


def _load_items(args: argparse.Namespace) -> list[GoldItem]:
    items: list[GoldItem] = []
    for name in args.sets:
        items += load_gold_items(name, path=args.mbpp_path if name == "mbpp_sanitized_test" else None, limit=args.limit)
    return items


def _decontamination_only(args: argparse.Namespace) -> dict[str, Any]:
    contract, decon = build_eval_contract(gold_set_files(args.sets, args.mbpp_path), registry_path=args.registry,
                                          freeze_path=args.freeze, ack_unavailable=args.ack_unavailable)
    if decon is None:
        verdict = {"sets": {}, "uncovered_sets": sorted(args.sets), "numbers_usable": False,
                   "error": "decontamination not run: " + "; ".join(contract["errors"])}
    else:
        verdict = decontamination_verdict(decontamination_coverage(_load_items(args), decon))
    result = portable_value({"schema": SCHEMA + "-decontamination", "contract": contract, "decontamination": verdict},
                            REPO_ROOT)
    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return result


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = _parse_args(argv)
    if args.decontamination_only:
        return _decontamination_only(args)
    import run_e1_harness as H

    device = H.resolve_device(args.device)
    dtype = H.resolve_dtype(args.dtype, device)
    model, tok, meta = H.load_eval_model_and_tokenizer(
        args.model, tokenizer_dir=args.tokenizer_dir, device=device, dtype=dtype, local_files_only=True)
    manifest = json.loads(Path(args.data_manifest).read_text(encoding="utf-8")) if args.data_manifest else None
    from orrery.document_prompts import resolve_checkpoint_doc_start

    doc_start = resolve_checkpoint_doc_start(tok, model.config, manifest=manifest, recorded=meta.get("document_start"))
    if doc_start is None:
        doc_start = resolve_doc_start({}, tok)
    items = _load_items(args)
    model.eval()
    result = score_gold_items(model, tok, items, device=device, doc_start=doc_start, window=args.window,
                              batch_size=args.batch_size)
    result["model"] = args.model
    gold_files = gold_set_files(args.sets, args.mbpp_path)
    contract, decon = build_eval_contract(gold_files, registry_path=args.registry, freeze_path=args.freeze,
                                          ack_unavailable=args.ack_unavailable, build_suite=bool(args.decontamination_check))
    result["contract"] = contract
    if args.decontamination_check and decon is not None:
        result["decontamination"] = decontamination_verdict(decontamination_coverage(items, decon))
        if not result["decontamination"]["numbers_usable"]:
            print(f"WARNING: gold not covered by the decontamination filter: {result['decontamination']['uncovered_sets']}; "
                  "do not use these likelihood numbers", file=sys.stderr)
    elif args.decontamination_check:
        result["decontamination"] = {"sets": {}, "uncovered_sets": sorted(args.sets), "numbers_usable": False,
                                     "error": "decontamination not run: " + "; ".join(contract["errors"])}
        print(f"WARNING: eval contract not verified ({contract['errors']}); numbers are non-comparable", file=sys.stderr)
    else:
        result["decontamination"] = "not checked (plan C5-L1 requires --decontamination-check before the numbers are used)"
    result["identity"] = build_identity(
        model_spec=args.model, model=model, tokenizer=tok, tokenizer_dir=args.tokenizer_dir, device=device, dtype=dtype,
        doc_start=doc_start, window=args.window, command=[sys.executable, *(sys.argv if argv is None else ["<main>", *argv])],
        contract=contract, gold_files=gold_files, limit=args.limit,
        item_counts={name: sum(1 for it in items if it.set_name == name) for name in args.sets})
    result["comparability"] = comparability(result["identity"], contract, result["decontamination"])
    result = portable_value(result, REPO_ROOT)  # no absolute local paths (argv, executable, registry/file paths) in the report
    text = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return result


if __name__ == "__main__":
    main()
