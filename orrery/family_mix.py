"""Weighted mixing across data families for the Orrery training loader (v5 lane F2).

v5 writes one shard directory and manifest per data family (code, web_rule, open_licensed, qa, wiki, books_pd,
textbooks, papers, ...). ``MixedFamilyLoader`` wraps one ``PinnedShardLoader`` per family and serves training batches
from the family chosen by a deterministic draw.

Mixing unit (the choice documented here and pinned by the tests): **one family per ``next_batch`` call**, i.e. per
micro-batch of ``batch_size`` rows. Every row of a batch comes from the same family; across calls the realized
fraction of batches (and, because every call serves ``batch_size * seq_len`` positions, of tokens) converges to the
normalized weights. Row-level mixing would need every family loader to be advanced per row, which breaks each
loader's own cursor/epoch accounting and the pinned-ring hot path; per-batch mixing leaves every sub-loader's
semantics untouched.

Determinism: the family for call number ``n`` is drawn from ``np.random.default_rng([seed, worker_rank, n, SALT])``.
The generator is rebuilt per call from the call counter, so it has no hidden position: the "RNG position" of the
mixing stream is the counter ``call_index`` stored in ``state_dict``. A restored loader therefore makes the identical
choices as an uninterrupted one, on every rank, and ranks differ only through ``worker_rank``.

Exhaustion: with ``exhaustion="error"`` (default) the sub-loaders are expected to be built with
``allow_epochs=False``; the first family that cannot serve a whole batch raises ``EpochWrapError`` (naming the
family), with the mixed loader's counters, and the failing sub-loader's own state, unchanged. With
``exhaustion="wrap"`` the sub-loaders are expected to be built with ``allow_epochs=True``; a family that runs out
starts its next epoch and the wrap is counted: ``family_stats()["wraps"]`` is the sub-loader's epoch number.

Ownership / threading: the mixed loader owns its sub-loaders (``close()`` closes all of them); one thread only.
State is plain ints, floats and strings, so it round-trips through ``torch.load(weights_only=True)``.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from orrery.data_pipeline import EpochWrapError

EXHAUSTION_POLICIES = ("error", "wrap")
_MIX_SALT = 0x6D6978  # "mix": keeps the mixing stream apart from the loaders' own seeded streams
_STATE_KIND = "mixed_family"
_STATE_VERSION = 1
_REQUIRED_SPEC_KEYS = frozenset({"name", "manifest", "weight"})
_OPTIONAL_SPEC_KEYS = frozenset(
    {
        "fim_rate",
        "fim_spm_rate",
        "fim_mode",
        "fim_ast_fraction",
        "fim_ast_sidecar",
        "fim_ast_report",
        "fim_ast_max_span",
        "loss_mask_sidecar",
    }
)
_SPEC_KEYS = _REQUIRED_SPEC_KEYS | _OPTIONAL_SPEC_KEYS
_VALID_FIM_MODES = frozenset({"random", "ast"})


@dataclass(frozen=True)
class FamilySpec:
    """One entry of a ``--data-families`` spec: a name, a manifest (or its directory), weight, and optional loader overrides."""

    name: str
    manifest: Path
    weight: float
    fim_rate: float | None = None
    fim_spm_rate: float | None = None
    fim_mode: str | None = None
    fim_ast_fraction: float | None = None
    fim_ast_sidecar: str | None = None
    fim_ast_max_span: int | None = None
    loss_mask_sidecar: str | None = None
    fim_ast_report: str | None = None

    @property
    def data_dir(self) -> Path:
        return self.manifest.parent

    @property
    def manifest_path(self) -> Path:
        return self.manifest

    def loader_overrides_dict(self) -> dict[str, Any]:
        """Plain JSON dict of only the explicitly set per-family loader overrides (empty when none are set)."""
        out: dict[str, Any] = {}
        for field in (
            "fim_rate",
            "fim_spm_rate",
            "fim_mode",
            "fim_ast_fraction",
            "fim_ast_sidecar",
            "fim_ast_report",
            "fim_ast_max_span",
            "loss_mask_sidecar",
        ):
            val = getattr(self, field)
            if val is not None:
                out[field] = val
        return out


def _check_weight(name: str, weight: Any) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(f"family {name!r}: weight must be a number, got {weight!r}")
    w = float(weight)
    if math.isnan(w) or math.isinf(w):
        raise ValueError(f"family {name!r}: weight must be finite, got {weight!r}")
    if w < 0.0:
        raise ValueError(f"family {name!r}: weight must not be negative, got {weight!r}")
    if w == 0.0:
        raise ValueError(
            f"family {name!r} is listed with weight 0: remove it from the spec instead of listing a family "
            f"that would never be read"
        )
    return w


def _normalize(weights: Sequence[float]) -> list[float]:
    total = math.fsum(weights)
    return [w / total for w in weights]


def parse_family_specs(spec: str | os.PathLike[str] | Sequence[Mapping[str, Any]]) -> list[FamilySpec]:
    """Parse a family spec: a JSON file path, an inline JSON string (starting with ``[``), or a list of mappings.

    Each entry is ``{"name": str, "manifest": path, "weight": number}`` plus optional per-family loader overrides
    (``fim_rate``, ``fim_spm_rate``, ``fim_mode``, ``fim_ast_fraction``, ``fim_ast_sidecar``, ``fim_ast_report``, ``fim_ast_max_span``,
    ``loss_mask_sidecar``) with no other keys. ``manifest`` may name a ``manifest.json`` file or the directory holding
    it; relative paths resolve against the spec file's directory (or the current directory for an inline spec). Names
    must be unique and non-empty; weights finite and > 0.
    """
    base = Path.cwd()
    if isinstance(spec, (str, os.PathLike)):
        text = str(spec)
        if text.lstrip().startswith("["):
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"--data-families inline JSON is not valid: {exc}") from None
        else:
            path = Path(text)
            if not path.is_file():
                raise FileNotFoundError(f"--data-families spec file not found: {path}")
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"--data-families spec file {path} is not valid JSON: {exc}") from None
            base = path.resolve().parent
    else:
        raw = list(spec)
    if not isinstance(raw, list) or not raw:
        raise ValueError("a family spec must be a non-empty JSON list of {name, manifest, weight} objects")
    out: list[FamilySpec] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise ValueError(f"family spec entry {i} must be an object, got {type(entry).__name__}")
        extra = set(entry) - _SPEC_KEYS
        missing = _REQUIRED_SPEC_KEYS - set(entry)
        if extra or missing:
            raise ValueError(
                f"family spec entry {i}: expected required keys name, manifest, weight "
                f"(missing {sorted(missing)}, unexpected {sorted(extra)})"
            )
        name = entry["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"family spec entry {i}: name must be a non-empty string, got {name!r}")
        if name in seen:
            raise ValueError(f"family name {name!r} is listed twice")
        seen.add(name)
        weight = _check_weight(name, entry["weight"])
        mpath = entry["manifest"]
        if not isinstance(mpath, (str, os.PathLike)) or not str(mpath):
            raise ValueError(f"family {name!r}: manifest must be a path, got {mpath!r}")
        p = Path(mpath)
        if not p.is_absolute():
            p = base / p
        if p.is_dir():
            p = p / "manifest.json"
        if p.name != "manifest.json":
            # The run verifies and trains on <dir>/manifest.json (the loaders and the integrity checks all derive the
            # manifest from the directory), so a differently named file would be hashed in the receipt but never read.
            raise ValueError(
                f"family {name!r}: the manifest file must be named manifest.json (or give its directory), got {p.name!r}"
            )

        def _opt_unit_float(key: str) -> float | None:
            raw_v = entry.get(key)
            if raw_v is None:
                return None
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                raise ValueError(f"family {name!r}: {key} must be a number in [0, 1], got {raw_v!r}")
            v = float(raw_v)
            if not math.isfinite(v) or not (0.0 <= v <= 1.0):
                raise ValueError(f"family {name!r}: {key} must be in [0, 1], got {raw_v!r}")
            return v

        fim_rate = _opt_unit_float("fim_rate")
        fim_spm_rate = _opt_unit_float("fim_spm_rate")
        fim_ast_fraction = _opt_unit_float("fim_ast_fraction")
        fim_mode_raw = entry.get("fim_mode")
        if fim_mode_raw is not None:
            if not isinstance(fim_mode_raw, str) or fim_mode_raw not in _VALID_FIM_MODES:
                raise ValueError(
                    f"family {name!r}: fim_mode must be one of {sorted(_VALID_FIM_MODES)}, got {fim_mode_raw!r}"
                )
            fim_mode: str | None = fim_mode_raw
        else:
            fim_mode = None
        fim_ast_sidecar_raw = entry.get("fim_ast_sidecar")
        if fim_ast_sidecar_raw is not None:
            if not isinstance(fim_ast_sidecar_raw, str) or not fim_ast_sidecar_raw.strip():
                raise ValueError(f"family {name!r}: fim_ast_sidecar must be a non-empty string, got {fim_ast_sidecar_raw!r}")
            fim_ast_sidecar: str | None = fim_ast_sidecar_raw.strip()
        else:
            fim_ast_sidecar = None
        fim_ast_report = entry.get("fim_ast_report")
        if fim_ast_report is not None:
            if not isinstance(fim_ast_report, str):
                raise ValueError(f"family {name!r}: fim_ast_report must be a relative path string")
            if fim_ast_report.startswith(("/", "\\")) or ":" in fim_ast_report or "\x00" in fim_ast_report or ".." in fim_ast_report.replace("\\", "/").split("/"):
                raise ValueError(f"family {name!r}: fim_ast_report must stay inside the family data directory")
        fim_ast_max_span_raw = entry.get("fim_ast_max_span")
        if fim_ast_max_span_raw is not None:
            if isinstance(fim_ast_max_span_raw, bool) or not isinstance(fim_ast_max_span_raw, int) or fim_ast_max_span_raw < 1:
                raise ValueError(f"family {name!r}: fim_ast_max_span must be an int >= 1, got {fim_ast_max_span_raw!r}")
            fim_ast_max_span: int | None = int(fim_ast_max_span_raw)
        else:
            fim_ast_max_span = None
        lms_raw = entry.get("loss_mask_sidecar")
        if lms_raw is not None:
            if not isinstance(lms_raw, str):
                raise ValueError(f"family {name!r}: loss_mask_sidecar must be a string, got {lms_raw!r}")
            loss_mask_sidecar: str | None = lms_raw.strip()
        else:
            loss_mask_sidecar = None

        out.append(
            FamilySpec(
                name=name,
                manifest=p.resolve(),
                weight=weight,
                fim_rate=fim_rate,
                fim_spm_rate=fim_spm_rate,
                fim_mode=fim_mode,
                fim_ast_fraction=fim_ast_fraction,
                fim_ast_sidecar=fim_ast_sidecar,
                fim_ast_report=fim_ast_report,
                fim_ast_max_span=fim_ast_max_span,
                loss_mask_sidecar=loss_mask_sidecar,
            )
        )
    return out


def check_same_tokenizer(tokenizer_sha256: Mapping[str, str | None]) -> str | None:
    """Refuse families whose manifests record different tokenizer SHA-256 digests; returns the shared digest.

    A manifest without a digest counts as its own value, so a mix of recorded and unrecorded digests is refused.
    """
    distinct = set(tokenizer_sha256.values())
    if len(distinct) > 1:
        detail = ", ".join(f"{name}={sha}" for name, sha in tokenizer_sha256.items())
        raise ValueError(f"data families were tokenized with different tokenizers (tokenizer_json_sha256: {detail})")
    return next(iter(distinct)) if distinct else None


@dataclass(frozen=True)
class FamilyMember:
    """One family handed to ``MixedFamilyLoader``: its already-built loader, weight and tokenizer digest."""

    name: str
    loader: Any  # PinnedShardLoader (duck-typed so tests can use the real thing with tiny shards)
    weight: float
    tokenizer_sha256: str | None = None
    manifest_sha256: str | None = None  # SHA-256 of the family's manifest.json; recorded in the state and checked on restore


class MixedFamilyLoader:
    """Serves batches from several ``PinnedShardLoader`` objects, one family per call, by normalized weight.

    Same call surface as ``PinnedShardLoader`` for the parts ``train_lm`` uses: ``next_batch(device)``,
    ``set_shape``, ``state_dict`` / ``load_state_dict``, ``close``, and the ``shard_len`` / ``cursor`` / ``epoch``
    attributes. ``shard_len`` and ``cursor`` are sums over families (informational); the pre-flight budget uses
    ``unread_tokens_estimate``.
    """

    def __init__(
        self,
        members: Sequence[FamilyMember],
        *,
        seed: int,
        worker_rank: int = 0,
        world_size: int = 1,
        exhaustion: str = "error",
        allow_manifest_mismatch: bool = False,
        allow_heterogeneous_sidecars: bool = False,
    ) -> None:
        self._loaders: list[Any] = []
        try:
            if not members:
                raise ValueError("MixedFamilyLoader needs at least one family")
            if exhaustion not in EXHAUSTION_POLICIES:
                raise ValueError(f"exhaustion must be one of {EXHAUSTION_POLICIES}, got {exhaustion!r}")
            if int(seed) < 0:
                raise ValueError(f"seed must be >= 0, got {seed}")
            names = [m.name for m in members]
            if len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
                raise ValueError(f"family names must be unique non-empty strings, got {names}")
            weights = [_check_weight(m.name, m.weight) for m in members]
            check_same_tokenizer({m.name: m.tokenizer_sha256 for m in members})
            first = members[0].loader
            for m in members:
                ld = m.loader
                geometry = (ld.batch_size, ld.seq_len, ld.worker_rank, ld.world_size)
                want = (first.batch_size, first.seq_len, int(worker_rank), int(world_size))
                if geometry != want:
                    raise ValueError(
                        f"family {m.name!r} loader has (batch_size, seq_len, rank, world)={geometry}, expected {want}"
                    )
                if not allow_heterogeneous_sidecars and tuple(ld.sidecar_names) != tuple(first.sidecar_names):
                    raise ValueError(
                        f"family {m.name!r} has sidecars {tuple(ld.sidecar_names)} but {members[0].name!r} has "
                        f"{tuple(first.sidecar_names)}: every family must serve the same sidecars"
                    )
                if _needs_doc_opener(ld):
                    openers = {(mm.name, int(mm.loader.bos_id)) for mm in members if _needs_doc_opener(mm.loader)}
                    if len({b for _, b in openers}) > 1:
                        raise ValueError(
                            f"families disagree on the document-start id that doc_shuffle / FIM / pack_mode rely on: "
                            f"{sorted(openers)}"
                        )
                want_wrap = exhaustion == "wrap"
                if bool(ld.allow_epochs) != want_wrap:
                    raise ValueError(
                        f"family {m.name!r} loader has allow_epochs={ld.allow_epochs} but exhaustion={exhaustion!r} "
                        f"needs allow_epochs={want_wrap}"
                    )
        except BaseException:
            for m in members:
                _close_quietly(m.loader)
            raise
        self.names: tuple[str, ...] = tuple(names)
        self.weights: tuple[float, ...] = tuple(weights)
        total = math.fsum(weights)
        self.probs: tuple[float, ...] = tuple(w / total for w in weights)
        cum = np.cumsum(np.asarray(self.probs, dtype=np.float64))
        cum[-1] = 1.0  # a draw in [0, 1) always lands on a family despite rounding
        self._cum = cum
        self._loaders = [m.loader for m in members]
        self.tokenizer_sha256 = check_same_tokenizer({m.name: m.tokenizer_sha256 for m in members})
        self.seed = int(seed)
        self.worker_rank = int(worker_rank)
        self.world_size = int(world_size)
        self.exhaustion = exhaustion
        self.manifest_sha256: tuple[str | None, ...] = tuple(m.manifest_sha256 for m in members)
        self.allow_manifest_mismatch = bool(allow_manifest_mismatch)
        self.allow_heterogeneous_sidecars = bool(allow_heterogeneous_sidecars)
        self._call_index = 0
        self._batches: list[int] = [0] * len(self._loaders)
        self._tokens: list[int] = [0] * len(self._loaders)

    @property
    def _rocm_varlen_bos_id(self) -> int | None:
        return getattr(self._loaders[0], "_rocm_varlen_bos_id", None) if self._loaders else None

    @_rocm_varlen_bos_id.setter
    def _rocm_varlen_bos_id(self, value: int | None) -> None:
        for ld in self._loaders:
            ld._rocm_varlen_bos_id = value

    # -- selection ---------------------------------------------------------------------------------------------

    def family_for_call(self, call_index: int) -> int:
        """Index of the family that serves call number ``call_index`` (a pure function of seed, rank, index)."""
        rng = np.random.default_rng([self.seed, self.worker_rank, int(call_index), _MIX_SALT])
        return int(np.searchsorted(self._cum, rng.random(), side="right"))

    # -- loader surface ----------------------------------------------------------------------------------------

    @property
    def batch_size(self) -> int:
        return int(self._loaders[0].batch_size)

    @property
    def seq_len(self) -> int:
        return int(self._loaders[0].seq_len)

    @property
    def call_index(self) -> int:
        return self._call_index

    @property
    def shard_len(self) -> int:
        return sum(int(ld.shard_len) for ld in self._loaders)

    @property
    def cursor(self) -> int:
        return sum(int(ld.cursor) for ld in self._loaders)

    @property
    def epoch(self) -> int:
        """Total epoch wraps over all families (0 until a ``wrap``-policy family starts its second epoch)."""
        return sum(int(ld.epoch) for ld in self._loaders)

    @property
    def tokens_yielded(self) -> int:
        return sum(self._tokens)

    @property
    def sidecar_names(self) -> tuple[str, ...]:
        if not self.allow_heterogeneous_sidecars:
            return tuple(self._loaders[0].sidecar_names)
        seen: list[str] = []
        for ld in self._loaders:
            for name in ld.sidecar_names:
                if name not in seen:
                    seen.append(name)
        return tuple(seen)

    def unread_tokens_estimate(self) -> int:
        """Tokens this loader can still serve before the first family runs dry, at the configured mix.

        ``min`` over families of (unread tokens of that family / its share of the mix). With the ``wrap`` policy
        nothing runs dry, so the estimate is only meaningful for ``error``.
        """
        best = math.inf
        for ld, p in zip(self._loaders, self.probs):
            unread = max(0, int(ld.shard_len) - int(ld.cursor))
            best = min(best, unread / p)
        return int(best)

    def set_shape(self, batch_size: int, seq_len: int) -> None:
        for ld in self._loaders:
            ld.set_shape(batch_size, seq_len)

    def next_batch(self, device: torch.device | str):
        """One batch from the family drawn for this call; same return shape as ``PinnedShardLoader.next_batch``.

        On ``EpochWrapError`` (``error`` policy) the call counter is not advanced and the error names the family.
        """
        idx = self.family_for_call(self._call_index)
        ld = self._loaders[idx]
        before = int(ld.tokens_yielded)
        try:
            out = ld.next_batch(device)
        except EpochWrapError as exc:
            raise EpochWrapError(
                f"family {self.names[idx]!r} ran out of data at mixed call {self._call_index}: {exc}"
            ) from exc
        self._call_index += 1
        self._batches[idx] += 1
        self._tokens[idx] += int(ld.tokens_yielded) - before
        return out

    def family_stats(self) -> dict[str, dict[str, Any]]:
        """Per family: weight, normalized share, batches and tokens served, realized token share, epoch wraps."""
        total_tokens = sum(self._tokens)
        stats: dict[str, dict[str, Any]] = {}
        for i, name in enumerate(self.names):
            stats[name] = {
                "weight": self.weights[i],
                "target_share": self.probs[i],
                "batches": self._batches[i],
                "tokens": self._tokens[i],
                "realized_share": (self._tokens[i] / total_tokens) if total_tokens else 0.0,
                "wraps": int(self._loaders[i].epoch),
            }
        return stats

    def format_mix(self) -> str:
        """One log line with the target and realized mix, e.g. ``code 0.60/0.58 (1200 tok), web 0.40/0.42 ...``."""
        parts = []
        for name, s in self.family_stats().items():
            wrap = f", {s['wraps']} wrap(s)" if s["wraps"] else ""
            parts.append(f"{name} {s['target_share']:.3f}/{s['realized_share']:.3f} ({s['tokens']:,} tok{wrap})")
        return "mix target/realized: " + ", ".join(parts)

    # -- state -------------------------------------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": _STATE_KIND,
            "format_version": _STATE_VERSION,
            "seed": self.seed,
            "worker_rank": self.worker_rank,
            "world_size": self.world_size,
            "exhaustion": self.exhaustion,
            "call_index": self._call_index,
            "names": list(self.names),
            "weights": [float(w) for w in self.weights],
            "manifest_sha256": list(self.manifest_sha256),
            "batches": list(self._batches),
            "tokens": list(self._tokens),
            "families": {name: ld.state_dict() for name, ld in zip(self.names, self._loaders)},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the call counter, the realized-mix counters and every sub-loader's state.

        Refuses a state from a different family set, weights (compared after normalizing, so ``[2, 1]`` equals
        ``[4, 2]``), seed, rank topology, exhaustion policy or family manifest: a changed mix is a new run. Every
        top-level field and counter is checked before anything is restored. The sub-loaders verify their own shard
        digests inside their ``load_state_dict`` (they cannot dry-run), so they are restored all-or-nothing: if one
        refuses, those already restored are put back to the state they had, and no counter changes. A missing key
        raises ``ValueError``, never ``KeyError``. ``allow_manifest_mismatch`` waives only the manifest digests.
        """
        if not isinstance(state, dict) or state.get("kind") != _STATE_KIND:
            raise ValueError("loader state is not a mixed-family state (was the run started with --data-families?)")
        if state.get("format_version") != _STATE_VERSION:
            raise ValueError(f"unsupported mixed-family state version {state.get('format_version')!r}")
        required = ["names", "weights", "seed", "worker_rank", "world_size", "exhaustion", "call_index", "batches", "tokens", "families"]
        if not self.allow_manifest_mismatch:
            required.append("manifest_sha256")
        absent = [k for k in required if k not in state]
        if absent:
            raise ValueError(f"mixed-family state is missing key(s) {absent}")
        for key, have in (
            ("names", list(self.names)),
            ("seed", self.seed),
            ("worker_rank", self.worker_rank),
            ("world_size", self.world_size),
            ("exhaustion", self.exhaustion),
        ):
            if state[key] != have:
                raise ValueError(f"mixed-family {key} mismatch on loader restore: checkpoint={state[key]!r}, current={have!r}")
        saved_weights = state["weights"]
        try:
            saved_probs = (
                _normalize([_check_weight(n, w) for n, w in zip(self.names, saved_weights)])
                if len(saved_weights) == len(self.names)
                else None
            )
        except (TypeError, ValueError):
            saved_probs = None
        if saved_probs is None or not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(saved_probs, self.probs)):
            raise ValueError(
                f"mixed-family weights mismatch on loader restore: checkpoint={saved_weights!r}, current={list(self.weights)!r} "
                f"(compared after normalizing)"
            )
        if not self.allow_manifest_mismatch and not isinstance(state["manifest_sha256"], list):
            raise ValueError(f"mixed-family manifest_sha256 must be a list, got {type(state['manifest_sha256']).__name__}")
        if not self.allow_manifest_mismatch and state["manifest_sha256"] != list(self.manifest_sha256):
            diff = [
                f"{n}: checkpoint={a}, current={b}"
                for n, a, b in zip(self.names, state["manifest_sha256"], self.manifest_sha256)
                if a != b
            ]
            raise ValueError(
                f"mixed-family manifest_sha256 mismatch on loader restore ({'; '.join(diff) or 'different family count'}): "
                f"a family's manifest changed since the state was written (--allow-resume-mismatch to continue anyway)"
            )
        n = len(self._loaders)
        try:
            call_index = int(state["call_index"])
            batches = [int(v) for v in state["batches"]]
            tokens = [int(v) for v in state["tokens"]]
        except (TypeError, ValueError):
            raise ValueError("mixed-family state has invalid counters") from None
        if call_index < 0 or len(batches) != n or len(tokens) != n or min(batches + tokens) < 0:
            raise ValueError("mixed-family state has invalid counters")
        subs = state["families"]
        if not isinstance(subs, dict) or set(subs) != set(self.names):
            raise ValueError(f"mixed-family state lists families {sorted(subs) if isinstance(subs, dict) else subs!r}")
        if not all(isinstance(subs[name], dict) for name in self.names):
            raise ValueError("mixed-family state has a family state that is not a dict")
        saved_manifests = state.get("manifest_sha256")
        previous = [ld.state_dict() for ld in self._loaders]
        restored = 0
        try:
            for idx, (name, ld) in enumerate(zip(self.names, self._loaders)):
                if (
                    self.allow_manifest_mismatch
                    and isinstance(saved_manifests, list)
                    and idx < len(saved_manifests)
                    and saved_manifests[idx] != self.manifest_sha256[idx]
                ):
                    restored += 1
                    continue
                ld.load_state_dict(subs[name])
                restored += 1
        except BaseException:
            for ld, old in zip(self._loaders[:restored], previous[:restored]):
                ld.load_state_dict(old)
            raise
        self._call_index = call_index
        self._batches = batches
        self._tokens = tokens

    # -- lifetime ----------------------------------------------------------------------------------------------

    def close(self) -> None:
        for ld in self._loaders:
            _close_quietly(ld)

    def __enter__(self) -> "MixedFamilyLoader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _needs_doc_opener(loader: Any) -> bool:
    """True when the loader splits documents at its ``bos_id`` (doc_shuffle, FIM or best-fit packing)."""
    return bool(
        getattr(loader, "doc_shuffle", False)
        or float(getattr(loader, "fim_rate", 0.0)) > 0.0
        or getattr(loader, "pack_mode", "concat") == "best_fit"
    )


def _close_quietly(loader: Any) -> None:
    close = getattr(loader, "close", None)
    if close is not None:
        try:
            close()
        except Exception:
            pass
