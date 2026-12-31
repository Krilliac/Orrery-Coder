"""Per-family overfitting control and best-checkpoint selection for ``train_lm``.

Default is off: a run that does not pass the new flags trains, evaluates, resumes and writes receipts
exactly as before. When enabled, each held-out evaluation updates a patience counter per family from
that family's ``family_val_loss``. After ``patience`` consecutive evals above the family's best, the
configured action runs: cap further wraps, down-weight or drop the family from the training mix, or
stop the run.

Validation scoring stays on the original mix weights so ``val_loss_contract`` remains pinned. Only
the training mix changes.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

OVERFIT_ACTIONS = ("cap", "downweight", "drop", "stop")
BEST_METRICS = ("combined", "family_weighted")
_STATE_KIND = "family_overfit"
_STATE_VERSION = 1


def _finite_loss(value: Any, family: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"family {family!r}: val_loss must be a number, got {value!r}")
    loss = float(value)
    if not math.isfinite(loss):
        raise ValueError(f"family {family!r}: val_loss must be finite, got {value!r}")
    return loss


def parse_family_weight_map(raw: str | Mapping[str, Any] | None, names: Sequence[str]) -> dict[str, float] | None:
    """Parse ``--best-checkpoint-family-weights``: a JSON object of family -> positive weight."""
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--best-checkpoint-family-weights is not valid JSON: {exc}") from None
    else:
        parsed = dict(raw)
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("--best-checkpoint-family-weights must be a non-empty JSON object of family -> weight")
    unknown = sorted(set(parsed) - set(names))
    missing = sorted(set(names) - set(parsed))
    if unknown or missing:
        raise ValueError(
            f"--best-checkpoint-family-weights must name every family "
            f"(missing {missing}, unexpected {unknown})"
        )
    out: dict[str, float] = {}
    for name in names:
        weight = parsed[name]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"family {name!r}: best-checkpoint weight must be a number, got {weight!r}")
        value = float(weight)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"family {name!r}: best-checkpoint weight must be finite and > 0, got {weight!r}")
        out[name] = value
    return out


def selection_metric(
    val_res: Mapping[str, Any],
    *,
    metric: str,
    family_weights: Mapping[str, float] | None = None,
) -> float:
    """The scalar a best-checkpoint decision minimises (lower is better)."""
    if metric not in BEST_METRICS:
        raise ValueError(f"best-checkpoint metric must be one of {BEST_METRICS}, got {metric!r}")
    if metric == "combined":
        if "val_loss" not in val_res:
            raise ValueError("combined best-checkpoint metric needs val_loss")
        return _finite_loss(val_res["val_loss"], "combined")
    per = val_res.get("family_val_loss")
    if not isinstance(per, Mapping) or not per:
        raise ValueError("family_weighted best-checkpoint metric needs family_val_loss")
    names = list(per)
    weights = dict(family_weights) if family_weights is not None else {name: 1.0 for name in names}
    missing = [name for name in names if name not in weights]
    if missing:
        raise ValueError(f"family_weighted metric is missing weights for {missing}")
    total_w = math.fsum(weights[name] for name in names)
    if total_w <= 0.0:
        raise ValueError("family_weighted metric weights must sum to > 0")
    return math.fsum(weights[name] * _finite_loss(per[name]["val_loss"], name) for name in names) / total_w


@dataclass
class FamilyTrack:
    best_val: float | None = None
    best_step: int | None = None
    bad_evals: int = 0
    triggered: bool = False
    trigger_step: int | None = None
    action_taken: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "best_val": self.best_val,
            "best_step": self.best_step,
            "bad_evals": self.bad_evals,
            "triggered": self.triggered,
            "trigger_step": self.trigger_step,
            "action_taken": self.action_taken,
        }


@dataclass
class FamilyOverfitController:
    """Patience tracker over per-family held-out loss. ``patience <= 0`` disables triggering."""

    patience: int = 0
    action: str = "drop"
    downweight: float = 0.5
    min_delta: float = 0.0
    families: dict[str, FamilyTrack] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    last_observed_step: int | None = None
    stop_requested: bool = False

    def __post_init__(self) -> None:
        if self.action not in OVERFIT_ACTIONS:
            raise ValueError(f"family overfit action must be one of {OVERFIT_ACTIONS}, got {self.action!r}")
        if int(self.patience) < 0:
            raise ValueError(f"family overfit patience must be >= 0, got {self.patience}")
        if not math.isfinite(self.downweight) or not (0.0 < float(self.downweight) < 1.0):
            raise ValueError(f"family overfit downweight must be in (0, 1), got {self.downweight!r}")
        if not math.isfinite(self.min_delta) or float(self.min_delta) < 0.0:
            raise ValueError(f"family overfit min-delta must be >= 0, got {self.min_delta!r}")
        self.patience = int(self.patience)
        self.downweight = float(self.downweight)
        self.min_delta = float(self.min_delta)

    @property
    def enabled(self) -> bool:
        return self.patience > 0

    def observe(self, step: int, family_val_loss: Mapping[str, Mapping[str, Any]] | None) -> list[dict[str, Any]]:
        """Update patience from one evaluation. Returns the trigger events produced by this eval."""
        if not self.enabled or not family_val_loss:
            return []
        step = int(step)
        if self.last_observed_step is not None and step <= self.last_observed_step:
            return []
        fired: list[dict[str, Any]] = []
        for name, payload in family_val_loss.items():
            track = self.families.setdefault(name, FamilyTrack())
            loss = _finite_loss(payload["val_loss"], name)
            if track.best_val is None or loss < track.best_val - self.min_delta:
                track.best_val = loss
                track.best_step = step
                track.bad_evals = 0
                continue
            if loss > track.best_val + self.min_delta:
                track.bad_evals += 1
            else:
                track.bad_evals = 0
            if track.triggered or track.bad_evals < self.patience:
                continue
            track.triggered = True
            track.trigger_step = step
            track.action_taken = self.action
            event = {
                "family": name,
                "step": step,
                "action": self.action,
                "best_val": track.best_val,
                "best_step": track.best_step,
                "val_loss": loss,
                "bad_evals": track.bad_evals,
                "patience": self.patience,
            }
            fired.append(event)
            self.events.append(event)
            if self.action == "stop":
                self.stop_requested = True
        self.last_observed_step = step
        return fired

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": _STATE_KIND,
            "format_version": _STATE_VERSION,
            "patience": self.patience,
            "action": self.action,
            "downweight": self.downweight,
            "min_delta": self.min_delta,
            "last_observed_step": self.last_observed_step,
            "stop_requested": self.stop_requested,
            "families": {name: track.as_dict() for name, track in self.families.items()},
            "events": list(self.events),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or state.get("kind") != _STATE_KIND:
            raise ValueError("family overfit state is missing or has the wrong kind")
        if state.get("format_version") != _STATE_VERSION:
            raise ValueError(f"unsupported family overfit state version {state.get('format_version')!r}")
        if int(state["patience"]) != self.patience or state["action"] != self.action:
            raise ValueError(
                f"family overfit settings mismatch on resume: checkpoint patience={state['patience']!r} "
                f"action={state['action']!r}, current patience={self.patience!r} action={self.action!r}"
            )
        self.downweight = float(state.get("downweight", self.downweight))
        self.min_delta = float(state.get("min_delta", self.min_delta))
        self.last_observed_step = None if state.get("last_observed_step") is None else int(state["last_observed_step"])
        self.stop_requested = bool(state.get("stop_requested", False))
        families = state.get("families") or {}
        if not isinstance(families, Mapping):
            raise ValueError("family overfit state families must be an object")
        self.families = {}
        for name, payload in families.items():
            if not isinstance(payload, Mapping):
                raise ValueError(f"family overfit state for {name!r} must be an object")
            self.families[str(name)] = FamilyTrack(
                best_val=None if payload.get("best_val") is None else float(payload["best_val"]),
                best_step=None if payload.get("best_step") is None else int(payload["best_step"]),
                bad_evals=int(payload.get("bad_evals", 0)),
                triggered=bool(payload.get("triggered", False)),
                trigger_step=None if payload.get("trigger_step") is None else int(payload["trigger_step"]),
                action_taken=payload.get("action_taken"),
            )
        events = state.get("events") or []
        if not isinstance(events, list):
            raise ValueError("family overfit state events must be a list")
        self.events = [dict(event) for event in events]

    def receipt(self, live_weights: Mapping[str, float] | None = None, wraps: Mapping[str, int] | None = None) -> dict[str, Any]:
        families = {}
        for name, track in self.families.items():
            row = track.as_dict()
            if live_weights is not None and name in live_weights:
                row["live_weight"] = float(live_weights[name])
            if wraps is not None and name in wraps:
                row["wraps"] = int(wraps[name])
            families[name] = row
        return {
            "enabled": self.enabled,
            "patience": self.patience,
            "action": self.action,
            "downweight": self.downweight,
            "min_delta": self.min_delta,
            "stop_requested": self.stop_requested,
            "last_observed_step": self.last_observed_step,
            "families": families,
            "events": list(self.events),
        }


@dataclass
class BestCheckpointTracker:
    """Keeps the lowest selection metric seen so far. Disk holds only the current best export."""

    enabled: bool = False
    metric: str = "combined"
    family_weights: dict[str, float] | None = None
    best_value: float | None = None
    best_step: int | None = None
    path: str | None = None

    def __post_init__(self) -> None:
        if self.metric not in BEST_METRICS:
            raise ValueError(f"best-checkpoint metric must be one of {BEST_METRICS}, got {self.metric!r}")

    def consider(self, step: int, val_res: Mapping[str, Any]) -> tuple[bool, float]:
        value = selection_metric(val_res, metric=self.metric, family_weights=self.family_weights)
        improved = self.best_value is None or value < self.best_value
        if improved:
            self.best_value = value
            self.best_step = int(step)
        return improved, value

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "best_checkpoint",
            "format_version": 1,
            "enabled": self.enabled,
            "metric": self.metric,
            "family_weights": None if self.family_weights is None else dict(self.family_weights),
            "best_value": self.best_value,
            "best_step": self.best_step,
            "path": self.path,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or state.get("kind") != "best_checkpoint":
            raise ValueError("best-checkpoint state is missing or has the wrong kind")
        if state.get("metric") != self.metric:
            raise ValueError(
                f"best-checkpoint metric mismatch on resume: checkpoint={state.get('metric')!r}, current={self.metric!r}"
            )
        self.best_value = None if state.get("best_value") is None else float(state["best_value"])
        self.best_step = None if state.get("best_step") is None else int(state["best_step"])
        self.path = state.get("path")
        saved_weights = state.get("family_weights")
        if saved_weights is not None:
            self.family_weights = {str(k): float(v) for k, v in dict(saved_weights).items()}

    def receipt(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "metric": self.metric,
            "family_weights": None if self.family_weights is None else dict(self.family_weights),
            "best_value": self.best_value,
            "best_step": self.best_step,
            "path": self.path,
        }
