"""Row, verdicts, gate protocol, gate chain, counters and the anomaly rule.

Ownership: a ``Row`` is owned by the single thread running the chain; gates may mutate ``row.text``, ``row.tags``
and ``row.licence_meta`` (documented per gate). ``GateCounters`` is owned by the run driver and only touched from
the thread that commits units.
"""
from __future__ import annotations

import enum
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Mapping, Optional

from . import GATE_IDS, RUN_ORDER, gate_bit


class Verdict(enum.IntEnum):
    KEEP = 0
    QUARANTINE = 1
    DROP = 2


@dataclass(frozen=True)
class GateResult:
    gate: str
    verdict: Verdict
    reason: Optional[str] = None
    detail: Optional[Mapping[str, Any]] = None
    evaluated: bool = True  # False: the gate had nothing to judge (for example no text yet); pass bit stays clear


@dataclass(frozen=True)
class DateEvidence:
    kind: str
    value: Optional[datetime]
    provable_upper_bound: bool
    origin: str


@dataclass
class Row:
    row_id: str
    source: str
    config: Optional[str] = None
    lang: Optional[str] = None
    path: str = ""
    repo: Optional[str] = None
    text: Optional[str] = None
    raw_k1: Optional[bytes] = None
    upstream: dict[str, Any] = field(default_factory=dict)
    licence_meta: dict[str, Any] = field(default_factory=dict)
    date_evidence: list[DateEvidence] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)
    canary: Optional[str] = None
    utf8_bytes_meta: Optional[int] = None

    def text_bytes(self) -> int:
        if self.text is not None:
            return len(self.text.encode("utf-8", "surrogatepass"))
        return int(self.utf8_bytes_meta or 0)


@dataclass
class RunContext:
    """Everything a gate may need; unset members mean "not configured" and gates must handle None."""
    spec: Any = None
    seed: int = 1337
    licence_policy: Any = None
    language_policy: Any = None
    date_resolver: Any = None
    parsers: Any = None
    v4_index: Any = None
    heldout: Any = None
    decon: Any = None
    fetcher: Any = None
    run_k2: dict[bytes, str] = field(default_factory=dict)
    prior_k2: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


class Gate:
    """Base class. Subclasses set ``id`` (one of ``GATE_IDS``), ``version`` and ``phase``."""

    id: str = ""
    version: str = "1"
    phase: Literal["A", "B", "C"] = "A"

    @property
    def bit(self) -> int:
        return gate_bit(self.id)

    def check(self, row: Row, ctx: RunContext) -> GateResult:  # pragma: no cover - interface
        raise NotImplementedError

    def keep(self, **detail: Any) -> GateResult:
        return GateResult(self.id, Verdict.KEEP, None, detail or None)

    def skip(self, reason: str = "not_applicable") -> GateResult:
        return GateResult(self.id, Verdict.KEEP, reason, None, evaluated=False)

    def drop(self, reason: str, **detail: Any) -> GateResult:
        return GateResult(self.id, Verdict.DROP, reason, detail or None)

    def quarantine(self, reason: str, **detail: Any) -> GateResult:
        return GateResult(self.id, Verdict.QUARANTINE, reason, detail or None)


@dataclass
class RowOutcome:
    verdict: Verdict
    reason: Optional[str]
    gate: Optional[str]
    results: list[GateResult]
    gates_evaluated: int
    pass_bits: int
    all_reasons: list[tuple[str, Verdict, str]]

    @property
    def kept(self) -> bool:
        return self.verdict is Verdict.KEEP


class GateChain:
    """Runs gates in ``RUN_ORDER`` (bit numbers stay those of ``GATE_IDS``).

    ``first_fail`` (production): stops at the first DROP; a QUARANTINE does not stop the chain, later gates still
    run (a quarantined row is measured and may still be dropped by a later gate).
    ``all`` (audit): evaluates every gate and returns the full pass bitmask and every reason.
    """

    def __init__(self, gates: list[Gate]):
        seen: set[str] = set()
        for g in gates:
            if g.id not in GATE_IDS:
                raise ValueError(f"unknown gate id {g.id!r}")
            if g.id in seen:
                raise ValueError(f"duplicate gate {g.id!r}")
            seen.add(g.id)
        self.gates = sorted(gates, key=lambda g: RUN_ORDER.index(g.id))

    def run(self, row: Row, ctx: RunContext, mode: Literal["first_fail", "all"] = "first_fail") -> RowOutcome:
        results: list[GateResult] = []
        evaluated = 0
        passed = 0
        reasons: list[tuple[str, Verdict, str]] = []
        for g in self.gates:
            res = g.check(row, ctx)
            results.append(res)
            if res.evaluated:
                evaluated |= 1 << g.bit
                if res.verdict is Verdict.KEEP:
                    passed |= 1 << g.bit
            if res.verdict is not Verdict.KEEP:
                reasons.append((res.gate, res.verdict, res.reason or ""))
                if res.verdict is Verdict.DROP and mode == "first_fail":
                    break
        verdict, reason, gate_id = Verdict.KEEP, None, None
        for want in (Verdict.DROP, Verdict.QUARANTINE):
            hit = next((r for r in results if r.verdict is want), None)
            if hit is not None:
                verdict, reason, gate_id = want, hit.reason, hit.gate
                break
        if verdict is not Verdict.KEEP:
            # A row that is not admitted must not shadow a later admissible copy: release the in-run K2 it registered.
            k2h = row.upstream.get("k2")
            if k2h:
                digest = bytes.fromhex(k2h)
                if ctx.run_k2.get(digest) == row.row_id:
                    del ctx.run_k2[digest]
        return RowOutcome(verdict, reason, gate_id, results, evaluated, passed, reasons)


@dataclass
class _GateStat:
    seen: int = 0
    passed: int = 0
    quarantined: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    dropped: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    dropped_bytes: int = 0
    would_fail: int = 0  # audit mode: evaluated and failed, even when an earlier gate already dropped the row


def _key(gate: str, reason: Optional[str]) -> str:
    r = reason or ""
    return r if r.startswith(gate + ":") else f"{gate}:{r}"


class GateCounters:
    """Per (source, lang, gate) counters plus per-(source, lang) row totals."""

    def __init__(self) -> None:
        self.gates: dict[tuple[str, str, str], _GateStat] = {}
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    def _row(self, source: str, lang: str) -> dict[str, Any]:
        return self.rows.setdefault((source, lang), {
            "rows_in": 0, "kept": 0, "quarantined": defaultdict(int), "dropped": defaultdict(int),
            "kept_bytes": 0, "quarantined_bytes": 0, "dropped_bytes": 0})

    def _gate(self, source: str, lang: str, gate: str) -> _GateStat:
        return self.gates.setdefault((source, lang, gate), _GateStat())

    def record(self, row: Row, outcome: RowOutcome, mode: str) -> None:
        lang = row.lang or "_unknown"
        nbytes = row.text_bytes()
        tot = self._row(row.source, lang)
        tot["rows_in"] += 1
        for res in outcome.results:
            if not res.evaluated:
                continue
            st = self._gate(row.source, lang, res.gate)
            st.seen += 1
            if res.verdict is Verdict.KEEP:
                st.passed += 1
            elif res.verdict is Verdict.QUARANTINE:
                st.quarantined[res.reason or ""] += 1
                st.would_fail += 1
            else:
                st.would_fail += 1
                # first-fail: only the deciding gate books the drop; audit: the deciding gate too, others only
                # count under would_fail so the sum of drops equals rows dropped.
                if res.gate == outcome.gate and res.reason == outcome.reason:
                    st.dropped[res.reason or ""] += 1
                    st.dropped_bytes += nbytes
        if outcome.verdict is Verdict.KEEP:
            tot["kept"] += 1
            tot["kept_bytes"] += nbytes
        elif outcome.verdict is Verdict.QUARANTINE:
            tot["quarantined"][_key(outcome.gate or "", outcome.reason)] += 1
            tot["quarantined_bytes"] += nbytes
        else:
            tot["dropped"][_key(outcome.gate or "", outcome.reason)] += 1
            tot["dropped_bytes"] += nbytes

    def reclassify_kept_as_dropped(self, source: str, lang: str, gate: str, reason: str, nbytes: int) -> None:
        """Phase B/C drop of a row that Phase A kept."""
        tot = self._row(source, lang)
        if tot["kept"] <= 0:
            raise ValueError("no kept row to reclassify")
        tot["kept"] -= 1
        tot["kept_bytes"] -= nbytes
        tot["dropped"][_key(gate, reason)] += 1
        tot["dropped_bytes"] += nbytes
        st = self._gate(source, lang, gate)
        st.seen += 1
        st.dropped[reason] += 1
        st.would_fail += 1
        st.dropped_bytes += nbytes

    def note_phase_b_seen(self, source: str, lang: str, gate: str, n: int = 1) -> None:
        st = self._gate(source, lang, gate)
        st.seen += n
        st.passed += n

    def invariant(self) -> None:
        for (source, lang), t in self.rows.items():
            total = t["kept"] + sum(t["quarantined"].values()) + sum(t["dropped"].values())
            if total != t["rows_in"]:
                raise AssertionError(
                    f"counter invariant broken for {source}/{lang}: kept+quarantined+dropped={total} "
                    f"!= rows_in={t['rows_in']}")

    def merge(self, other: "GateCounters") -> None:
        for key, o in other.rows.items():
            t = self._row(*key)
            for k in ("rows_in", "kept", "kept_bytes", "quarantined_bytes", "dropped_bytes"):
                t[k] += o[k]
            for k in ("quarantined", "dropped"):
                for r, n in o[k].items():
                    t[k][r] += n
        for key, o in other.gates.items():
            s = self._gate(*key)
            s.seen += o.seen
            s.passed += o.passed
            s.dropped_bytes += o.dropped_bytes
            s.would_fail += o.would_fail
            for r, n in o.quarantined.items():
                s.quarantined[r] += n
            for r, n in o.dropped.items():
                s.dropped[r] += n

    def to_json(self) -> dict[str, Any]:
        gates: dict[str, Any] = {}
        for (source, lang, gate), s in sorted(self.gates.items()):
            gates.setdefault(source, {}).setdefault(lang, {})[gate] = {
                "seen": s.seen, "passed": s.passed, "quarantined": dict(sorted(s.quarantined.items())),
                "dropped": dict(sorted(s.dropped.items())), "dropped_bytes": s.dropped_bytes,
                "would_fail": s.would_fail}
        rows: dict[str, Any] = {}
        for (source, lang), t in sorted(self.rows.items()):
            rows.setdefault(source, {})[lang] = {
                "rows_in": t["rows_in"], "kept": t["kept"], "kept_bytes": t["kept_bytes"],
                "quarantined": dict(sorted(t["quarantined"].items())), "quarantined_bytes": t["quarantined_bytes"],
                "dropped": dict(sorted(t["dropped"].items())), "dropped_bytes": t["dropped_bytes"]}
        return {"gates": gates, "rows": rows}

    @classmethod
    def from_json(cls, obj: Mapping[str, Any]) -> "GateCounters":
        c = cls()
        for source, langs in obj.get("rows", {}).items():
            for lang, t in langs.items():
                r = c._row(source, lang)
                for k in ("rows_in", "kept", "kept_bytes", "quarantined_bytes", "dropped_bytes"):
                    r[k] = int(t[k])
                for k in ("quarantined", "dropped"):
                    for reason, n in t[k].items():
                        r[k][reason] = int(n)
        for source, langs in obj.get("gates", {}).items():
            for lang, gates in langs.items():
                for gate, s in gates.items():
                    st = c._gate(source, lang, gate)
                    st.seen, st.passed = int(s["seen"]), int(s["passed"])
                    st.dropped_bytes, st.would_fail = int(s["dropped_bytes"]), int(s["would_fail"])
                    for reason, n in s["quarantined"].items():
                        st.quarantined[reason] = int(n)
                    for reason, n in s["dropped"].items():
                        st.dropped[reason] = int(n)
        return c

    def per_gate_totals(self, source: str) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for (src, _lang, gate), s in self.gates.items():
            if src != source:
                continue
            o = out.setdefault(gate, {"seen": 0, "passed": 0, "dropped": 0, "quarantined": 0, "would_fail": 0})
            o["seen"] += s.seen
            o["passed"] += s.passed
            o["dropped"] += sum(s.dropped.values())
            o["quarantined"] += sum(s.quarantined.values())
            o["would_fail"] += s.would_fail
        return out


def find_anomalies(counters: GateCounters, source: str, expected_zero: frozenset[str] | set[str],
                   active_gates: list[str], min_rows: int = 50) -> list[dict[str, Any]]:
    """Gates that dropped or quarantined 0% or 100% of the rows they saw (and are not listed as expected).

    Only gates that saw at least ``min_rows`` rows are judged: a 0% rate over a handful of rows says nothing.
    """
    totals = counters.per_gate_totals(source)
    out: list[dict[str, Any]] = []
    for g in active_gates:
        t = totals.get(g)
        if not t or t["seen"] < min_rows or g in expected_zero:
            continue
        bad = t["dropped"] + t["quarantined"]
        if bad == 0:
            out.append({"gate": g, "kind": "zero_drop", "seen": t["seen"]})
        elif bad >= t["seen"]:  # nothing passed: dropped, quarantined, or a mix of both
            kind = "full_drop" if t["dropped"] == t["seen"] else ("full_quarantine" if t["quarantined"] == t["seen"] else "full_no_pass")
            out.append({"gate": g, "kind": kind, "seen": t["seen"]})
    return out
