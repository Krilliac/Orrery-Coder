"""Stage-2 independent-oracle interface (interface only; nothing here executes code).

A model's own tests can only reject (``SelfTestFilter`` cannot return PASS). Admission needs evidence from a
source that is not the generator. In stage 1 ``OracleGate`` drops every model-generated row, and
``spec.load_source`` refuses a model-generated source unless an ``IndependentOracle`` is registered.
Execution would go through ``orrery.exec_isolation.backend_for("windows-sandbox"|"wsl")`` via ``SandboxRunner``.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from .framework import Gate, GateResult, Row, RunContext

FORBIDDEN_ORIGINS = frozenset({"same_row", "same_generator", "same_call", "model_judge", "llm_scorer",
                               "embedding_similarity"})


class EvidenceKind(enum.Enum):
    ORRERY_TESTS = "orrery_tests"
    HUMAN_REFERENCE_DIFFERENTIAL = "human_reference_differential"
    MULTI_HUMAN_SOLUTIONS = "multi_human_solutions"
    PROPERTY_METAMORPHIC = "property_metamorphic"
    CROSS_IMPLEMENTATION = "cross_implementation"
    TYPE_CHECKER = "type_checker"
    API_RESOLUTION = "api_resolution"


@dataclass(frozen=True)
class Evidence:
    kind: EvidenceKind
    origin: str  # "orrery-tests:<sha>", "v4:<sha1>", "human:<prov_id>"
    origin_provenance: Literal["human", "orrery", "tool"]
    artifact_sha256: str


@dataclass(frozen=True)
class CandidateUnit:
    prov_id: str
    lang: str
    code: str
    entry_points: tuple[str, ...]
    generator: str
    seed_ref: str | None
    self_tests: tuple[str, ...]  # model-written


class OracleVerdict(enum.Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NO_ORACLE = "NO_ORACLE"


@dataclass(frozen=True)
class OracleResult:
    verdict: OracleVerdict
    evidence: tuple[Evidence, ...] = ()
    coverage_line: float = 0.0
    coverage_branch: float = 0.0
    mutation_score: float = 0.0
    mutants: int = 0
    executed_asserts: int = 0
    sandbox_receipt: dict = field(default_factory=dict)  # backend, image sha, network="none"


class SandboxRunner(Protocol):
    """Wraps orrery.exec_isolation.backend_for(...): no network, no host mounts, CPU/RAM/time caps, stdin closed."""

    def run_self_tests(self, unit: "CandidateUnit") -> bool:
        """Run the unit's model-written tests in isolation; True when they all passed."""


class IndependentOracle(Protocol):
    name: str
    kinds: frozenset[EvidenceKind]

    def evaluate(self, unit: CandidateUnit, sandbox: SandboxRunner) -> OracleResult: ...


class SelfTestFilter:
    """The model's own tests: can only reject."""

    def run(self, unit: CandidateUnit, sandbox: SandboxRunner) -> Literal["FAIL", "NO_SIGNAL"]:
        if not unit.self_tests:
            return "NO_SIGNAL"
        return self.interpret(bool(sandbox.run_self_tests(unit)))

    @staticmethod
    def interpret(sandbox_passed: bool) -> Literal["FAIL", "NO_SIGNAL"]:
        """A passing self-test is no signal; only a failing one carries information."""
        return "NO_SIGNAL" if sandbox_passed else "FAIL"


def _attributable_to_generator(ev: Evidence, unit: CandidateUnit) -> bool:
    gen = unit.generator.lower()
    return bool(gen) and gen not in ("none",) and gen in ev.origin.lower()


def admit(unit: CandidateUnit, oracle_results: list[OracleResult], self_test: str) -> bool:
    """True only if every condition of the design holds; NO_ORACLE or anything missing -> False."""
    if self_test != "NO_SIGNAL":  # FAIL rejects; nothing else may admit
        return False
    if any(r.verdict is OracleVerdict.FAIL for r in oracle_results):
        return False
    for r in oracle_results:
        if r.verdict is not OracleVerdict.PASS:
            continue
        good = [e for e in r.evidence
                if e.origin.split(":", 1)[0] not in FORBIDDEN_ORIGINS and e.origin not in FORBIDDEN_ORIGINS
                and e.origin_provenance in ("human", "orrery", "tool") and not _attributable_to_generator(e, unit)]
        if not good:
            continue
        if min(r.coverage_line, r.coverage_branch) >= 0.80 and r.mutation_score >= 0.70 and r.mutants >= 10 \
                and r.executed_asserts >= 1:
            return True
    return False


class OracleGate(Gate):
    """Gate 19. Human rows: not applicable (bit set, pass). Model-generated rows: always dropped in stage 1."""
    id = "oracle"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if ctx.spec is not None and ctx.spec.model_generated:
            return self.drop("no_independent_oracle")
        return self.keep(applicable=False)
