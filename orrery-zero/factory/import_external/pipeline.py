"""Gate chain assembly and run configuration."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from . import GATE_VERSION, GATE_IDS, RUN_ORDER
from .dates import DateGate
from .decon import DeconGate
from .dedup import ExactDedupGate, HeldoutOverlapGate, NearDupV4Gate, PrefetchDedupGate
from .framework import Gate, GateChain
from .hygiene import AiMarkerGate, ExerciseGate, HygieneGate, PathBlocklistGate, PlaceholderGate
from .intake import FetchVerifyDecodeGate, IntakeSchemaGate, MetaSizeGate
from .langscope import EnglishScopeGate, LanguageScopeGate
from .licence import FileLicenceGate, FileLicenceScanner, LicencePolicy, RowLicenceGate
from .oracle import OracleGate
from .parsing import ParseGate
from .provenance import config_sha256
from .minhash import MinHasher

CONFIG_DIR = Path(__file__).resolve().parent / "config"

LEETCODE_COPYRIGHT = (
    (r"著作权归领扣网络所有|leetcode\s{0,4}(?:\(c\)|©)?\s{0,4}copyright|copyright\s{0,4}(?:\(c\)|©)?\s{0,4}(?:\d{4}\s{0,4})?leetcode",
     "leetcode_copyright"),
)


@dataclass
class GateConfig:
    licence_policy: LicencePolicy
    language_policy: dict[str, Any]
    scanner: FileLicenceScanner
    disabled: frozenset[str] = frozenset()
    audit_all: bool = False
    near_dup_threshold: float = 0.75
    problem_cap: int = 3
    repo_cap_frac: float = 0.05

    @classmethod
    def load(cls, config_dir: Path = CONFIG_DIR, *, disabled: Iterable[str] = (), audit_all: bool = False,
             licence_policy: Optional[LicencePolicy] = None) -> "GateConfig":
        lp = licence_policy or LicencePolicy.from_config(config_dir / "licence_policy.json")
        lang = json.loads((config_dir / "language_policy.json").read_text(encoding="utf-8"))
        return cls(lp, lang, FileLicenceScanner(lp), frozenset(disabled), audit_all)

    def sha256(self) -> str:
        return config_sha256(GATE_VERSION, GATE_IDS, RUN_ORDER, self.language_policy, self.licence_policy.copyleft_disjunction,
                             sorted(self.licence_policy.exact.items()), MinHasher().params(), self.near_dup_threshold,
                             self.problem_cap, self.repo_cap_frac, sorted(self.disabled))


def build_gates(cfg: GateConfig, *, path_blocklist: tuple[tuple[str, str], ...] = ()) -> list[Gate]:
    gates: list[Gate] = [
        IntakeSchemaGate(), LanguageScopeGate(), PathBlocklistGate(path_blocklist), ExerciseGate(), RowLicenceGate(),
        DateGate(), MetaSizeGate(), PrefetchDedupGate(), FetchVerifyDecodeGate(), HygieneGate(),
        FileLicenceGate(cfg.scanner, extra_drop_markers=LEETCODE_COPYRIGHT), AiMarkerGate(),
        EnglishScopeGate.from_policy(cfg.language_policy), ParseGate(cfg.language_policy.get("parse", {}),
                                                                     cfg.language_policy.get("parse_default", "tag_only")),
        ExactDedupGate(), HeldoutOverlapGate(), NearDupV4Gate(cfg.near_dup_threshold), DeconGate(), PlaceholderGate(),
        OracleGate(),
    ]
    return [g for g in gates if g.id not in cfg.disabled]


def build_chain(cfg: GateConfig, **kw: Any) -> GateChain:
    return GateChain(build_gates(cfg, **kw))
