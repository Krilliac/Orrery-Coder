"""Wave 4 formal verification packs. Keep the E24 streaming engine alongside this file."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from dataclasses import replace
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

if __package__:
    from .build_e24_algorithms_packs import (
        Family, PERMISSIVE, Source, check_content, cli, parse, read_small_json,
    )
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from build_e24_algorithms_packs import (
        Family, PERMISSIVE, Source, check_content, cli, parse, read_small_json,
    )

SOURCES = {
    "mathlib4": Source(
        "leanprover-community/mathlib4", "b7808c32e98265187e4a9da8ff7380cebbf94efc",
        "Apache-2.0", "LICENSE", r"Mathlib/(?!.*\btest/).+\.lean",
    ),
    "lean4": Source(
        "leanprover/lean4", "6dbc49f1acc18c461dc4500871ba6b9cd4a9b89f",
        "Apache-2.0", "LICENSE", r"(?:src/(?!lake/tests/).+\.lean|doc/.+\.md)",
    ),
    "tla_modules": Source(
        "tlaplus/CommunityModules", "1208ecff78e617762ca5d85d2bcdd75a06cc7a13",
        "MIT", "LICENSE", r".+\.(?:tla|md)",
    ),
    "z3": Source(
        "Z3Prover/z3", "0cf6503b3b6f5a6121393dad3916d9b93596eda1",
        "MIT", "LICENSE.txt", r"(?:src/.+\.(?:cpp|h)|doc/.+\.md)",
    ),
}
FAMILIES = {
    "e25_lean4_proofs": Family(
        350000, ("mathlib4", "lean4"),
        ("theorem", "lemma", "by\n", "def "), "lean4",
    ),
    "e25_type_theory": Family(
        250000, ("mathlib4", "lean4"),
        ("inductive", "instance", "universe", "type theory"), "type_theory",
    ),
    "e25_tla_specs": Family(
        200000, ("tla_modules",),
        ("invariant", "variable", "next ==", "module"), "tla+",
    ),
    "e25_smt_proofs": Family(
        200000, ("z3",),
        ("smt", "solver", "unsat", "theorem"), "z3",
    ),
}


def reviewed_pin(path, pattern, terms):
    """No default Coq repository rights are inferred from language or file extension."""
    pin = parse(read_small_json(path, 8192))
    if (
        set(pin) != {"repo", "revision", "license", "license_file", "notice_sha256"}
        or not all(isinstance(v, str) for v in pin.values())
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,38}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}", pin["repo"])
        or pin["repo"].casefold() in {s.repo.casefold() for s in SOURCES.values()}
        or not re.fullmatch("[0-9a-f]{40}", pin["revision"])
        or not re.fullmatch("[0-9a-f]{64}", pin["notice_sha256"])
        or not re.fullmatch(
            r"(?:LICENSE|LICENCE|COPYING)(?:[.-][A-Za-z0-9_-]+)*",
            pin["license_file"],
            re.I,
        )
        or pin["license"] not in PERMISSIVE
    ):
        raise ValueError("invalid reviewed source pin")
    for value in pin.values():
        check_content(value, pin["license"])
    return Source(**pin, path_pattern=pattern, terms=terms)


class ProofPins:
    @staticmethod
    def add_arguments(parser):
        parser.add_argument(
            "--coq-pin", metavar="JSON",
            help="reviewed Coq .v source for e25_type_theory (source_id coq)",
        )
        parser.add_argument(
            "--z3-pin", metavar="JSON",
            help="reviewed Z3 .smt2/.py source for e25_smt_proofs (source_id z3_examples)",
        )

    @staticmethod
    def configure(args):
        sources, families = SOURCES.copy(), FAMILIES.copy()
        if args.coq_pin:
            sources["coq"] = reviewed_pin(
                args.coq_pin,
                r".+\.v",
                ("inductive ", "theorem ", "lemma ", "definition ", "proof.", "fixpoint ", "qed."),
            )
            fam = families["e25_type_theory"]
            families["e25_type_theory"] = replace(fam, sources=fam.sources + ("coq",))
        if args.z3_pin:
            sources["z3_examples"] = reviewed_pin(
                args.z3_pin,
                r".+\.(?:smt2|py)",
                ("import z3", "from z3", "(check-sat", "(set-logic", "(get-proof"),
            )
            fam = families["e25_smt_proofs"]
            families["e25_smt_proofs"] = replace(fam, sources=fam.sources + ("z3_examples",))
        return sources, families


def main(argv=None):
    return cli(argv, "E25", SOURCES, FAMILIES, ProofPins)


if __name__ == "__main__":
    raise SystemExit(main())
