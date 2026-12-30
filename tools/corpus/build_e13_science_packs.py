"""Stream reviewed hard-science and engineering documents into E13 family packs."""

from __future__ import annotations

from pathlib import Path
import sys

if __package__:
    from .corpus_pack_common import require, run_packer
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from corpus_pack_common import require, run_packer


FAMILIES = (
    "e13_physics",
    "e13_chemistry",
    "e13_biology",
    "e13_ee_dsp",
    "e13_scientific_computing",
)


def validate_record(row: dict) -> None:
    require(row["license"] in {"CC-BY-4.0", "CC0-1.0"}, "science_text_license_not_permitted")
    require(not ({"context", "schema", "schema_sha256", "evidence"} & row.keys()),
            "unexpected_science_pair_field")


def main(argv: list[str] | None = None) -> int:
    return run_packer(expert="E13", families=FAMILIES, validator=validate_record, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
