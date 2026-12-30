"""Stream reviewed creative prose and dialogue into E14 family packs."""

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
    "e14_fiction",
    "e14_dialogue",
    "e14_worldbuilding",
    "e14_style_tone",
    "e14_conversational_prose",
)


def validate_record(row: dict) -> None:
    require(row["license"] in {"CC-BY-4.0", "CC0-1.0"}, "creative_text_license_not_permitted")
    require(not ({"schema", "schema_sha256", "evidence"} & row.keys()),
            "unexpected_creative_schema_field")
    if row["family"] == "e14_style_tone":
        context = row.get("context")
        require(isinstance(context, str) and bool(context.strip()), "style_context_required")
        require(row["checks"].get("authored_pair_same_rights") is True,
                "style_pair_rights_review_required")
        require(row["text"].strip() not in context, "style_target_copied_in_context")
    else:
        require("context" not in row, "unexpected_creative_context")


def main(argv: list[str] | None = None) -> int:
    return run_packer(expert="E14", families=FAMILIES, validator=validate_record, argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())
