#!/usr/bin/env python3
"""Stream E20 database and storage candidate rows through corpus admission checks.

The source-family allowlists follow the Wave-3 E20 recipe. Repository terms
alone do not admit a file: the shared CLI also requires pinned provenance and
reviewed file-license evidence for each candidate row.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

if __package__:
    from .corpus_pack_e19_e21 import run_cli
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from corpus_pack_e19_e21 import run_cli


FAMILIES = (
    {
        "id": "duckdb/duckdb",
        "license": "MIT",
        "include_globs": ["src/**", "tools/**"],
    },
    {
        "id": "apache/kafka",
        "license": "Apache-2.0",
        "include_globs": [
            "clients/src/main/**",
            "core/src/main/**",
            "storage/src/main/**",
            "docs/**",
        ],
    },
    {
        "id": "apache/datafusion",
        "license": "Apache-2.0",
        "include_globs": ["datafusion/**", "docs/source/**"],
    },
    {
        "id": "apache/spark",
        "license": "Apache-2.0",
        "include_globs": [
            "sql/core/src/main/**",
            "sql/catalyst/src/main/**",
            "streaming/src/main/**",
        ],
    },
)


def main(argv: list[str] | None = None) -> int:
    """Run the shared streaming packer with the E20 admission allowlists."""
    return run_cli(
        expert="E20",
        families=FAMILIES,
        description="Build streaming E20 database and storage corpus packs.",
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
