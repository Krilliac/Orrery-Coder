#!/usr/bin/env python3
"""Stream admitted E21 testing, QA and debugging records into corpus packs.

The family selection follows the Wave-3 E21 recipe. Repository-level licenses
identify candidates; the shared packer requires pinned provenance and reviewed
file-level license evidence before admitting any record.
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
        "id": "pytest-dev/pytest",
        "license": "MIT",
        "include_globs": ["src/**", "doc/en/**"],
    },
    {
        "id": "google/googletest",
        "license": "BSD-3-Clause",
        "include_globs": [
            "googletest/include/**",
            "googletest/src/**",
            "googlemock/include/**",
            "googlemock/src/**",
            "docs/**",
        ],
    },
    {
        "id": "google/oss-fuzz",
        "license": "Apache-2.0",
        "include_globs": ["docs/**", "infra/**"],
    },
    {
        "id": "leanovate/gopter",
        "license": "MIT",
        "include_globs": ["*.go", "gen/**", "prop/**"],
        "exclude_globs": ["*_test.go", "**/*_test.go"],
    },
)


def main(argv: list[str] | None = None) -> int:
    """Run the shared CPU-only streaming admission and packing CLI."""
    return run_cli(
        expert="E21",
        families=FAMILIES,
        description="Build streaming E21 Testing/QA/Debugging corpus packs.",
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
