"""Pack reviewed local JVM/enterprise sources into provenance-bearing JSONL.

Example: python build_e16_jvm_packs.py --source-root snapshots --manifest reviewed.jsonl --dry-run
The manifest supplies pinned revisions and reviewed file license receipts. No
network download or source execution occurs. Run with --help for CLI options.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

if __package__:
    from .corpus_pack_e16_e18 import run_cli
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from corpus_pack_e16_e18 import run_cli


EXCLUDE_GLOBS = [
    "**/vendor/**", "**/vendored/**", "**/third_party/**",
    "**/thirdparty/**", "**/third-party/**", "**/external/**",
    "**/generated/**", "**/assets/**", "**/weights/**",
    "**/checkpoints/**", "**/datasets/**", "**/testdata/**",
    "**/fixtures/**", "**/benchmarks/**", "**/HumanEval/**",
    "**/MBPP/**", "**/cryptanalysis/**", "**/attacks/**",
    "**/exploits/**", "**/test/**", "**/tests/**",
]

EXTENSIONS = {
    ".java", ".kt", ".kts", ".scala", ".sbt", ".groovy", ".gradle",
    ".xml", ".properties", ".md", ".rst", ".txt", ".adoc", ".yaml",
    ".yml", ".json", ".toml", ".conf", ".proto",
}

SOURCES = {
    "spring-projects/spring-framework": {
        "license": "Apache-2.0",
        "include_globs": [
            "spring-core/src/main/**", "spring-context/src/main/**",
            "spring-web/src/main/**", "framework-docs/**",
        ],
        "exclude_globs": EXCLUDE_GLOBS,
        "extensions": EXTENSIONS,
    },
    "ktorio/ktor": {
        "license": "Apache-2.0",
        "include_globs": ["ktor-server/**", "ktor-client/**", "ktor-http/**"],
        "exclude_globs": EXCLUDE_GLOBS,
        "extensions": EXTENSIONS,
    },
    "apache/pekko": {
        "license": "Apache-2.0",
        "include_globs": [
            "actor/src/main/**", "remote/src/main/**", "cluster/src/main/**",
            "docs/src/main/**",
        ],
        "exclude_globs": EXCLUDE_GLOBS,
        "extensions": EXTENSIONS,
    },
}


def main(argv: list[str] | None = None) -> int:
    """Synchronously pack E16 using this module's read-only policy constants."""
    return run_cli("e16", SOURCES, EXTENSIONS, argv)


if __name__ == "__main__":
    raise SystemExit(main())
