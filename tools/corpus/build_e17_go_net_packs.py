"""Pack reviewed local Go/networking sources into provenance-bearing JSONL.

Example: python build_e17_go_net_packs.py --source-root snapshots --manifest reviewed.jsonl --dry-run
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
    "**/exploits/**", "**/test/**", "**/tests/**", "**/*_test.go",
]

GO_EXTENSIONS = {".go", ".c", ".h", ".s", ".asm", ".md", ".rst", ".txt", ".html"}
GRPC_EXTENSIONS = {
    ".go", ".c", ".cc", ".cpp", ".h", ".hpp", ".inc", ".py",
    ".proto", ".md", ".rst", ".txt", ".yaml", ".yml", ".json",
    ".toml", ".conf", ".cmake",
}
CADDY_EXTENSIONS = {".go", ".md", ".txt", ".json", ".yaml", ".yml", ".toml"}
EXTENSIONS = GO_EXTENSIONS | GRPC_EXTENSIONS | CADDY_EXTENSIONS

SOURCES = {
    "golang/go": {
        "license": "BSD-3-Clause",
        "include_globs": ["src/net/**", "src/context/**", "src/sync/**", "src/runtime/**"],
        "exclude_globs": EXCLUDE_GLOBS,
        "extensions": GO_EXTENSIONS,
    },
    "grpc/grpc": {
        "license": "Apache-2.0",
        "include_globs": ["doc/**", "src/core/**", "examples/**"],
        "exclude_globs": EXCLUDE_GLOBS,
        "extensions": GRPC_EXTENSIONS,
    },
    "caddyserver/caddy": {
        "license": "Apache-2.0",
        "include_globs": ["modules/caddyhttp/**", "caddy.go", "listeners.go"],
        "exclude_globs": EXCLUDE_GLOBS,
        "extensions": CADDY_EXTENSIONS,
    },
}


def main(argv: list[str] | None = None) -> int:
    """Synchronously pack E17 using this module's read-only policy constants."""
    return run_cli("e17", SOURCES, EXTENSIONS, argv)


if __name__ == "__main__":
    raise SystemExit(main())
