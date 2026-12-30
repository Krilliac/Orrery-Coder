"""Pack reviewed .NET, PowerShell, and MSBuild source snapshots for E18.

The input is a local manifest of file-level admissions. No source is fetched.
Run with ``--help`` for the input, output, and dry-run options.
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
    "**/vendor/**", "**/vendored/**", "**/third_party/**", "**/thirdparty/**",
    "**/third-party/**",
    "**/external/**", "**/generated/**", "**/assets/**",
    "**/weights/**", "**/checkpoints/**", "**/datasets/**",
    "**/testdata/**", "**/fixtures/**", "**/benchmarks/**",
    "**/HumanEval/**", "**/MBPP/**", "**/cryptanalysis/**",
    "**/attacks/**", "**/exploits/**", "**/test/**", "**/tests/**",
]

SOURCES = {
    "dotnet/runtime": {
        "license": "MIT",
        "include_globs": ["src/libraries/**", "src/coreclr/**", "docs/**"],
        "exclude_globs": EXCLUDE_GLOBS,
    },
    "PowerShell/PowerShell": {
        "license": "MIT",
        "include_globs": ["src/**", "docs/**"],
        "exclude_globs": EXCLUDE_GLOBS,
    },
    "dotnet/msbuild": {
        "license": "MIT",
        "include_globs": ["src/**"],
        "exclude_globs": EXCLUDE_GLOBS + [
            "**/*.UnitTests/**", "**/*.Tests/**", "**/tests/**",
            "**/test/**", "**/samples/**",
        ],
    },
}

EXTENSIONS = {
    ".cs", ".csproj", ".props", ".targets", ".sln", ".ps1", ".psm1",
    ".psd1", ".c", ".cc", ".cpp", ".h", ".hpp", ".idl", ".rc",
    ".xml", ".json", ".md", ".rst", ".txt", ".yml", ".yaml",
}


def main(argv: list[str] | None = None) -> int:
    return run_cli("e18", SOURCES, EXTENSIONS, argv)


if __name__ == "__main__":
    raise SystemExit(main())
