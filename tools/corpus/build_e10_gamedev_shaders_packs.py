"""Pack Wave-31 E10 engine, plugin, graphics and shader candidates offline."""

from __future__ import annotations

import os
import sys
from pathlib import Path, PurePosixPath

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
if __name__ == "__main__":
    sys.dont_write_bytecode = True

if __package__:
    from .build_e9_devops_packs import run_cli
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from build_e9_devops_packs import run_cli


SHADER_EXTENSIONS = {
    ".hlsl": "HLSL",
    ".usf": "HLSL",
    ".ush": "HLSL",
    ".glsl": "GLSL",
    ".vert": "GLSL",
    ".frag": "GLSL",
    ".comp": "GLSL",
    ".wgsl": "WGSL",
}


def shader_language(source_path: str) -> str | None:
    """Tag shader files, never code snippets in documentation or host code."""
    path = PurePosixPath(source_path.casefold())
    suffix = path.suffix
    if suffix in {".vert", ".frag", ".comp"}:
        # A compound name such as sky.hlsl.vert declares both language and stage.
        explicit = path.with_suffix("").suffix
        if explicit in {".hlsl", ".glsl", ".wgsl"}:
            suffix = explicit
    return SHADER_EXTENSIONS.get(suffix)


def main(argv: list[str] | None = None) -> int:
    return run_cli("E10", shader_language, argv)


if __name__ == "__main__":
    raise SystemExit(main())
