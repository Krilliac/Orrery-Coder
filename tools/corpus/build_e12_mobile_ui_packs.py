"""Stream reviewed, permissively licensed E12 documents into family JSONL packs.

The E11 module supplies the shared admission, bounded JSONL reader and writer.
This module only chooses a mobile/UI family and language tags; it never imports
UI frameworks, executes corpus text, fetches sources, or reads model weights.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Sequence
import zlib

if __package__:
    from .build_e11_ml_gpu_packs import build_packs
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from build_e11_ml_gpu_packs import build_packs


_FLUTTER = re.compile(
    r"package:flutter/|\b(?:buildcontext|statefulwidget|statelesswidget)\b"
)
_SWIFT_UI = re.compile(r"\b(?:swiftui|uikit|uiviewcontroller)\b")
_ANDROID_UI = re.compile(r"androidx\.compose|@composable\b|android\.view")
_REACT_NATIVE = re.compile(r"react-native|\baccessibilityrole\b")
_CSS_UI = re.compile(
    r"prefers-reduced-motion|forced-colors|@media\b|:focus(?:-visible|-within)?\b|\baria-[a-z]"
)
_DOCUMENT_EXTENSIONS = frozenset({".md", ".rst", ".txt", ".adoc"})


def classify_e12(
    source_path: str, text: str, source_id: str
) -> tuple[str, tuple[str, ...]] | None:
    """Return one family and precise tags without mutating caller-owned values.

    Classification is pure and has no thread affinity. Extension-backed language
    tags do not imply a framework: plain Dart receives only ``dart``, for
    example. Framework documentation requires a concrete marker in its body.
    ``source_id`` is accepted for the common classifier interface, but repository
    names alone do not establish a language or UI framework.
    """
    suffix = PurePosixPath(source_path.replace("\\", "/")).suffix.casefold()
    body = text.casefold()
    if suffix == ".dart":
        tags = ("dart", "flutter") if _FLUTTER.search(body) else ("dart",)
        return "e12_flutter_dart", tags
    if suffix == ".swift":
        tags = ("swift", "swiftui") if "swiftui" in body else ("swift",)
        if "uikit" in body or "uiviewcontroller" in body:
            tags += ("uikit",)
        return "e12_swift_ui", tags
    if suffix in {".kt", ".kts"}:
        tags = ("kotlin", "android") if _ANDROID_UI.search(body) else ("kotlin",)
        if "androidx.compose" in body or "@composable" in body:
            tags += ("jetpack-compose",)
        return "e12_kotlin_android", tags
    if suffix in {".css", ".scss", ".sass"}:
        tags = ("css", "accessibility") if _CSS_UI.search(body) else ("css",)
        if suffix != ".css":
            tags += (suffix[1:],)
        return "e12_css_a11y", tags
    if suffix in {".js", ".jsx", ".ts", ".tsx"} and _REACT_NATIVE.search(body):
        language = "typescript" if suffix in {".ts", ".tsx"} else "javascript"
        return "e12_react_native", (language, "react-native")
    if suffix in {".html", ".htm", ".jsx", ".tsx"} and _CSS_UI.search(body):
        language = "typescript" if suffix == ".tsx" else "javascript" if suffix == ".jsx" else "html"
        return "e12_css_a11y", (language, "accessibility")
    if suffix in _DOCUMENT_EXTENSIONS:
        if _FLUTTER.search(body):
            return "e12_flutter_dart", ("dart", "flutter")
        if _SWIFT_UI.search(body):
            tags = ("swift", "swiftui") if "swiftui" in body else ("swift", "uikit")
            return "e12_swift_ui", tags
        if _ANDROID_UI.search(body):
            tags = ("kotlin", "android")
            if "androidx.compose" in body or "@composable" in body:
                tags += ("jetpack-compose",)
            return "e12_kotlin_android", tags
        if _REACT_NATIVE.search(body):
            return "e12_react_native", ("javascript", "react-native")
        if _CSS_UI.search(body):
            return "e12_css_a11y", ("css", "accessibility")
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Run a synchronous caller-local build; shared core owns all file handles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True,
                        help="Reviewed .jsonl or .jsonl.gz input; repeat for multiple files")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New lane-local output directory")
    parser.add_argument("--dry-run", action="store_true",
                        help="Read, filter and count without writing any output")
    args = parser.parse_args(argv)
    try:
        summary = build_packs(args.input, args.output_dir, expert="E12",
                              classify=classify_e12, dry_run=args.dry_run)
    except (OSError, ValueError, EOFError, zlib.error):
        parser.exit(2, "E12 pack build failed: invalid input or unavailable output.\n")
    print(json.dumps(summary, sort_keys=True, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
