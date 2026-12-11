"""Languages added after the 25 Stage 1 canonical languages (owner decision 2026-12-11).

``reuse.CANONICAL_LANGS`` (the 25) is deliberately NOT extended: ``canonical_minus_markdown`` source specs, the training
quotas and every existing test enumerate exactly those 25, so growing the tuple would change what existing sources keep. The
new keys live here and are recognised only for a source whose spec lists one of them (``extended_for``), which keeps the
behaviour of every existing source byte-identical, drop-reason strings included.

``assembly`` is the 26th language. The six shader/GPU/config languages are PROVISIONAL (their yield is reported separately
so the owner can drop any of them): hlsl, glsl, cuda, wgsl, xml, toml.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

ASSEMBLY = "assembly"
PROVISIONAL_LANGS: tuple[str, ...] = ("hlsl", "glsl", "cuda", "wgsl", "xml", "toml")
NEW_LANGS: tuple[str, ...] = (ASSEMBLY,) + PROVISIONAL_LANGS
NEW_LANG_SET = frozenset(NEW_LANGS)

# go-enry / Linguist label (compared exactly, as the Stack v3 ``language`` column carries them) -> key. All but "Game Boy
# Assembly" were seen in Stack v3 shard part-00000 (2026-12-11); that one is a Linguist name not seen in the sample. The prefilter script
# ``ops/gcp/stackv3_prefilter_newlangs.py`` is stand-alone (it runs on a VM with pyarrow only) and keeps its own copy of
# this table; a test pins the two together.
EXTRA_LABEL_MAP: dict[str, str] = {
    "Assembly": ASSEMBLY, "Unix Assembly": ASSEMBLY, "Motorola 68K Assembly": ASSEMBLY, "Game Boy Assembly": ASSEMBLY,
    "HLSL": "hlsl", "GLSL": "glsl", "Cuda": "cuda", "WGSL": "wgsl", "XML": "xml", "TOML": "toml",
}

# Lower-case spellings (``canonical_from_label`` lower-cases and strips) -> key.
EXTRA_ALIASES: dict[str, str] = {
    "assembly": ASSEMBLY, "asm": ASSEMBLY, "nasm": ASSEMBLY, "masm": ASSEMBLY, "gas": ASSEMBLY, "gnu assembler": ASSEMBLY,
    "unix assembly": ASSEMBLY, "unix-assembly": ASSEMBLY, "motorola 68k assembly": ASSEMBLY,
    "game boy assembly": ASSEMBLY, "netwide assembler": ASSEMBLY,
    "hlsl": "hlsl", "glsl": "glsl", "cuda": "cuda", "cu": "cuda", "wgsl": "wgsl", "xml": "xml", "toml": "toml",
}

# Path fallback (only used when the dataset carries no language label). ``.inc`` is NOT here: it is PHP/Pascal/C include
# files as often as assembly, so it counts as assembly only through an explicit "Assembly" label. Lower-cased suffixes, so
# ``.S`` (assembler with preprocessor) and ``.s`` both map.
EXTRA_EXTENSIONS: tuple[tuple[str, str], ...] = (
    (".asm", ASSEMBLY), (".nasm", ASSEMBLY), (".s", ASSEMBLY),
    (".hlsl", "hlsl"), (".hlsli", "hlsl"),
    (".glsl", "glsl"), (".vert", "glsl"), (".frag", "glsl"), (".geom", "glsl"), (".tesc", "glsl"), (".tese", "glsl"),
    (".cu", "cuda"), (".cuh", "cuda"),
    (".wgsl", "wgsl"), (".xml", "xml"), (".toml", "toml"),
)


def extended_for(languages: Optional[Iterable[str]]) -> bool:
    """True when a source's language set asks for any of the new languages (and only then do they resolve)."""
    return languages is not None and not NEW_LANG_SET.isdisjoint(languages)


def label_to_key(label: Any) -> Optional[str]:
    """The new-language key for a dataset label, or None."""
    if not isinstance(label, str):
        return None
    got = EXTRA_LABEL_MAP.get(label.strip())
    if got:
        return got
    return EXTRA_ALIASES.get(label.strip().lower())


def path_to_key(path: Any) -> Optional[str]:
    low = (path or "").lower() if isinstance(path, str) else ""
    for ext, lang in EXTRA_EXTENSIONS:
        if low.endswith(ext):
            return lang
    return None
