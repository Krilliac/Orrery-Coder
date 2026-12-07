"""The training-data NOTICE format shared by its compiler and its release gate.

``orrery-zero/factory/v5/attribution.py`` writes the notice and ``orrery/push_to_hf.py`` refuses a model release whose
notice is not one; both import the header constants and ``check_notice_structure`` from here, so the format cannot
drift between the writer and the gate. ``has_visible`` is the one "does this string show anything" test, used by the
compiler (attribution text, dataset ids), the gate (LICENSE, notices) and the v5 prose licence gate (attribution
fields).

Standard library only, no import-time side effects. Pure functions on immutable module constants: thread-safe.
"""
from __future__ import annotations

import re
import unicodedata

# Letters and symbols that render as nothing although their category is not a space/format/mark one: the Hangul fillers
# (U+115F, U+1160, U+3164, U+FFA0) and the blank Braille pattern (U+2800).
_INVISIBLE = frozenset({0x115F, 0x1160, 0x3164, 0xFFA0, 0x2800})
_INVISIBLE_CATEGORIES = frozenset({"Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Co", "Cn", "Mn", "Me"})

NOTICE_SCHEMA = "orrery-v5-notice-v1"
NOTICE_SCHEMA_LINE = f"Schema: {NOTICE_SCHEMA}"
NOTICE_TITLE = "# NOTICE: training-data attribution"

# The totals line the compiler writes once, right after the schema (and optional release) line.
_TOTALS = re.compile(r"Families: ([1-9]\d*); sources: ([1-9]\d*); documents: [\d,]+; tokens: [\d,]+ "
                     r"\(token bytes: [\d,]+\)")


def has_visible(s: str) -> bool:
    """True when ``s`` holds a visible character: printable, not whitespace, not a space/format/control/combining
    mark/private-use/unassigned character (Unicode Z*, Cc, Cf, Cs, Co, Cn, Mn, Me) and not one of ``_INVISIBLE``. So a
    zero-width space, a BOM, a word joiner, a Hangul filler or a blank Braille pattern alone is blank. Linear in
    ``len(s)``; stops at the first visible character."""
    return any(ch.isprintable() and not ch.isspace() and ord(ch) not in _INVISIBLE
               and unicodedata.category(ch) not in _INVISIBLE_CATEGORIES for ch in s)


def check_notice_structure(text: str) -> list[str]:
    """Findings (empty when the notice is well formed) for a decoded notice. Lines are split with ``splitlines`` so
    CRLF is tolerated; a BOM must be removed by the caller (decode with ``utf-8-sig``). Rules:

    * the first line is exactly ``NOTICE_TITLE`` and exactly one line equals ``NOTICE_SCHEMA_LINE``;
    * exactly one totals line ``Families: F; sources: S; documents: ...; tokens: ... (token bytes: ...)`` with F, S >= 1;
    * F ``## Family: `` lines; S ``### `` lines and S ``- Licences:`` lines;
    * every ``- Licences:`` line is followed by at least one ``  - `` licence line;
    * every line starting with ``>`` is exactly ``>`` or ``> `` followed by visible text;
    * every ``Required attribution:`` line is followed (after blank lines) by a ``> `` line with visible text.
    """
    lines = text.splitlines()
    out: list[str] = []
    if not lines or lines[0] != NOTICE_TITLE:
        out.append(f"the first line is not {NOTICE_TITLE!r}")
    n_schema = sum(1 for ln in lines if ln == NOTICE_SCHEMA_LINE)
    if n_schema != 1:
        out.append(f"{n_schema} lines equal {NOTICE_SCHEMA_LINE!r} (need exactly 1)")
    totals = [m for m in (_TOTALS.fullmatch(ln) for ln in lines) if m is not None]
    if len(totals) != 1:
        out.append(f"{len(totals)} totals lines 'Families: ...; sources: ...' (need exactly 1)")
    else:
        families, sources = int(totals[0].group(1)), int(totals[0].group(2))
        n_fam = sum(1 for ln in lines if ln.startswith("## Family: "))
        if n_fam != families:
            out.append(f"{n_fam} '## Family: ' sections but the totals line says {families}")
        n_src = sum(1 for ln in lines if ln.startswith("### "))
        if n_src != sources:
            out.append(f"{n_src} '### ' source sections but the totals line says {sources}")
        n_lic = sum(1 for ln in lines if ln == "- Licences:")
        if n_lic != sources:
            out.append(f"{n_lic} '- Licences:' lines but the totals line says {sources} sources")
    for i, ln in enumerate(lines):
        if ln == "- Licences:" and not (i + 1 < len(lines) and lines[i + 1].startswith("  - ")):
            out.append(f"line {i + 1}: '- Licences:' is not followed by a licence line")
        if ln.startswith(">") and ln != ">" and not (ln.startswith("> ") and has_visible(ln[2:])):
            out.append(f"line {i + 1}: a quoted line shows no text")
        if ln == "Required attribution:":
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if not (j < len(lines) and lines[j].startswith("> ") and has_visible(lines[j][2:])):
                out.append(f"line {i + 1}: 'Required attribution:' is not followed by visible attribution text")
    return out
