"""Rule-based quality and English filters for v5 prose families (no model scoring of any kind).

Every public rule function is pure and returns ``(keep, reason, stats)``. ``reason`` is ``"ok"`` when kept.
Thresholds live in ``config/prose_quality.json`` (``base`` plus per-family overrides, merged recursively and cached
at load).

Sources (checked against huggingface/datatrove main, src/datatrove/pipeline/filters and examples/fineweb.py, on
2026-12-06; the JSON holds the numbers; "own" marks values chosen here, not published):
  * Gopher (Rae et al. 2021, Appendix A, Table A1) as implemented by datatrove ``GopherQualityFilter`` and
    ``GopherRepetitionFilter``: 50..100,000 non-symbol words; mean word length 3..10; '#' and '...' per word <= 0.1
    (denominator: all words); <= 90% lines starting with a bullet (the characters "•" and "-", over all
    ``splitlines()`` lines); <= 30% lines ending with an ellipsis; >= 80% of words with an alphabetic char; >= 2 of
    {the, be, to, of, and, that, have, with} (case-sensitive set intersection, as datatrove); duplicate line and
    paragraph fractions 0.30 by count and 0.20 by chars; top 2/3/4-gram char fraction 0.20/0.18/0.16 (n-grams joined
    with a space, score counts a lone n-gram too); duplicate 5..10-gram char fraction 0.15 .. 0.10. The web_rule
    profile uses exactly these. UNCONFIRMED deviation: datatrove tokenises words with nltk (punkt-style
    ``split_into_words``); this module splits on whitespace (stdlib only). Own deviation (all families, web_rule
    included): the alphabetic-word fraction counts a token as alphabetic only when it has a letter AND no digit
    (an "alpha word"; datatrove needs only a letter), so hex dumps, base64 and identifiers such as ``0x1f`` or
    ``v2`` never count as words.
  * C4 (Raffel et al. 2020, section 2.2) as implemented by datatrove ``C4QualityFilter``: lines are stripped;
    lines with a word over 1000 chars, lines under 3 words, lines containing "javascript" and the policy phrases
    (terms of use, privacy policy, cookie policy, uses cookies, use of cookies, use cookies) are dropped; the page is
    dropped when a surviving line has "lorem ipsum" or "{" or when fewer than 5 sentences remain; Wikipedia-style
    citation markers ([1], [edit], [citation needed]) are removed. The terminal-punctuation line filter exists
    (``filter_terminal_punct``) but is OFF for web_rule, exactly as datatrove examples/fineweb.py runs
    ``C4QualityFilter(filter_no_terminal_punct=False)``. Like datatrove, the filter rewrites the document to the
    kept lines. Sentence counting uses a regex, not nltk (UNCONFIRMED deviation). ``min_kept_line_frac`` is own.
  * FineWeb heuristics (Penedo et al. 2024, datatrove ``FineWebQualityFilter``): line ends with a TERMINAL_PUNCTUATION
    character (the 159-entry set from datatrove ``utils/text.py``, stored in the config) >= 0.12 of lines; lines of
    <= 30 chars at most 0.67; duplicate-line chars over the text length without newline characters at most 0.01;
    newlines per word at most 0.3.
  * Order for web_rule, as datatrove examples/fineweb.py (the model-based LanguageFilter replaced by the rule-based
    English check): English, GopherRepetition and GopherQuality on the raw text, then C4 (which edits the text),
    then FineWeb on the C4-edited text.
  * Own (chosen here, not published): every threshold of the non-web profiles (wiki, books_pd, textbooks, papers,
    qa), all ``english`` thresholds, the per-family ``max_bytes``, and every ``exempt`` setting.

Tokens containing a digit are never alpha words (all families), so digit-bearing code tokens (``0x1f``, ``v2``,
``m/s²``: ``'²'.isdigit()`` is True) never count as prose. Code made of alphabetic tokens (lower-case SQL, Python) is
caught by the unfenced-code detector below (lane C2). An "alpha word" is a whitespace token with at least one letter
and no digit. The document word floor (``min_words``) and the remainder floor (``prose_floor``) count alpha words
only; the Gopher alphabetic-word fraction counts alpha words over all tokens; the English stop-word fraction divides
by every non-symbol token, digit-bearing ones included. The upper bound ``max_words`` and the Gopher mean word length
count every non-symbol token.

Code spans are never a reason to keep a document. In qa, textbooks and papers (web_rule, wiki and books_pd remove no
fence), closed fenced blocks and ``<pre>`` elements are removed from the PROSE statistics, whatever they contain.
Fences follow CommonMark: an opener is three or more backticks or tildes indented at most three spaces (a tab or four
spaces make an indented line, not a fence), and a backtick opener whose info string holds a backtick is not an
opener; the closer is a line of the same character, at least as many marks, indented at most three spaces and
followed only by spaces or tabs; an unclosed fence removes nothing. Inline ``<code>`` and math are never removed.

Unfenced code (lane C2; on in wiki, textbooks, qa and papers, off in web_rule and books_pd) is removed the same way,
after fences and ``<pre>``, so it counts toward the same share cap and never toward a word floor. Every non-blank
line is scored once by ``code_line_kind`` as CODE, WEAK or PROSE: math spans and TeX markup are prose, a line whose
share of English stop words that are not code keywords (``_PROSE_STOP_WORDS``; string literals and trailing comments
of a code-like line do not count) is over ``code_max_line_stopword_frac`` is prose, and code needs a code-syntax line
start (Python, C family, JavaScript, Visual Basic, SQL in any case, CSS declarations, markup-only lines) or a density
of code symbols. Removed: (1) CommonMark indented blocks (four columns, a tab counting to the next multiple of four,
after a blank line, ending before a less indented line) holding a CODE line and at least ``indented_min_code_frac``
non-prose lines (``indented_code``); own deviations, from the sampled rows, where extracted lists and definition
lists are indented: a block inside a list item and a block whose first line is a list marker are not code blocks;
(2) runs of CODE and WEAK lines, with at most ``code_max_blank_gap`` blank lines in a row inside, from a CODE line to
a CODE line, with at least ``code_min_run_lines`` CODE lines making at least ``code_min_run_frac`` of the run's
non-blank lines (``code_runs``); a run that fails as a whole is cut where more than ``code_max_noncode_gap`` non-CODE
lines (WEAK or blank) follow each other, and each part is judged on its own (lane C3). Before blocks and runs are
built, block recognisers (lane C3) mark whole multi-line constructs as CODE that per-line scoring cannot see: SQL
statements written one clause per line (a select/with/insert/update/delete/create head, clause-keyword continuation
lines, keywords all lower or all upper case, no English stop word and no sentence punctuation, the companion keyword,
SQL syntax, and an end at ";" or a blank line), balanced JSON blocks with a quoted key, nested YAML (lower-case keys,
consistent indentation, three keys and two parent keys or three levels, no sentence punctuation), Makefile rules
with tab-indented recipes, and minified lines (long, few spaces, dense in ";{}()="), which carry a run on their own.
Thresholds were calibrated on streamed Common Pile samples (``code_detect_calibration.py``). A document with removed
spans then has to pass, in this order:
  * the prose remainder (the text outside the spans) must stand on its own: at least
    ``max(min_words, exempt.min_prose_words)`` alpha words of remainder (else ``prose_too_short``, also for an
    all-code document). Words inside removed spans never count toward any word floor;
  * the removed share is capped: more than ``exempt.max_exempt_frac`` of the characters, or more than
    ``exempt.max_removed_chars`` characters, gives ``exempt_share_too_high``;
  * on the FULL text (spans included): the whole English check (Latin-script and ASCII fractions and the stop-word
    fraction) and all of Gopher repetition (line, paragraph, top 2-4-gram, duplicate 5-10-gram). These are the
    checks the same document would face without fences, so fencing text can only add checks, never remove them
    (Gopher quality is the one exception: code would fail its word statistics);
  * on the remainder, every prose rule with the family's own thresholds (``min_words`` included): English, Gopher
    repetition and Gopher quality.
A document without removed spans is its own remainder and gets every prose rule once (``min_words`` alpha words is
its length floor).

Config: ``ProseConfig`` is strict. The schema must be ``orrery-prose-quality-v4`` and every section (top level,
``base``, each family, and ``english``/``exempt``/``c4``/``fineweb``/n-gram tables inside them) may hold only known
keys; an unknown, removed or misspelt key raises ValueError naming it, and every merged profile must hold every
required key. The code-detection values in ``exempt`` are also type- and range-checked (``_CODE_VALUE_RULES``).

Ownership: ``ProseConfig`` is immutable after load (cached profiles must not be mutated); all functions are
thread-safe and allocate per call. Complexity: linear in text size plus O(words * 9) n-gram scans; the code detector
scores each line once on at most ``_SCAN_CHARS`` characters with bounded regexes and never raises.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional

CONFIG_DIR = Path(__file__).resolve().parent / "config"
SCHEMA = "orrery-prose-quality-v4"
RULES_VERSION = "prose-quality-8.0.0"

FAMILIES = ("web_rule", "wiki", "books_pd", "textbooks", "papers", "qa", "open_licensed")

GOPHER_STOP_WORDS = frozenset({"the", "be", "to", "of", "and", "that", "have", "with"})
# Common English function words for the English check (own list).
ENGLISH_STOP_WORDS = frozenset(
    "the be to of and a in that have i it for not on with he as you do at this but his by from they we say her she "
    "or an will my one all would there their is are was were has had which can been".split())

Stats = dict[str, Any]
Result = tuple[bool, str, Stats]


class DocResult(NamedTuple):
    keep: bool
    reason: str
    stats: Stats
    text: str  # cleaned text (C4 line cleaner applied); equals the input when no cleaning is enabled


# Allowed keys per config section (ProseConfig refuses anything else, naming the key).
_TOP_KEYS = frozenset({"schema", "base", "families"})
_PROFILE_KEYS = frozenset({
    "c4", "dup_ngram_char_frac", "english", "exempt", "fineweb", "max_bullet_line_frac", "max_bytes",
    "max_dup_line_char_frac", "max_dup_line_frac", "max_dup_para_char_frac", "max_dup_para_frac",
    "max_ellipsis_line_frac", "max_ellipsis_ratio", "max_hash_ratio", "max_mean_word_len", "max_words",
    "min_alpha_word_frac", "min_mean_word_len", "min_stopwords", "min_words", "top_ngram_char_frac"})
_SECTION_KEYS: dict[str, frozenset[str]] = {
    "english": frozenset({"min_ascii_frac", "min_latin_frac", "min_stopword_frac"}),
    "exempt": frozenset({"code_max_blank_gap", "code_max_line_stopword_frac", "code_max_noncode_gap",
                         "code_min_run_frac", "code_min_run_lines",
                         "code_min_symbol_frac", "code_min_symbol_tokens", "code_prose_min_tokens", "code_runs",
                         "fenced_code", "indented_code", "indented_min_code_frac", "max_exempt_frac",
                         "max_removed_chars", "min_prose_words", "pre_blocks"}),
    "c4": frozenset({"enabled", "doc_phrases", "drop_curly_bracket", "filter_terminal_punct", "line_drop_words",
                     "line_phrases", "max_word_len", "min_kept_line_frac", "min_sentences", "min_words_per_line",
                     "remove_citations", "terminal_chars"}),
    "fineweb": frozenset({"enabled", "max_char_dup_ratio", "max_newline_ratio", "max_short_line_ratio",
                          "min_line_punct_ratio", "short_line_len", "stop_chars"}),
    "top_ngram_char_frac": frozenset({"2", "3", "4"}),
    "dup_ngram_char_frac": frozenset({"5", "6", "7", "8", "9", "10"}),
}
# Keys a merged profile must hold (the rule code indexes them directly). c4/fineweb need theirs only when enabled.
_REQUIRED_SECTION: dict[str, frozenset[str]] = {
    "english": _SECTION_KEYS["english"],
    "exempt": _SECTION_KEYS["exempt"],
    "c4": frozenset({"enabled"}),
    "fineweb": frozenset({"enabled"}),
}
_REQUIRED_WHEN_ENABLED: dict[str, frozenset[str]] = {
    "c4": frozenset({"doc_phrases", "line_phrases", "max_word_len", "min_kept_line_frac", "min_sentences",
                     "min_words_per_line", "terminal_chars"}),
    "fineweb": _SECTION_KEYS["fineweb"],
}


def _check_keys(where: str, d: Any, allowed: frozenset[str]) -> None:
    if not isinstance(d, Mapping):
        raise ValueError(f"prose quality config {where} must be an object")
    for k in d:
        if k not in allowed:
            raise ValueError(f"unknown prose quality config key {where}.{k}")


def _check_profile_keys(where: str, prof: Any) -> None:
    _check_keys(where, prof, _PROFILE_KEYS)
    for sec, allowed in _SECTION_KEYS.items():
        if sec in prof:
            _check_keys(f"{where}.{sec}", prof[sec], allowed)


# Value rules of the code-detection keys in ``exempt``: (type, minimum, maximum or None). bool is checked on its own
# (in Python a bool is an int, so an int key refuses bools explicitly).
_CODE_VALUE_RULES: dict[str, tuple[type, float, Optional[float]]] = {
    "code_runs": (bool, 0, None), "indented_code": (bool, 0, None),
    "code_max_blank_gap": (int, 0, 10), "code_max_noncode_gap": (int, 0, 1000), "code_min_run_lines": (int, 1, 1000),
    "code_min_symbol_tokens": (int, 1, 100),
    "code_prose_min_tokens": (int, 1, 100), "code_max_line_stopword_frac": (float, 0.0, 1.0),
    "code_min_run_frac": (float, 0.0, 1.0), "code_min_symbol_frac": (float, 0.0, 10.0),
    "indented_min_code_frac": (float, 0.0, 1.0)}


def _check_code_values(where: str, ex: Mapping[str, Any]) -> None:
    for k, (typ, lo, hi) in _CODE_VALUE_RULES.items():
        v = ex[k]
        if typ is bool:
            ok = isinstance(v, bool)
        elif typ is int:
            ok = isinstance(v, int) and not isinstance(v, bool) and lo <= v <= (hi if hi is not None else v)
        else:
            ok = (isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
                  and lo <= v <= (hi if hi is not None else v))
        if not ok:
            raise ValueError(f"prose quality config {where}.exempt.{k} has invalid value {v!r} (want {typ.__name__}"
                             + (f" in [{lo}, {hi}])" if typ is not bool else ")"))


def _check_required(where: str, prof: Mapping[str, Any]) -> None:
    for k in sorted(_PROFILE_KEYS):
        if k not in prof:
            raise ValueError(f"prose quality config {where} lacks required key {k}")
    for sec, need in _REQUIRED_SECTION.items():
        need = need | (_REQUIRED_WHEN_ENABLED.get(sec, frozenset()) if prof[sec].get("enabled") else frozenset())
        for k in sorted(need):
            if k not in prof[sec]:
                raise ValueError(f"prose quality config {where}.{sec} lacks required key {k}")
    _check_code_values(where, prof["exempt"])


def validate_config(raw: Any) -> None:
    """Strict check of a prose quality config (see the module docstring). Raises ValueError naming the key."""
    _check_keys("(top level)", raw, _TOP_KEYS)
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"unexpected prose quality schema {raw.get('schema')!r} (want {SCHEMA!r})")
    _check_profile_keys("base", raw.get("base"))
    fams = raw.get("families")
    _check_keys("families", fams, frozenset(FAMILIES))
    for fam, over in fams.items():
        _check_profile_keys(f"families.{fam}", over)


def _merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict) and k not in ("top_ngram_char_frac", "dup_ngram_char_frac"):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True, eq=False)
class ProseConfig:
    raw: Mapping[str, Any]
    _profiles: dict[str, dict[str, Any]] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        validate_config(self.raw)  # also on direct construction, so ProseConfig(raw) is held to the same rules
        for fam, over in self.raw["families"].items():
            prof = _merge(self.raw["base"], over)
            _check_required(f"families.{fam} (merged with base)", prof)
            self._profiles[fam] = prof

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ProseConfig":
        return cls(json.loads(Path(path or CONFIG_DIR / "prose_quality.json").read_text(encoding="utf-8")))

    def families(self) -> frozenset[str]:
        return frozenset(self._profiles)

    def profile(self, family: str) -> dict[str, Any]:
        """The merged profile, built once at load. Shared object: callers must not mutate it."""
        return self._profiles[family]

    def sha256(self) -> str:
        blob = json.dumps([RULES_VERSION, self.raw], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- tokenisation

_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~…–—‘’“”")


def words_of(text: str) -> list[str]:
    """Whitespace tokens that are not made only of punctuation/symbols (Gopher "non-symbol words")."""
    return [w for w in text.split() if not all(c in _PUNCT for c in w)]


def is_alpha_word(w: str) -> bool:
    """An "alpha word": at least one letter and no digit (``0x1f``, ``v2``, ``COVID-19`` and base64 are not)."""
    return any(c.isalpha() for c in w) and not any(c.isdigit() for c in w)


def alpha_words_of(text: str) -> list[str]:
    """Whitespace tokens that are alpha words (the only tokens any word floor counts)."""
    return [w for w in text.split() if is_alpha_word(w)]


_STOP_EDGE = "\"'.,;:!?()[]{}"


def _stopword_stats(text: str) -> tuple[int, int]:
    """(English stop-word hits, denominator). The denominator is every non-symbol token, digit-bearing ones included,
    so near-code tokens dilute the fraction instead of being skipped; a hit is a token that, lower-cased and with edge
    punctuation stripped, is in ``ENGLISH_STOP_WORDS``."""
    toks = words_of(text)
    return sum(1 for w in toks if w.lower().strip(_STOP_EDGE) in ENGLISH_STOP_WORDS), len(toks)


# --------------------------------------------------------------------------- code spans (removed from prose stats)

# One line that starts like a fence: up to three spaces (CommonMark: a tab or 4+ spaces is an indented line), a run
# of three or more backticks or tildes, then the rest of the line (the info string of an opener).
_FENCE_LINE = re.compile(r" {0,3}(`{3,}|~{3,})([^\n]*)")
_FENCE_TRAIL = " \t\r"  # a closer may be followed only by spaces or tabs (and the CR of a CRLF line end)
_PRE_TAG = re.compile(r"<pre\b[^>]{0,500}>|</pre\s*>", re.I)


def _closer(line: str) -> tuple[str, int]:
    """(fence character, number of marks) when the line is a CommonMark closing fence, else ("", 0)."""
    m = _FENCE_LINE.match(line)
    if m is None or m.group(2).strip(_FENCE_TRAIL):
        return "", 0
    return m.group(1)[0], len(m.group(1))


def _fenced_spans(lines: list[str]) -> list[tuple[int, int]]:
    """Line ranges [start, end] of closed fences (see the module docstring for the CommonMark opener and closer
    rules). An unclosed opener contributes nothing and the scan goes on after it.

    Linear: one backward pass stores, per fence character, the suffix maximum of closer lengths at or after each
    line, so whether an opener of k marks has a closer anywhere below it is one lookup. Only an opener that has one
    scans forward, and the lines it scans are inside its span, which the forward pass then skips: every line is
    matched at most three times. Memory: two int lists of len(lines) + 1."""
    n = len(lines)
    suf = {"`": [0] * (n + 1), "~": [0] * (n + 1)}  # suf[ch][i]: longest ch-closer among lines[i:]
    bt, tl = suf["`"], suf["~"]
    for j in range(n - 1, -1, -1):
        ch, k = _closer(lines[j])
        bt[j] = max(bt[j + 1], k) if ch == "`" else bt[j + 1]
        tl[j] = max(tl[j + 1], k) if ch == "~" else tl[j + 1]
    spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        m = _FENCE_LINE.match(lines[i])
        if m is None:
            i += 1
            continue
        fence, info = m.group(1), m.group(2)
        ch, k = fence[0], len(fence)
        if (ch == "`" and "`" in info) or suf[ch][i + 1] < k:
            i += 1  # not an opener (CommonMark), or no closer below it: nothing removed, scanning goes on
            continue
        j = i + 1
        while True:  # terminates: suf[ch][i + 1] >= k guarantees a ch-closer of >= k marks below line i
            cch, ck = _closer(lines[j])
            if cch == ch and ck >= k:
                break
            j += 1
        spans.append((i, j))
        i = j + 1
    return spans


def _pre_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of <pre> elements, pairing each opener with the next closer. Openers inside an open element are
    ignored; an unclosed opener contributes nothing. O(len(text))."""
    out: list[tuple[int, int]] = []
    open_m: Optional[re.Match[str]] = None
    for m in _PRE_TAG.finditer(text):
        if m.group(0)[1] != "/":
            if open_m is None:
                open_m = m
        elif open_m is not None:
            out.append((open_m.start(), m.end()))
            open_m = None
    return out


# --------------------------------------------------------------------------- unfenced code (indented blocks, code runs)

PROSE, WEAK, CODE = 0, 1, 2  # line kinds of ``code_line_kind`` (a blank line is never asked about)

_TAB_STOP = 4
_SCAN_CHARS = 500  # the line rules read at most this many characters of a stripped line (bounded regex work)
# A list item marker after the indentation (CommonMark bullet or ordered marker, plus the bullet characters that
# extracted text uses), followed by a space, a tab or the end of the line.
_LIST_ITEM = re.compile(r"(?:[-*+•–—▪●]|\d{1,9}[.)]|\(?[a-z]\))(?:[ \t]|$)")
# Math spans removed before a line is scored (bounded, so each match attempt is O(span limit)): $$..$$, $..$, \(..\),
# \[..\] and the Pressbooks [latex]..[/latex] shortcode.
_MATH_SPAN = re.compile(r"\$\$.{0,2000}?\$\$|\$[^$]{1,300}\$|\\\(.{0,1000}?\\\)|\\\[.{0,2000}?\\\]"
                        r"|\[latex\].{0,2000}?\[/latex\]", re.I)
# A LaTeX command left after the math spans are gone: the line is mathematics or TeX markup, never code here. Also
# TeX markup: two or more backslash commands, or one followed by "{" or "[" (TikZ/pgf output, \rm, \widetilde{..}),
# and the sub/superscript forms "_{" and "^{".
_TEX_MARKUP = re.compile(r"\\[A-Za-z@]{2,}\s*[{\[]|\\[A-Za-z@]{2,}.{0,500}?\\[A-Za-z@]{2,}|[_^]\{|\\[{}]"
                         r"|\\\\\s*$")
# A "$" left after the math spans are gone that is not a variable sigil ($x, ${..}, $(..)): a math span that the
# line wrap cut, so the line is mathematics.
_STRAY_DOLLAR = re.compile(r"\$(?![A-Za-z_({])")
_URL = re.compile(r"(?:https?|ftp)://\S{1,2000}|www\.\S{1,2000}")
# HTML character references ("&empty;", "&#x2713;"): read as one letter, so their ";" is not a statement end.
_ENTITY = re.compile(r"&(?:[A-Za-z][A-Za-z0-9]{1,30}|#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6});")
_LATEX_CMD = re.compile(r"\\(?:begin|end|frac|dfrac|tfrac|left|right|math[a-z]{2,4}|text[a-z]{0,2}|emph|sqrt|sum|prod"
                        r"|int|oint|lim|cdot|times|div|pm|mp|leq?|geq?|neq|approx|equiv|sim|infty|partial|nabla"
                        r"|alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|kappa|lambda|mu|nu|xi|rho|sigma"
                        r"|tau|phi|varphi|chi|psi|omega|pi|label|ref|eqref|cite|section|subsection|item|hline|quad"
                        r"|qquad|ce|nonumber|displaystyle|over|hat|bar|vec|dot|overline|underline)(?![A-Za-z])")
# Line starts that are code syntax (case-sensitive: code keywords are lower case, a prose sentence starts upper case).
_CODE_START = re.compile(
    r"(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(.{0,300}\)\s*(?:->\s*[^:]{1,80})?:\s*(?:#.*)?$"
    r"|class\s+[A-Za-z_]\w*\s*(?:\([^)]{0,200}\))?\s*:\s*(?:#.*)?$"
    r"|import\s+[A-Za-z_][\w.]*(?:\s+as\s+[A-Za-z_]\w*)?(?:\s*,\s*[A-Za-z_][\w.]*(?:\s+as\s+[A-Za-z_]\w*)?){0,20}\s*;?$"
    r"|from\s+\.{0,3}[A-Za-z_][\w.]*\s+import\s+(?:\*|\(|[A-Za-z_]\w*\s*(?:,|as\b|$))"
    r"|import\s+[{*\w$, ]{1,200}\s+from\s+['\"]"
    r"|#\s{0,2}(?:include|define|ifdef|ifndef|endif|pragma|undef)\b"
    r"|#!/"
    r"|<\?php\b"
    r"|(?:using|package)\s+[\w.:]+\s*;$"
    r"|(?:function|func|fn)\s+[A-Za-z_$][\w$]*\s*\([^)]{0,200}\)\s*(?:->\s*[\w<>\[\], &]{1,60}\s*)?(?:\{|$)"
    r"|(?:var|const)\s+[A-Za-z_$][\w$]*\s*(?::\s*[\w<>\[\]]{1,40}\s*)?=|let\s+(?:mut\s+)?[A-Za-z_$][\w$]*\s*=.{0,300};$"
    r"|(?:if|elif|while)\s+[^:]{0,200}(?:==|!=|<=|>=|\bnot\b|\bin\b|\bis\b|[(\[])[^:]{0,200}:\s*(?:#.*)?$"
    r"|for\s+[A-Za-z_][\w, ()]{0,80}\s+in\s+.{1,200}:\s*(?:#.*)?$"
    r"|(?:else|try|finally)\s*:\s*(?:#.*)?$|except\b[\w.(), ]{0,120}:\s*(?:#.*)?$"
    r"|(?:if|for|while|switch|catch)\s*\([^)]{0,300}[=<>!;&|][^)]{0,300}\)\s*\{?\s*$"
    r"|(?:if|for|while|switch|catch)\s*\(.{0,300}\)\s*\{\s*$"
    # shell: a "$ " prompt, an unambiguous command-line tool with an argument, or a common word-like command
    # ("find", "make", "cat", ...) only with a flag, a path or an assignment after it
    r"|\$\s+[a-z][\w.+-]*(?:\s|$)"
    r"|(?:sudo|apt-get|apt|yum|dnf|pacman|pip3?|npm|npx|yarn|git|docker|kubectl|ls|grep|egrep|sed|awk|chmod|chown"
    r"|mkdir|rmdir|rm|tar|curl|wget|ssh|scp|rsync|systemctl|journalctl|brew|conda|cmake|gcc|clang|mvn|gradle"
    r"|ifconfig|mount|umount|crontab|useradd|usermod)\s+(?:-{1,2}\w|[\w./~$@:=*-]+(?:\s|$))"
    r"|(?:find|make|export|echo|cat|cut|sort|head|tail|kill|touch|source|cd|cp|mv|ln|ps|ip|du|df|python3?|node|java"
    r"|ruby|perl|php|bash|sh|zsh)\s+(?:-{1,2}\w|[~./$]|\S*[/=])"
    # Visual Basic declarations and block ends
    r"|(?:Dim|ReDim|Private|Public|Protected|Friend|Const)\s+[A-Za-z_]\w*(?:\([^)]{0,40}\))?\s+As\s+(?:New\s+)?[\w.]+"
    r"|End\s+(?:Sub|Function|Property|If|Class|Module|With|Select|Try|Get|Set|While|Using|Namespace|Structure|Enum"
    r"|Interface)\s*$"
    r"|(?:(?:Private|Public|Protected|Friend)\s+)?(?:Shared\s+)?(?:Sub|Function)\s+[A-Za-z_]\w*\s*\("
    # a line made only of markup tags and short text between them (HTML, XML), except inline formatting tags and
    # all-capital placeholders such as <EMAIL_ADDRESS>
    r"|<(?!/?(?:sup|sub|i|b|em|strong|span|br|u|small|big)\b)(?!/?[A-Z_]+>)/?[A-Za-z!?][^>]{0,300}>"
    r"(?:[^<]{0,80}<[^>]{0,300}>){0,20}$")
# return/raise/yield/throw and a short expression (at most ``_RETURN_MAX_TOKENS`` tokens, no sentence break, not
# ending in "," or "."), so "yield on large field trials. Theor Appl Genet," stays prose.
_RETURN = re.compile(r"(?:return|raise|yield|throw)(?:\s+(.{1,200}))?$")
_RETURN_MAX_TOKENS = 8
_SENTENCE_BREAK = re.compile(r"[.!?]\s|[.,]$")
# SQL statements, case-insensitive (lower-case SQL is the case a stop-word check cannot see): a statement keyword
# followed by the syntax that makes it a statement and not an English sentence.
_SQL_START = re.compile(
    r"(?:select\s+(?:distinct\s+|all\s+|top\s+\d+\s+)?(?:\*|[\w.`\"\[\]]+\s*(?:\(|,|\bas\b|\bfrom\b))"
    r"|with\s+(?:recursive\s+)?[\w`\"]+\s*(?:\([\w, ]{0,200}\)\s*)?as\s*\("
    r"|insert\s+into\s+[\w.`\"\[\]]+\s*(?:\(|values\b|select\b|$)"
    r"|update\s+[\w.`\"\[\]]+\s+set\s+[\w.`\"\[\]]+\s*="
    r"|delete\s+from\s+[\w.`\"\[\]]+\s*(?:where\b|;|$)"
    r"|create\s+(?:or\s+replace\s+)?(?:temp(?:orary)?\s+|unique\s+)?(?:table|view|index|procedure|function|trigger"
    r"|database|schema)\s+(?:if\s+not\s+exists\s+)?[\w.`\"\[\]]+\s*(?:\(|as\b|on\b|$)"
    r"|alter\s+table\s+[\w.`\"\[\]]+\s+(?:add|drop|alter|modify|rename)\b"
    r"|drop\s+(?:table|view|index|database|schema)\s+(?:if\s+exists\s+)?[\w.`\"\[\]]+\s*;?$)", re.I)
# SQL clause lines that continue a statement (weak: they extend a run but never start one); "a.id" is fine, a
# sentence break or a final period is not.
_SQL_CLAUSE = re.compile(r"(?:from|where|and|or|on|join|(?:inner|left|right|full|cross)(?:\s+outer)?\s+join"
                         r"|group\s+by|order\s+by|having|limit|offset|union(?:\s+all)?|values|set|into|as)\b"
                         r"(?:(?![.!?]\s)[^!?]){0,200}(?<!\.)$", re.I)
# A CSS declaration ("width: 100%;", "border-collapse: collapse;"): lower-case property, colon, value, semicolon.
_CSS_DECL = re.compile(r"-?[a-z][a-z-]{1,40}\s*:\s*[^;:]{1,200};$")
_CLOSER = re.compile(r"[)\]}]{1,6}[;,)]?$|end;?$|(?:pass|break|continue|fi|done|esac|then|do|begin)$")
_COMMENT = re.compile(r"(?://|/\*|\*/|#|--\s|<!--)")
_ASSIGN = re.compile(r"[A-Za-z_$][\w.$]*(?:\[[^\]]{0,60}\])?\s*(?:[-+*/%|&^]|<<|>>)?=(?!=)\s*\S")
# Code symbols. Spaced arrows, "<=" / ">=", "++" ("C++"), "||" (wiki and Markdown table rows) and inner ";" are left
# out: prose, tables and mathematics use them.
# "==" and "!=" count only with an operand on both sides, so a wiki heading "== History ==" is not code.
_CODE_OPS = re.compile(r"(?:(?<=[\w)\]'\"])|(?<=[\w)\]'\"]\s))(?:==|!=)(?!=)(?=\s?[\w(\['\"-])"
                       r"|&&|[-+*/]=(?!=)|\w->\w|\w::\w|\)\s*=>|=>\s*\{|\w\s*<-\s*[\w(]|[{}]")
# name( with a name of two or more characters holding a lower-case letter or "_" and ending in a letter or "_" (not
# "BA(Hons)", "HD95(mm)" or the formula "Sc22.3(5)"), followed by an argument or ")" ("Sens(%)" is a table header);
# "word(s)" and the usual mathematical function names are not calls. Counted by ``_count_calls``, a linear scanner
# that gives exactly the matches of the C2 regular expression
#   \b(?!(?:MATH)\()(?=[\w.]{0,80}[a-z_])[A-Za-z_][\w.]*[A-Za-z_]\((?!s\))(?=[\w"'\[\]()*&@:$-]|\s*\))
# (which backtracked quadratically on long dotted runs such as "a.a.a.a...": every start inside the run rescanned it).
_CALL_MATH = frozenset("sin cos tan cot sec csc sinh cosh tanh arcsin arccos arctan log ln lg exp max min det arg deg "
                       "gcd lcm mod var cov corr sup inf lim dim ker tr rank Pr E P Var Cov".split())
_CALL_MATH_MAX = max(len(x) for x in _CALL_MATH)  # longer names are never compared (no quadratic slicing)
_NAME_RUN = re.compile(r"[\w.]+")  # a maximal run of name characters (each run is matched once: linear)
_CALL_AFTER = re.compile(r"(?!s\))(?=[\w\"'\[\]()*&@:$-]|\s*\))")  # what may follow the "(" of a call
_ASCII_ID_START = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_")
_LOWER_OR_US = frozenset("abcdefghijklmnopqrstuvwxyz_")


def _count_calls(s: str) -> int:
    """Number of name calls in ``s`` (the matches of the regular expression above, counted in O(len(s)))."""
    if "(" not in s:
        return 0
    count = 0
    n = len(s)
    for m in _NAME_RUN.finditer(s):
        # A match is a suffix s[p:q] of a name run followed directly by "(" (the run holds no "(", so the "(" of a
        # match is the one right after its run); the regex's leftmost valid start p gives the run's one match.
        q = m.end()
        if q >= n or s[q] != "(" or s[q - 1] not in _ASCII_ID_START or not _CALL_AFTER.match(s, q + 1):
            continue
        r = m.start()
        # nxt: the nearest index >= p holding a lower-case letter or "_" (the look-ahead (?=[\w.]{0,80}[a-z_]) holds
        # at p when nxt - p <= 80; every index up to q - 1 is a name character). Filled right to left.
        nxt = q - 1 if s[q - 1] in _LOWER_OR_US else n + 81
        for p in range(q - 2, r - 1, -1):  # p <= q - 2: the name has at least two characters
            c = s[p]
            if c in _LOWER_OR_US:
                nxt = p
            # \b before an ASCII letter: p starts the run, or the character before it is "." (any other run character
            # is a word character)
            if c in _ASCII_ID_START and (p == r or s[p - 1] == ".") and nxt - p <= 80 \
                    and (q - p > _CALL_MATH_MAX or s[p:q] not in _CALL_MATH):
                count += 1  # some valid start exists, so the regex matches once here (only the count is used)
                break
    return count
# snake_case (two or more characters each side, so "x_i" is not), camelCase of six or more characters starting with
# two lower-case letters ("getName", not "pH", "mL", "mmHg" or "iPhone") and dotted calls ("os.path.join(").
_IDENT = re.compile(r"\b[a-z][a-z0-9]+_[a-z0-9]{2,}\w*|\b(?=\w{6})[a-z]{2,}[A-Z][a-z0-9]+\w*"
                    r"|\b[A-Za-z_]\w*\.[a-z_]\w*\(")
_END_CODE = (";", "{", "};", ");", "});")
# A brace pair holding no ";", ":", "=", quote or nested brace is set or index notation ("{1, 2, 3}", "V = {v1, v2}",
# "b[0-9]\{3\}"), not a code block or object literal: its braces are not code symbols.
_SET_LITERAL = re.compile(r"\{[^{};:\"'=\n]{0,200}\}")
# English stop words that are not keywords of common languages (and, as, by, for, from, in, is, not, on, or, with
# and all are SQL/Python keywords; "a", "i" and "do" are variable names or shell syntax): the prose test of a line
# counts only these, so lower-case SQL or Python cannot pass as prose through its keywords.
_PROSE_STOP_WORDS = frozenset(ENGLISH_STOP_WORDS - {"and", "as", "by", "for", "from", "in", "is", "not", "on", "or",
                                                    "with", "all", "a", "i", "do"})
# String literals and trailing comments, removed before the prose test of a line that has code syntax (an error
# message or a comment does not make a code line prose). Bounded, so each match attempt is O(300).
_STRING_OR_COMMENT = re.compile(r"\"[^\"\n]{0,300}\"|'[^'\n]{0,300}'|`[^`\n]{0,300}`|\s(?://|#)\s.*$")
_HAS_QUOTE_OR_COMMENT = re.compile(r"[\"'`#]|//")  # no match here: _STRING_OR_COMMENT cannot match either


def _indent_width(line: str) -> int:
    """Leading indentation in columns (a tab advances to the next multiple of four, as CommonMark)."""
    col = 0
    for ch in line:
        if ch == " ":
            col += 1
        elif ch == "\t":
            col += _TAB_STOP - col % _TAB_STOP
        else:
            break
    return col


def _stop_frac_over(toks: list[str], thr: float) -> bool:
    """Whether ``_PROSE_STOP_WORDS`` hits / len(toks) > thr (``toks`` not empty). The count only grows, so the scan
    stops at the first hit that puts the fraction over the threshold; the comparison is the same division as the
    full test, so the verdict is identical."""
    n = len(toks)
    sw = 0
    for w in toks:
        if w.lower().strip(_STOP_EDGE) in _PROSE_STOP_WORDS:
            sw += 1
            if sw / n > thr:
                return True
    return False


def code_line_kind(line: str, ex: Mapping[str, Any]) -> int:
    """``CODE``, ``WEAK`` or ``PROSE`` for one non-blank line (thresholds from the profile's ``exempt`` section).

    The line is stripped and cut to ``_SCAN_CHARS`` characters. Its math spans ($..$, \\(..\\), \\[..\\],
    [latex]..[/latex]) are removed; a line that still holds a LaTeX command, TeX markup or a stray "$" (a math span
    cut by the line wrap) is mathematics and ``PROSE``, and URLs are dropped before scoring. A line with at least
    ``code_prose_min_tokens`` tokens whose fraction of ``_PROSE_STOP_WORDS`` (English stop words that are not code
    keywords; string literals and trailing comments removed first when the line has code syntax) is over
    ``code_max_line_stopword_frac`` is ``PROSE`` whatever else it holds (a sentence with inline code is prose).
    ``CODE``: a code-syntax line start (``_CODE_START``, case-sensitive; ``_SQL_START``, case-insensitive; a CSS
    declaration; a short return/raise/yield/throw expression), or at least ``code_min_symbol_tokens`` code symbols
    (``_CODE_OPS`` outside set literals, name calls, snake_case/camelCase/dotted-call identifiers, a final ";" or "{")
    making at least ``code_min_symbol_frac`` of the tokens, or an assignment with a code symbol. ``WEAK`` (can
    continue a run, never counts toward one): other assignments, closers, comment lines, SQL clause lines, or fewer
    code symbols. Never raises; O(len(line))."""
    s = line.strip()[:_SCAN_CHARS]
    if "$" in s or "\\" in s or "[latex]" in s.lower():
        s = _MATH_SPAN.sub(" ", s).strip()
        if not s or _LATEX_CMD.search(s) or _TEX_MARKUP.search(s) or _STRAY_DOLLAR.search(s):
            return PROSE
    elif "_{" in s or "^{" in s:
        return PROSE
    if "://" in s or "www." in s:
        s = _URL.sub(" ", s).strip()  # a URL is neither prose nor code
    if "&" in s:
        s = _ENTITY.sub("e", s)
    raw_toks = s.split()
    if not raw_toks:
        return PROSE
    comment = _COMMENT.match(s) is not None
    min_toks = ex["code_prose_min_tokens"]
    thr = ex["code_max_line_stopword_frac"]
    if not comment and len(raw_toks) >= min_toks:
        # Fast path, same verdict as the full test below: a line that is not a comment line reaches the stop-word
        # test with the stripped tokens (string literals and trailing comments removed) when it has code syntax and
        # with the raw tokens otherwise. When both token lists are long enough and over the threshold the line is
        # PROSE either way, so it is decided here without running the code-syntax expressions. With no quote and no
        # "#" or "//" the two lists are the same.
        if not _HAS_QUOTE_OR_COMMENT.search(s):
            if _stop_frac_over(raw_toks, thr):
                return PROSE
        else:
            stripped = _STRING_OR_COMMENT.sub(" ", s).split()
            if len(stripped) >= min_toks and _stop_frac_over(stripped, thr) and _stop_frac_over(raw_toks, thr):
                return PROSE
    start = bool(_CODE_START.match(s) or _SQL_START.match(s) or _CSS_DECL.match(s))
    if not start:
        m = _RETURN.match(s)
        if m is not None:
            rest = m.group(1) or ""
            start = len(rest.split()) <= _RETURN_MAX_TOKENS and not _SENTENCE_BREAK.search(rest)
    if not start and comment:
        return WEAK  # a comment line ("// read the file", "# step 2") may continue a run, whatever its words
    ops = _SET_LITERAL.sub(" ", s) if "{" in s else s
    sym = (len(_CODE_OPS.findall(ops)) + _count_calls(s) + len(_IDENT.findall(s))
           + (1 if s.endswith(_END_CODE) else 0))
    toks = (_STRING_OR_COMMENT.sub(" ", s) if start or sym else s).split()
    n = len(toks)
    if n >= min_toks:
        sw = sum(1 for w in toks if w.lower().strip(_STOP_EDGE) in _PROSE_STOP_WORDS)
        if sw / n > ex["code_max_line_stopword_frac"]:
            return PROSE
    n = max(1, n)
    if start:
        return CODE
    if sym >= ex["code_min_symbol_tokens"] and sym / n >= ex["code_min_symbol_frac"]:
        return CODE
    if _ASSIGN.match(s):
        return CODE if sym else WEAK  # "x = foo(y)" or "x = 1;" is code; "f = ma" may be mathematics
    if sym or _CLOSER.match(s) or _SQL_CLAUSE.match(s):
        return WEAK
    return PROSE


def _indented_blocks(lines: list[str], skip: list[bool]) -> list[tuple[int, int]]:
    """Line ranges [start, end] of CommonMark-style indented blocks: a line indented four or more columns after a
    blank line (or at the start), continued by blank lines and lines indented four or more columns, ending before
    the next less indented non-blank line (trailing blank lines are not part of it). Not a block (own deviations,
    from the sampled rows, where extracted lists and definition lists are indented): a block inside a list item (the
    last non-blank line before it is a list item or its continuation) and a block whose first line starts with a
    list marker. Lines already removed (``skip``) end a block. One pass, O(len(lines))."""
    n = len(lines)
    out: list[tuple[int, int]] = []
    list_indent: Optional[int] = None  # content column of the open list item, None outside lists
    prev_blank = True
    i = 0
    while i < n:
        if skip[i]:
            prev_blank = True
            list_indent = None
            i += 1
            continue
        ln = lines[i]
        if not ln.strip():
            prev_blank = True
            i += 1
            continue
        ind = _indent_width(ln)
        body = ln.lstrip(" \t")
        if ind >= 4 and prev_blank and list_indent is None and not _LIST_ITEM.match(body):
            j = i
            last = i
            while j < n and not skip[j] and (not lines[j].strip() or _indent_width(lines[j]) >= 4):
                if lines[j].strip():
                    last = j
                j += 1
            out.append((i, last))
            prev_blank = False
            i = last + 1
            continue
        m = _LIST_ITEM.match(body)
        if m and ind <= (3 if list_indent is None else list_indent + 3):
            list_indent = ind + max(1, m.end())  # content column of this item
        elif list_indent is not None and not (ind >= list_indent or not prev_blank):
            list_indent = None  # a less indented paragraph after a blank line closes the list
        prev_blank = False
        i += 1
    return out


# ---- block recognisers (lane C3): multi-line constructs that per-line scoring cannot see. Each marks whole blocks of
# consecutive non-blank lines as CODE before indented blocks and runs are built; each needs syntax that ordinary prose
# (sentences, "Note: ..." lines, bullet lists, definition lists) does not have. One pass each, O(len(lines)).

# SQL statements written one clause per line. A head line starts with a statement keyword, a continuation line with a
# clause keyword or a bracket; keywords are all lower or all upper case ("Select the ..." is a sentence).
_SQL_HEAD = re.compile(r"(select|with|insert|update|delete|create)\b", re.I)
_SQL_CONT_KW = re.compile(r"(from|where|join|inner|left|right|full|outer|cross|natural|on|using|group|order|having"
                          r"|limit|offset|fetch|union|intersect|except|and|or|not|set|values|into|returning|select"
                          r"|when|then|else|end|case|window|partition|table|view|index)\b|[()]", re.I)
_SQL_REQUIRED = {"select": "from", "with": "select", "insert": ("values", "select"), "update": "set",
                 "delete": ("from", "where"), "create": ("table", "view", "index")}
# A select-list or expression line inside a statement ("  u.name,", "  count(*) as n"): only identifier, number,
# string and operator characters, at most _SQL_EXPR_MAX_TOKENS tokens.
_SQL_EXPR_CHARS = re.compile(r"[\w.*,()'\"`\[\]=<>!+\-/%:| \t;]{1,200}")
_SQL_EXPR_MAX_TOKENS = 6
# SQL structure a statement must show somewhere (keywords, commas and brackets alone are not enough: verse and
# headings have them): an operator or "*", a ";" terminator, a call "count(", a dotted name "u.id" (two or more
# characters after the dot, so "D.C" is not one), a snake_case name or a variable or parameter ("@t", "$1"); or, on
# its words, a clause pair such as "group by" / "order by" / "primary key" / "not null", a join or a values list; in
# a create statement also a column type ("id integer"). The dotted name starts only at a word start ("(?<!\w)"),
# so a long word run without a dot is scanned once, not once per letter (linear on "values (0x<60k hex>)").
_SQL_EVIDENCE = re.compile(r"[=*;<>]|\w\(|(?<!\w)[A-Za-z_]\w*\.[A-Za-z_]\w|[A-Za-z0-9]_[A-Za-z0-9]|@[A-Za-z_]|\$\d")
_SQL_EVIDENCE_WORDS = re.compile(r"\b(?:(?:group|order|partition)\s+by|primary\s+key|not\s+null|join|values"
                                 r"|references)\b")
_SQL_CREATE_WORDS = re.compile(_SQL_EVIDENCE_WORDS.pattern + r"|\b(?:int|integer|bigint|smallint|serial|varchar|char"
                               r"|text|numeric|decimal|real|float|double|boolean|bool|date|datetime|timestamp|blob)\b")
_SQL_STRIP = re.compile(r"'[^'\n]{0,300}'|\"[^\"\n]{0,300}\"|--\s.*$")  # literals and "-- " comments
_SENTENCE_PUNCT = re.compile(r"[.!?](?:\s|$)")


def _sql_words(s: str) -> list[str]:
    """Lower-cased word tokens of a statement line with string literals and "-- " comments removed."""
    return [w.lower() for w in re.findall(r"[A-Za-z_]+", _SQL_STRIP.sub(" ", s))]


def _sql_line_ok(s: str) -> bool:
    """A line that can be part of a SQL statement: no English stop word that is not an SQL keyword
    (``_PROSE_STOP_WORDS``, outside literals and comments) and no sentence punctuation."""
    body = _SQL_STRIP.sub(" ", s)
    if _SENTENCE_PUNCT.search(body):
        return False
    return not any(w.lower().strip(_STOP_EDGE) in _PROSE_STOP_WORDS for w in body.split())


def _sql_keyword_case_ok(word: str) -> bool:
    return word.islower() or word.isupper() or not any(c.isalpha() for c in word)


def _mark_sql_statements(lines: list[str], kinds: list[int]) -> None:
    """A head line (``_SQL_HEAD``) followed by continuation lines (``_SQL_CONT_KW`` at the start, or a short
    expression line), all passing ``_sql_line_ok``, ending at a line that ends with ";" or before a blank line or the
    end of the text; at least two lines, at least one continuation line starting with a clause keyword, the keyword the
    statement needs (select ... from, update ... set, ...), and SQL structure (``_SQL_EVIDENCE`` on a line, or
    ``_SQL_EVIDENCE_WORDS``, in a create statement ``_SQL_CREATE_WORDS``, on its words): every line becomes CODE. A
    rejected statement is skipped as a whole (no rescans: linear)."""
    n = len(lines)
    i = 0
    while i < n:
        if kinds[i] < 0:
            i += 1
            continue
        s = lines[i].strip()
        m = _SQL_HEAD.match(s)
        if m is None or not _sql_keyword_case_ok(m.group(1)) or not _sql_line_ok(s):
            i += 1
            continue
        j = i
        clause = False
        while j + 1 < n and kinds[j + 1] >= 0 and not lines[j].rstrip().endswith(";"):
            t = lines[j + 1].strip()
            if not _sql_line_ok(t):
                break
            c = _SQL_CONT_KW.match(t)
            if c is not None and _sql_keyword_case_ok(c.group(0)):
                clause = clause or c.group(1) is not None
            elif not (_SQL_EXPR_CHARS.fullmatch(t) and len(t.split()) <= _SQL_EXPR_MAX_TOKENS):
                break
            j += 1
        ended = lines[j].rstrip().endswith(";") or j + 1 >= n or kinds[j + 1] < 0
        head = m.group(1).lower()
        if j > i and (clause or head == "create") and ended:  # column definitions follow "create table x ("
            words = set()
            for k in range(i, j + 1):
                words.update(_sql_words(lines[k]))
            need = _SQL_REQUIRED[head]
            need_any = (need,) if isinstance(need, str) else need
            words_rx = _SQL_CREATE_WORDS if head == "create" else _SQL_EVIDENCE_WORDS
            if any(w in words for w in need_any) and (
                    any(_SQL_EVIDENCE.search(lines[k]) for k in range(i, j + 1))
                    or any(words_rx.search(" ".join(_sql_words(lines[k]))) for k in range(i, j + 1))):
                for k in range(i, j + 1):
                    kinds[k] = CODE
        i = j + 1


# JSON: a balanced {...} / [...] block of lines made only of JSON tokens, with a quoted key and colon. A number or
# literal must not run into a word character, so a digit string can be read one way only (no backtracking blow-up).
_JSON_STR = r'"(?:[^"\\\n]|\\.){0,300}"'
_JSON_LINE = re.compile(rf"(?:(?:{_JSON_STR}|-?\d{{1,30}}(?:\.\d{{1,30}})?(?:[eE][-+]?\d{{1,5}})?(?![\w.])"
                        r"|(?:true|false|null)(?!\w)|[{}\[\],:])\s*){1,400}")
_JSON_KEY = re.compile(rf"{_JSON_STR}\s*:")
_JSON_MIN_LINES = 3


def _json_depth_delta(s: str) -> tuple[int, int]:
    """(net bracket change, lowest running depth relative to the line start) outside string literals."""
    depth = low = 0
    in_str = esc = False
    for c in s:
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            low = min(low, depth)
    return depth, low


def _mark_json_blocks(lines: list[str], kinds: list[int]) -> None:
    """Within each stretch of consecutive lines that fit ``_JSON_LINE``, every top-level balanced block (from a line
    that opens a bracket at depth 0 to the line that closes it) of at least ``_JSON_MIN_LINES`` lines holding a quoted
    key becomes CODE. Linear: each line is matched once and its brackets counted once."""
    n = len(lines)
    start = -1
    depth = 0
    has_key = False
    for i in range(n + 1):
        s = lines[i].strip() if i < n and kinds[i] >= 0 else ""
        if not s or len(s) > _SCAN_CHARS or not _JSON_LINE.fullmatch(s):
            start, depth, has_key = -1, 0, False  # the stretch ends: an open block is dropped
            continue
        delta, low = _json_depth_delta(s)
        if start < 0:
            if low < 0 or delta <= 0 or not s.startswith(("{", "[")):
                continue  # a block starts on a line that opens at depth 0
            start, depth, has_key = i, 0, False
        elif depth + low < 0:
            start, depth, has_key = -1, 0, False  # closes more than it opened: not a block
            continue
        depth += delta
        has_key = has_key or _JSON_KEY.search(s) is not None
        if depth == 0:
            if has_key and i - start + 1 >= _JSON_MIN_LINES:
                for k in range(start, i + 1):
                    kinds[k] = CODE
            start, has_key = -1, False


# YAML: lower-case keys ("image: nginx", "ports:") and "- item" lines with consistent indentation and no sentence
# punctuation, holding at least three keys and real nesting (two parent keys, or three open indentation levels). A
# parent key is a key without a value, followed by a deeper line. Flat "key: value" lists and bullet lists (prose
# "Note: ..." lines are capitalised anyway) never have that structure.
_YAML_KEY = re.compile(r"( *)(- +)?([a-z_][\w.-]{0,40}):(?:[ ]+(\S.{0,120}))?")
_YAML_ITEM = re.compile(r"( *)(- +)(\S.{0,120})")
_YAML_MIN_LINES = 3
_YAML_MIN_KEYS = 3
# Nesting alone is not enough: an outline of lower-case words ("pros:" / "  price: cheap for what you get",
# "ingredients:" / "  flour: 2 cups") has it too. A block needs one line with configuration syntax: a key with "_",
# "-" or "." or in camelCase ("runs-on", "max_size", "apiVersion"), or a value that is a boolean or null, a quoted
# string, a dotted version ("1.0.0"), a flow list or map, an anchor or alias, a template ("${x}", "{{ x }}",
# "<%= x %>"), a URL, a path or a reference ("actions/checkout", "nginx:1.19", "a=b", "x@v4"). Plain numbers, times
# and words are not.
_YAML_CODE_KEY = re.compile(r"[\w.-]*(?:[_.-]|[a-z][A-Z])[\w.-]*")
_YAML_CODE_VALUE = re.compile(
    r"(?:true|false|null|~|[\"'].*[\"']|v?\d+\.\d+\.\d+\S*|[\[{&*!|<>].*)"
    r"|\S*(?:[A-Za-z_]/[A-Za-z_.]|[A-Za-z]:[\w/]|\$\{|\{\{|://|[\w)]=|\w@\w)\S*")


def _mark_yaml_blocks(lines: list[str], kinds: list[int]) -> None:
    """Consecutive non-blank YAML lines (``_YAML_KEY`` / ``_YAML_ITEM`` on the line without its line end, spaces only
    for indentation, values without sentence punctuation). Indentation must be consistent: after a parent key the
    next line is deeper than the key (or a "- " item at the key's column), otherwise a line returns to a column that is
    still open; a "- key: value" item opens the column of its key. A stretch of at least ``_YAML_MIN_LINES`` lines with
    ``_YAML_MIN_KEYS`` keys, two parent keys or three open levels, and one line with configuration syntax
    (``_YAML_CODE_KEY`` / ``_YAML_CODE_VALUE``) becomes CODE. Linear: the scan resumes at the line that ended a
    stretch."""
    n = len(lines)
    i = 0
    while i < n:
        j = i
        stack: list[int] = []  # open indentation columns
        keys = parents = depth = 0
        evidence = False
        parent_col = -1  # column of the previous line's key when it was a parent key, else -1
        while j < n and kinds[j] >= 0:
            ln = lines[j].rstrip()
            mk = _YAML_KEY.fullmatch(ln)
            mi = None if mk else _YAML_ITEM.fullmatch(ln)
            if mk is not None:
                ind, dash, value = len(mk.group(1)), mk.group(2) or "", mk.group(4) or ""
            elif mi is not None:
                ind, dash, value = len(mi.group(1)), mi.group(2), mi.group(3)
            else:
                break
            if value and _SENTENCE_PUNCT.search(value):
                break
            evidence = evidence or (mk is not None and _YAML_CODE_KEY.fullmatch(mk.group(3)) is not None) \
                or (value != "" and _YAML_CODE_VALUE.fullmatch(value) is not None)
            col = ind + len(dash)  # where this line's key (or item value) starts
            if not stack:
                stack.append(ind)
            elif parent_col >= 0:
                if not (ind > parent_col or (ind == parent_col and dash)):
                    break
                parents += 1
                if ind > stack[-1]:
                    stack.append(ind)
            else:
                while stack and ind < stack[-1]:
                    stack.pop()
                if not stack or stack[-1] != ind:
                    break
            if mk is not None and dash and col > stack[-1]:
                stack.append(col)  # the mapping inside a "- key: value" item continues at the key's column
            depth = max(depth, len(stack))
            parent_col = col if mk is not None and not value else -1
            keys += mk is not None
            j += 1
        if j - i >= _YAML_MIN_LINES and keys >= _YAML_MIN_KEYS and (parents >= 2 or depth >= 3) and evidence:
            for k in range(i, j):
                kinds[k] = CODE
        i = max(j, i + 1)


# Makefile: a rule line ("all: main.o util.o", "clean:") followed by tab-indented recipe lines; variable lines
# ("CC=gcc") right above the rule belong to it.
_MAKE_RULE = re.compile(r"[\w.%$(){}/-]+(?:[ \t]+[\w.%$(){}/-]+){0,30}[ \t]*::?(?![=:])"
                        r"(?:[ \t]+[^\s=#;][^=#;]{0,300})?")
_MAKE_VAR = re.compile(r"[A-Za-z_][A-Za-z0-9_]*[ \t]*[:+?]?=")
_MAKE_AUTO = re.compile(r"\$[({@<^?*]")


def _mark_makefile_rules(lines: list[str], kinds: list[int]) -> None:
    """A rule line (``_MAKE_RULE``, no English stop word) followed by one or more lines that start with a tab and
    are not prose (or hold a make variable such as "$(CC)" or "$@"), at least one of them CODE or holding a make
    variable: the rule, its recipe and the variable lines right above it become CODE. Linear."""
    n = len(lines)
    i = 0
    while i < n:
        s = lines[i].strip()
        if kinds[i] < 0 or lines[i][:1] in " \t" or not _MAKE_RULE.fullmatch(s) \
                or any(w.lower() in _PROSE_STOP_WORDS for w in re.findall(r"[A-Za-z]+", s)):
            i += 1
            continue
        j = i
        strong = False
        while j + 1 < n and kinds[j + 1] >= 0 and lines[j + 1].startswith("\t"):
            auto = _MAKE_AUTO.search(lines[j + 1]) is not None
            if kinds[j + 1] == PROSE and not auto:
                break
            strong = strong or auto or kinds[j + 1] == CODE
            j += 1
        if j > i and strong:
            a = i
            while a > 0 and kinds[a - 1] >= 0 and _MAKE_VAR.match(lines[a - 1]):
                a -= 1
            for k in range(a, j + 1):
                kinds[k] = CODE
        i = j + 1


# Minified code: one long line dense in ";{}()=" with few spaces (JavaScript or CSS bundles).
_MINIFIED_MIN_CHARS = 200
_MINIFIED_WINDOW = 2000
_MINIFIED_MAX_SPACE_FRAC = 0.10
_MINIFIED_MIN_DENSITY = 0.08


def _is_minified(s: str) -> bool:
    """A stripped line of at least ``_MINIFIED_MIN_CHARS`` characters whose first ``_MINIFIED_WINDOW`` characters hold
    at most ``_MINIFIED_MAX_SPACE_FRAC`` spaces or tabs, at least ``_MINIFIED_MIN_DENSITY`` of ";{}()=", three ";",
    two braces (bundles always have blocks; chemical notations such as SMILES and InChI, dense in "();=", have none)
    and no TeX markup. O(min(len(s), _MINIFIED_WINDOW))."""
    if len(s) < _MINIFIED_MIN_CHARS:
        return False
    w = s[:_MINIFIED_WINDOW]
    semi, brace, paren = w.count(";"), w.count("{") + w.count("}"), w.count("(") + w.count(")")
    if semi < 3 or brace < 2:
        return False
    if w.count(" ") + w.count("\t") > _MINIFIED_MAX_SPACE_FRAC * len(w):
        return False
    if (semi + brace + paren + w.count("=")) < _MINIFIED_MIN_DENSITY * len(w):
        return False
    return not (_LATEX_CMD.search(w[:_SCAN_CHARS]) or _TEX_MARKUP.search(w[:_SCAN_CHARS]))


def _code_spans(lines: list[str], ex: Mapping[str, Any]) -> list[tuple[int, int]]:
    """Line ranges [start, end] of detected unfenced code (see the module docstring): indented blocks with at least
    one ``CODE`` line and ``CODE``+``WEAK`` lines making at least ``indented_min_code_frac`` of their non-blank
    lines (``indented_code``), and runs of ``CODE``/``WEAK`` lines (at most ``code_max_blank_gap`` blank lines in a
    row inside) that start and end on a ``CODE`` line, hold at least ``code_min_run_lines`` ``CODE`` lines and whose
    ``CODE`` lines are at least ``code_min_run_frac`` of their non-blank lines (``code_runs``). A run that fails as a
    whole is split where more than ``code_max_noncode_gap`` non-``CODE`` lines (``WEAK`` or blank) follow each other,
    and each part is judged on its own (``_split_run``). Before that, the block recognisers (SQL statements, JSON,
    YAML, Makefile rules) turn whole blocks into ``CODE`` lines, and a minified line is ``CODE`` and carries its run
    on its own (it stands for at least ``code_min_run_lines`` lines). Each line is scored once; O(len(lines))."""
    n = len(lines)
    kinds: list[int] = [-1] * n  # -1 blank
    dense = [False] * n  # minified lines
    for i, ln in enumerate(lines):
        if ln.strip():
            kinds[i] = code_line_kind(ln, ex)
            if len(ln) >= _MINIFIED_MIN_CHARS and _is_minified(ln.strip()):
                kinds[i] = CODE
                dense[i] = True
    _mark_sql_statements(lines, kinds)
    _mark_json_blocks(lines, kinds)
    _mark_yaml_blocks(lines, kinds)
    _mark_makefile_rules(lines, kinds)
    taken = [False] * n
    spans: list[tuple[int, int]] = []
    if ex.get("indented_code"):
        for a, b in _indented_blocks(lines, taken):
            ks = [k for k in kinds[a:b + 1] if k >= 0]
            if ks and CODE in ks and sum(1 for k in ks if k != PROSE) / len(ks) >= ex["indented_min_code_frac"]:
                spans.append((a, b))
                for k in range(a, b + 1):
                    taken[k] = True
    if ex.get("code_runs"):
        gap = int(ex["code_max_blank_gap"])
        i = 0
        while i < n:
            if taken[i] or kinds[i] != CODE:
                i += 1
                continue
            last_code = i  # i: first CODE line of the run; extend while CODE/WEAK lines (and short gaps) follow
            blanks = 0
            j = i + 1
            while j < n and not taken[j]:
                k = kinds[j]
                if k == -1:
                    blanks += 1
                    if blanks > gap:
                        break
                elif k == PROSE:
                    break
                else:
                    blanks = 0
                    if k == CODE:
                        last_code = j
                j += 1
            if _run_ok(kinds, dense, i, last_code, ex):
                spans.append((i, last_code))
            else:
                spans.extend(_split_run(kinds, dense, i, last_code, ex))
            i = last_code + 1
    spans.sort()
    return spans


def _run_ok(kinds: list[int], dense: list[bool], a: int, b: int, ex: Mapping[str, Any]) -> bool:
    """Whether the run [a, b] (from a CODE line to a CODE line) is code: at least ``code_min_run_lines`` CODE lines
    (or one minified line) making at least ``code_min_run_frac`` of its non-blank lines. O(b - a)."""
    code = nonblank = 0
    heavy = False
    for k in range(a, b + 1):
        if kinds[k] >= 0:
            nonblank += 1
            if kinds[k] == CODE:
                code += 1
                heavy = heavy or dense[k]
    return (code >= ex["code_min_run_lines"] or heavy) and code / nonblank >= ex["code_min_run_frac"]


def _split_run(kinds: list[int], dense: list[bool], a: int, b: int,
               ex: Mapping[str, Any]) -> list[tuple[int, int]]:
    """A run that fails as a whole (diluted by long stretches of WEAK lines, closers or comments) is cut where more
    than ``code_max_noncode_gap`` non-CODE lines (WEAK or blank) follow each other; each part, from a CODE line to a
    CODE line, is judged on its own (``_run_ok``). A run that passes as a whole is never cut, so WEAK lines inside
    accepted code stay removed. O(b - a)."""
    limit = int(ex["code_max_noncode_gap"])
    out: list[tuple[int, int]] = []
    start = last = a
    noncode = 0
    for k in range(a + 1, b + 1):
        if kinds[k] == CODE:
            if noncode > limit:  # close the part [start, last] and start a new one here
                if _run_ok(kinds, dense, start, last, ex):
                    out.append((start, last))
                start = k
            last = k
            noncode = 0
        else:
            noncode += 1
    if start != a and _run_ok(kinds, dense, start, last, ex):  # the last part (the whole run is never re-judged)
        out.append((start, last))
    return out


class ExemptSplit(NamedTuple):
    prose: str  # the text outside the removed spans
    exempt_chars: int  # characters removed (all kinds of span)
    spans: int  # number of removed spans (all kinds)
    code_chars: int = 0  # of which: characters in detected unfenced code (indented blocks and code runs)
    code_spans: int = 0  # of which: number of detected unfenced code spans


def split_exempt(text: str, ex: Mapping[str, Any]) -> ExemptSplit:
    """Remove closed fenced blocks, <pre> elements (whatever they contain) and detected unfenced code (indented
    blocks and code runs) from the text used for the prose statistics (see the module docstring). Removal never
    makes a document pass on its own."""
    cur = text
    removed = 0
    spans = 0
    if ex.get("fenced_code") and ("```" in cur or "~~~" in cur):
        lines = cur.split("\n")
        keep = [True] * len(lines)
        last = len(lines) - 1
        for a, b in _fenced_spans(lines):
            spans += 1
            for k in range(a, b + 1):
                keep[k] = False
                removed += len(lines[k]) + (k < last)  # its newline, when it has one
        cur = "\n".join(ln for ln, kp in zip(lines, keep) if kp)
    if ex.get("pre_blocks") and "<" in cur:
        found = _pre_spans(cur)
        if found:
            parts: list[str] = []
            last = 0
            for start, end in found:
                parts.append(cur[last:start])
                parts.append("\n")
                removed += end - start
                last = end
            parts.append(cur[last:])
            spans += len(found)
            cur = "".join(parts)
    code_chars = 0
    code_spans = 0
    if ex.get("indented_code") or ex.get("code_runs"):
        lines = cur.split("\n")
        found_lines = _code_spans(lines, ex)
        if found_lines:
            keep = [True] * len(lines)
            last = len(lines) - 1
            for a, b in found_lines:
                code_spans += 1
                for k in range(a, b + 1):
                    keep[k] = False
                    code_chars += len(lines[k]) + (k < last)  # its newline, when it has one
            cur = "\n".join(ln for ln, kp in zip(lines, keep) if kp)
    return ExemptSplit(cur, removed + code_chars, spans + code_spans, code_chars, code_spans)


# --------------------------------------------------------------------------- Gopher quality

def gopher_quality(text: str, p: Mapping[str, Any]) -> Result:
    """datatrove GopherQualityFilter semantics (whitespace tokenisation), except that the alphabetic-word fraction
    counts alpha words (a letter and no digit, see the module docstring)."""
    all_words = text.split()
    n_all = len(all_words)
    words = [w for w in all_words if not all(c in _PUNCT for c in w)]
    n = len(words)
    st: Stats = {"words": n}
    if n == 0 or n < p["min_words"]:
        return False, "gopher_too_few_words", st
    if n > p["max_words"]:
        return False, "gopher_too_many_words", st
    mean = sum(len(w) for w in words) / n
    st["mean_word_len"] = round(mean, 3)
    if mean < p["min_mean_word_len"]:
        return False, "gopher_mean_word_len_low", st
    if mean > p["max_mean_word_len"]:
        return False, "gopher_mean_word_len_high", st
    hash_ratio = text.count("#") / n_all
    ell_ratio = (text.count("...") + text.count("…")) / n_all
    st["hash_ratio"] = round(hash_ratio, 4)
    st["ellipsis_ratio"] = round(ell_ratio, 4)
    if hash_ratio > p["max_hash_ratio"]:
        return False, "gopher_hash_ratio", st
    if ell_ratio > p["max_ellipsis_ratio"]:
        return False, "gopher_ellipsis_ratio", st
    lines = text.splitlines()
    if lines:
        bullets = sum(1 for ln in lines if ln.lstrip().startswith(("•", "-")))
        ell_lines = sum(1 for ln in lines if ln.rstrip().endswith(("...", "…")))
        st["bullet_line_frac"] = round(bullets / len(lines), 4)
        st["ellipsis_line_frac"] = round(ell_lines / len(lines), 4)
        if bullets / len(lines) > p["max_bullet_line_frac"]:
            return False, "gopher_bullet_lines", st
        if ell_lines / len(lines) > p["max_ellipsis_line_frac"]:
            return False, "gopher_ellipsis_lines", st
    alpha = sum(1 for w in all_words if is_alpha_word(w)) / n_all  # a token with a digit is not alphabetic
    st["alpha_word_frac"] = round(alpha, 4)
    if alpha < p["min_alpha_word_frac"]:
        return False, "gopher_alpha_word_frac", st
    hits = len(GOPHER_STOP_WORDS.intersection(all_words))
    st["stopword_hits"] = hits
    if hits < p["min_stopwords"]:
        return False, "gopher_stopwords", st
    return True, "ok", st


# --------------------------------------------------------------------------- Gopher repetition

def _dup_counts(items: list[str]) -> tuple[int, int]:
    seen: set[str] = set()
    n_dup = 0
    chars = 0
    for it in items:
        if it in seen:
            n_dup += 1
            chars += len(it)
        else:
            seen.add(it)
    return n_dup, chars


def _top_ngram_chars(words: list[str], n: int) -> int:
    """datatrove find_top_duplicate: n-grams joined with a space; score = len(top gram) * its count (also when 1)."""
    if len(words) < n:
        return 0
    c = Counter(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))
    gram, cnt = c.most_common(1)[0]
    return len(gram) * cnt


def _dup_ngram_chars(words: list[str], n: int) -> int:
    seen: set[str] = set()
    repeated = 0
    idx = 0
    limit = len(words) - n + 1
    while idx < limit:
        g = "".join(words[idx:idx + n])
        if g in seen:
            repeated += len(g)
            idx += n
        else:
            seen.add(g)
            idx += 1
    return repeated


def gopher_repetition(text: str, p: Mapping[str, Any]) -> Result:
    """datatrove GopherRepetitionFilter semantics: line, paragraph, top 2-4-gram and duplicate 5-10-gram rules."""
    st: Stats = {}
    total = len(text)
    if total == 0:
        return False, "repetition_empty", st
    paras = [x for x in re.split(r"\n{2,}", text.strip()) if x]
    lines = [x for x in re.split(r"\n+", text) if x]
    if paras:
        d, c = _dup_counts(paras)
        st["dup_para_frac"] = round(d / len(paras), 4)
        st["dup_para_char_frac"] = round(c / total, 4)
        if d / len(paras) > p["max_dup_para_frac"]:
            return False, "rep_dup_paragraph_frac", st
        if c / total > p["max_dup_para_char_frac"]:
            return False, "rep_dup_paragraph_chars", st
    if lines:
        d, c = _dup_counts(lines)
        st["dup_line_frac"] = round(d / len(lines), 4)
        st["dup_line_char_frac"] = round(c / total, 4)
        if d / len(lines) > p["max_dup_line_frac"]:
            return False, "rep_dup_line_frac", st
        if c / total > p["max_dup_line_char_frac"]:
            return False, "rep_dup_line_chars", st
    words = text.split()
    for k, thr in sorted(p["top_ngram_char_frac"].items(), key=lambda kv: int(kv[0])):
        frac = _top_ngram_chars(words, int(k)) / total
        st[f"top_{k}gram_char_frac"] = round(frac, 4)
        if frac > thr:
            return False, f"rep_top_{k}gram", st
    for k, thr in sorted(p["dup_ngram_char_frac"].items(), key=lambda kv: int(kv[0])):
        frac = min(1.0, _dup_ngram_chars(words, int(k)) / total)
        st[f"dup_{k}gram_char_frac"] = round(frac, 4)
        if frac > thr:
            return False, f"rep_dup_{k}gram", st
    return True, "ok", st


# --------------------------------------------------------------------------- C4 line cleaner

_CITATION = re.compile(r"\[\d*]|\[edit]|\[citation needed]")
# The lookbehind makes a run of terminators start one match attempt, not one per character (a run of n that never ends
# a sentence cost O(n^2) without it); the matches are the same ones.
_SENT_END = re.compile(r"(?<![.!?])[.!?]+[\"”']?(?:\s|$)")


def _c4_run(text: str, c4: Mapping[str, Any]) -> tuple[str, Stats, Optional[str]]:
    """datatrove C4QualityFilter line logic. -> (cleaned, stats, doc_drop_reason or None)."""
    term = tuple(c4["terminal_chars"])
    phrases = tuple(c4["line_phrases"])
    drop_words = tuple(c4.get("line_drop_words", ("javascript",)))
    doc_phrases = tuple(c4["doc_phrases"])
    kept: list[str] = []
    dropped: Counter = Counter()
    nonempty = 0
    sentences = 0
    doc_reason: Optional[str] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        nonempty += 1
        words = line.split()
        if c4["max_word_len"] != -1 and any(len(w) > c4["max_word_len"] for w in words):
            dropped["long_word"] += 1
            continue
        if c4.get("remove_citations"):
            line = _CITATION.sub("", line)
        if c4.get("filter_terminal_punct") and (not line.endswith(term) or line.endswith("...")):
            dropped["no_terminal_punct"] += 1
            continue
        if len(words) < c4["min_words_per_line"]:
            dropped["short_line"] += 1
            continue
        low = line.lower()
        if any(ph in low for ph in doc_phrases):
            doc_reason = "c4_doc_phrase"
            break
        if any(w in low for w in drop_words):
            dropped["javascript"] += 1
            continue
        if c4.get("drop_curly_bracket") and "{" in line:
            doc_reason = "c4_curly_bracket"
            break
        if any(ph in low for ph in phrases):
            dropped["boilerplate"] += 1
            continue
        sentences += max(1, len(_SENT_END.findall(line)))
        kept.append(line)
    return "\n".join(kept).strip(), {"lines_in": nonempty, "lines_kept": len(kept), "sentences": sentences,
                                     "dropped": dict(dropped)}, doc_reason


def c4_clean_lines(text: str, c4: Mapping[str, Any]) -> tuple[str, Stats]:
    """The C4 line cleaner: cleaned text plus stats (``stats["doc_drop"]`` is the doc-level reason or None)."""
    cleaned, st, doc_reason = _c4_run(text, c4)
    st["doc_drop"] = doc_reason
    return cleaned, st


def c4_doc_filter(text: str, c4: Mapping[str, Any]) -> tuple[bool, str, Stats, str]:
    """Line cleaner plus doc-level C4 rules. -> (keep, reason, stats, cleaned_text)."""
    cleaned, st, doc_reason = _c4_run(text, c4)
    if doc_reason:
        return False, doc_reason, st, text
    if st["lines_in"] and st["lines_kept"] / st["lines_in"] < c4["min_kept_line_frac"]:
        return False, "c4_too_few_lines_kept", st, cleaned
    if st["sentences"] < c4["min_sentences"]:
        return False, "c4_too_few_sentences", st, cleaned
    return True, "ok", st, cleaned


# --------------------------------------------------------------------------- FineWeb heuristics

def fineweb_rules(text: str, fw: Mapping[str, Any]) -> Result:
    """datatrove FineWebQualityFilter semantics. ``evaluate_document`` passes the C4-edited text, as the datatrove
    FineWeb pipeline does."""
    lines = [ln for ln in text.split("\n") if ln.strip() != ""]
    st: Stats = {}
    if not lines:
        return False, "fineweb_empty", st
    stops = tuple(fw["stop_chars"])
    lp = sum(1 for ln in lines if ln.endswith(stops)) / len(lines)
    short = sum(1 for ln in lines if len(ln) <= fw["short_line_len"]) / len(lines)
    denom = len(text.replace("\n", ""))
    _, dup_chars = _dup_counts(lines)
    cdup = dup_chars / denom if denom else 1.0
    nwords = max(1, len(text.split()))
    nl_ratio = text.count("\n") / nwords
    st.update(line_punct_ratio=round(lp, 4), short_line_ratio=round(short, 4),
              char_dup_ratio=round(cdup, 4), newline_ratio=round(nl_ratio, 4))
    if lp < fw["min_line_punct_ratio"]:
        return False, "fineweb_line_punct", st
    if short > fw["max_short_line_ratio"]:
        return False, "fineweb_short_lines", st
    if cdup > fw["max_char_dup_ratio"]:
        return False, "fineweb_char_dup", st
    if nl_ratio > fw["max_newline_ratio"]:
        return False, "fineweb_newline_ratio", st
    return True, "ok", st


# --------------------------------------------------------------------------- English (rule based)

def english_check(text: str, e: Mapping[str, Any], *, judge_stopwords: bool = True,
                  min_stopword_frac: Optional[float] = None) -> Result:
    """Latin-script fraction of letters, ASCII fraction of non-space characters and (unless ``judge_stopwords`` is
    False) the English stop-word fraction over every non-symbol token (digit-bearing ones included). Always judged:
    a text without letters fails (``english_no_letters``), and so does a stop-word check without tokens."""
    letters = [c for c in text if c.isalpha()]
    st: Stats = {"letters": len(letters)}
    if not letters:
        return False, "english_no_letters", st
    latin = sum(1 for c in letters if c < "ɐ") / len(letters)
    nonspace = [c for c in text if not c.isspace()]
    ascii_frac = sum(1 for c in nonspace if c < "\u0080") / max(1, len(nonspace))
    st.update(latin_frac=round(latin, 4), ascii_frac=round(ascii_frac, 4))
    if latin < e["min_latin_frac"]:
        return False, "english_non_latin", st
    if ascii_frac < e["min_ascii_frac"]:
        return False, "english_non_ascii", st
    if not judge_stopwords:
        return True, "ok", st
    hits, denom = _stopword_stats(text)
    sw = hits / denom if denom else 0.0
    st["stopword_frac"] = round(sw, 4)
    if sw < (e["min_stopword_frac"] if min_stopword_frac is None else min_stopword_frac):
        return False, "english_stopword_frac", st
    return True, "ok", st


class _Prep(NamedTuple):
    split: ExemptSplit
    prose_words: int  # alpha words of the remainder


def _prepare(text: str, p: Mapping[str, Any]) -> _Prep:
    sp = split_exempt(text, p["exempt"])
    return _Prep(sp, len(alpha_words_of(sp.prose)))


def prose_floor(p: Mapping[str, Any]) -> int:
    """Alpha words the prose remainder of a document with removed spans needs: the family's ``min_words`` or
    ``exempt.min_prose_words``, whichever is larger (code words and digit-bearing tokens never count)."""
    return max(int(p["min_words"]), int(p["exempt"]["min_prose_words"]))


def _english_prepared(text: str, prep: _Prep, p: Mapping[str, Any]) -> Result:
    """With removed spans: the remainder needs ``prose_floor`` words, the FULL text must pass the whole English check,
    then the remainder must pass it too. Without removed spans the text is checked once."""
    if not prep.split.exempt_chars:
        return english_check(text, p["english"])
    st: Stats = {"prose_words": prep.prose_words}
    if prep.prose_words < prose_floor(p):
        return False, "prose_too_short", st
    ok, reason, full = english_check(text, p["english"])
    st["full"] = full
    if not ok:
        return ok, reason, st
    ok, reason, rem = english_check(prep.split.prose, p["english"])
    st.update(rem)
    return ok, reason, st


def english_for_document(text: str, p: Mapping[str, Any]) -> Result:
    """The English verdict ``evaluate_document`` gives (same span removal, full-text and remainder checks)."""
    return _english_prepared(text, _prepare(text, p), p)


# --------------------------------------------------------------------------- document driver

def _share_too_high(text: str, sp: ExemptSplit, ex: Mapping[str, Any]) -> bool:
    """Removed share over ``max_exempt_frac`` of the characters, or more than ``max_removed_chars`` characters
    (either limit may be null = off)."""
    frac, cap_chars = ex["max_exempt_frac"], ex["max_removed_chars"]
    if frac is not None and sp.exempt_chars / len(text) > frac:
        return True
    return cap_chars is not None and sp.exempt_chars > cap_chars


def evaluate_document(text: str, family: str, cfg: ProseConfig) -> DocResult:
    """Order: upper word bound (all non-symbol words) -> span removal -> without removed spans: ``min_words`` alpha
    words on the text; with them: remainder floor (``prose_floor`` alpha words: ``prose_too_short``), then the
    removed-share caps
    (``exempt_share_too_high``) -> English (full text, then remainder) -> full-text Gopher repetition (only when
    spans were removed) -> on the prose remainder: Gopher repetition, Gopher quality (family thresholds) -> C4 (edits
    the text) -> FineWeb on the C4-edited text. With no removed span the remainder is the raw text, which gives the
    datatrove examples/fineweb.py order for web_rule. First failing rule decides; nothing in a removed span can make
    a document pass."""
    p = cfg.profile(family)
    ex = p["exempt"]
    stats: Stats = {"family": family, "chars_in": len(text)}
    total_words = len(words_of(text))
    stats["words_total"] = total_words
    if total_words > p["max_words"]:
        return DocResult(False, "gopher_too_many_words", stats, text)
    prep = _prepare(text, p)
    sp = prep.split
    stats["exempt_chars"] = sp.exempt_chars
    stats["exempt_spans"] = sp.spans
    stats["code_chars"] = sp.code_chars
    stats["code_spans"] = sp.code_spans
    stats["prose_words"] = prep.prose_words
    if not sp.exempt_chars:
        if prep.prose_words < p["min_words"]:  # alpha words: digit-bearing tokens never reach the floor
            return DocResult(False, "gopher_too_few_words", stats, text)
    else:
        if prep.prose_words < prose_floor(p):  # before the share cap: an all-code document is prose_too_short
            return DocResult(False, "prose_too_short", stats, text)
        stats["exempt_frac"] = round(sp.exempt_chars / len(text), 4)
        if _share_too_high(text, sp, ex):
            return DocResult(False, "exempt_share_too_high", stats, text)
    ok, reason, st = _english_prepared(text, prep, p)
    stats["english"] = st
    if not ok:
        return DocResult(False, reason, stats, text)
    checks = []
    if sp.exempt_chars:
        checks.append(("repetition_full", lambda: gopher_repetition(text, p)))  # spans included
    # The remainder gets the family's own thresholds, min_words included (never zeroed).
    checks += [("repetition", lambda: gopher_repetition(sp.prose, p)), ("quality", lambda: gopher_quality(sp.prose, p))]
    for name, fn in checks:
        ok, reason, st = fn()
        stats[name] = st
        if not ok:
            return DocResult(False, reason, stats, text)
    cleaned = text
    if p["c4"].get("enabled"):
        ok, reason, st, cleaned = c4_doc_filter(text, p["c4"])
        stats["c4"] = st
        if not ok:
            return DocResult(False, reason, stats, cleaned)
    if p["fineweb"].get("enabled"):
        ok, reason, st = fineweb_rules(cleaned, p["fineweb"])
        stats["fineweb"] = st
        if not ok:
            return DocResult(False, reason, stats, cleaned)
    return DocResult(True, "ok", stats, cleaned)
