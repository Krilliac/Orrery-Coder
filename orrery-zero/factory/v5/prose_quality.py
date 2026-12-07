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
``m/s²``: ``'²'.isdigit()`` is True) never count as prose. Known gap: unfenced or indented code made of alphabetic
tokens (SQL, Python) is not detected yet; it is tracked as lane C2. Indented blocks are not removed spans. An "alpha
word" is a whitespace token with at least one letter and no digit. The document word floor (``min_words``) and the
remainder floor (``prose_floor``) count alpha words only; the Gopher alphabetic-word fraction counts alpha words over all tokens; the English stop-word fraction divides
by every non-symbol token, digit-bearing ones included. The upper bound ``max_words`` and the Gopher mean word length
count every non-symbol token.

Code spans are never a reason to keep a document. In qa, textbooks and papers (web_rule, wiki and books_pd remove
nothing), closed fenced blocks and ``<pre>`` elements are removed from the PROSE statistics, whatever they contain.
Fences follow CommonMark: an opener is three or more backticks or tildes indented at most three spaces (a tab or four
spaces make an indented line, not a fence), and a backtick opener whose info string holds a backtick is not an
opener; the closer is a line of the same character, at least as many marks, indented at most three spaces and
followed only by spaces or tabs; an unclosed fence removes nothing. Inline ``<code>``, indented blocks and math are
never removed. A document with removed spans then has to pass, in this order:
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

Config: ``ProseConfig`` is strict. The schema must be ``orrery-prose-quality-v2`` and every section (top level,
``base``, each family, and ``english``/``exempt``/``c4``/``fineweb``/n-gram tables inside them) may hold only known
keys; an unknown, removed or misspelt key raises ValueError naming it, and every merged profile must hold every
required key.

Ownership: ``ProseConfig`` is immutable after load (cached profiles must not be mutated); all functions are
thread-safe and allocate per call. Complexity: linear in text size plus O(words * 9) n-gram scans.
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
SCHEMA = "orrery-prose-quality-v2"
RULES_VERSION = "prose-quality-6.0.0"

FAMILIES = ("web_rule", "wiki", "books_pd", "textbooks", "papers", "qa")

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
    "exempt": frozenset({"fenced_code", "max_exempt_frac", "max_removed_chars", "min_prose_words", "pre_blocks"}),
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


def _check_required(where: str, prof: Mapping[str, Any]) -> None:
    for k in sorted(_PROFILE_KEYS):
        if k not in prof:
            raise ValueError(f"prose quality config {where} lacks required key {k}")
    for sec, need in _REQUIRED_SECTION.items():
        need = need | (_REQUIRED_WHEN_ENABLED.get(sec, frozenset()) if prof[sec].get("enabled") else frozenset())
        for k in sorted(need):
            if k not in prof[sec]:
                raise ValueError(f"prose quality config {where}.{sec} lacks required key {k}")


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


class ExemptSplit(NamedTuple):
    prose: str  # the text outside the removed spans
    exempt_chars: int  # characters removed
    spans: int  # number of removed spans


def split_exempt(text: str, ex: Mapping[str, Any]) -> ExemptSplit:
    """Remove closed fenced blocks and <pre> elements, whatever they contain, from the text used for the prose
    statistics (see the module docstring). Removal never makes a document pass on its own."""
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
    return ExemptSplit(cur, removed, spans)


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
_SENT_END = re.compile(r"[.!?]+[\"”']?(?:\s|$)")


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
