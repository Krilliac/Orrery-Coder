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
    ``split_into_words``); this module splits on whitespace (stdlib only).
  * C4 (Raffel et al. 2020, section 2.2) as implemented by datatrove ``C4QualityFilter``: lines are stripped;
    lines with a word over 1000 chars, lines under 3 words, lines containing "javascript" and the policy phrases
    (terms of use, privacy policy, cookie policy, uses cookies, use of cookies, use cookies) are dropped; the page is
    dropped when a surviving line has "lorem ipsum" or "{" or when fewer than 5 sentences remain; Wikipedia-style
    citation markers ([1], [edit], [citation needed]) are removed. The terminal-punctuation line filter exists
    (``filter_terminal_punct``) but is OFF for web_rule, exactly as datatrove examples/fineweb.py runs
    ``C4QualityFilter(filter_no_terminal_punct=False)``. Sentence counting uses a regex, not nltk (UNCONFIRMED
    deviation). ``min_kept_line_frac`` is own.
  * FineWeb heuristics (Penedo et al. 2024, datatrove ``FineWebQualityFilter``): line ends with a TERMINAL_PUNCTUATION
    character (the 159-entry set from datatrove ``utils/text.py``, stored in the config) >= 0.12 of lines; lines of
    <= 30 chars at most 0.67; duplicate-line chars over ``len(text without "
")`` at most 0.01; newlines per word
    at most 0.3. They run on the raw document, not on the C4-cleaned text, so they can fire.
  * Own (chosen here, not published): every threshold of the non-web profiles (wiki, books_pd, textbooks, papers,
    qa), all ``english`` thresholds, the per-family ``max_bytes``, and the code-exemption sanity limits.

Code/math exemption: fenced code (a fence must start a line and have a matching closing fence; an unclosed fence
exempts nothing), <pre>/<code> HTML, optionally indented blocks and math spans are removed before the prose ratios
run, but only spans that look like code: no line over ``max_line_len``, a symbol fraction of at least
``min_symbol_frac`` (not for math) and, below ``strong_symbol_frac`` symbols, an English stop-word fraction of at most ``max_stopword_frac`` (so prose or
foreign text wrapped in a fence is not exempt). Wiki and books_pd have no exemption at all. The exempt share of a
document is capped per family (``max_exempt_frac``). When fewer than ``min_prose_words`` prose words remain the
Gopher/repetition/FineWeb ratios are skipped but the English check still runs on the prose (Latin/ASCII fractions
only, from ``dominant_min_letters`` letters).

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
SCHEMA = "orrery-prose-quality-v1"
RULES_VERSION = "prose-quality-2.0.0"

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
        for fam, over in self.raw["families"].items():
            p = _merge(self.raw["base"], over)
            self._profiles[fam] = p

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ProseConfig":
        data = json.loads(Path(path or CONFIG_DIR / "prose_quality.json").read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(f"unexpected prose quality schema {data.get('schema')!r}")
        return cls(data)

    def families(self) -> frozenset[str]:
        return frozenset(self._profiles)

    def profile(self, family: str) -> dict[str, Any]:
        """The merged profile, built once at load. Shared object: callers must not mutate it."""
        return self._profiles[family]

    def sha256(self) -> str:
        blob = json.dumps([RULES_VERSION, self.raw], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- tokenisation

_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\u2026\u2013\u2014\u2018\u2019\u201c\u201d")


def words_of(text: str) -> list[str]:
    """Whitespace tokens that are not made only of punctuation/symbols (Gopher "non-symbol words")."""
    return [w for w in text.split() if not all(c in _PUNCT for c in w)]


def _lines(text: str) -> list[str]:
    return [ln for ln in text.split("\n") if ln.strip()]


# --------------------------------------------------------------------------- exemptions

_HTML_CODE = re.compile(r"<(pre|code)\b[^>]*>[\s\S]{0,50000}?</\1\s*>", re.I)
_MATH_BLOCK = re.compile(r"\$\$[\s\S]{0,20000}?\$\$|\\begin\{[a-zA-Z*]+\}[\s\S]{0,20000}?\\end\{[a-zA-Z*]+\}|"
                         r"\\\[[\s\S]{0,20000}?\\\]")
_MATH_INLINE = re.compile(r"\$[^$\n]{1,200}\$")
_FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*$")


def _span_ok(span: str, ex: Mapping[str, Any], *, symbols: bool) -> bool:
    """Code sanity for an exempt candidate: line length, symbol density, and not English-prose-like."""
    if max(len(ln) for ln in span.split("\n")) > ex["max_line_len"]:
        return False
    chars = [c for c in span if not c.isspace()]
    if not chars:
        return False
    if symbols and sum(1 for c in chars if not c.isalnum()) / len(chars) < ex["min_symbol_frac"]:
        return False
    if symbols and sum(1 for c in chars if not c.isalnum()) / len(chars) >= ex["strong_symbol_frac"]:
        return True  # dense symbols: code regardless of keywords such as "for"/"in" that are also stop words
    toks = [t for t in (w.lower().strip("\"'.,;:!?()[]{}") for w in span.split()) if t and t[0].isalpha()]
    if toks and sum(1 for t in toks if t in ENGLISH_STOP_WORDS) / len(toks) > ex["max_stopword_frac"]:
        return False
    return True


def _fenced_spans(lines: list[str]) -> list[tuple[int, int]]:
    """Line ranges [start, end] of fences opened at a line start and closed by a line of the same character with at
    least as many marks and nothing else. An unclosed opener contributes nothing. O(lines)."""
    spans: list[tuple[int, int]] = []
    failed_min: dict[str, int] = {}  # per fence char: smallest opener length known to have no closer
    i, n = 0, len(lines)
    while i < n:
        m = _FENCE_OPEN.match(lines[i])
        if not m:
            i += 1
            continue
        fence = m.group(1)
        ch, k = fence[0], len(fence)
        if k >= failed_min.get(ch, 1 << 30):
            i += 1
            continue
        close = None
        j = i + 1
        while j < n:
            s = lines[j].strip()
            if len(s) >= k and s == ch * len(s):
                close = j
                break
            j += 1
        if close is None:
            failed_min[ch] = k
            i += 1  # unclosed: no exemption; a later opener may still close
            continue
        spans.append((i, close))
        i = close + 1
    return spans


def _strip_indented_blocks(text: str, ex: Mapping[str, Any]) -> tuple[str, int]:
    """Remove runs of >= 2 indented (4 spaces or a tab) non-blank lines that pass the code sanity check."""
    lines = text.split("\n")
    out: list[str] = []
    removed = 0
    i, n = 0, len(lines)

    def indented(s: str) -> bool:
        return s.startswith("    ") or s.startswith("\t")

    while i < n:
        if indented(lines[i]) and lines[i].strip():
            j = last = i
            while j < n and ((indented(lines[j]) and lines[j].strip()) or not lines[j].strip()):
                if lines[j].strip():
                    last = j
                j += 1
            block = lines[i:last + 1]
            if sum(1 for k in block if k.strip()) >= 2 and _span_ok("\n".join(block), ex, symbols=True):
                removed += sum(len(k) + 1 for k in block)
                out.append("")
                i = last + 1
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), removed


def split_exempt(text: str, ex: Mapping[str, Any]) -> tuple[str, int]:
    """-> (prose with validated code/math spans removed, chars removed)."""
    cur = text
    removed = 0
    if ex.get("fenced_code") and ("```" in cur or "~~~" in cur):
        lines = cur.split("\n")
        keep = [True] * len(lines)
        for a, b in _fenced_spans(lines):
            span = "\n".join(lines[a:b + 1])
            if _span_ok(span, ex, symbols=True):
                removed += len(span) + 1
                for k in range(a, b + 1):
                    keep[k] = False
        cur = "\n".join(ln for ln, kp in zip(lines, keep) if kp)

    def sub(rx: "re.Pattern[str]", s: str, symbols: bool) -> str:
        nonlocal removed

        def rep(m: "re.Match[str]") -> str:
            nonlocal removed
            g = m.group(0)
            if not _span_ok(g, ex, symbols=symbols):
                return g
            removed += len(g)
            return "\n"
        return rx.sub(rep, s)

    if ex.get("html_code"):
        cur = sub(_HTML_CODE, cur, True)
    if ex.get("math"):
        cur = sub(_MATH_BLOCK, cur, False)
        cur = sub(_MATH_INLINE, cur, False)
    if ex.get("indented_code"):
        cur, n = _strip_indented_blocks(cur, ex)
        removed += n
    return cur, removed


# --------------------------------------------------------------------------- Gopher quality

def gopher_quality(text: str, p: Mapping[str, Any]) -> Result:
    """datatrove GopherQualityFilter semantics (whitespace tokenisation)."""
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
    ell_ratio = (text.count("...") + text.count("\u2026")) / n_all
    st["hash_ratio"] = round(hash_ratio, 4)
    st["ellipsis_ratio"] = round(ell_ratio, 4)
    if hash_ratio > p["max_hash_ratio"]:
        return False, "gopher_hash_ratio", st
    if ell_ratio > p["max_ellipsis_ratio"]:
        return False, "gopher_ellipsis_ratio", st
    lines = text.splitlines()
    if lines:
        bullets = sum(1 for ln in lines if ln.lstrip().startswith(("\u2022", "-")))
        ell_lines = sum(1 for ln in lines if ln.rstrip().endswith(("...", "\u2026")))
        st["bullet_line_frac"] = round(bullets / len(lines), 4)
        st["ellipsis_line_frac"] = round(ell_lines / len(lines), 4)
        if bullets / len(lines) > p["max_bullet_line_frac"]:
            return False, "gopher_bullet_lines", st
        if ell_lines / len(lines) > p["max_ellipsis_line_frac"]:
            return False, "gopher_ellipsis_lines", st
    alpha = sum(1 for w in all_words if any(c.isalpha() for c in w)) / n_all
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
_SENT_END = re.compile(r"[.!?]+[\"\u201d']?(?:\s|$)")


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
    """datatrove FineWebQualityFilter semantics, on the raw (uncleaned) text."""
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

def english_check(text: str, e: Mapping[str, Any], *, min_letters: Optional[int] = None,
                  judge_stopwords: bool = True) -> Result:
    """Stop-word fraction of alphabetic tokens plus Latin-script and ASCII fractions. Too little text to judge
    (fewer than ``min_letters`` letters) keeps the document with reason ``unjudged`` (the length rules decide)."""
    letters = [c for c in text if c.isalpha()]
    st: Stats = {"letters": len(letters)}
    if len(letters) < (e["min_letters"] if min_letters is None else min_letters):
        return True, "unjudged", st
    latin = sum(1 for c in letters if c < "\u0250") / len(letters)
    nonspace = [c for c in text if not c.isspace()]
    ascii_frac = sum(1 for c in nonspace if c < "\u0080") / max(1, len(nonspace))
    toks = [t for t in (w.lower().strip("\"'.,;:!?()[]{}") for w in text.split()) if t and t[0].isalpha()]
    sw = (sum(1 for t in toks if t in ENGLISH_STOP_WORDS) / len(toks)) if toks else 0.0
    st.update(latin_frac=round(latin, 4), ascii_frac=round(ascii_frac, 4), stopword_frac=round(sw, 4))
    if latin < e["min_latin_frac"]:
        return False, "english_non_latin", st
    if ascii_frac < e["min_ascii_frac"]:
        return False, "english_non_ascii", st
    if judge_stopwords and sw < e["min_stopword_frac"]:
        return False, "english_stopword_frac", st
    return True, "ok", st


class _Prep(NamedTuple):
    prose: str
    exempt_chars: int
    prose_words: int
    code_dominant: bool


def _prepare(text: str, p: Mapping[str, Any]) -> _Prep:
    prose, exempt_chars = split_exempt(text, p["exempt"])
    pw = len(words_of(prose))
    return _Prep(prose, exempt_chars, pw, exempt_chars > 0 and pw < p["exempt"]["min_prose_words"])


def _english_prepared(prep: _Prep, p: Mapping[str, Any]) -> Result:
    if prep.code_dominant:
        return english_check(prep.prose, p["english"], min_letters=p["english"]["dominant_min_letters"],
                             judge_stopwords=False)
    return english_check(prep.prose, p["english"])


def english_for_document(text: str, p: Mapping[str, Any]) -> Result:
    """The English verdict ``evaluate_document`` would give (same exemption and code-dominant logic)."""
    return _english_prepared(_prepare(text, p), p)


# --------------------------------------------------------------------------- document driver

def evaluate_document(text: str, family: str, cfg: ProseConfig) -> DocResult:
    """Order: exemptions -> word-count bounds -> exempt-share cap -> English -> Gopher quality -> Gopher repetition
    -> FineWeb (all on the raw document, code spans removed) -> C4 cleaner and doc rules (cleaned text returned).
    First failing rule decides."""
    p = cfg.profile(family)
    stats: Stats = {"family": family, "chars_in": len(text)}
    prep = _prepare(text, p)
    stats["exempt_chars"] = prep.exempt_chars
    total_words = len(words_of(text))
    stats["words_total"] = total_words
    if total_words < p["min_words"]:
        return DocResult(False, "gopher_too_few_words", stats, text)
    if total_words > p["max_words"]:
        return DocResult(False, "gopher_too_many_words", stats, text)
    cap = p["exempt"].get("max_exempt_frac")
    if cap is not None and text and prep.exempt_chars / len(text) > cap:
        return DocResult(False, "exempt_share_too_high", stats, text)
    ok, reason, st = _english_prepared(prep, p)
    stats["english"] = st
    if not ok:
        return DocResult(False, reason, stats, text)
    if prep.code_dominant:
        stats["prose_rules"] = "skipped_code_or_math_dominant"
    else:
        checks = [("quality", lambda: gopher_quality(prep.prose, {**p, "min_words": 0} if prep.exempt_chars else p)),
                  ("repetition", lambda: gopher_repetition(prep.prose, p))]
        if p["fineweb"].get("enabled"):
            checks.append(("fineweb", lambda: fineweb_rules(prep.prose, p["fineweb"])))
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
    return DocResult(True, "ok", stats, cleaned)
