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

Code exemption (qa, textbooks, papers only; web_rule, wiki and books_pd exempt nothing). A span is a candidate only
when it is a closed fenced block (an opener of three or more backticks or tildes at a line start, closed by a line of
the same character with at least as many marks) or a ``<pre>`` element. Inline ``<code>``, indented blocks and math
are never exempt. A candidate is exempt only with positive code evidence, measured on its content lines (the fence
lines and the ``<pre>``/``<code>`` tags are excluded from every statistic): no line over ``max_line_len``; at least
``min_code_line_frac`` of its non-blank lines match the code-line heuristic (``is_code_line``); at least
``min_ascii_letter_frac`` of its letters ASCII. Inside an exempt span, lines that read as prose (``is_prose_line``)
are not exempt: they stay in the prose remainder and are judged with it. The exempt share of a document is capped per
family (``max_exempt_frac``).

Checks on the FULL text (exempt spans included), for every family: the Latin-script and ASCII fractions of the
English check and the Gopher line and paragraph repetition rules. The prose remainder (the text outside exempt spans)
gets the English stop-word check, Gopher quality and the full Gopher repetition (with n-grams). There is no
"unjudged = keep": when a document with exempt spans has a remainder of fewer than ``min_prose_words`` words, it is
kept only when exempt spans cover at least ``code_dominant_min_frac`` of its characters and the remainder is empty
(no alphabetic token) or passes the Latin/ASCII fractions and the English stop-word floor of the qa profile
(``remainder_min_stopword_frac``, taken from ``families.qa.english.min_stopword_frac`` at load); otherwise it is
dropped (``prose_too_short_code_minor`` or an ``english_*`` reason). A document without exempt spans is all prose and
always gets every prose rule (Gopher ``min_words`` is its length floor).

Ownership: ``ProseConfig`` is immutable after load (cached profiles must not be mutated); all functions are
thread-safe and allocate per call. Complexity: linear in text size plus O(words * 9) n-gram scans.
"""
from __future__ import annotations

import copy
import hashlib
import html
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional

CONFIG_DIR = Path(__file__).resolve().parent / "config"
SCHEMA = "orrery-prose-quality-v1"
RULES_VERSION = "prose-quality-3.0.0"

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
        qa = self.raw["families"].get("qa")
        qa_floor = _merge(self.raw["base"], qa)["english"]["min_stopword_frac"] if qa is not None else None
        for fam, over in self.raw["families"].items():
            p = _merge(self.raw["base"], over)
            # derived at load (from raw, so covered by sha256): the lenient floor for a short prose remainder
            p["exempt"]["remainder_min_stopword_frac"] = (qa_floor if qa_floor is not None
                                                          else p["english"]["min_stopword_frac"])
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

_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~…–—‘’“”")


def words_of(text: str) -> list[str]:
    """Whitespace tokens that are not made only of punctuation/symbols (Gopher "non-symbol words")."""
    return [w for w in text.split() if not all(c in _PUNCT for c in w)]


def _alpha_tokens(text: str) -> list[str]:
    """Lower-cased whitespace tokens, edge punctuation stripped, that start with a letter (English stop-word stats)."""
    return [t for t in (w.lower().strip("\"'.,;:!?()[]{}") for w in text.split()) if t and t[0].isalpha()]


# --------------------------------------------------------------------------- code exemption

_FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*$")
_PRE_TAG = re.compile(r"<pre\b[^>]{0,500}>|</pre\s*>", re.I)
_CODE_OPEN = re.compile(r"^\s*<code\b[^>]{0,500}>", re.I)
_CODE_CLOSE = re.compile(r"</code\s*>\s*$", re.I)

# Small multi-language keyword list (own). Lower-case keywords match case-sensitively, so a prose line starting
# with "If" or "For" is not a hit; SQL keywords are upper case.
_CODE_KEYWORDS = (
    "def class return import from if elif else for foreach while do switch case break continue try except catch "
    "finally raise throw function func fn var let const val public private protected static void int char float "
    "double long short bool boolean unsigned signed struct enum typedef using namespace package async await yield "
    "lambda assert pass print echo SELECT INSERT UPDATE DELETE CREATE ALTER DROP WITH FROM WHERE JOIN"
).split()
_CODE_START = re.compile(
    r"^\s*(?:"
    r"(?:" + "|".join(_CODE_KEYWORDS) + r")(?:$|[\s(:;{])"  # keyword
    r"|#\s*(?:include|define|ifn?def|endif|pragma|import)\b|@[A-Za-z_]\w*"  # preprocessor / decorator
    r"|\$\s+\S"  # shell prompt
    r"|</?[A-Za-z][\w:-]*(?:[\s/>]|$)"  # markup tag
    r"|[A-Za-z_$][\w$]*(?:(?:\.|->|::)[A-Za-z_$][\w$]*)*"  # identifier (dotted) followed by
    r"(?:\(|\[|\.[A-Za-z_]|->|::|\s*(?:[-+*/%|&^]|<<|>>|:)?=(?!=))"  # ( [ . -> :: or an assignment
    r")")
_CODE_END = (";", "{", "}", ":", ")", "(", "[", "]", ",", ">")
_EDGE_PUNCT = "\"'.,;:!?()[]{}<>"


def is_prose_line(line: str, ex: Mapping[str, Any]) -> bool:
    """A sentence-like line: at least ``prose_line_min_tokens`` tokens of which at least ``prose_line_min_alpha_frac``
    are purely alphabetic once edge punctuation is stripped (Unicode letters count, so foreign prose is prose)."""
    toks = line.split()
    if len(toks) < ex["prose_line_min_tokens"]:
        return False
    alpha = sum(1 for t in toks if t.strip(_EDGE_PUNCT).isalpha())
    return alpha >= ex["prose_line_min_alpha_frac"] * len(toks)


def is_code_line(line: str, ex: Mapping[str, Any]) -> bool:
    """Positive code evidence for one line: not prose-like, and either starts like code (keyword, preprocessor,
    decorator, shell prompt, markup tag, identifier followed by ``( [ . -> ::`` or an assignment) or ends with one of
    ``; { } : ) ( [ ] , >``."""
    s = line.strip()
    if not s or is_prose_line(s, ex):
        return False
    return bool(_CODE_START.match(s)) or s.endswith(_CODE_END)


def _code_span(content: list[str], ex: Mapping[str, Any]) -> Optional[list[bool]]:
    """Judge the content lines of a candidate span. -> None when the span is not exempt, else a per-line mask
    (True = exempt; prose-like lines are False and stay in the prose remainder)."""
    nonblank = [ln for ln in content if ln.strip()]
    if not nonblank:
        return None
    if max(len(ln) for ln in nonblank) > ex["max_line_len"]:
        return None
    if sum(1 for ln in nonblank if is_code_line(ln, ex)) < ex["min_code_line_frac"] * len(nonblank):
        return None
    letters = [c for ln in nonblank for c in ln if c.isalpha()]
    if not letters or sum(1 for c in letters if c < "\u0080") < ex["min_ascii_letter_frac"] * len(letters):
        return None
    return [not (ln.strip() and is_prose_line(ln, ex)) for ln in content]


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


def _pre_spans(text: str) -> list[tuple[int, int, int, int]]:
    """(open_start, open_end, close_start, close_end) of <pre> elements, pairing each opener with the next closer.
    Openers inside an open element are ignored; an unclosed opener contributes nothing. O(len(text))."""
    out: list[tuple[int, int, int, int]] = []
    open_m: Optional[re.Match[str]] = None
    for m in _PRE_TAG.finditer(text):
        if m.group(0)[1] != "/":
            if open_m is None:
                open_m = m
        elif open_m is not None:
            out.append((open_m.start(), open_m.end(), m.start(), m.end()))
            open_m = None
    return out


class ExemptSplit(NamedTuple):
    prose: str  # the text outside exempt spans (prose-like lines of exempt spans included)
    exempt_chars: int  # characters removed (fence lines, tags and exempt content lines)
    spans: int  # number of exempt spans


def split_exempt(text: str, ex: Mapping[str, Any]) -> ExemptSplit:
    """Remove exempt code spans (see the module docstring)."""
    cur = text
    removed = 0
    spans = 0
    if ex.get("fenced_code") and ("```" in cur or "~~~" in cur):
        lines = cur.split("\n")
        keep = [True] * len(lines)
        for a, b in _fenced_spans(lines):
            mask = _code_span(lines[a + 1:b], ex)
            if mask is None:
                continue
            spans += 1
            for k in (a, b):
                keep[k] = False
                removed += len(lines[k]) + 1
            for off, exempt in enumerate(mask):
                if exempt:
                    keep[a + 1 + off] = False
                    removed += len(lines[a + 1 + off]) + 1
        cur = "\n".join(ln for ln, kp in zip(lines, keep) if kp)
    if ex.get("pre_blocks") and "<" in cur:
        parts: list[str] = []
        last = 0
        for o_start, o_end, c_start, c_end in _pre_spans(cur):
            inner = _CODE_CLOSE.sub("", _CODE_OPEN.sub("", cur[o_end:c_start], count=1), count=1)
            content = html.unescape(inner).split("\n")
            mask = _code_span(content, ex)
            if mask is None:
                continue
            spans += 1
            back = "\n".join(ln for ln, exempt in zip(content, mask) if not exempt)
            parts.append(cur[last:o_start])
            parts.append("\n" + back + "\n" if back else "\n")
            removed += max(0, (c_end - o_start) - len(back))
            last = c_end
        if parts:
            parts.append(cur[last:])
            cur = "".join(parts)
    return ExemptSplit(cur, removed, spans)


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


def gopher_repetition(text: str, p: Mapping[str, Any], *, ngrams: bool = True) -> Result:
    """datatrove GopherRepetitionFilter semantics. ``ngrams=False`` runs only the line and paragraph rules."""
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
    if not ngrams:
        return True, "ok", st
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
    False) the English stop-word fraction of alphabetic tokens. Always judged: a text without letters fails
    (``english_no_letters``), and so does a stop-word check without alphabetic tokens."""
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
    toks = _alpha_tokens(text)
    sw = (sum(1 for t in toks if t in ENGLISH_STOP_WORDS) / len(toks)) if toks else 0.0
    st["stopword_frac"] = round(sw, 4)
    if sw < (e["min_stopword_frac"] if min_stopword_frac is None else min_stopword_frac):
        return False, "english_stopword_frac", st
    return True, "ok", st


class _Prep(NamedTuple):
    split: ExemptSplit
    prose_words: int


def _prepare(text: str, p: Mapping[str, Any]) -> _Prep:
    sp = split_exempt(text, p["exempt"])
    return _Prep(sp, len(words_of(sp.prose)))


def _remainder_is_short(prep: _Prep, p: Mapping[str, Any]) -> bool:
    """The short-remainder rule applies to documents with at least one exempt span. A document without one is all
    prose and is judged by every prose rule (Gopher ``min_words`` is its length floor), so it is never unjudged."""
    return prep.split.exempt_chars > 0 and prep.prose_words < p["exempt"]["min_prose_words"]


def _short_remainder(text: str, prep: _Prep, p: Mapping[str, Any]) -> Result:
    """Verdict for a document with exempt spans whose prose remainder has fewer than ``min_prose_words`` words."""
    ex = p["exempt"]
    frac = prep.split.exempt_chars / len(text) if text else 0.0
    st: Stats = {"prose_words": prep.prose_words, "exempt_frac": round(frac, 4)}
    if frac < ex["code_dominant_min_frac"]:
        return False, "prose_too_short_code_minor", st
    if not _alpha_tokens(prep.split.prose):
        st["remainder"] = "empty"
        return True, "ok", st
    floor = ex.get("remainder_min_stopword_frac", p["english"]["min_stopword_frac"])
    ok, reason, est = english_check(prep.split.prose, p["english"], min_stopword_frac=floor)
    st.update(est)
    return ok, reason, st


def _english_prepared(text: str, prep: _Prep, p: Mapping[str, Any]) -> Result:
    """Script fractions on the full text, then the remainder verdict (short remainder rule or full English check)."""
    ok, reason, full = english_check(text, p["english"], judge_stopwords=False)
    if not ok:
        return ok, reason, {"full": full}
    if _remainder_is_short(prep, p):
        ok, reason, st = _short_remainder(text, prep, p)
    else:
        ok, reason, st = english_check(prep.split.prose, p["english"])
    st["full"] = full
    return ok, reason, st


def english_for_document(text: str, p: Mapping[str, Any]) -> Result:
    """The English verdict ``evaluate_document`` gives (same exemption and short-remainder logic)."""
    return _english_prepared(text, _prepare(text, p), p)


# --------------------------------------------------------------------------- document driver

def evaluate_document(text: str, family: str, cfg: ProseConfig) -> DocResult:
    """Order: word-count bounds -> exemptions -> exempt-share cap -> full-text line/paragraph repetition -> English
    (full-text script fractions, then the remainder) -> on the prose remainder: Gopher repetition, Gopher quality ->
    C4 (edits the text) -> FineWeb on the C4-edited text. With no exempt span the remainder is the raw text, which
    gives the datatrove examples/fineweb.py order for web_rule. First failing rule decides."""
    p = cfg.profile(family)
    ex = p["exempt"]
    stats: Stats = {"family": family, "chars_in": len(text)}
    total_words = len(words_of(text))
    stats["words_total"] = total_words
    if total_words < p["min_words"]:
        return DocResult(False, "gopher_too_few_words", stats, text)
    if total_words > p["max_words"]:
        return DocResult(False, "gopher_too_many_words", stats, text)
    prep = _prepare(text, p)
    sp = prep.split
    stats["exempt_chars"] = sp.exempt_chars
    stats["exempt_spans"] = sp.spans
    cap = ex.get("max_exempt_frac")
    if cap is not None and text and sp.exempt_chars / len(text) > cap:
        return DocResult(False, "exempt_share_too_high", stats, text)
    if sp.exempt_chars:
        ok, reason, st = gopher_repetition(text, p, ngrams=False)  # exempt spans included
        stats["repetition_full"] = st
        if not ok:
            return DocResult(False, reason, stats, text)
    ok, reason, st = _english_prepared(text, prep, p)
    stats["english"] = st
    if not ok:
        return DocResult(False, reason, stats, text)
    if _remainder_is_short(prep, p):
        stats["prose_rules"] = "skipped_code_dominant"
    else:
        qp = {**p, "min_words": 0} if sp.exempt_chars else p
        for name, fn in (("repetition", lambda: gopher_repetition(sp.prose, p)),
                         ("quality", lambda: gopher_quality(sp.prose, qp))):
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
