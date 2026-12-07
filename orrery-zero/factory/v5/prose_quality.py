"""Rule-based quality and English filters for v5 prose families (no model scoring of any kind).

Every public rule function is pure and returns ``(keep, reason, stats)``. ``reason`` is ``"ok"`` when kept.
Thresholds live in ``config/prose_quality.json`` (``base`` plus per-family overrides, merged recursively).

Sources of the thresholds (the JSON holds the numbers; "own" marks values chosen here, not published):
  * Gopher (Rae et al. 2021, "Scaling Language Models: ...", Appendix A, quality and repetition filters): word count
    50..100,000; mean word length 3..10; symbol-to-word ratio < 0.1 for '#' and '...'; <= 90% lines starting with a
    bullet; <= 30% lines ending with an ellipsis; >= 80% words with an alphabetic char; >= 2 of {the, be, to, of,
    and, that, have, with}; duplicate line / paragraph fraction <= 0.30 and chars <= 0.20; top 2/3/4-gram char
    fraction <= 0.20/0.18/0.16; duplicate 5..10-gram char fraction <= 0.15/0.14/0.13/0.12/0.11/0.10. The ``web_rule``
    profile uses exactly these. Counting follows the open datatrove implementation (non-symbol words; the
    duplicate n-gram scan skips n words after a repeat). The bullet set adds "*" (own).
  * C4 (Raffel et al. 2020, section 2.2): keep lines ending in . ! ? or a quote mark (own addition: the closing
    curly double quote), lines with >= 3 words, drop lines containing "javascript", drop the page on "lorem
    ipsum" or "{", drop pages with < 5 sentences (kept lines). The policy-boilerplate phrases are the datatrove C4
    list (terms of use, privacy policy, cookie policy, uses cookies, use of cookies, use cookies).
    ``min_kept_line_frac`` (own): drop the page if fewer than that share of its non-empty lines survive.
  * FineWeb heuristics (Penedo et al. 2024): terminal-punctuation line ratio >= 0.12, short-line (<= 30 chars)
    ratio <= 0.67, duplicate-line char ratio <= 0.01, newline-to-word ratio <= 0.3. web_rule only.
  * Own (chosen here, not published): every threshold of the non-web profiles (wiki, books_pd, textbooks, papers,
    qa) which relax Gopher by family: books are long and hard-wrapped, papers carry math and long terms, qa posts
    are short and carry code. Also all ``english`` thresholds (stop-word fraction and Latin/ASCII fractions) and
    the ``min_prose_words`` code-exemption guard.

Code/math exemption: fenced code, <pre>/<code> HTML, optionally indented blocks and math spans are removed before
the prose ratios run, so a Stack Exchange answer made of code is not dropped for being code. If fewer than
``min_prose_words`` prose words remain after removal the prose-ratio rules are skipped (the word-count bounds still
apply to the full text) and the document is kept with reason ``ok``.

Ownership: ``ProseConfig`` is immutable after load; all functions are thread-safe and allocate per call.
Complexity: linear in text size except n-gram scans (O(words * 9)).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional

CONFIG_DIR = Path(__file__).resolve().parent / "config"
SCHEMA = "orrery-prose-quality-v1"
RULES_VERSION = "prose-quality-1.0.0"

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


@dataclass(frozen=True)
class ProseConfig:
    raw: Mapping[str, Any]

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ProseConfig":
        data = json.loads(Path(path or CONFIG_DIR / "prose_quality.json").read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(f"unexpected prose quality schema {data.get('schema')!r}")
        return cls(data)

    def profile(self, family: str) -> dict[str, Any]:
        fams = self.raw["families"]
        if family not in fams:
            raise KeyError(f"unknown prose family {family!r}")
        return _merge(self.raw["base"], fams[family])

    def sha256(self) -> str:
        blob = json.dumps([RULES_VERSION, self.raw], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- exemptions

_FENCE = re.compile(r"(?:```|~~~)[\s\S]*?(?:```|~~~|\Z)")
_HTML_CODE = re.compile(r"<(pre|code)\b[^>]*>[\s\S]*?</\1\s*>", re.I)
_MATH_BLOCK = re.compile(r"\$\$[\s\S]*?\$\$|\\begin\{[a-zA-Z*]+\}[\s\S]*?\\end\{[a-zA-Z*]+\}|\\\[[\s\S]*?\\\]")
_MATH_INLINE = re.compile(r"\$[^$\n]{1,200}\$")


def _strip_indented_blocks(text: str) -> tuple[str, int]:
    """Remove runs of >= 2 indented (4 spaces or a tab) non-blank lines; blank lines inside a run belong to it."""
    lines = text.split("\n")
    out: list[str] = []
    removed = 0
    i = 0
    n = len(lines)

    def indented(s: str) -> bool:
        return s.startswith("    ") or s.startswith("\t")

    while i < n:
        if indented(lines[i]) and lines[i].strip():
            j = i
            last = i
            while j < n and (indented(lines[j]) and lines[j].strip() or not lines[j].strip()):
                if lines[j].strip():
                    last = j
                j += 1
            count = sum(1 for k in range(i, last + 1) if lines[k].strip())
            if count >= 2:
                removed += sum(len(lines[k]) + 1 for k in range(i, last + 1))
                out.append("")
                i = last + 1
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), removed


def split_exempt(text: str, exempt: Mapping[str, Any]) -> tuple[str, int]:
    """-> (prose with exempt spans removed, chars removed)."""
    cur = text
    removed = 0

    def sub(rx: "re.Pattern[str]", s: str) -> str:
        nonlocal removed

        def rep(m: "re.Match[str]") -> str:
            nonlocal removed
            removed += len(m.group(0))
            return "\n"
        return rx.sub(rep, s)

    if exempt.get("fenced_code"):
        cur = sub(_FENCE, cur)
    if exempt.get("html_code"):
        cur = sub(_HTML_CODE, cur)
    if exempt.get("math"):
        cur = sub(_MATH_BLOCK, cur)
        cur = sub(_MATH_INLINE, cur)
    if exempt.get("indented_code"):
        cur, n = _strip_indented_blocks(cur)
        removed += n
    return cur, removed


# --------------------------------------------------------------------------- tokenisation

_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\u2026\u2013\u2014\u2018\u2019\u201c\u201d")


def words_of(text: str) -> list[str]:
    """Whitespace tokens that are not made only of punctuation/symbols (Gopher "non-symbol words")."""
    return [w for w in text.split() if not all(c in _PUNCT for c in w)]


def _lines(text: str) -> list[str]:
    return [ln for ln in text.split("\n") if ln.strip()]


# --------------------------------------------------------------------------- Gopher quality

def gopher_quality(text: str, p: Mapping[str, Any]) -> Result:
    words = words_of(text)
    n = len(words)
    st: Stats = {"words": n}
    if n < p["min_words"]:
        return False, "gopher_too_few_words", st
    if n > p["max_words"]:
        return False, "gopher_too_many_words", st
    mean = sum(len(w) for w in words) / n
    st["mean_word_len"] = round(mean, 3)
    if mean < p["min_mean_word_len"]:
        return False, "gopher_mean_word_len_low", st
    if mean > p["max_mean_word_len"]:
        return False, "gopher_mean_word_len_high", st
    hash_ratio = text.count("#") / n
    ell_ratio = (text.count("...") + text.count("\u2026")) / n
    st["hash_ratio"] = round(hash_ratio, 4)
    st["ellipsis_ratio"] = round(ell_ratio, 4)
    if hash_ratio > p["max_hash_ratio"]:
        return False, "gopher_hash_ratio", st
    if ell_ratio > p["max_ellipsis_ratio"]:
        return False, "gopher_ellipsis_ratio", st
    lines = [ln.strip() for ln in _lines(text)]
    if lines:
        bullets = sum(1 for ln in lines if ln[0] in "\u2022-*")
        ell_lines = sum(1 for ln in lines if ln.endswith("...") or ln.endswith("\u2026"))
        st["bullet_line_frac"] = round(bullets / len(lines), 4)
        st["ellipsis_line_frac"] = round(ell_lines / len(lines), 4)
        if bullets / len(lines) > p["max_bullet_line_frac"]:
            return False, "gopher_bullet_lines", st
        if ell_lines / len(lines) > p["max_ellipsis_line_frac"]:
            return False, "gopher_ellipsis_lines", st
    alpha = sum(1 for w in words if any(c.isalpha() for c in w)) / n
    st["alpha_word_frac"] = round(alpha, 4)
    if alpha < p["min_alpha_word_frac"]:
        return False, "gopher_alpha_word_frac", st
    hits = len(GOPHER_STOP_WORDS & {w.lower().strip("\"'.,;:!?()[]") for w in words})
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
    if len(words) < n:
        return 0
    c = Counter("".join(words[i:i + n]) for i in range(len(words) - n + 1))
    gram, cnt = c.most_common(1)[0]
    return len(gram) * cnt if cnt > 1 else 0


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
    paras = [x for x in re.split(r"\n{2,}", text) if x.strip()]
    lines = _lines(text)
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
    words = words_of(text)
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

def c4_clean_lines(text: str, c4: Mapping[str, Any]) -> tuple[str, Stats]:
    """Drop C4-rejected lines, keep blank lines (collapsed) so paragraph breaks survive. Never raises."""
    term = tuple(c4["terminal_chars"])
    phrases = tuple(s.lower() for s in c4["line_phrases"])
    min_words = c4["min_words_per_line"]
    max_wlen = c4["max_word_len"]
    kept: list[str] = []
    dropped = Counter()
    nonempty = 0
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        nonempty += 1
        low = s.lower()
        if not s.endswith(term):
            dropped["no_terminal_punct"] += 1
        elif len(s.split()) < min_words:
            dropped["short_line"] += 1
        elif max(len(w) for w in s.split()) > max_wlen:
            dropped["long_word"] += 1
        elif any(ph in low for ph in phrases):
            dropped["boilerplate"] += 1
        else:
            kept.append(s)
    while kept and kept[-1] == "":
        kept.pop()
    cleaned = "\n".join(kept)
    n_kept = sum(1 for k in kept if k)
    return cleaned, {"lines_in": nonempty, "lines_kept": n_kept, "dropped": dict(dropped)}


_SENT_END = re.compile(r"[.!?]+[\"\u201d']?(?:\s|$)")


def c4_doc_filter(text: str, c4: Mapping[str, Any]) -> tuple[bool, str, Stats, str]:
    """Doc-level C4 rules plus the line cleaner. -> (keep, reason, stats, cleaned_text)."""
    low = text.lower()
    for ph in c4["doc_phrases"]:
        if ph in low:
            return False, "c4_doc_phrase", {"phrase": ph}, text
    if c4.get("drop_curly_bracket") and "{" in text:
        return False, "c4_curly_bracket", {}, text
    cleaned, st = c4_clean_lines(text, c4)
    if st["lines_in"] and st["lines_kept"] / st["lines_in"] < c4["min_kept_line_frac"]:
        return False, "c4_too_few_lines_kept", st, cleaned
    n_sent = len(_SENT_END.findall(cleaned))
    st["sentences"] = n_sent
    if n_sent < c4["min_sentences"]:
        return False, "c4_too_few_sentences", st, cleaned
    return True, "ok", st, cleaned


# --------------------------------------------------------------------------- FineWeb heuristics

def fineweb_rules(text: str, fw: Mapping[str, Any]) -> Result:
    lines = _lines(text)
    st: Stats = {}
    if not lines:
        return False, "fineweb_empty", st
    stops = (".", "'", "\"", "!", "?")
    lp = sum(1 for ln in lines if ln.rstrip().endswith(stops)) / len(lines)
    short = sum(1 for ln in lines if len(ln.strip()) <= fw["short_line_len"]) / len(lines)
    total = len(text)
    _, dup_chars = _dup_counts([ln.strip() for ln in lines])
    cdup = dup_chars / total if total else 0.0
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

def english_check(text: str, e: Mapping[str, Any]) -> Result:
    """Stop-word fraction of alphabetic tokens plus Latin-script and ASCII fractions. Too little text to judge
    (fewer than ``min_letters`` letters) keeps the document with reason ``unjudged`` (the length rules decide)."""
    letters = [c for c in text if c.isalpha()]
    st: Stats = {"letters": len(letters)}
    if len(letters) < e["min_letters"]:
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
    if sw < e["min_stopword_frac"]:
        return False, "english_stopword_frac", st
    return True, "ok", st


# --------------------------------------------------------------------------- document driver

def evaluate_document(text: str, family: str, cfg: ProseConfig) -> DocResult:
    """Order: C4 cleaner (if enabled) -> exemptions -> word-count bounds -> English -> Gopher quality ->
    Gopher repetition -> FineWeb (if enabled). First failing rule decides."""
    p = cfg.profile(family)
    stats: Stats = {"family": family, "chars_in": len(text)}
    cleaned = text
    if p["c4"].get("enabled"):
        ok, reason, st, cleaned = c4_doc_filter(text, p["c4"])
        stats["c4"] = st
        if not ok:
            return DocResult(False, reason, stats, cleaned)
    prose, exempt_chars = split_exempt(cleaned, p["exempt"])
    stats["exempt_chars"] = exempt_chars
    total_words = len(words_of(cleaned))
    stats["words_total"] = total_words
    if total_words < p["min_words"]:
        return DocResult(False, "gopher_too_few_words", stats, cleaned)
    prose_words = len(words_of(prose))
    if exempt_chars and prose_words < p["exempt"]["min_prose_words"]:
        stats["prose_rules"] = "skipped_code_or_math_dominant"
        if total_words > p["max_words"]:
            return DocResult(False, "gopher_too_many_words", stats, cleaned)
        return DocResult(True, "ok", stats, cleaned)
    checks = [("english", lambda: english_check(prose, p["english"])),
              ("quality", lambda: gopher_quality(prose, {**p, "min_words": 0} if exempt_chars else p)),
              ("repetition", lambda: gopher_repetition(prose, p))]
    if p["fineweb"].get("enabled"):
        checks.append(("fineweb", lambda: fineweb_rules(prose, p["fineweb"])))
    for name, fn in checks:
        ok, reason, st = fn()
        stats[name] = st
        if not ok:
            return DocResult(False, reason, stats, cleaned)
    if total_words > p["max_words"]:
        return DocResult(False, "gopher_too_many_words", stats, cleaned)
    return DocResult(True, "ok", stats, cleaned)
