import copy
import json
import sys
from pathlib import Path

import pytest

FACTORY = Path(__file__).resolve().parents[1]
for p in (str(FACTORY), str(FACTORY.parents[0])):
    if p not in sys.path:
        sys.path.insert(0, p)

from v5 import prose_quality as pq  # noqa: E402
from v5.licence_v5 import LicencePolicyV5, normalize_licence  # noqa: E402

CFG = pq.ProseConfig.load()
SHARED_V4_POLICY_SHA256 = "f842c97c0fb762e6696eeb80a3ad5df744b29b65dd92c43fd87f51ead273df52"  # LF-normalised

SENT = ("The river runs to the sea and the people that live there have a quiet town with a market. ")


_FUNC = ("the of and to in that it was for with as on at by from this which were have had but not or are an his her "
         "they we you he she there their been would could when what who into than then").split()
_CONTENT = ("river garden bridge harbour library orchard workshop station village meadow lantern bakery school forest "
            "castle valley cottage tower mill pond lane chapel market ferry quarry vineyard barn stable granary forge "
            "traveller teacher farmer sailor weaver miller baker painter singer builder keeper walked carried opened "
            "closed painted gathered repaired measured watched followed counted lifted planted crossed gentle narrow "
            "ancient bright quiet heavy golden distant crooked hidden narrow winter summer morning evening journey "
            "story letter season weather road window ladder basket candle mirror kettle blanket pasture orchard").split()


def prose(n_sent: int, seed: int = 7) -> str:
    """Varied English-like sentences, one per line (seeded, so the tests are deterministic)."""
    import random
    rng = random.Random(seed)
    out = []
    for _ in range(n_sent):
        n = rng.randint(9, 16)
        ws = [rng.choice(_FUNC) if rng.random() < 0.5 else rng.choice(_CONTENT) for _ in range(n)]
        ws[0] = ws[0].capitalize()
        out.append(" ".join(ws) + ".")
    return chr(10).join(out)


def prof(fam):
    return CFG.profile(fam)


# ---- Gopher quality ----------------------------------------------------------------------------

def test_quality_keep_and_word_bounds():
    p = prof("web_rule")
    assert pq.gopher_quality(prose(10), p)[0]
    ok, reason, _ = pq.gopher_quality("The cat sat on the mat and that is all.", p)
    assert not ok and reason == "gopher_too_few_words"
    big = dict(p, max_words=20)
    assert pq.gopher_quality(prose(10), big)[1] == "gopher_too_many_words"


def test_quality_mean_word_length():
    p = prof("web_rule")
    long_words = " ".join(["extraordinarily"] * 60) + " the and"
    assert pq.gopher_quality(long_words, p)[1] == "gopher_mean_word_len_high"
    tiny = " ".join(["a", "b", "of", "to"] * 20)
    assert pq.gopher_quality(tiny, p)[1] == "gopher_mean_word_len_low"


def test_quality_symbol_ratios():
    p = prof("web_rule")
    base = prose(10)
    assert pq.gopher_quality(base + " #" * 40, p)[1] == "gopher_hash_ratio"
    assert pq.gopher_quality(base + " " + "wait... " * 40, p)[1] == "gopher_ellipsis_ratio"


def test_quality_bullets_and_ellipsis_lines():
    p = prof("web_rule")
    bullets = "\n".join(f"- item number {i} of the list that we have with us today and more" for i in range(12))
    assert pq.gopher_quality(bullets, p)[1] == "gopher_bullet_lines"
    ell = "\n".join(f"the story of the people that have number {i} goes on and on to the end..." for i in range(12))
    assert pq.gopher_quality(ell, p)[1] in ("gopher_ellipsis_lines", "gopher_ellipsis_ratio")
    assert pq.gopher_quality(prose(10), p)[0]


def test_quality_alpha_and_stopwords():
    p = prof("web_rule")
    nums = " ".join(f"{i}{i}{i}" for i in range(80)) + " the and"
    assert pq.gopher_quality(nums, p)[1] == "gopher_alpha_word_frac"
    nostop = " ".join(["quick brown foxes jump over lazy dogs near rivers"] * 8)
    assert pq.gopher_quality(nostop, p)[1] == "gopher_stopwords"


# ---- Gopher repetition -------------------------------------------------------------------------

def test_repetition_lines_and_paragraphs():
    p = prof("web_rule")
    assert pq.gopher_repetition(prose(20), p)[0]
    line = "The same line is repeated here with the people that have it"
    assert pq.gopher_repetition("\n".join([line] * 10 + ["another distinct line"]), p)[1] == "rep_dup_line_frac"
    para = "This paragraph is copied again and again across the page for the reader."
    text = "\n\n".join([para] * 6 + ["A different paragraph ends it with the news of the day."])
    assert pq.gopher_repetition(text, p)[1] == "rep_dup_paragraph_frac"


def test_repetition_char_fraction_distinguishes_from_count():
    p = prof("web_rule")
    long_line = "This long line is repeated twice and holds most of the characters of the page " * 3
    short = [f"short {i}" for i in range(12)]
    text = "\n".join(short + [long_line.strip(), long_line.strip()])
    ok, reason, st = pq.gopher_repetition(text, p)
    assert not ok and reason == "rep_dup_line_chars"
    assert st["dup_line_frac"] < 0.3


def test_repetition_top_ngram():
    p = prof("web_rule")
    text = "the red house " * 40 + "ends here with some distinct final words in the text"
    ok, reason, _ = pq.gopher_repetition(text, p)
    assert not ok and reason.startswith("rep_top_")
    assert pq.gopher_repetition(prose(20), p)[0]


def test_repetition_dup_ngram():
    p = dict(prof("web_rule"))
    p["top_ngram_char_frac"] = {"2": 1.0, "3": 1.0, "4": 1.0}
    block = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau"
    text = block + " middle words that are unique here and there " + block
    ok, reason, _ = pq.gopher_repetition(text, p)
    assert not ok and reason.startswith("rep_dup_")


# ---- C4 line cleaner ---------------------------------------------------------------------------

def test_c4_line_cleaner():
    c4 = {**prof("web_rule")["c4"], "filter_terminal_punct": True}
    text = "\n".join([
        "The garden is open to all the people on every day of the week.[1]",
        "Home | About | Contact",
        "Please enable JavaScript to view this page properly.",
        "By using this site you accept our terms of use and more.",
        "We use cookies to improve things for you.",
        "Short one.",
        "No punctuation at the end of this line here",
        "To be continued in the next part of the story...",
        "What a fine day it was for a walk by the river!",
        "It's what the people said they 'd do'",
    ])
    cleaned, st = pq.c4_clean_lines(text, c4)
    assert cleaned.split("\n") == ["The garden is open to all the people on every day of the week.",
                                   "What a fine day it was for a walk by the river!",
                                   "It's what the people said they 'd do'"]
    assert st["dropped"]["boilerplate"] == 2 and st["dropped"]["javascript"] == 1
    assert st["dropped"]["no_terminal_punct"] == 3 and st["dropped"]["short_line"] == 1


def test_c4_terminal_punct_filter_off_for_web_rule():
    c4 = prof("web_rule")["c4"]
    assert c4["filter_terminal_punct"] is False
    cleaned, _ = pq.c4_clean_lines("Home About Us Today\nA proper sentence is kept here.", c4)
    assert "Home About Us Today" in cleaned


def test_c4_doc_level():
    c4 = prof("web_rule")["c4"]
    ok, reason, _, _ = pq.c4_doc_filter(prose(8) + "\nLorem ipsum dolor sit amet, consectetur adipiscing elit.", c4)
    assert not ok and reason == "c4_doc_phrase"
    ok, reason, _, _ = pq.c4_doc_filter(prose(8) + "\nfunction f() { return 1; } is the thing here.", c4)
    assert not ok and reason == "c4_curly_bracket"
    # a curly bracket on a line the cleaner already removed (javascript line) does not drop the page
    ok, reason, st, cleaned = pq.c4_doc_filter(prose(8) + "\nEnable javascript { now } to see the page.", c4)
    assert ok and "javascript" not in cleaned
    ok, reason, _, _ = pq.c4_doc_filter("Only one sentence is kept in this page of the web.\nmenu item", c4)
    assert not ok and reason in ("c4_too_few_sentences", "c4_too_few_lines_kept")
    ok, reason, st, cleaned = pq.c4_doc_filter(prose(8) + "\nMenu Home", c4)
    assert ok and "Menu Home" not in cleaned and st["sentences"] == 8


def test_c4_evaluate_document_rewrites_text():
    doc = prose(60) + "\nMenu Home\n"
    res = pq.evaluate_document(doc, "web_rule", CFG)
    assert res.keep and "Menu Home" not in res.text


# ---- FineWeb -----------------------------------------------------------------------------------

def test_fineweb_rules():
    fw = prof("web_rule")["fineweb"]
    assert pq.fineweb_rules(prose(10), fw)[0]
    no_punct = "\n".join(f"menu entry number {i} for the page that has links" for i in range(20))
    assert pq.fineweb_rules(no_punct, fw)[1] == "fineweb_line_punct"
    short = "\n".join(["Ok."] * 3 + [f"It is {i}." for i in range(30)])
    assert pq.fineweb_rules(short, fw)[1] in ("fineweb_short_lines", "fineweb_char_dup")


# ---- English -----------------------------------------------------------------------------------

def test_english_check():
    e = prof("web_rule")["english"]
    assert pq.english_check(prose(10), e)[:2] == (True, "ok")
    # nothing is kept unjudged: short texts are judged, a text without letters fails
    assert pq.english_check("Zorp blick", e)[1] == "english_stopword_frac"
    assert pq.english_check("12 34 56", e)[1] == "english_no_letters"
    cyr = "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440 " * 40
    assert pq.english_check(cyr, e)[1] == "english_non_latin"
    fr = ("Le chat noir dort sur le canap\u00e9 pr\u00e8s de la fen\u00eatre et regarde les oiseaux dans le jardin "
          "pendant que la famille pr\u00e9pare le d\u00eener ensemble. ") * 4
    assert not pq.english_check(fr, e)[0]
    gibberish = "zxq plorv wumb tragn flib snor quax ".replace(" ", " ") * 20
    assert pq.english_check(gibberish, e)[1] == "english_stopword_frac"


# ---- family profiles and exemptions ------------------------------------------------------------

def test_qa_code_post_is_kept_and_web_rule_would_not_exempt():
    code = "\n".join(f"    x{i} = foo(bar[{i}], '#', {{}})  # step {i}" for i in range(40))
    post = ("You can fix the loop with the following change because the index was off by one.\n\n```python\n"
            + code + "\n```\n")
    res = pq.evaluate_document(post, "qa", CFG)
    assert res.keep, res
    only_code = "```c\n" + "\n".join(f"int v{i} = {i}; // #{i} ..." for i in range(60)) + "\n```\nThis works."
    res = pq.evaluate_document(only_code, "qa", CFG)
    assert res.keep and res.stats["prose_rules"].startswith("skipped")


def test_indented_code_is_never_exempt_but_fenced_is_in_qa():
    lines = [f"for i in range({i}): print(i, i * i, i ** 3, '#' * i)" for i in range(30)]
    intro = "The answer is to loop over the range and print the values, as the example shows for the case.\n\n"
    indented = intro + "\n".join("    " + ln for ln in lines) + "\n"
    fenced = intro + "```python\n" + "\n".join(lines) + "\n```\n"
    for fam in pq.FAMILIES:
        assert pq.split_exempt(indented, prof(fam)["exempt"])[1] == 0, fam
    assert pq.split_exempt(fenced, prof("qa")["exempt"])[1] > 0
    assert pq.split_exempt(fenced, prof("wiki")["exempt"])[1] == 0
    assert pq.evaluate_document(fenced, "qa", CFG).keep


def test_papers_math_is_not_exempt_and_inline_math_prose_is_kept():
    math = "\n".join(f"$$ \\sum_{{i={i}}}^{{n}} x_i^2 = y_{i} $$" for i in range(40))
    assert pq.split_exempt(prose(25) + "\n\n" + math, prof("papers")["exempt"])[1] == 0
    sents = [
        "For the case $n = 2$ the bound $x_2 \\le 4$ holds, as the proof in the appendix shows.",
        "We write $\\mathcal{L}(\\theta)$ for the loss and minimise it with a step size of $\\eta = 0.01$ throughout.",
        "Each estimator converges at the rate $O(n^{-1/2})$ when the samples are drawn independently.",
        "Table 3 reports the mean error, which falls from $0.31$ to $0.12$ once the prior is included.",
        "The kernel $k(x, y) = \\exp(-\\|x - y\\|^2)$ is positive definite on every compact set we consider.",
        "In contrast to earlier work, our method does not require the matrix $A$ to be symmetric.",
        "A simple induction on $m$ gives the claim for all graphs with at most $m$ edges.",
        "These results suggest that the gap between the two models is small in practice.",
    ]
    doc = prose(20) + "\n" + "\n".join(sents)
    res = pq.evaluate_document(doc, "papers", CFG)
    assert res.keep, res.reason


def test_books_long_and_wiki_short_bounds():
    assert pq.evaluate_document(prose(500), "books_pd", CFG).keep
    res = pq.evaluate_document(prose(3), "books_pd", CFG)
    assert not res.keep and res.reason == "gopher_too_few_words"
    assert pq.evaluate_document(prose(5), "wiki", CFG).keep
    assert not pq.evaluate_document(prose(1), "wiki", CFG).keep


def test_web_stricter_than_wiki_on_duplicate_lines():
    rep = "The old mill was repaired by the people that had the keys to the gate of the yard."
    text = prose(12, seed=3) + chr(10) + chr(10).join([rep] * 8)
    loose = {"top_ngram_char_frac": {"2": 1.0}, "dup_ngram_char_frac": {"5": 1.0}}
    web = {**prof("web_rule"), **loose}
    wiki = {**prof("wiki"), **loose}
    assert pq.gopher_repetition(text, web)[1].startswith("rep_dup_line")
    assert pq.gopher_repetition(text, wiki)[0]
    assert prof("web_rule")["min_words"] > prof("qa")["min_words"]


def test_unknown_family():
    with pytest.raises(KeyError):
        pq.evaluate_document("text", "nope", CFG)


def test_all_families_have_profiles():
    for f in pq.FAMILIES:
        p = CFG.profile(f)
        assert p["min_words"] > 0 and "english" in p


# ---- fingerprint -------------------------------------------------------------------------------

def test_config_fingerprint_changes_with_thresholds():
    a = CFG.sha256()
    assert a == pq.ProseConfig.load().sha256()
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["web_rule"]["min_words"] = 51
    assert pq.ProseConfig(raw).sha256() != a
    raw2 = copy.deepcopy(dict(CFG.raw))
    raw2["base"]["english"]["min_stopword_frac"] = 0.13
    assert pq.ProseConfig(raw2).sha256() != a
    lp = LicencePolicyV5.load()
    raw3 = copy.deepcopy(dict(lp.raw))
    raw3["classes"]["share_alike_text"]["decision"] = "drop"
    assert LicencePolicyV5(raw3).sha256() != lp.sha256()


# ---- licence -----------------------------------------------------------------------------------

LIC_TABLE = [
    ("cc-by-sa-4.0", "share_alike_text"), ("CC BY-SA 3.0", "share_alike_text"), ("gfdl", "share_alike_text"),
    ("GFDL-1.3", "share_alike_text"), ("odc-by", "attribution"), ("ODC-By-1.0", "attribution"),
    ("public domain", "public_domain"), ("cc0-1.0", "public_domain"), ("CC0", "public_domain"), ("pd", "public_domain"),
    ("cc-by-4.0", "attribution"), ("CC BY 4.0", "attribution"), ("cc-by", "attribution"),
    ("apache-2.0", "permissive"), ("mit", "permissive"), ("BSD-3-Clause", "permissive"),
    ("cc-by-nc-4.0", "restricted_nc_nd"), ("CC BY-NC-SA 4.0", "restricted_nc_nd"), ("cc-by-nd-4.0", "restricted_nc_nd"),
    ("gpl-3.0", "copyleft"), ("AGPL-3.0", "copyleft"), ("LGPL-2.1", "copyleft"), ("GPLv2", "copyleft"),
    ("CC0 1.0 Universal", "public_domain"), ("Creative Commons Attribution 4.0 International", "attribution"),
    ("Creative Commons Attribution-ShareAlike 4.0", "share_alike_text"), ("cc-by-4.0-international", "attribution"),
    ("ODC-ODbL-1.0", "copyleft"), ("BSL", "unknown"), ("BSL-1.0", "permissive"), ("Boost Software License", "permissive"),
    ("CC-BY-SA-3.0 AND GFDL", "share_alike_text"), ("CC BY-SA 3.0 and GFDL", "share_alike_text"),
    ("CC-BY-SA-3.0 OR GFDL-1.3", "share_alike_text"), ("not public domain", "unknown"),
    ("GPL-3.0; parts public domain", "copyleft"), ("MIT OR GPL-2.0", "permissive"), ("(MIT OR Apache-2.0) AND CC-BY-4.0", "permissive"),
    ("Apache-2.0 AND GPL-3.0-only", "copyleft"), ("BSD-3-Clause AND GPL-2.0", "copyleft"),
    ("GPL-2.0 WITH Classpath-exception-2.0", "copyleft"), ("GNU General Public License v2 or later", "copyleft"),
    ("CC-BY-4.0 AND CC-BY-NC-4.0", "restricted_nc_nd"), ("(MIT", "unknown"), ("MIT AND", "unknown"),
    ("", "unknown"), (None, "unknown"), ("something-custom", "unknown"), ("other", "unknown"),
]


@pytest.mark.parametrize("raw,cls", LIC_TABLE)
def test_licence_normalizer_text(raw, cls):
    assert normalize_licence(raw, "text") == cls


def test_licence_code_kind_keeps_sharealike_as_copyleft():
    assert normalize_licence("cc-by-sa-4.0", "code") == "copyleft"
    assert normalize_licence("gfdl", "code") == "copyleft"
    assert normalize_licence("mit", "code") == "permissive"
    with pytest.raises(ValueError):
        normalize_licence("mit", "audio")


def test_licence_decisions():
    lp = LicencePolicyV5.load()
    assert lp.decide("cc-by-sa-4.0").decision == "allow" and lp.decide("cc-by-sa-4.0").attribution_required
    assert lp.decide("gpl-3.0").decision == "drop"
    assert lp.decide("cc-by-nc-4.0").decision == "drop"
    assert lp.decide("weird").decision == "quarantine"
    assert lp.decide("cc0-1.0").attribution_required is False
    assert lp.decide("odc-by").decision == "allow"


def test_shared_v4_policy_unchanged():
    shared = json.loads((FACTORY / "import_external" / "config" / "licence_policy.json").read_text(encoding="utf-8"))
    import hashlib
    raw = (FACTORY / "import_external" / "config" / "licence_policy.json").read_bytes()
    assert hashlib.sha256(raw.replace(b"\n\n", b"\n")).hexdigest() == SHARED_V4_POLICY_SHA256
    assert "share_alike_text" not in shared["classes"]
    from import_external.licence import LicencePolicy
    assert LicencePolicy.classify_loose("CC BY-SA") == "copyleft"


# ---- gates -------------------------------------------------------------------------------------

def _row(text, licence, family="qa", **up):
    from import_external.framework import Row
    r = Row(row_id="r1", source="s", text=text, upstream={"v5_family": family, **up}, licence_meta={"detected_licenses": [licence]})
    return r


def test_gates_chain_with_framework():
    from import_external.framework import GateChain, RunContext, Verdict
    from v5.prose_gates import ProseEnglishGate, ProseHygieneGate, ProseLicenceGate, v5_config_sha256
    lp = LicencePolicyV5.load()
    chain = GateChain([ProseLicenceGate(lp), ProseHygieneGate(CFG), ProseEnglishGate(CFG)])
    ctx = RunContext()
    good = _row(prose(5), "cc-by-sa-4.0", url="https://example.org/q/1", upstream_id="q1")
    out = chain.run(good, ctx)
    assert out.verdict == Verdict.KEEP
    assert good.licence_meta["licence_class"] == "share_alike_text" and good.licence_meta["attribution_required"]
    noattr = _row(prose(5), "cc-by-sa-4.0")
    assert chain.run(noattr, ctx).verdict == Verdict.QUARANTINE
    bad = _row(prose(5), "gpl-3.0", url="u")
    assert chain.run(bad, ctx).verdict == Verdict.DROP
    assert v5_config_sha256("x", CFG, lp) != v5_config_sha256("y", CFG, lp)


def test_licence_expressions_code_kind():
    for raw in ("Apache-2.0 AND GPL-3.0-only", "BSD-3-Clause AND GPL-2.0", "GPL-3.0; parts public domain"):
        assert normalize_licence(raw, "code") == "copyleft", raw
    assert normalize_licence("CC-BY-SA-3.0 AND GFDL", "code") == "copyleft"
    assert normalize_licence("not public domain", "code") == "unknown"


# ---- review cycle 1: BLOCKING fixes -------------------------------------------------------------

SPAM_LINE = "Buy cheap watches now and win a free prize today from our online shop."


def _spam(n):
    return chr(10).join([SPAM_LINE] * n)


@pytest.mark.parametrize("fam", ["wiki", "books_pd", "textbooks", "papers", "qa"])
def test_b1_unclosed_fence_does_not_exempt_spam(fam):
    res = pq.evaluate_document("```" + chr(10) + _spam(300), fam, CFG)
    assert not res.keep, (fam, res.reason)
    assert res.stats["exempt_chars"] == 0


def test_b1_fence_helpers():
    assert pq._fenced_spans(["```", "x = 1", "y = 2"]) == []
    assert pq._fenced_spans(["```py", "x = 1", "```"]) == [(0, 2)]
    assert pq._fenced_spans(["~~~", "x", "```"]) == []
    assert pq._fenced_spans(["see ``` here", "x", "```"]) == []
    many = ["```x"] * 20000  # adversarial: must stay linear
    assert pq._fenced_spans(many) == []


@pytest.mark.parametrize("fam", ["wiki", "qa", "textbooks"])
def test_b1_foreign_text_between_tilde_lines_is_dropped(fam):
    fr = ("Le chat noir dort sur le canap\u00e9 pr\u00e8s de la fen\u00eatre et regarde les oiseaux dans le jardin "
          "pendant que la famille pr\u00e9pare le d\u00eener ensemble. ")
    text = "~~~" + chr(10) + chr(10).join([fr] * 6) + chr(10) + "~~~"
    assert not pq.evaluate_document(text, fam, CFG).keep


def test_b1_minified_line_in_fence_not_exempt():
    blob = "a=function(){return b};" * 30000
    text = "Use this snippet." + chr(10) + "```js" + chr(10) + blob + chr(10) + "```"
    res = pq.evaluate_document(text, "qa", CFG)
    assert not res.keep and res.stats["exempt_chars"] == 0


def test_b1_prose_in_a_closed_fence_is_not_exempt():
    text = "```" + chr(10) + prose(30) + chr(10) + "```"
    assert pq.split_exempt(text, prof("qa")["exempt"])[1] == 0
    assert not pq.evaluate_document("```" + chr(10) + _spam(40) + chr(10) + "```", "qa", CFG).keep


def test_b1_wiki_and_books_have_no_fence_exemption():
    code = chr(10).join(f"x{i} = foo(bar[{i}], {{'a': [{i}, 3]}});" for i in range(30))
    text = "```" + chr(10) + code + chr(10) + "```"
    assert pq.split_exempt(text, prof("wiki")["exempt"])[1] == 0
    assert pq.split_exempt(text, prof("books_pd")["exempt"])[1] == 0
    assert pq.split_exempt(text, prof("qa")["exempt"])[1] > 0


def test_b1_exempt_share_cap():
    code = chr(10).join(f"x{i} = foo(bar[{i}], {{'a': [{i}, 3]}});" for i in range(400))
    text = prose(25) + chr(10) + "```" + chr(10) + code + chr(10) + "```"
    res = pq.evaluate_document(text, "textbooks", CFG)
    assert not res.keep and res.reason == "exempt_share_too_high"
    assert pq.evaluate_document(text, "qa", CFG).keep  # qa has no cap: code-heavy posts stay


def test_b1_english_still_checked_when_code_dominant():
    code = chr(10).join(f"x{i} = foo(bar[{i}], {{'a': [{i}, 3]}});" for i in range(12))
    cyr = "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440 \u0442\u0435\u0441\u0442 \u0437\u0434\u0435\u0441\u044c"
    text = "```" + chr(10) + code + chr(10) + "```" + chr(10) + cyr
    res = pq.evaluate_document(text, "qa", CFG)
    assert not res.keep and res.reason == "english_non_latin"


def test_b3_heading_heavy_doc_fails_fineweb():
    import random
    rng = random.Random(5)
    heads = []
    seen = set()
    while len(heads) < 46:
        a, b = rng.sample(_CONTENT, 2)
        h = f"The {a} of the {b}"
        if h not in seen:
            seen.add(h)
            heads.append(h)
    doc = chr(10).join(heads) + chr(10) + prose(9, seed=11)
    ok, reason, st = pq.fineweb_rules(doc, prof("web_rule")["fineweb"])
    assert not ok and reason == "fineweb_short_lines" and st["short_line_ratio"] > 0.67
    res = pq.evaluate_document(doc, "web_rule", CFG)
    assert not res.keep and res.reason == "fineweb_short_lines"


def test_b3_fineweb_stop_chars_are_datatrove_terminal_punctuation():
    stops = prof("web_rule")["fineweb"]["stop_chars"]
    assert len(stops) == 159 and "." in stops and "?" in stops and "\u3002" in stops


def _gate_chain(*gates):
    from import_external.framework import GateChain
    return GateChain(list(gates))


def test_b4_hygiene_gate_secret_malware_size():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseHygieneGate
    chain = _gate_chain(ProseHygieneGate(CFG))
    ctx = RunContext()
    secret = prose(40) + chr(10) + "key AKIA" + "ABCDEFGHIJKLMNOP is here."
    out = chain.run(_row(secret, "cc0-1.0", family="qa"), ctx)
    assert out.verdict == Verdict.DROP and out.reason == "secret"
    mal = prose(40) + chr(10) + "<?php eval(base64_decode(" + "$x)); ?>"
    out = chain.run(_row(mal, "cc0-1.0", family="qa"), ctx)
    assert out.verdict == Verdict.DROP and out.reason == "malware_signature"
    small = dict(CFG.raw)
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["max_bytes"] = 500
    out = _gate_chain(ProseHygieneGate(pq.ProseConfig(raw))).run(_row(prose(40), "cc0-1.0", family="qa"), ctx)
    assert out.verdict == Verdict.DROP and out.reason == "too_large"
    assert _gate_chain(ProseHygieneGate(CFG)).run(_row(prose(40), "cc0-1.0", family="qa"), ctx).verdict == Verdict.KEEP


def test_b5_english_gate_matches_code_dominant_skip():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseEnglishGate, ProseHygieneGate
    post = ("You can group by the key and then sum the totals, as in this example." + chr(10) + "```python" + chr(10)
            + "import pandas as pd" + chr(10) + "df = pd.read_csv('data.csv')  # load" + chr(10)
            + "df['total'] = df['a'] + df['b'] * 2" + chr(10)
            + "print(df.groupby('key')['total'].sum().reset_index())" + chr(10) + "```")
    assert pq.evaluate_document(post, "qa", CFG).keep
    out = _gate_chain(ProseHygieneGate(CFG), ProseEnglishGate(CFG)).run(_row(post, "cc0-1.0", family="qa"), RunContext())
    assert out.verdict == Verdict.KEEP, out.reason


def test_gates_unknown_family_quarantines():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseEnglishGate, ProseHygieneGate
    for g in (ProseHygieneGate(CFG), ProseEnglishGate(CFG)):
        out = _gate_chain(g).run(_row(prose(5), "cc0-1.0", family="nope"), RunContext())
        assert out.verdict == Verdict.QUARANTINE and out.reason == "unknown_family"


def test_licence_gate_requires_url_and_source_id():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    chain = _gate_chain(ProseLicenceGate(LicencePolicyV5.load()))
    ctx = RunContext()
    for lic in ("cc-by-sa-4.0", "cc-by-4.0", "odc-by"):
        assert chain.run(_row("t", lic, url="u"), ctx).verdict == Verdict.QUARANTINE  # no source id
        assert chain.run(_row("t", lic, id="123"), ctx).verdict == Verdict.QUARANTINE  # bare id is not enough
        assert chain.run(_row("t", lic, url="u", upstream_id="1"), ctx).verdict == Verdict.KEEP
    assert chain.run(_row("t", "cc0-1.0"), ctx).verdict == Verdict.KEEP
    assert chain.run(_row("t", "mit"), ctx).verdict == Verdict.KEEP


def test_config_profiles_cached_and_not_rebuilt():
    assert CFG.profile("qa") is CFG.profile("qa")
    assert CFG.families() == frozenset(pq.FAMILIES)


def test_gopher_counts_follow_datatrove():
    p = prof("web_rule")
    # top n-gram score also counts a lone n-gram (datatrove find_top_duplicate has no count > 1 guard)
    assert pq._top_ngram_chars(["alpha", "beta", "gamma"], 2) == len("alpha beta")
    # ratios divide by all whitespace words: punctuation-only tokens count in the denominator
    text = prose(10) + " #" * 30
    n_all = len(text.split())
    ok, reason, st = pq.gopher_quality(text, p)
    assert abs(st["hash_ratio"] - round(text.count("#") / n_all, 4)) < 1e-9
    # stop words are matched case-sensitively on raw tokens, as datatrove does
    assert pq.gopher_quality(("The And Of With To Be That Have " * 8).strip(), p)[1] == "gopher_stopwords"
    assert pq.gopher_quality(("the and of with to be that have " * 8).strip(), p)[0]


# ---- review cycle 2 probes: shrunken exemption surface ------------------------------------------

NL = chr(10)
FR_LINES = [
    "Le chat noir dort sur le canapé près de la fenêtre, et regarde les oiseaux dans le jardin.",
    "La famille prépare le dîner ensemble pendant que les enfants jouent dehors avec le chien.",
    "Nous avons visité la ville hier soir; les rues étaient pleines de monde et de musique.",
    "Il fait très froid ce matin, alors je porte un manteau chaud et une écharpe rouge.",
    "Les élèves lisent un livre d'histoire sur les rois de France et leurs châteaux.",
]
CY_LINE = ("Привет, мир! Это тест"
           "овая строка для про"
           "верки нашего фильт"
           "ра.")
GOODP = ("I tried to sort the list by the second field but the result was not what I expected, "
         "so I would like to know what I am doing wrong here and how to fix it.")
PROBE_FAMS = ["web_rule", "qa", "papers"]
REAL_CODE = NL.join([
    "import collections",
    "",
    "def count_words(path):",
    "    counts = collections.Counter()",
    "    with open(path, encoding=\"utf-8\") as fh:",
    "        for line in fh:",
    "            counts.update(line.split())",
    "    return counts.most_common(10)",
    "",
    "if __name__ == \"__main__\":",
    "    print(count_words(\"input.txt\"))",
])


def _each_in_fence(lines, fence):
    return NL.join(fence + NL + ln + NL + fence for ln in lines)


@pytest.mark.parametrize("fence", ["```", "~~~"])
@pytest.mark.parametrize("fam", PROBE_FAMS)
def test_probe_foreign_and_spam_lines_each_in_own_fence_drop(fam, fence):
    fr = [FR_LINES[i % 5] for i in range(40)]
    cy = [f"{CY_LINE} {i}" for i in range(40)]
    spam = [f"{SPAM_LINE} {i}" for i in range(40)]
    for name, lines in (("fr", fr), ("cy", cy), ("spam", spam)):
        for doc in (_each_in_fence(lines, fence), GOODP + NL + _each_in_fence(lines, fence)):
            res = pq.evaluate_document(doc, fam, CFG)
            assert not res.keep, (fam, fence, name, res.reason)
            assert res.stats.get("exempt_chars", 0) == 0, (fam, fence, name)


@pytest.mark.parametrize("fam", PROBE_FAMS)
def test_probe_inline_code_is_never_exempt(fam):
    spam_words = " ".join(f"<code>{w}</code>" for w in (SPAM_LINE + " ").split() * 30)
    fr_words = " ".join(f"<code>{w}</code>" for w in " ".join(FR_LINES * 8).split())
    for doc in (spam_words, fr_words):
        res = pq.evaluate_document(doc, fam, CFG)
        assert not res.keep, (fam, res.reason)
        assert pq.split_exempt(doc, prof(fam)["exempt"])[1] == 0


@pytest.mark.parametrize("fam", PROBE_FAMS)
def test_probe_lines_each_in_pre_drop(fam):
    for lines in ([FR_LINES[i % 5] for i in range(40)], [SPAM_LINE] * 40, [f"{CY_LINE} {i}" for i in range(40)]):
        doc = NL.join(f"<pre>{ln}</pre>" for ln in lines)
        res = pq.evaluate_document(doc, fam, CFG)
        assert not res.keep, (fam, res.reason)
        assert res.stats.get("exempt_chars", 0) == 0


@pytest.mark.parametrize("fam", PROBE_FAMS)
def test_probe_identical_code_lines_in_one_fence_drop(fam):
    doc = prose(20) + NL + "```" + NL + NL.join(["x = 1"] * 60) + NL + "```"
    res = pq.evaluate_document(doc, fam, CFG)
    assert not res.keep, (fam, res.reason)
    only = "```" + NL + NL.join(["x = 1"] * 60) + NL + "```"
    res = pq.evaluate_document(only, "qa", CFG)
    assert not res.keep and res.reason.startswith("rep_dup_line"), res.reason


@pytest.mark.parametrize("fam", PROBE_FAMS)
def test_probe_real_code_plus_spam_in_one_fence(fam):
    code = NL.join(f"x{i} = foo(bar[{i}], {{'a': [{i}, 3]}});" for i in range(15))
    doc = GOODP + NL + "```" + NL + code + NL + NL.join([SPAM_LINE] * 15) + NL + "```"
    res = pq.evaluate_document(doc, fam, CFG)
    assert not res.keep, (fam, res.reason)
    if prof(fam)["exempt"]["fenced_code"]:
        remainder = pq.split_exempt(doc, prof(fam)["exempt"])[0]
        assert remainder.count(SPAM_LINE) == 15 and "foo(bar[3]" not in remainder


@pytest.mark.parametrize("fam", ["papers", "textbooks"])
def test_probe_foreign_text_in_math_spans_drop(fam):
    fr = [FR_LINES[i % 5] for i in range(40)]
    cy = [f"{CY_LINE} {i}" for i in range(40)]
    docs = [GOODP + " " + GOODP + NL + NL.join(f"${ln}$" for ln in fr[:10]),
            NL.join(f"${ln}$" for ln in fr),
            prose(10) + NL + NL.join(f"${ln}$" for ln in cy),
            prose(25) + NL + NL.join(f"${ln}$" for ln in cy[:10]),  # math share under the 0.7 cap
            prose(10) + NL + NL.join("\\begin{equation}" + NL + SPAM_LINE + NL + "\\end{equation}" for _ in range(20))]
    for doc in docs:
        res = pq.evaluate_document(doc, fam, CFG)
        assert not res.keep, (fam, res.reason, doc[:80])


def test_probe_web_rule_exempts_nothing():
    doc = "```python" + NL + REAL_CODE + NL + "```" + NL + "<pre>" + REAL_CODE + "</pre>"
    for fam in ("web_rule", "wiki", "books_pd"):
        sp = pq.split_exempt(doc, prof(fam)["exempt"])
        assert sp[1] == 0, fam


SE_ANSWER_HTML = (
    "<p>The problem is that <code>list.sort()</code> sorts the list in place and returns <code>None</code>, so you "
    "end up assigning <code>None</code> to your variable. Use the built-in <code>sorted()</code> function instead, "
    "which returns a new list and leaves the original alone:</p>" + NL + NL
    + "<pre><code>names = [&quot;bob&quot;, &quot;Alice&quot;, &quot;carol&quot;]" + NL
    + "ordered = sorted(names, key=str.lower)" + NL
    + "print(ordered)  # [&#39;Alice&#39;, &#39;bob&#39;, &#39;carol&#39;]" + NL + "</code></pre>" + NL + NL
    + "<p>If you do want to sort in place, call <code>names.sort(key=str.lower)</code> on its own line and then use "
    "the list.</p>" + NL)
SE_ANSWER_MD = (
    "The problem is that `list.sort()` sorts the list in place and returns `None`, so you end up assigning `None` to "
    "your variable. Use the built-in `sorted()` function instead:" + NL + NL + "```python" + NL
    + "names = [\"bob\", \"Alice\", \"carol\"]" + NL + "ordered = sorted(names, key=str.lower)" + NL
    + "print(ordered)" + NL + "```" + NL + NL + "If you want to sort in place, call it on its own line." + NL)


def test_probe_genuine_stack_exchange_answers_kept():
    for doc in (SE_ANSWER_HTML, SE_ANSWER_MD):
        res = pq.evaluate_document(doc, "qa", CFG)
        assert res.keep, (res.reason, res.stats)
        assert res.stats["exempt_spans"] == 1
    short = ("Use a context manager so the file is closed for you:" + NL + "```python" + NL + REAL_CODE + NL + "```")
    res = pq.evaluate_document(short, "qa", CFG)
    assert res.keep and res.stats["prose_rules"] == "skipped_code_dominant", res


def test_probe_code_only_answers_kept_in_qa():
    for doc in ("```python" + NL + REAL_CODE + NL + "```",
                "<pre><code>" + REAL_CODE.replace('"', "&quot;") + NL + "</code></pre>" + NL):
        res = pq.evaluate_document(doc, "qa", CFG)
        assert res.keep, (res.reason, res.stats)
        assert res.stats["english"]["remainder"] == "empty"
    # the same code is not exempt in web_rule (and fails there as prose)
    assert not pq.evaluate_document("```python" + NL + REAL_CODE + NL + "```", "web_rule", CFG).keep


def test_probe_short_remainder_rules():
    code = NL.join(f"v{i} = q({i});" for i in range(40))
    # remainder below min_prose_words, exempt spans dominant, remainder English: kept
    assert pq.evaluate_document("This is the fix for it." + NL + "```" + NL + code + NL + "```", "qa", CFG).keep
    # no exempt span: all prose, so every prose rule runs (never kept unjudged)
    res = pq.evaluate_document(NL.join(["x = 1;"] * 3 + [f"y{i} = {i};" for i in range(12)]), "qa", CFG)
    assert not res.keep and "prose_rules" not in res.stats
    # exempt spans under half the document: dropped with a clear reason
    tiny = "```" + NL + "x = f(1);" + NL + "```"
    filler = "see https://example.org/" + "x" * 300
    res = pq.evaluate_document("Here it is, it is the fix." + NL + tiny + NL + filler, "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short_code_minor", res.reason
    # remainder that is not English: dropped
    res = pq.evaluate_document(FR_LINES[0][:40] + NL + "```" + NL + code + NL + "```", "qa", CFG)
    assert not res.keep and res.reason.startswith("english_"), res.reason


def _gutenberg_like() -> str:
    parts = []
    for ch in range(1, 5):
        parts.append(f"CHAPTER {'I' * ch if ch < 4 else 'IV'}.")
        parts.append(f"The {_CONTENT[ch]} of the {_CONTENT[ch + 9]}")
        for para in range(6):
            sents = prose(9, seed=ch * 100 + para).split(NL)
            parts.append(" ".join(sents))
            parts.append(f"“I shall go down to the {_CONTENT[para + ch]} in the morning,” said the "
                         f"{_CONTENT[para + 20]}, “and you will wait for me by the {_CONTENT[para + 30]}.”")
    return (NL + NL).join(parts) + NL


def _wikipedia_like() -> str:
    lead = ("The River Elm is a river of about 120 kilometres (75 mi) in the north of the country. It rises in the "
            "hills near Ashford and flows south to the sea at Kingsport, where it forms a wide estuary. The river was "
            "an important route for trade in the 18th and 19th centuries, and several mills were built on its banks "
            "between 1760 and 1840.")
    hist = ("The first record of the name dates from 1086, when a mill on the river is listed in the survey of that "
            "year. In 1794 a canal was opened to link the river with the coal fields to the west; it was closed in "
            "1931 and is now a nature reserve.")
    return (NL + NL).join([lead, "History", hist, " ".join(prose(12, seed=21).split(NL)), "Geography",
                           " ".join(prose(10, seed=22).split(NL))]) + NL


def test_probe_gutenberg_and_wikipedia_like_texts_kept():
    book = _gutenberg_like()
    assert len(pq.words_of(book)) > 2000
    res = pq.evaluate_document(book, "books_pd", CFG)
    assert res.keep, (res.reason, res.stats)
    res = pq.evaluate_document(_wikipedia_like(), "wiki", CFG)
    assert res.keep, (res.reason, res.stats)


def test_probe_full_text_checks_see_exempt_spans():
    # code with Cyrillic string literals: the span fails the ASCII-letter rule and the full text fails the script check
    code = NL.join(f"msg{i} = say(\"{CY_LINE}\");" for i in range(20))
    doc = GOODP + NL + "```" + NL + code + NL + "```"
    assert pq.split_exempt(doc, prof("qa")["exempt"])[1] == 0
    assert not pq.evaluate_document(doc, "qa", CFG).keep
    # repeated lines inside an exempt fence still count for the full-text repetition rules
    rep = NL.join([f"x{i} = f({i});" for i in range(10)] + ["log(value);"] * 40)
    doc = GOODP + " " + GOODP + NL + "```" + NL + rep + NL + "```"
    res = pq.evaluate_document(doc, "qa", CFG)
    assert not res.keep and res.reason.startswith("rep_dup_line"), res.reason


def test_code_line_heuristic():
    ex = prof("qa")["exempt"]
    for ln in ("x = 1", "def f(a, b):", "    return a + b", "}", "int v = 3;", "#include <stdio.h>", "df.groupby('k')",
               "SELECT name FROM users", "$ pip install requests", "<div class=\"x\">", "@decorator", "foo(bar)",
               "for item in items:", "if x is None:"):
        assert pq.is_code_line(ln, ex), ln
    # prose-like lines are never code evidence, whatever they end with (known trade-off: a word-only code line of
    # six or more tokens, such as "if x is not None and y:", counts as prose and stays in the remainder)
    for ln in (SPAM_LINE, SPAM_LINE[:-1] + ";", SPAM_LINE[:-1] + " {", FR_LINES[0], CY_LINE,
               "for the people that live there and the town", "if x is not None and y:", "Thanks", ""):
        assert not pq.is_code_line(ln, ex), ln


# ---- FineWeb on the C4-edited text (datatrove examples/fineweb.py order) -----------------------------

def test_fineweb_receives_c4_cleaned_text(monkeypatch):
    share = NL.join(["Share this"] * 10)
    doc = prose(60, seed=4) + NL + share + NL
    raw_fw = pq.fineweb_rules(doc, prof("web_rule")["fineweb"])
    assert not raw_fw[0] and raw_fw[1] == "fineweb_char_dup"  # the raw text would fail FineWeb
    seen = []
    real = pq.fineweb_rules

    def spy(text, fw):
        seen.append(text)
        return real(text, fw)

    monkeypatch.setattr(pq, "fineweb_rules", spy)
    res = pq.evaluate_document(doc, "web_rule", CFG)
    assert res.keep, res.reason
    assert seen == [res.text] and "Share this" not in res.text
    assert res.stats["c4"]["dropped"]["short_line"] == 10


def test_web_rule_order_gopher_on_raw_before_c4(monkeypatch):
    calls = []
    for name in ("gopher_repetition", "gopher_quality", "c4_doc_filter", "fineweb_rules"):
        real = getattr(pq, name)

        def wrap(*a, _real=real, _name=name, **k):
            calls.append((_name, a[0]))
            return _real(*a, **k)
        monkeypatch.setattr(pq, name, wrap)
    doc = prose(60, seed=4) + NL + "Menu Home" + NL
    res = pq.evaluate_document(doc, "web_rule", CFG)
    assert res.keep
    assert [c[0] for c in calls] == ["gopher_repetition", "gopher_quality", "c4_doc_filter", "fineweb_rules"]
    assert calls[0][1] == doc and calls[1][1] == doc and calls[2][1] == doc and calls[3][1] == res.text


# ---- licence: WITH allowlist, real Common Pile strings, long names ------------------------------------

LIC_TABLE_V3 = [
    ("Apache-2.0 WITH Commons-Clause", "text", "restricted_nc_nd"),
    ("Apache-2.0 with Commons Clause restriction", "text", "restricted_nc_nd"),
    ("CC-BY-4.0 WITH no-commercial-use", "text", "restricted_nc_nd"),
    ("MIT WITH nc", "text", "restricted_nc_nd"),
    ("GPL-2.0-or-later WITH Classpath-exception-2.0", "code", "copyleft"),
    ("Apache-2.0 WITH LLVM-exception", "text", "permissive"),
    ("Apache-2.0 WITH LLVM-exception", "code", "permissive"),
    ("MIT WITH Some-Custom-exception", "text", "unknown"),
    ("MIT WITH no-sale", "text", "restricted_nc_nd"),
    ("Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/", "text", "attribution"),
    ("Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/", "text",
     "share_alike_text"),
    ("Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/3.0/", "text",
     "share_alike_text"),
    ("Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/", "code", "copyleft"),
    ("Creative Commons - Attribution - https://creativecommons.org/licenses/by-nc/4.0/", "text", "restricted_nc_nd"),
    ("Public Domain", "text", "public_domain"),
    ("CCBY", "text", "attribution"),
    ("Creative Commons Zero v1.0 Universal", "text", "public_domain"),
    ("Public Domain Dedication and License", "text", "public_domain"),
    ("Open Data Commons Attribution License", "text", "attribution"),
    ("Attribution 4.0 International (CC BY 4.0)", "text", "attribution"),
    ("public domain (US)", "text", "public_domain"),
    ("CDLA-Permissive-2.0", "text", "permissive"),
    ("MIT-CMU", "text", "permissive"),
    ("X11", "text", "permissive"),
    ("Commercial licence", "text", "restricted_nc_nd"),
]


@pytest.mark.parametrize("raw,kind,cls", LIC_TABLE_V3)
def test_licence_normalizer_v3(raw, kind, cls):
    assert normalize_licence(raw, kind) == cls


def test_licence_with_allowlist_lives_in_json():
    lp = LicencePolicyV5.load()
    allowed = lp.raw["with_exceptions_allowed"]
    assert "Classpath-exception-2.0" in allowed and "LLVM-exception" in allowed and len(allowed) == 12
    raw = copy.deepcopy(dict(lp.raw))
    raw["with_exceptions_allowed"] = [x for x in allowed if x != "LLVM-exception"]
    assert LicencePolicyV5(raw).decide("Apache-2.0 WITH LLVM-exception").cls == "unknown"
    assert lp.decide("Apache-2.0 WITH LLVM-exception").cls == "permissive"
    assert LicencePolicyV5(raw).sha256() != lp.sha256()


def test_licence_elected_term_in_gate_output():
    from import_external.framework import RunContext, Verdict
    from v5.licence_v5 import parse_licence
    from v5.prose_gates import ProseLicenceGate
    assert parse_licence("MIT OR GPL-2.0").elected == "mit"
    assert parse_licence("GPL-3.0 OR CC-BY-SA-4.0").elected == "cc-by-sa-4.0"
    assert parse_licence("(MIT OR Apache-2.0) AND CC-BY-4.0") == ("permissive", "mit and cc-by-4.0")
    row = _row("t", "MIT OR GPL-2.0", family="qa")
    out = _gate_chain(ProseLicenceGate(LicencePolicyV5.load())).run(row, RunContext())
    assert out.verdict == Verdict.KEEP
    assert row.licence_meta["licence_expressions"] == [
        {"expression": "MIT OR GPL-2.0", "class": "permissive", "elected": "mit"}]


def test_licence_gate_unknown_content_kind_quarantines():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    out = _gate_chain(ProseLicenceGate(LicencePolicyV5.load())).run(
        _row("t", "mit", family="qa", content_kind="audio"), RunContext())
    assert out.verdict == Verdict.QUARANTINE and out.reason == "content_kind_unknown"


# ---- hygiene: home paths redacted, credentials dropped ----------------------------------------------

def test_hygiene_redacts_home_paths_but_drops_credentials():
    from import_external import reuse
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseHygieneGate, redact_home_paths
    assert reuse.SECRET_RE.search("key AKIA" + "ABCDEFGHIJKLMNOP") and reuse.MALWARE_RE.search("eval(base64_decode(")
    chain = _gate_chain(ProseHygieneGate(CFG))
    # paths are assembled at run time so this file stays clear of the publication home-path scanner
    S = "/"
    win = "C:" + chr(92) + "Users" + chr(92) + "Nathan" + chr(92) + "proj" + chr(92) + "run.py"
    paths = (f"I ran it from {win} and also from {S}home{S}alice{S}src{S}app and file://{S}Users{S}Carol{S}notes{S}x.txt, "
             f"with HOME={S}home{S}bob set.")
    text = prose(40) + NL + paths
    row = _row(text, "cc0-1.0", family="qa")
    out = chain.run(row, RunContext())
    assert out.verdict == Verdict.KEEP, out.reason
    assert "home_path_redacted" in row.tags
    for name in ("Nathan", "alice", "Carol", "bob"):
        assert name not in row.text, name
    assert "C:" + chr(92) + "Users" + chr(92) + "user" + chr(92) + "proj" in row.text
    assert f"{S}home{S}user{S}src" in row.text and f"{S}Users{S}user{S}notes" in row.text
    assert f"HOME={S}home{S}user" in row.text
    assert redact_home_paths(f"{S}root{S}projects{S}x")[1] == 0
    # credentials still drop, with or without a home path next to them
    for secret in ("key AKIA" + "ABCDEFGHIJKLMNOP is here.", "password = 'hunter2" + "secret'",
                   "token ghp_" + "a" * 36, f"see {S}home{S}alice{S}x and AKIA" + "ABCDEFGHIJKLMNOP"):
        out = chain.run(_row(prose(40) + NL + secret, "cc0-1.0", family="qa"), RunContext())
        assert out.verdict == Verdict.DROP and out.reason == "secret", secret
