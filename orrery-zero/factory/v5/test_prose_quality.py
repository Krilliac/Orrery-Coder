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
SHARED_V4_POLICY_SHA256 = "90bbdf1d231134728afeaf592b965231a40d0a1212219d88fd48c584cf787224"  # of the file with LF line endings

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


def _nocap_cfg():
    """The live config with both removed-share caps off in the three code families, so a test can reach the rule
    that comes after the cap."""
    raw = copy.deepcopy(dict(CFG.raw))
    for fam in ("qa", "textbooks", "papers"):
        raw["families"][fam]["exempt"]["max_exempt_frac"] = None
        raw["families"][fam]["exempt"]["max_removed_chars"] = None
    return pq.ProseConfig(raw)


NOCAP = _nocap_cfg()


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

def test_qa_code_post_is_kept_but_code_never_earns_a_keep():
    code = "\n".join(f"    x{i} = foo(bar[{i}], '#', {{}})  # step {i}" for i in range(6))
    post = ("You can fix the loop with the following change, because the index was off by one and so the last item "
            "of the list was never read by the code that you wrote.\n\n```python\n" + code + "\n```\n")
    res = pq.evaluate_document(post, "qa", CFG)
    assert res.keep, res
    assert res.stats["exempt_spans"] == 1 and "foo(bar" not in pq.split_exempt(post, prof("qa")["exempt"]).prose
    # a one-line note under a long fence: the remainder is too short, so the document drops whatever the code is
    only_code = "```c\n" + "\n".join(f"int v{i} = {i}; // #{i} ..." for i in range(60)) + "\n```\nThis works."
    res = pq.evaluate_document(only_code, "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short", res
    # web_rule removes nothing: the code is judged as prose there
    assert pq.split_exempt(post, prof("web_rule")["exempt"]).exempt_chars == 0


def test_indented_code_is_never_exempt_but_fenced_is_in_qa():
    lines = [f"for i in range({i}): print(i, i * i, i ** 3, '#' * i)" for i in range(30)]
    intro = ("The answer is to loop over the range and print the values, as the example below shows for the case that "
             "you asked about in your question.\n\n")
    indented = intro + "\n".join("    " + ln for ln in lines) + "\n"
    fenced = intro + "```python\n" + "\n".join(lines) + "\n```\n"
    for fam in pq.FAMILIES:
        assert pq.split_exempt(indented, prof(fam)["exempt"])[1] == 0, fam
    assert pq.split_exempt(fenced, prof("qa")["exempt"])[1] > 0
    assert pq.split_exempt(fenced, prof("wiki")["exempt"])[1] == 0
    assert pq.evaluate_document(intro + "```python\n" + "\n".join(lines[:4]) + "\n```\n", "qa", CFG).keep
    # 30 near-identical lines in the fence: the full-text repetition rules still see them (code never helps);
    # with the caps on, the 0.7 share cap drops it first
    res = pq.evaluate_document(fenced, "qa", NOCAP)
    assert not res.keep and res.reason.startswith("rep_"), res.reason
    assert pq.evaluate_document(fenced, "qa", CFG).reason == "exempt_share_too_high"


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
    ("ODC-ODbL-1.0", "copyleft"), ("BSL", "unknown"), ("BSL-1.0", "permissive"),
    ("Boost Software License 1.0", "permissive"), ("Boost Software License", "unknown"),
    # GFDL is anchored to the versioned SPDX ids; the bare Hugging Face tag "gfdl" (a family) is mapped to GFDL-1.3
    ("CC-BY-SA-3.0 AND GFDL", "share_alike_text"), ("CC BY-SA 3.0 and GFDL", "share_alike_text"),
    ("CC-BY-SA-3.0 AND GFDL-1.3", "share_alike_text"), ("CC BY-SA 3.0 and GFDL-1.2-or-later", "share_alike_text"),
    ("CC-BY-SA-3.0 OR GFDL-1.3", "share_alike_text"), ("not public domain", "unknown"),
    ("GPL-3.0; parts public domain", "copyleft"), ("MIT OR GPL-2.0", "copyleft"), ("(MIT OR Apache-2.0) AND CC-BY-4.0", "permissive"),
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
    assert normalize_licence("GFDL-1.3", "code") == "copyleft"
    assert normalize_licence("gfdl", "code") == "copyleft"  # the bare tag (a family) is mapped to GFDL-1.3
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
    assert lp.decide("ODC-By-1.0").decision == "allow"
    assert lp.decide("odc-by").decision == "allow"  # the bare Hugging Face tag (a family) is mapped to ODC-By-1.0


def test_shared_v4_policy_unchanged():
    shared = json.loads((FACTORY / "import_external" / "config" / "licence_policy.json").read_text(encoding="utf-8"))
    import hashlib
    raw = (FACTORY / "import_external" / "config" / "licence_policy.json").read_bytes()
    assert hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == SHARED_V4_POLICY_SHA256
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


def test_b1_minified_line_in_fence_never_keeps():
    blob = "a=function(){return b};" * 30000
    for intro in ("Use this snippet.", GOODP + " " + GOODP):
        text = intro + chr(10) + "```js" + chr(10) + blob + chr(10) + "```"
        res = pq.evaluate_document(text, "qa", CFG)
        assert not res.keep, res.reason


def test_b1_prose_in_a_closed_fence_never_counts_toward_a_keep():
    text = "```" + chr(10) + prose(30) + chr(10) + "```"
    assert pq.split_exempt(text, prof("qa")["exempt"]).exempt_chars > 0  # removed, whatever it contains
    res = pq.evaluate_document(text, "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short", res.reason
    assert not pq.evaluate_document("```" + chr(10) + _spam(40) + chr(10) + "```", "qa", CFG).keep


def test_b1_wiki_and_books_have_no_fence_exemption():
    code = chr(10).join(f"x{i} = foo(bar[{i}], {{'a': [{i}, 3]}});" for i in range(30))
    text = "```" + chr(10) + code + chr(10) + "```"
    # wiki removes no fence (lane C2: only the detected code lines inside it, not the fence lines)
    sp = pq.split_exempt(text, prof("wiki")["exempt"])
    assert sp.exempt_chars == sp.code_chars == len(code) + 1 and sp.prose == "```" + chr(10) + "```"
    assert pq.split_exempt(text, prof("books_pd")["exempt"])[1] == 0
    assert pq.split_exempt(text, prof("qa")["exempt"])[1] > 0
    prose_fence = "```" + chr(10) + prose(30) + chr(10) + "```"  # a fence of prose: wiki removes nothing at all
    assert pq.split_exempt(prose_fence, prof("wiki")["exempt"]).exempt_chars == 0


def test_b1_exempt_share_cap():
    code = chr(10).join(f"x{i} = foo(bar[{i}], {{'a': [{i}, 3]}});" for i in range(400))
    text = prose(25) + chr(10) + "```" + chr(10) + code + chr(10) + "```"
    for fam in ("textbooks", "papers", "qa"):  # cycle 4: qa has the same 0.7 cap
        res = pq.evaluate_document(text, fam, CFG)
        assert not res.keep and res.reason == "exempt_share_too_high", (fam, res.reason)
    # without the caps the 25-sentence remainder passes every prose rule on its own, and the full text passes the
    # script and repetition checks (the code is not what keeps it): the cap alone drops it
    assert pq.evaluate_document(text, "qa", NOCAP).keep


def test_b1_full_text_script_check_sees_removed_spans():
    # clean English remainder (over min_prose_words) plus a fence of Cyrillic lines: only the full-text check fails
    cy = chr(10).join(f"{CY_LINE} {i}" for i in range(20))
    text = GOODP + chr(10) + "```" + chr(10) + cy + chr(10) + "```"
    for fam in ("qa", "textbooks", "papers"):
        sp = pq.split_exempt(text, prof(fam)["exempt"])
        assert sp.prose.strip() == GOODP and pq.english_check(sp.prose, prof(fam)["english"])[0]
    res = pq.evaluate_document(text, "qa", NOCAP)
    assert not res.keep and res.reason == "english_non_latin", res.reason
    assert not pq.evaluate_document(text, "qa", CFG).keep
    assert pq.english_for_document(text, prof("qa"))[1] == "english_non_latin"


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


def test_b5_english_gate_matches_evaluate():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseEnglishGate, ProseHygieneGate
    code = (chr(10) + "```python" + chr(10) + "import pandas as pd" + chr(10) + "df = pd.read_csv('data.csv')  # load"
            + chr(10) + "df['total'] = df['a'] + df['b'] * 2" + chr(10)
            + "print(df.groupby('key')['total'].sum().reset_index())" + chr(10) + "```")
    long_intro = ("You can group the rows by the key and then sum the totals, as in this example, which reads the file "
                  "once and prints one row for each key.")
    short_intro = "You can group by the key and then sum the totals, as in this example."
    for intro, verdict, reason in ((long_intro, Verdict.KEEP, None), (short_intro, Verdict.DROP, "prose_too_short")):
        post = intro + code
        res = pq.evaluate_document(post, "qa", CFG)
        assert res.keep == (verdict == Verdict.KEEP) and (reason is None or res.reason == reason), res.reason
        for gates in ((ProseHygieneGate(CFG),), (ProseEnglishGate(CFG),)):
            out = _gate_chain(*gates).run(_row(post, "cc0-1.0", family="qa"), RunContext())
            assert out.verdict == verdict and (reason is None or out.reason == reason), (gates, out.reason)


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
    for lic in ("cc-by-sa-4.0", "cc-by-4.0", "ODC-By-1.0"):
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


@pytest.mark.parametrize("fam", PROBE_FAMS)
def test_probe_identical_code_lines_in_one_fence_drop(fam):
    doc = prose(20) + NL + "```" + NL + NL.join(["x = 1"] * 60) + NL + "```"
    res = pq.evaluate_document(doc, fam, CFG)
    assert not res.keep, (fam, res.reason)
    only = "```" + NL + NL.join(["x = 1"] * 60) + NL + "```"
    res = pq.evaluate_document(only, "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short", res.reason
    # with enough prose around it the document still drops: the "1" tokens in the fence dilute the full-text
    # stop-word fraction (every non-symbol token counts), and the repeated lines fail the full-text repetition rules
    full = GOODP + " " + GOODP + NL + only
    res = pq.evaluate_document(full, "qa", CFG)
    assert not res.keep and res.reason in ("english_stopword_frac", "rep_dup_line_frac"), res.reason
    assert pq.gopher_repetition(full, prof("qa"))[1].startswith("rep_dup_line")


@pytest.mark.parametrize("fam", PROBE_FAMS)
def test_probe_real_code_plus_spam_in_one_fence(fam):
    code = NL.join(f"x{i} = foo(bar[{i}], {{'a': [{i}, 3]}});" for i in range(15))
    doc = GOODP + NL + "```" + NL + code + NL + NL.join([SPAM_LINE] * 15) + NL + "```"
    res = pq.evaluate_document(doc, fam, CFG)
    assert not res.keep, (fam, res.reason)
    if prof(fam)["exempt"]["fenced_code"]:
        remainder = pq.split_exempt(doc, prof(fam)["exempt"]).prose
        assert SPAM_LINE not in remainder and "foo(bar[3]" not in remainder  # the whole fence is removed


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
    for fam in ("web_rule", "books_pd"):
        sp = pq.split_exempt(doc, prof(fam)["exempt"])
        assert sp[1] == 0, fam
    # wiki removes no fence and no <pre> element; since lane C2 it removes the detected code lines only
    sp = pq.split_exempt(doc, prof("wiki")["exempt"])
    assert sp.exempt_chars == sp.code_chars > 0 and "```python" in sp.prose and "<pre>" in sp.prose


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
    assert not res.keep and res.reason == "prose_too_short", res


def test_probe_code_only_answers_drop_in_qa():
    for doc in ("```python" + NL + REAL_CODE + NL + "```",
                "<pre><code>" + REAL_CODE.replace('"', "&quot;") + NL + "</code></pre>" + NL):
        for fam in ("qa", "textbooks", "papers"):
            res = pq.evaluate_document(doc, fam, CFG)
            assert not res.keep, (fam, res.stats)
        res = pq.evaluate_document(doc, "qa", CFG)
        assert res.reason == "prose_too_short" and res.stats["prose_words"] == 0, res.reason
    # the same code is not exempt in web_rule (and fails there as prose)
    assert not pq.evaluate_document("```python" + NL + REAL_CODE + NL + "```", "web_rule", CFG).keep


S20 = "I think the problem is that you call the function before the list has been filled with all the values."
S19 = S20.replace(" with all the ", " with the ")


def test_probe_short_remainder_rules():
    code = NL.join(f"v{i} = q({i});" for i in range(40))
    # remainder below min_prose_words: dropped, however much code follows
    res = pq.evaluate_document("This is the fix for it." + NL + "```" + NL + code + NL + "```", "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short", res.reason
    # the floor is min_prose_words words of remainder: 20 passes, 19 drops
    assert len(pq.words_of(S20)) == 20 and len(pq.words_of(S19)) == 19
    small = "```" + NL + NL.join(f"v{i} = q({i});" for i in range(8)) + NL + "```"
    assert pq.evaluate_document(S20 + NL + small, "qa", CFG).keep
    res = pq.evaluate_document(S19 + NL + small, "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short", res.reason
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["exempt"]["min_prose_words"] = 21
    assert pq.evaluate_document(S20 + NL + small, "qa", pq.ProseConfig(raw)).reason == "prose_too_short"
    # unfenced statements are detected code (lane C2): nothing is left for the prose floor
    unfenced = NL.join(["x = 1;"] * 3 + [f"y{i} = {i};" for i in range(12)])
    res = pq.evaluate_document(unfenced, "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short" and res.stats["code_spans"] == 1, res.reason
    # web_rule detects nothing: all prose, so every prose rule runs on it
    res = pq.evaluate_document(unfenced, "web_rule", CFG)
    assert not res.keep and res.reason.startswith(("gopher_", "english_", "rep_")), res.reason
    # remainder that is not English: dropped (by the share cap first with the caps on)
    fr_doc = FR_LINES[0] + " " + FR_LINES[1] + NL + "```" + NL + code + NL + "```"
    res = pq.evaluate_document(fr_doc, "qa", NOCAP)
    assert not res.keep and res.reason.startswith("english_"), res.reason
    assert not pq.evaluate_document(fr_doc, "qa", CFG).keep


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
    assert pq.split_exempt(doc, prof("qa")["exempt"]).prose.strip() == GOODP
    res = pq.evaluate_document(doc, "qa", NOCAP)
    assert not res.keep and res.reason == "english_non_latin", res.reason
    assert not pq.evaluate_document(doc, "qa", CFG).keep
    # repeated lines inside an exempt fence still count for the full-text repetition rules
    rep = NL.join([f"x{i} = f({i});" for i in range(10)] + ["log(value);"] * 40)
    doc = GOODP + " " + GOODP + NL + "```" + NL + rep + NL + "```"
    res = pq.evaluate_document(doc, "qa", NOCAP)
    assert not res.keep and res.reason.startswith("rep_dup_line"), res.reason
    assert not pq.evaluate_document(doc, "qa", CFG).keep


def test_exempt_config_keys_and_versions():
    # lane C2 added unfenced-code detection (indented blocks and code runs) to the exempt section
    for fam in pq.FAMILIES:
        assert set(prof(fam)["exempt"]) == {
            "fenced_code", "max_exempt_frac", "max_removed_chars", "min_prose_words", "pre_blocks", "indented_code",
            "code_runs", "indented_min_code_frac", "code_min_run_lines", "code_min_run_frac", "code_max_blank_gap",
            "code_max_line_stopword_frac", "code_prose_min_tokens", "code_min_symbol_tokens",
            "code_min_symbol_frac", "code_max_noncode_gap"}, fam  # lane C3: run splitting at long non-code gaps
    assert not hasattr(pq, "is_code_line") and not hasattr(pq, "is_prose_line")
    assert pq.RULES_VERSION == "prose-quality-8.0.0" and pq.SCHEMA == "orrery-prose-quality-v4"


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
    assert parse_licence("MIT OR Apache-2.0").elected == "mit"
    assert parse_licence("CC-BY-SA-4.0 OR CC-BY-4.0").elected == "cc-by-4.0"
    assert parse_licence("MIT OR GPL-2.0").cls == "copyleft"  # an alternative that is not admitted: nothing is elected
    assert parse_licence("GPL-3.0 OR CC-BY-SA-4.0").cls == "copyleft"
    p = parse_licence("(MIT OR Apache-2.0) AND CC-BY-4.0")
    assert (p.cls, p.elected) == ("permissive", "mit and cc-by-4.0") and set(p.obligations) == {"attribution", "permissive"}
    row = _row("t", "MIT OR Apache-2.0", family="qa")
    out = _gate_chain(ProseLicenceGate(LicencePolicyV5.load())).run(row, RunContext())
    assert out.verdict == Verdict.KEEP
    exprs = row.licence_meta["licence_expressions"]
    assert len(exprs) == 1 and {k: exprs[0][k] for k in ("expression", "class", "elected")} == {
        "expression": "MIT OR Apache-2.0", "class": "permissive", "elected": "mit"}
    # an AND carries the obligations of every term: no url/source id -> attribution_missing
    for lic in ("MIT AND CC-BY-4.0", "(MIT OR Apache-2.0) AND CC-BY-4.0", "BSD-3-Clause AND ODC-By-1.0",
                "MIT AND (CC-BY-4.0 OR Apache-2.0)"):
        out = _gate_chain(ProseLicenceGate(LicencePolicyV5.load())).run(_row("t", lic), RunContext())
        assert out.verdict == Verdict.QUARANTINE and out.reason == "attribution_missing", (lic, out.reason)
        row = _row("t", lic, url="https://example.org/q/1", upstream_id="q1")
        out = _gate_chain(ProseLicenceGate(LicencePolicyV5.load())).run(row, RunContext())
        assert out.verdict == Verdict.KEEP and row.licence_meta["attribution_required"], (lic, out.reason)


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
    win = "C:" + chr(92) + "Users" + chr(92) + "alex" + chr(92) + "proj" + chr(92) + "run.py"
    paths = (f"I ran it from {win} and also from {S}home{S}alice{S}src{S}app and file://{S}Users{S}Carol{S}notes{S}x.txt, "
             f"with HOME={S}home{S}bob set.")
    text = prose(40) + NL + paths
    row = _row(text, "cc0-1.0", family="qa")
    out = chain.run(row, RunContext())
    assert out.verdict == Verdict.KEEP, out.reason
    assert "home_path_redacted" in row.tags
    for name in ("alex", "alice", "Carol", "bob"):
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


# ---- review cycle 3 probes: removed spans never earn a keep -------------------------------------------

PRIDE = ("It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want "
         "of a wife. However little known the feelings or views of such a man may be on his first entering a "
         "neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered "
         "the rightful property of some one or other of their daughters.")
EN60 = " ".join(PRIDE.split()[:60])
EN_SHORT = ("I tried to run the script that you posted and it failed with an error on the second line of the file. "
            "Here is what I have so far and what the output was when I ran it on my machine with the default settings. ")
FR_VOCAB = ("achetez des montres pas cheres livraison gratuite offre limitee cliquez ici maintenant venez nous voir prix "
            "bas bonjour mes amis merci beaucoup vraiment super bonne journee nouveau produit qualite garantie").split()
ES_VOCAB = ("compre relojes baratos ahora mismo envio gratis oferta limitada haga clic aqui venga a vernos precios bajos "
            "hola amigos muchas gracias").split()
CODE_FAMS = ("qa", "textbooks", "papers")


def _relaxed_cfg():
    """The live config with the removed-share caps off and no document word floor, so a drop has to come from a
    content rule (remainder size, English, repetition, quality), not from the cap or the length bound."""
    raw = copy.deepcopy(dict(CFG.raw))
    for fam in CODE_FAMS:
        raw["families"][fam]["exempt"]["max_exempt_frac"] = None
        raw["families"][fam]["exempt"]["max_removed_chars"] = None
        raw["families"][fam]["min_words"] = 1
    return pq.ProseConfig(raw)


RELAXED = _relaxed_cfg()


def _junk_bodies(n, seed):
    """The reviewer's junk bodies (cycle 3 probes): French comma/colon lines, em-dash spam, code interleaved with
    Spanish. Seeded, so the lines are the same on every run."""
    import random
    rnd = random.Random(seed)

    def lines(vocab, k, end):
        return [" ".join(rnd.choice(vocab) for _ in range(k)).capitalize() + end for _ in range(n)]

    fr_comma = lines(FR_VOCAB, 4, ",")
    fr_colon = lines(FR_VOCAB, 5, ":")
    spam = [f"Buy cheap {rnd.choice(['watches', 'pills', 'loans', 'shoes', 'bags'])} \u2014 "
            f"{rnd.choice(['best', 'top', 'hot', 'new'])} prices \u2014 order {rnd.randint(1, 99999)};" for _ in range(n)]
    inter = []
    for j in range(n // 2):
        inter += [f"x{j} = {j}", " ".join(rnd.choice(ES_VOCAB) for _ in range(5))]
    return {"fr_comma": NL.join(fr_comma), "fr_colon": NL.join(fr_colon), "spam": NL.join(spam),
            "interleave_es": NL.join(inter)}


WRAPS = {
    "fence": lambda b: "```" + NL + b + NL + "```" + NL,
    "tilde": lambda b: "~~~" + NL + b + NL + "~~~" + NL,
    "lang_fence": lambda b: "```text" + NL + b + NL + "```" + NL,
    "pre": lambda b: "<pre>" + b + "</pre>" + NL,
    "pre_code": lambda b: "<pre><code>" + b + "</code></pre>" + NL,
    "none": lambda b: b + NL,
}


def _drops_everywhere(doc, label):
    for cfg in (CFG, RELAXED):
        for fam in CODE_FAMS:
            res = pq.evaluate_document(doc, fam, cfg)
            assert not res.keep, (label, fam, cfg is RELAXED, res.stats)
            if cfg is RELAXED:
                assert res.reason not in ("exempt_share_too_high", "gopher_too_few_words"), (label, fam, res.reason)


def test_c3_reviewer_fenced_french_and_spam_drop():
    # the exact probes from the review: 40 lines, random.Random(3), four French words per line
    import random
    rnd = random.Random(3)
    fr = NL.join(" ".join(rnd.choice(FR_VOCAB) for _ in range(4)).capitalize() + "," for _ in range(40))
    spam = NL.join(f"Buy cheap {rnd.choice(['watches', 'pills', 'loans', 'shoes', 'bags'])} \u2014 "
                   f"{rnd.choice(['best', 'top', 'hot', 'new'])} prices \u2014 order {rnd.randint(1, 99999)};"
                   for _ in range(40))
    assert fr.split(NL)[0] == "Offre mes bonjour cheres," and spam.split(NL)[0] == (
        "Buy cheap watches \u2014 best prices \u2014 order 78613;")
    for name, body in (("fr", fr), ("spam", spam)):
        for wrap in ("fence", "pre_code", "pre", "tilde"):
            for lead in ("", EN60 + NL + NL):
                _drops_everywhere(lead + WRAPS[wrap](body), (name, wrap, bool(lead)))
                _drops_everywhere((lead + WRAPS[wrap](body)).replace(NL, "\r\n"), (name, wrap, bool(lead), "crlf"))


@pytest.mark.parametrize("wrap", sorted(WRAPS))
@pytest.mark.parametrize("name", ["fr_comma", "fr_colon", "spam", "interleave_es"])
def test_c3_junk_after_60_english_words_drops_whatever_the_wrapping(name, wrap):
    body = _junk_bodies(40, 1)[name]
    for lead in (EN60 + NL + NL, EN_SHORT + NL + NL, ""):
        _drops_everywhere(lead + WRAPS[wrap](body), (name, wrap, lead[:10]))


@pytest.mark.parametrize("name", ["fr_comma", "fr_colon", "spam", "interleave_es"])
def test_c3_fencing_never_changes_the_verdict_of_mostly_english_text(name):
    # 60 English words + 20 junk lines (about 43% English): whatever the verdict without a fence, a fence or <pre>
    # around the junk gives the same one (removal neither rescues junk nor hurts the prose)
    body = _junk_bodies(20, 1)[name]
    for fam in CODE_FAMS:
        for cfg in (CFG, RELAXED):
            plain = pq.evaluate_document(EN60 + NL + NL + WRAPS["none"](body), fam, cfg)
            for wrap in ("fence", "pre_code"):
                res = pq.evaluate_document(EN60 + NL + NL + WRAPS[wrap](body), fam, cfg)
                if not plain.keep:
                    assert not res.keep, (name, fam, wrap, res.reason)


def test_c3_reviewer_prose_probes_drop():
    fr_short = ["Bonjour mes amis,", "Achetez des montres,", "Les prix sont bas,", "Cliquez ici maintenant,",
                "Venez nous voir,", "Livraison gratuite,", "Offre limitee,", "Merci beaucoup,"] * 30
    spam = ["Buy cheap watches \u2014 best prices \u2014 click here;", "Cheap pills \u2014 no prescription \u2014 order now;",
            "Hot singles \u2014 in your area \u2014 tonight;", "Win money \u2014 casino bonus \u2014 free spins;"] * 40
    inter_fr, inter_es = [], []
    for i in range(60):
        inter_fr += [f"x{i} = {i}", "Achetez des montres pas cheres"]
        inter_es += [f"y{i}();", "compre relojes baratos ahora mismo"]
    de = ("Ich habe das Skript ausprobiert und es funktioniert nicht richtig auf meinem Rechner mit den Standard "
          "Einstellungen heute leider. ")
    code = NL.join(f"value_{i} = compute(value_{i - 1}, {i})" for i in range(1, 60))
    colon = ["Note importante pour vous:", "Voici la liste:", "Prix special:", "Contact rapide:"] * 40
    tags = ["<b>Achetez des montres pas cheres</b>", "<i>Livraison gratuite pour tous</i>"] * 60
    fence = WRAPS["fence"]
    docs = {
        "fr_comma_fence": EN_SHORT + NL + NL + fence(NL.join(fr_short)),
        "spam_emdash_semicolon": EN_SHORT + NL + NL + fence(NL.join(spam)),
        "interleave_code_fr": EN_SHORT + NL + NL + fence(NL.join(inter_fr)),
        "interleave_code_es": EN_SHORT + NL + NL + fence(NL.join(inter_es)),
        "crlf_fr_comma": (EN_SHORT + NL + NL + fence(NL.join(fr_short))).replace(NL, "\r\n"),
        "mixed_fence": EN_SHORT + NL + NL + "```" + NL + NL.join(fr_short) + NL + "~~~" + NL,
        "pre_in_fence": EN_SHORT + NL + NL + fence("<pre>" + NL + NL.join(fr_short) + NL + "</pre>"),
        "pre_comma_fr": EN_SHORT + NL + NL + "<pre>" + NL.join(fr_short) + "</pre>" + NL,
        "pre_code_wrap": EN_SHORT + NL + NL + "<pre><code>" + NL.join(fr_short) + "</code></pre>" + NL,
        "long_line_999": EN_SHORT + NL + NL + fence(("acheter montres pas cheres, " * 35)[:990] + ","),
        "german_remainder_code_dominant": de + NL + NL + "```python" + NL + code + NL + "```" + NL,
        "only_code": "```python" + NL + code + NL + "```" + NL,
        "fr_only_fence": fence(NL.join(fr_short)),
        "fr_colon_fence": EN_SHORT + NL + NL + fence(NL.join(colon)),
        "tag_wrapped_fr": EN_SHORT + NL + NL + fence(NL.join(tags)),
    }
    for label, doc in docs.items():
        _drops_everywhere(doc, label)
    for doc in ("Thanks, that worked for me.",
                "Merci beaucoup, cela a fonctionne pour moi, vraiment super, bonne journee."):
        assert not pq.evaluate_document(doc, "qa", CFG).keep, doc


def test_c3_reviewer_gate_probes_drop():
    import random
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseEnglishGate, ProseHygieneGate
    rnd = random.Random(3)
    fr = NL.join(" ".join(rnd.choice(FR_VOCAB) for _ in range(4)).capitalize() + "," for _ in range(40))
    spam = NL.join(f"Buy cheap {rnd.choice(['watches', 'pills', 'loans', 'shoes', 'bags'])} \u2014 "
                   f"{rnd.choice(['best', 'top', 'hot', 'new'])} prices \u2014 order {rnd.randint(1, 99999)};"
                   for _ in range(40))
    cases = (("```" + NL + fr + NL + "```" + NL, "prose_too_short"), ("```" + NL + spam + NL + "```" + NL, "prose_too_short"),
             ("<pre><code>" + fr + "</code></pre>", "prose_too_short"), (fr, "english_stopword_frac"))
    for body, reason in cases:
        res = pq.evaluate_document(body, "qa", CFG)
        assert not res.keep and res.reason == reason, (body[:30], res.reason)
        for gate in (ProseHygieneGate(CFG), ProseEnglishGate(CFG)):
            out = _gate_chain(gate).run(_row(body, "cc0-1.0", family="qa"), RunContext())
            assert out.verdict == Verdict.DROP and out.reason == reason, (body[:30], gate, out.reason)


# ---- review cycle 3: tests that kill the surviving mutations ------------------------------------------

def test_c3_nested_pre_openers_are_ignored():
    sp = pq.split_exempt("<pre>A" + NL + "<pre>B</pre>C", prof("qa")["exempt"])
    assert "A" not in sp.prose and "B" not in sp.prose and sp.prose.strip() == "C" and sp.spans == 1
    assert pq._pre_spans("<pre>A<pre>B</pre>C</pre>") == [(0, len("<pre>A<pre>B</pre>"))]


def test_c3_scan_continues_after_an_unclosed_fence():
    assert pq._fenced_spans(["```", "a", "~~~", "b", "~~~"]) == [(2, 4)]
    assert pq._fenced_spans(["````", "a", "```", "b", "~~~", "c", "~~~"]) == [(4, 6)]


def test_c3_max_words_bound_applies():
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["max_words"] = 50
    doc = prose(20)
    assert len(pq.words_of(doc)) > 50 and pq.evaluate_document(doc, "qa", CFG).keep
    assert pq.evaluate_document(doc, "qa", pq.ProseConfig(raw)).reason == "gopher_too_many_words"
    # the bound counts every word of the document, removed spans included (the remainder alone is under it)
    fenced = S20 + NL + "```" + NL + NL.join(f"v{i} = q({i});" for i in range(8)) + NL + "```"
    raw["families"]["qa"]["max_words"] = 25
    assert len(pq.words_of(fenced)) > 25 >= len(pq.words_of(pq.split_exempt(fenced, prof("qa")["exempt"]).prose))
    assert pq.evaluate_document(fenced, "qa", CFG).keep
    assert pq.evaluate_document(fenced, "qa", pq.ProseConfig(raw)).reason == "gopher_too_many_words"


def test_c3_credential_hit_needs_the_whole_match_to_be_a_home_path():
    from v5.prose_gates import credential_hit
    bs = chr(92)
    # a quoted password whose value is a home path: the secret-pattern hit is more than the path, so it counts
    assert credential_hit('password = "C:' + bs + "Users" + bs + "user" + bs + 'x"')
    assert credential_hit('password = "C:' + bs + "Users" + bs + "bob" + bs + 'x"')
    # a bare redacted or system home path is not a credential
    for path in ("C:" + bs + "Users" + bs + "user", "C:" + bs + "Users" + bs + "Public" + bs + "x.txt"):
        assert not credential_hit("see " + path + " for the log"), path


def test_c3_credentials_inside_home_path_components_drop():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseHygieneGate, credential_hit
    S, bs = "/", chr(92)
    tok = "sk-" + "abcdefghijklmnopqrstu"
    ghp = "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789AB"
    texts = (f"{S}root{S}{tok}{S} ok", "C:" + bs + "Users" + bs + ghp + bs + "x", f"{S}home{S}user{S}{ghp}",
             f"{S}home{S}user{S} AKIA" + "ABCDEFGHIJKLMNOP", "C:" + bs + "Users" + bs + "user AKIA" + "ABCDEFGHIJKLMNOP",
             f"{S}Users{S}{ghp}{S}x")
    chain = _gate_chain(ProseHygieneGate(CFG))
    for t in texts:
        assert credential_hit(t), t
        out = chain.run(_row(prose(40) + NL + t, "cc0-1.0", family="qa"), RunContext())
        assert out.verdict == Verdict.DROP and out.reason == "secret", (t, out.reason)
    # a plain directory under /root is not a secret and is left alone
    assert not credential_hit(f"{S}root{S}projects{S}x")


def test_c3_redaction_leaves_system_profiles_and_keeps_punctuation():
    from v5.prose_gates import redact_home_paths
    S, bs = "/", chr(92)
    for t in ("see C:" + bs + "Users" + bs + "Public" + bs + "Documents" + bs + "x.txt",
              "C:" + bs + "Users" + bs + "Default" + bs + "AppData", f"{S}Users{S}Shared{S}foo{S}",
              "C:" + bs + "Users" + bs + "All Users" + bs + "x", f"{S}Users{S}user{S}"):
        assert redact_home_paths(t) == (t, 0), t
    cases = {
        f"{S}home{S}bob{S}x": f"{S}home{S}user{S}x",
        f"path={S}home{S}bob": f"path={S}home{S}user",
        "C:" + bs + "Users" + bs + "bob" + bs + "x": "C:" + bs + "Users" + bs + "user" + bs + "x",
        "(see C:" + bs + "Users" + bs + "bob), then": "(see C:" + bs + "Users" + bs + "user), then",
        "in C:" + bs + "Users" + bs + "bob. Next": "in C:" + bs + "Users" + bs + "user. Next",
        f"file://{S}home{S}alice{S}doc": f"file://{S}home{S}user{S}doc",
        f"HOME={S}Users{S}carol;": f"HOME={S}Users{S}user;",
    }
    for t, want in cases.items():
        assert redact_home_paths(t) == (want, 1), t
    assert redact_home_paths(f"https://x.org{S}home{S}alice{S}doc")[1] == 0  # a URL path, not a home directory


# ---- review cycle 3: licence obligations, anchoring, CC URLs, Unicode ---------------------------------

@pytest.mark.parametrize("raw", ["Apache-2.0 for academic research use only", "Apache 2.0 only for non-profits",
                                 "apache-whatever-proprietary", "bsdlike-proprietary", "BSD-Protection",
                                 "BSD-3-Clause-No-Nuclear-License", "Apache", "MIT (research only)",
                                 "Apache License 2.0 (no commercial use)", "x11-distribute-modifications-variant"])
def test_c3_permissive_is_anchored_to_ids_and_long_names(raw):
    assert normalize_licence(raw, "text") != "permissive"
    assert LicencePolicyV5.load().decide(raw).decision != "allow"


def test_c3_permissive_ids_and_long_names_still_map():
    for raw in ("MIT", "Apache-2.0", "Apache License, Version 2.0", "The MIT License", "BSD-3-Clause",
                'BSD 3-Clause "New" or "Revised" License', 'BSD 2-Clause "Simplified" License', "0BSD", "ISC"):
        assert normalize_licence(raw, "text") == "permissive", raw


def test_c3_cc_url_decoding_and_surrounding_text():
    base = "https://creativecommons.org/licenses/"
    assert normalize_licence(base + "by%2Dnc/4.0/", "text") == "restricted_nc_nd"
    assert normalize_licence(base + "by_nc/4.0/", "text") == "restricted_nc_nd"
    assert normalize_licence(base + "by%5Fsa/4.0/", "text") == "share_alike_text"
    # text around the URL that disagrees with it: the stricter reading wins
    assert normalize_licence("Creative Commons - Attribution Share-Alike - " + base + "by/4.0/", "text") == "share_alike_text"
    assert normalize_licence("Creative Commons - Attribution Share-Alike - " + base + "by/4.0/", "code") == "copyleft"
    assert normalize_licence("Creative Commons - Attribution Non-Commercial - " + base + "by/4.0/", "text") == (
        "restricted_nc_nd")
    assert normalize_licence(base + "by/4.0/?x=nc", "text") == "restricted_nc_nd"
    # agreeing text does not make it stricter
    assert normalize_licence("Creative Commons - Attribution - " + base + "by/4.0/", "text") == "attribution"
    assert normalize_licence("CC BY 4.0 " + base + "by/4.0/legalcode", "text") == "attribution"


def test_c3_nc_nd_tokens_restrict():
    for raw in ("NC", "ND", "cc-by-4.0; nc", "CC-BY 4.0 + NC", "CC-BY-4.0/NC", "CC-BY-4.0_NC", "by-nc", "mit-nd"):
        assert normalize_licence(raw, "text") == "restricted_nc_nd", raw


def test_c3_unicode_nfkc_then_non_ascii_letters_are_unknown():
    assert normalize_licence("\uff23\uff23 \uff22\uff39-\uff2e\uff23", "text") == "restricted_nc_nd"  # fullwidth
    assert normalize_licence("C\u200bC B\u200bY-N\u200bC", "text") == "restricted_nc_nd"  # zero-width spaces dropped
    assert normalize_licence("CC BY\u2010NC 4.0", "text") == "restricted_nc_nd"  # Unicode hyphen
    assert normalize_licence("CC BY-N\u0421", "text") == "unknown"  # Cyrillic Es instead of C
    assert normalize_licence("\u0421C BY 4.0", "text") == "unknown"
    assert normalize_licence("M\u0399T", "text") == "unknown"  # Greek Iota
    # a non-ASCII word next to a permissive id: the whole string is unknown (not read as plain MIT/Apache)
    assert normalize_licence("MIT-\u043d\u0435\u0442", "text") == "unknown"
    assert normalize_licence("Apache-2.0 \u0437\u0430\u043f\u0440\u0435\u0449\u0435\u043d\u043e", "text") == "unknown"
    # format characters are dropped before tokenising, so a zero-width space cannot split an NC/ND token
    assert normalize_licence("N\u200bC", "text") == "restricted_nc_nd"
    assert normalize_licence("MIT; N\u200bD", "text") == "restricted_nc_nd"


def test_c3_igo_variants_are_treated_alike():
    classes = {normalize_licence(raw, "text") for raw in ("CC-BY-3.0-IGO", "CC BY-IGO 3.0", "cc-by-igo-3.0")}
    assert len(classes) == 1
    assert normalize_licence("cc-by-xx", "text") == "unknown" and normalize_licence("ccbyzz", "text") == "unknown"


def test_c3_and_unions_obligations():
    from v5.licence_v5 import parse_licence
    lp = LicencePolicyV5.load()
    for raw in ("MIT AND CC-BY-4.0", "(MIT OR Apache-2.0) AND CC-BY-4.0", "BSD-3-Clause AND ODC-By-1.0",
                "MIT AND (CC-BY-4.0 OR Apache-2.0)"):
        d = lp.decide(raw)
        assert d.decision == "allow" and d.attribution_required and "attribution" in d.obligations, raw
        assert lp.required_groups_for(d) == lp.required_groups("attribution") != [], raw
    assert parse_licence("MIT AND (CC-BY-4.0 OR Apache-2.0)").elected == "mit and cc-by-4.0"
    # the most restrictive class still decides
    assert lp.decide("ISC AND CC-BY-NC-4.0").decision == "drop"
    assert lp.decide("Apache-2.0 AND CC-BY-SA-4.0").cls == "share_alike_text"


# The reviewer's licence probe list (cycle 3), pinned to the checked outputs.
LIC_TABLE_C3 = [('(MIT OR Apache-2.0) AND CC-BY-4.0', 'permissive'), ('MIT AND CC-BY-4.0', 'permissive'),
    ('Apache-2.0 AND CC-BY-SA-4.0', 'share_alike_text'), ('CC0-1.0 AND CC-BY-4.0', 'attribution'),
    ('BSD-3-Clause AND ODC-By-1.0', 'permissive'), ('CC BY-NC', 'restricted_nc_nd'),
    ('CC BY\u2010NC 4.0', 'restricted_nc_nd'), ('CC BY\u2013NC', 'restricted_nc_nd'),
    ('CC\xa0BY-NC', 'restricted_nc_nd'), ('cc by nc', 'restricted_nc_nd'),
    ('Attribution-NonCommercial 4.0', 'restricted_nc_nd'),
    ('Attribution-NonCommercial-ShareAlike', 'restricted_nc_nd'),
    ('https://example.org/lic?type=by-nc', 'restricted_nc_nd'),
    ('https://creativecommons.org/licenses/by/4.0/?x=nc', 'restricted_nc_nd'),
    ('https://creativecommons.org/licenses/by%2Dnc/4.0/', 'restricted_nc_nd'),
    ('https://creativecommons.org/licenses/by_nc/4.0/', 'restricted_nc_nd'),
    ('creativecommons.org/licenses/BY-NC/4.0', 'restricted_nc_nd'), ('CC0 OR CC-BY-NC', 'restricted_nc_nd'),
    ('CC-BY-NC OR CC0', 'restricted_nc_nd'), ('LicenseRef-scancode-proprietary', 'unknown'), ('Custom', 'unknown'),
    ('Other', 'unknown'), ('', 'unknown'), ('  ', 'unknown'), ('MiT', 'permissive'),
    ('cC-By-Nc-4.0', 'restricted_nc_nd'), ('CC-BY-4.0 WITH Commons-Clause', 'restricted_nc_nd'),
    ('Apache-2.0 WITH LLVM-exception', 'permissive'), ('MIT WITH foo', 'unknown'),
    ('CC BY-ND 4.0', 'restricted_nc_nd'), ('CC-BY-SA-4.0', 'share_alike_text'), ('GFDL-1.3', 'share_alike_text'),
    ('CC-BY-SA-4.0 OR GPL-3.0', 'copyleft'), ('BSD-3-Clause-No-Nuclear-License', 'unknown'),
    ('Apache License 2.0 (no commercial use)', 'unknown'), ('MIT (research only)', 'unknown'),
    ('CC-BY-4.0, CC-BY-NC-4.0', 'restricted_nc_nd'), ('cc-by-4.0; nc', 'restricted_nc_nd'),
    ('Creative Commons Attribution Non Commercial', 'restricted_nc_nd'), ('CC BY NC-SA', 'restricted_nc_nd'),
    ('CC-BYNC', 'restricted_nc_nd'), ('CCBY-NC-ND', 'restricted_nc_nd'), ('ccbyncnd', 'restricted_nc_nd'),
    ('CC-BY 4.0 + NC', 'restricted_nc_nd'), ('CC-BY-4.0/NC', 'restricted_nc_nd'),
    ('CC-BY-4.0_NC', 'restricted_nc_nd'), ('by-nc', 'restricted_nc_nd'), ('BY-NC-SA 3.0', 'restricted_nc_nd'),
    ('NC', 'restricted_nc_nd'), ('non commercial', 'restricted_nc_nd'),
    ('Apache 2.0 only for non-profits', 'unknown'), ('Public Domain', 'public_domain'),
    ('public domain (US)', 'public_domain'), ('Public Domain Mark', 'public_domain'),
    ('not public domain', 'unknown'), ('PD', 'public_domain'), ('pdm', 'public_domain'),
    ('CC-PDM-1.0', 'public_domain'), ('US Government Work', 'public_domain'), ('OGL-UK-3.0', 'unknown'),
    ('CC-BY-3.0-IGO', 'unknown'), ('CC BY-IGO 3.0', 'unknown'), ('CC-BY-SA-3.0-IGO', 'unknown'),
    ('cc-by-xx', 'unknown'), ('ccbyzz', 'unknown'), ('MIT OR', 'unknown'), ('(MIT', 'unknown'), ('MIT)', 'unknown'),
    ('MIT AND', 'unknown'), ('and', 'unknown'), ('or', 'unknown'), ('cc-by-4.0 and later', 'unknown'),
    ('GPL-2.0-or-later', 'copyleft'), ('LGPL-2.1+', 'copyleft'), ('Apache-2.0 OR LicenseRef-NC', 'restricted_nc_nd'),
    ('CC-BY-4.0 with attribution-noncommercial', 'restricted_nc_nd'),
    ('apache-2.0-noncommercial', 'restricted_nc_nd'), ('bsd-nc', 'restricted_nc_nd'), ('psf-nc', 'restricted_nc_nd'),
    ('python-noncommercial', 'restricted_nc_nd'), ('mit-nd', 'restricted_nc_nd'),
    ('Apache-2.0 with additional restrictions', 'unknown'), ('CC BY-NC\u200b', 'restricted_nc_nd'),
    ('C\u200bC B\u200bY-N\u200bC', 'restricted_nc_nd'),
    ('\uff23\uff23 \uff22\uff39-\uff2e\uff23', 'restricted_nc_nd'), ('CC BY-N\u0421', 'unknown'),
    ('CC-BY-SA-4.0 AND CC-BY-NC-SA-4.0', 'restricted_nc_nd'), ('openrail', 'unknown'), ('OpenRAIL-M', 'unknown'),
    ('llama2', 'unknown'), ('cc-by-nc-sa-4.0 OR cc0', 'restricted_nc_nd'),
    ('Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/', 'attribution'),
    ('Creative Commons - Attribution Non-Commercial - https://creativecommons.org/licenses/by/4.0/', 'restricted_nc_nd'),
    ('Creative Commons - Attribution - https://creativecommons.org/licenses/by-nc/4.0/', 'restricted_nc_nd'),
    ('Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/', 'share_alike_text'),
    ('Public Domain Dedication and License', 'public_domain'),
    ('Open Data Commons Attribution License', 'attribution'), ('odc-by', 'attribution'), ('ODbL', 'copyleft'),
    ('cc-by-sa-4.0 WITH Classpath-exception-2.0', 'share_alike_text'),
    ('MIT AND (CC-BY-4.0 OR CC-BY-NC-4.0)', 'restricted_nc_nd'), ('MIT OR CC-BY-4.0', 'attribution'),
    ('CC-BY-4.0 OR MIT', 'attribution'), ('MIT-0', 'permissive'), ('Unlicense', 'public_domain'),
    ('WTFPL', 'permissive'), ('Apache', 'unknown'), ('apache-whatever-proprietary', 'unknown'),
    ('bsdlike-proprietary', 'unknown'), ('boost-nc', 'restricted_nc_nd'), ('BSD-4-Clause', 'unknown'),
    ('BSD-Protection', 'unknown'), ('x11-distribute-modifications-variant', 'unknown'),
    ('zlib-acknowledgement', 'unknown'), ('ISC AND CC-BY-NC-4.0', 'restricted_nc_nd'),
    ('Apache-2.0 WITH Classpath-exception-2.0 AND CC-BY-NC-4.0', 'restricted_nc_nd'),
]


@pytest.mark.parametrize("raw,cls", LIC_TABLE_C3)
def test_c3_reviewer_licence_table(raw, cls):
    assert normalize_licence(raw, "text") == cls


# ---- review cycle 4: the remainder stands on its own, capped code share, anchored licence ids, strict config ----

PROSE37 = ("The method of the study was to look at how the students and the teachers worked with the new tools in the "
           "class, and what they said about it after the term had come to an end.")
P75 = ("The aim of this paper is to show that the new model of river flow can be fitted with a small set of data, and "
       "that it gives a good account of how the water level rises in the wet season. We test it on three sites in the "
       "north, where the records go back to the early part of the last century, and we find that the fit is close at "
       "each of them.")
# a stop-word-poor English remainder (passes Gopher quality and repetition, fails the English stop-word fraction)
LOW_STOP = ("Install numpy, pandas, scipy, matplotlib, seaborn and sklearn using pip; then import numpy, check "
            "versions, rerun notebooks, compare outputs, plot residuals, save figures, commit changes, push branches, "
            "open pull requests, request reviews, merge carefully.")
HEX2000 = ("```" + NL + NL.join(" ".join(f"0x{(i * 16 + j) * 2654435761 % (1 << 32):08x}" for j in range(8))
                               for i in range(2000)) + NL + "```" + NL)
ALL_CODE = ("```python" + NL + NL.join(f"value_{i} = compute(alpha_{i}, beta_{i})" for i in range(80)) + NL + "```"
            + NL)


def _numfence(n, per=6, start=100):
    nums = [str(start + i) for i in range(n)]
    return "```" + NL + NL.join(" ".join(nums[i:i + per]) for i in range(0, n, per)) + NL + "```" + NL


def _prosefence(n_sent, seed):
    """A closed fence of varied English sentences: neutral to the full-text English and repetition checks, so a test
    can isolate the removed-share caps (a fence of numbers would now dilute the full-text stop-word fraction)."""
    return "```" + NL + prose(n_sent, seed=seed) + NL + "```" + NL


def _share(doc, fam="qa"):
    return pq.split_exempt(doc, prof(fam)["exempt"]).exempt_chars / len(doc)


# -- B1: the remainder must reach max(min_words, min_prose_words) prose words and pass every prose rule

def test_c4_b1_textbooks_remainder_needs_the_family_floor():
    assert len(pq.words_of(PROSE37)) == 37 and pq.prose_floor(prof("textbooks")) == 100
    doc = PROSE37 + NL + NL + _numfence(70)
    assert len(pq.words_of(doc)) >= 100  # the 70 numbers would lift it over 100: code words never count
    res = pq.evaluate_document(doc, "textbooks", CFG)
    assert not res.keep and res.reason == "prose_too_short" and res.stats["prose_words"] == 37, res.reason
    assert pq.english_for_document(doc, prof("textbooks"))[1] == "prose_too_short"  # the English gate agrees
    # the same input plus enough real prose to reach 100 words: kept
    more = PROSE37 + " " + PRIDE
    assert len(pq.words_of(more)) >= 100
    res = pq.evaluate_document(more + NL + NL + _numfence(70), "textbooks", CFG)
    assert res.keep, res.reason


def test_c4_b1_papers_remainder_needs_the_family_floor():
    assert len(pq.words_of(P75)) == 75 and pq.prose_floor(prof("papers")) == 200
    doc = P75 + NL + NL + _numfence(150, 10, 1000)
    assert len(pq.words_of(doc)) >= 200
    res = pq.evaluate_document(doc, "papers", CFG)
    assert not res.keep and res.reason == "prose_too_short", res.reason
    assert pq.prose_floor(prof("qa")) == 20  # qa: min_words 10, min_prose_words 20


def test_c4_b1_remainder_quality_uses_the_family_min_words(monkeypatch):
    seen = []
    real = pq.gopher_quality

    def spy(text, p):
        seen.append((text, p["min_words"]))
        return real(text, p)

    monkeypatch.setattr(pq, "gopher_quality", spy)
    more = PROSE37 + " " + PRIDE
    doc = more + NL + NL + _numfence(70)
    assert pq.evaluate_document(doc, "textbooks", CFG).keep
    assert seen == [(pq.split_exempt(doc, prof("textbooks")["exempt"]).prose, 100)]  # never zeroed


# -- B3: qa share cap 0.7 and the absolute max_removed_chars cap in all three families

def test_c4_b3_qa_share_cap_and_hexdump():
    assert prof("qa")["exempt"]["max_exempt_frac"] == 0.7
    for fam in CODE_FAMS:
        assert prof(fam)["exempt"]["max_removed_chars"] == 20000, fam
    doc = S20 + NL + NL + HEX2000
    res = pq.evaluate_document(doc, "qa", CFG)
    assert not res.keep and res.reason == "exempt_share_too_high", res.reason


def test_c4_b3_absolute_removed_chars_cap():
    doc = prose(160, seed=5) + NL + NL + _prosefence(320, 43)
    sp = pq.split_exempt(doc, prof("textbooks")["exempt"])
    assert sp.exempt_chars > 20000 and sp.exempt_chars / len(doc) <= 0.7  # only the absolute cap applies
    for fam in CODE_FAMS:
        res = pq.evaluate_document(doc, fam, CFG)
        assert not res.keep and res.reason == "exempt_share_too_high", (fam, res.reason)
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["textbooks"]["exempt"]["max_removed_chars"] = None
    assert pq.evaluate_document(doc, "textbooks", pq.ProseConfig(raw)).keep
    # boundary: exactly max_removed_chars passes, one character more drops
    small = S20 + NL + "```" + NL + NL.join(f"v{i} = q({i});" for i in range(8)) + NL + "```"
    removed = pq.split_exempt(small, prof("qa")["exempt"]).exempt_chars
    assert pq.evaluate_document(small, "qa", CFG).keep
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["exempt"]["max_removed_chars"] = removed
    assert pq.evaluate_document(small, "qa", pq.ProseConfig(raw)).keep
    raw["families"]["qa"]["exempt"]["max_removed_chars"] = removed - 1
    assert pq.evaluate_document(small, "qa", pq.ProseConfig(raw)).reason == "exempt_share_too_high"


def test_c4_share_cap_boundary():
    base = PROSE37 + " " + PRIDE + NL + NL
    lo = base + _prosefence(15, 41)
    assert 0.655 < _share(lo) < 0.695
    hi = next(d for d in (base + _prosefence(n, 41) for n in range(16, 40)) if _share(d) > 0.705)
    assert _share(hi) < 0.745
    for fam in ("qa", "textbooks"):
        assert pq.evaluate_document(lo, fam, CFG).keep, fam
        res = pq.evaluate_document(hi, fam, CFG)
        assert not res.keep and res.reason == "exempt_share_too_high", (fam, res.reason)
        assert pq.evaluate_document(hi, fam, NOCAP).keep, fam  # the cap alone drops it


@pytest.mark.parametrize("fam", ["qa", "textbooks", "papers"])
def test_c4_reason_order_prose_too_short_before_share_cap(fam):
    # an all-code document, or a too-short remainder under a huge fence: prose_too_short, whatever the share
    for doc in (ALL_CODE, "This is the fix for it." + NL + HEX2000):
        assert _share(doc, fam) > 0.7
        res = pq.evaluate_document(doc, fam, CFG)
        assert not res.keep and res.reason == "prose_too_short", (fam, res.reason)
    # enough prose for the family, too much code: exempt_share_too_high
    doc = prose(25) + NL + HEX2000
    assert len(pq.words_of(pq.split_exempt(doc, prof(fam)["exempt"]).prose)) >= pq.prose_floor(prof(fam))
    res = pq.evaluate_document(doc, fam, CFG)
    assert not res.keep and res.reason == "exempt_share_too_high", (fam, res.reason)


# -- English: remainder, full-text ASCII, Latin threshold

def test_c4_remainder_english_is_checked_on_its_own():
    doc = LOW_STOP + NL + NL + "```" + NL + prose(6, seed=31) + NL + "```" + NL
    e = prof("qa")["english"]
    assert pq.english_check(doc, e)[0]  # the full text (stop-word rich fence included) passes
    assert pq.english_check(LOW_STOP, e)[1] == "english_stopword_frac"
    assert pq.gopher_quality(LOW_STOP, prof("qa"))[0] and pq.gopher_repetition(LOW_STOP, prof("qa"))[0]
    res = pq.evaluate_document(doc, "qa", CFG)
    assert not res.keep and res.reason == "english_stopword_frac", res.reason
    assert pq.english_for_document(doc, prof("qa"))[1] == "english_stopword_frac"


def test_c4_full_text_ascii_rule_sees_removed_spans():
    base = PROSE37 + " " + PRIDE
    box = "```" + NL + NL.join(chr(0x2500) * k + chr(0x2524) for k in range(1, 30)) + NL + "```" + NL
    doc = base + NL + NL + box
    assert pq.evaluate_document(base, "qa", CFG).keep
    ok, reason, st = pq.english_check(doc, prof("qa")["english"])
    assert reason == "english_non_ascii" and st["latin_frac"] == 1.0
    res = pq.evaluate_document(doc, "qa", CFG)
    assert not res.keep and res.reason == "english_non_ascii", res.reason


def test_c4_latin_threshold_is_the_configured_one():
    e = prof("qa")["english"]
    cyr = "".join(chr(c) for c in (0x43C, 0x438, 0x440, 0x430))
    text = "the cat sat on the mat and it was happy with that " * 4 + (cyr + " ") * 12
    ok, reason, st = pq.english_check(text, e)
    assert not ok and reason == "english_non_latin" and 0.7 < st["latin_frac"] < 0.8, st


# -- fences and <pre>

def test_c4_fence_opener_indent_and_closer_length():
    tab = chr(9)
    assert pq._fenced_spans(["    ```", "x", "```"]) == []  # 4 spaces: an indented line, not a fence
    assert pq._fenced_spans([tab + "```", "x", "```"]) == []  # a tab is 4 columns
    assert pq._fenced_spans(["   ```", "x", "```"]) == [(0, 2)]  # up to 3 spaces is a fence
    assert pq._fenced_spans(["```", "x", "````"]) == [(0, 2)]  # a longer closer closes
    assert pq._fenced_spans(["~~~~", "x", "~~~~~"]) == [(0, 2)]
    assert pq._fenced_spans(["````", "x", "```"]) == []  # a shorter one does not
    doc = S20 + NL + "    ```" + NL + "v = q(1);" + NL + "    ```"
    assert pq.split_exempt(doc, prof("qa")["exempt"]).exempt_chars == 0


def test_c4_removed_chars_count_and_pre_newline():
    ex = prof("qa")["exempt"]
    fence = "```" + NL + "x" + NL + "```"
    assert pq.split_exempt(fence, ex).exempt_chars == len(fence) == 9  # no trailing newline: nothing extra
    assert pq.split_exempt("a" + NL + fence, ex).exempt_chars == 9
    assert pq.split_exempt(fence + NL + "b", ex).exempt_chars == 10
    assert pq.split_exempt("a" + NL + fence + NL, ex).exempt_chars == 10
    sp = pq.split_exempt("one<pre>x y</pre>two", ex)
    assert sp.prose == "one" + NL + "two" and sp.exempt_chars == len("<pre>x y</pre>")
    assert pq.words_of(sp.prose) == ["one", "two"]  # the words on either side stay apart


# -- B4: strict config

def _cycle3_style_raw():
    raw = copy.deepcopy(dict(CFG.raw))
    raw["schema"] = "orrery-prose-quality-v1"
    raw["base"]["exempt"] = {"code_dominant_min_frac": 0.5, "fenced_code": False, "max_exempt_frac": None,
                             "max_line_len": 1000, "min_ascii_letter_frac": 0.9, "min_code_line_frac": 0.5,
                             "min_prose_words": 20, "pre_blocks": False, "prose_line_min_alpha_frac": 0.8,
                             "prose_line_min_tokens": 6}
    del raw["families"]["qa"]["exempt"]["max_exempt_frac"]
    return raw


def test_c4_b4_old_and_misspelt_prose_configs_are_refused(tmp_path):
    old = tmp_path / "prose_quality_cycle3.json"
    old.write_text(json.dumps(_cycle3_style_raw()), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        pq.ProseConfig.load(old)
    relabelled = _cycle3_style_raw()
    relabelled["schema"] = pq.SCHEMA
    with pytest.raises(ValueError, match="code_dominant_min_frac"):
        pq.ProseConfig(relabelled)
    for where, key in (("base", "code_dominant_min_frac"), ("qa", "min_code_line_frac"),
                       ("textbooks", "prose_line_min_tokens")):
        raw = copy.deepcopy(dict(CFG.raw))
        (raw["base"] if where == "base" else raw["families"][where])["exempt"][key] = 0.5
        with pytest.raises(ValueError, match=key):
            pq.ProseConfig(raw)
    typo = copy.deepcopy(dict(CFG.raw))
    typo["families"]["qa"]["min_stopword_frac_typo"] = 0.9
    path = tmp_path / "prose_quality_typo.json"
    path.write_text(json.dumps(typo), encoding="utf-8")
    with pytest.raises(ValueError, match="min_stopword_frac_typo"):
        pq.ProseConfig.load(path)
    for mutate, key in ((lambda r: r["base"]["english"].__setitem__("min_latin_fract", 0.9), "min_latin_fract"),
                        (lambda r: r["families"].__setitem__("novels", {}), "novels"),
                        (lambda r: r.__setitem__("extra", 1), "extra"),
                        (lambda r: r["base"]["top_ngram_char_frac"].__setitem__("5", 0.1), "top_ngram_char_frac.5"),
                        (lambda r: r["families"]["web_rule"]["fineweb"].__setitem__("min_line_punct", 0.1),
                         "min_line_punct"),
                        (lambda r: r["base"]["exempt"].pop("max_removed_chars"), "max_removed_chars")):
        raw = copy.deepcopy(dict(CFG.raw))
        mutate(raw)
        with pytest.raises(ValueError, match=key):
            pq.ProseConfig(raw)
    assert pq.ProseConfig(copy.deepcopy(dict(CFG.raw))).sha256() == CFG.sha256()


def test_c4_b4_licence_policy_is_strict(tmp_path):
    import v5.licence_v5 as lv
    lp = LicencePolicyV5.load()
    assert lv.NORMALIZER_VERSION == "9" and lp.raw["normalizer_version"] == "9"
    old = copy.deepcopy(dict(lp.raw))
    old["normalizer_version"] = "3"
    path = tmp_path / "licence_policy_v3.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(ValueError, match="normalizer_version"):
        LicencePolicyV5.load(path)
    with pytest.raises(ValueError, match="normalizer_version"):
        LicencePolicyV5(old)
    for mutate, key in ((lambda r: r.__setitem__("permisive_ids", ["GPL-3.0"]), "permisive_ids"),
                        (lambda r: r.pop("normalizer_version"), "normalizer_version"),
                        (lambda r: r.__setitem__("schema", "orrery-licence-policy-v4"), "schema"),
                        (lambda r: r["classes"].__setitem__("share_alike", {"decision": "allow",
                                                                            "attribution_required": True}),
                         "share_alike"),
                        (lambda r: r["classes"]["unknown"].__setitem__("decison", "allow"), "decison"),
                        (lambda r: r["classes"]["unknown"].__setitem__("decision", "keep"), "decision"),
                        (lambda r: r["classes"].pop("copyleft"), "copyleft")):
        raw = copy.deepcopy(dict(lp.raw))
        mutate(raw)
        with pytest.raises(ValueError, match=key):
            LicencePolicyV5(raw)


# -- B2: anchored GFDL, ODC-By, public domain (every pattern a full match)

B2_UNKNOWN = ["GFDL-1.3 no redistribution", "GFDL-1.3 all rights reserved", "GFDL proprietary",
              "fdl1.3 evaluation only", "gfdl-1.3-invariant-sections-research-only", "OpenStreetMap ODC-By proprietary", "pd-research-only",
              "gfdl proprietary", "gfdl-only-research", "fdl1.3", "GFDL-1.4", "GFDL-1.3-invariants", "GFDL-1.3-invariant-only", "gfdl13",
              "GNU Free Documentation License", "GNU Free Documentation License v1.3 proprietary",
              "odc-by proprietary", "ODC-By research", "ODC-By-2.0", "OpenStreetMap ODC-By", "odc-by-1.0-research",
              "cc0-99", "pddl-99", "publicdomain9", "pd self", "public domain research only"]


@pytest.mark.parametrize("raw", B2_UNKNOWN)
def test_c4_b2_extra_words_make_gfdl_odcby_pd_unknown(raw):
    lp = LicencePolicyV5.load()
    for kind in ("text", "code"):
        d = lp.decide(raw, kind)
        assert (d.cls, d.decision) == ("unknown", "quarantine"), (raw, kind, d.cls)


@pytest.mark.parametrize("raw", ["GFDL-1.1", "GFDL-1.2", "GFDL-1.3", "gfdl-1.3", "GFDL-1.1-only", "GFDL-1.2-or-later",
                                 "GFDL-1.3-invariants-only", "GFDL-1.3-invariants-or-later",
                                 "GFDL-1.1-no-invariants-only", "GFDL-1.2-no-invariants-or-later",
                                 "GNU Free Documentation License v1.3", "GNU Free Documentation License v1.2 only",
                                 "GNU Free Documentation License v1.1 or later - invariants",
                                 "GNU Free Documentation License v1.3 or later - no invariants"])
def test_c4_b2_gfdl_spdx_ids_and_long_names(raw):
    assert normalize_licence(raw, "text") == "share_alike_text"
    assert normalize_licence(raw, "code") == "copyleft"


@pytest.mark.parametrize("raw", ["ODC-By-1.0", "odc-by-1.0", "Open Data Commons Attribution License v1.0",
                                 "Open Data Commons Attribution License"])
def test_c4_b2_odcby_id_and_long_name(raw):
    assert normalize_licence(raw, "text") == normalize_licence(raw, "code") == "attribution"


def test_c4_b2_comma_and_semicolon_are_and():
    assert normalize_licence("MIT, GPL-3.0", "text") == "copyleft"
    assert normalize_licence("MIT; GPL-3.0", "text") == "copyleft"
    assert normalize_licence("MIT, CC-BY-4.0", "text") == "permissive"
    assert "attribution" in LicencePolicyV5.load().decide("MIT, CC-BY-4.0").obligations


# -- NITs: permissive ids, CC URL language suffixes, CC versions, non-ASCII and spaced forms

@pytest.mark.parametrize("raw,cls", [
    ("BSD", "unknown"), ("BSD-1-Clause", "unknown"), ("BSD-3-Clause-Clear", "unknown"), ("BSD-4-Clause", "unknown"),
    ("Boost Software", "unknown"), ("Boost Software 1.0", "unknown"), ("Boost Software License", "unknown"),
    ("BSD-2-Clause", "permissive"), ("BSD-3-Clause", "permissive"), ("0BSD", "permissive"),
    ("BSD Zero Clause License", "permissive"), ('BSD 2-Clause "Simplified" License', "permissive"),
    ("BSL-1.0", "permissive"), ("Boost Software License 1.0", "permissive")])
def test_c4_permissive_bsd_and_boost_ids(raw, cls):
    assert normalize_licence(raw, "text") == cls


def test_c4_permissive_id_list_in_json():
    ids = LicencePolicyV5.load().raw["permissive_ids"]
    assert {x for x in ids if "bsd" in x.lower()} == {"0BSD", "BSD-2-Clause", "BSD-3-Clause"}
    assert {x for x in ids if "boost" in x.lower() or x.startswith("BSL")} == {"BSL-1.0"}


CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"


@pytest.mark.parametrize("suffix,cls", [
    ("deed.en", "attribution"), ("legalcode.fr", "attribution"), ("deed.de/", "attribution"),
    ("deed.zh-hans", "attribution"), ("legalcode.pt_BR", "attribution"),
    ("deed.nc", "unknown"), ("deed.nd", "unknown"), ("deed.sa", "unknown"), ("legalcode.nd", "unknown"),
    ("legalcode.nc", "unknown"), ("deed.xx", "unknown"), ("deed.qq", "unknown"), ("deed.en-nc", "unknown"),
    ("deed.en_nd", "unknown")])
def test_c4_cc_url_language_suffix(suffix, cls):
    assert normalize_licence(CC_BY_URL + suffix, "text") == cls
    sa = normalize_licence("https://creativecommons.org/licenses/by-sa/3.0/" + suffix, "text")
    assert sa == ("share_alike_text" if cls == "attribution" else "unknown")


@pytest.mark.parametrize("raw,cls", [
    ("cc-by-1.0", "attribution"), ("cc-by-2.0", "attribution"), ("CC BY 2.5", "attribution"),
    ("cc-by-3.0", "attribution"), ("CC-BY-4.0", "attribution"), ("cc-by-sa-1.0", "share_alike_text"),
    ("CC BY-SA 2.5", "share_alike_text"), ("https://creativecommons.org/licenses/by/2.5/", "attribution"),
    ("CC-BY-99", "unknown"), ("cc by 1234", "unknown"), ("cc-by-3.5", "unknown"), ("cc-by-5.0", "unknown"),
    ("cc-by-4", "unknown"), ("cc-by-40", "unknown"), ("cc-by-sa-4.1", "unknown"),
    ("https://creativecommons.org/licenses/by/4.1/", "unknown"),
    ("https://creativecommons.org/licenses/by-sa/5.0/", "unknown")])
def test_c4_cc_by_versions(raw, cls):
    assert normalize_licence(raw, "text") == cls


@pytest.mark.parametrize("raw", ["M.I.T.", "m i t", "M I T", "M.I.T", "m.i.t", "c c by", "MI" + chr(0x2603) + "T",
                                 "MIT" + chr(0x2603), "M" + chr(0x301) + "IT", "M" + chr(0x34F) + "IT",
                                 "Apache" + chr(0x2010) + "2.0", "CC BY" + chr(0x2010) + "SA 4.0"])
def test_c4_spaced_dotted_and_non_ascii_forms_are_unknown(raw):
    assert normalize_licence(raw, "text") == "unknown"


def test_c4_unicode_dash_before_nc_still_restricts():
    assert normalize_licence("CC BY" + chr(0x2010) + "NC 4.0", "text") == "restricted_nc_nd"


# -- deep nesting and the gate

def test_c4_deep_nesting_is_unknown_never_an_exception(monkeypatch):
    import v5.licence_v5 as lv
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    lp = LicencePolicyV5.load()
    deep = "(" * 400 + "MIT" + ")" * 400
    assert lv.parse_licence(deep).cls == "unknown"
    assert (lp.decide(deep).cls, lp.decide(deep).decision) == ("unknown", "quarantine")
    assert lp.decide("(" * 64 + "MIT" + ")" * 64).cls == "permissive"  # the limit is 64
    assert lp.decide("(" * 65 + "MIT" + ")" * 65).cls == "unknown"
    assert lp.decide("(" * 5000 + "MIT" + ")" * 5000).cls == "unknown"
    out = _gate_chain(ProseLicenceGate(lp)).run(_row("t", deep, url="https://example.org/q/1", upstream_id="q1"),
                                                RunContext())
    assert out.verdict == Verdict.QUARANTINE and out.reason == "licence_unknown"

    def boom(*a, **k):
        raise RuntimeError("parser bug")

    monkeypatch.setattr(lv, "_parse", boom)  # any failure inside parsing: unknown, quarantined, not raised
    assert (lp.decide("MIT").cls, lp.decide("MIT").decision) == ("unknown", "quarantine")
    out = _gate_chain(ProseLicenceGate(lp)).run(_row("t", "MIT"), RunContext())
    assert out.verdict == Verdict.QUARANTINE and out.reason == "licence_unknown"


def test_c4_gate_quarantines_unknown_licences():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    chain = _gate_chain(ProseLicenceGate(LicencePolicyV5.load()))
    for lic in ("something-custom", "GFDL proprietary", "odc-by proprietary", "pd-research-only"):
        row = _row("t", lic, url="https://example.org/q/1", upstream_id="q1")  # attribution fields present
        out = chain.run(row, RunContext())
        assert out.verdict == Verdict.QUARANTINE and out.reason == "licence_unknown", (lic, out.reason)


def test_c4_gate_keeps_the_notice_flag_from_metadata():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    chain = _gate_chain(ProseLicenceGate(LicencePolicyV5.load()))
    row = _row("t", "cc0-1.0")
    row.licence_meta["notice_required"] = True
    assert chain.run(row, RunContext()).verdict == Verdict.KEEP
    assert row.licence_meta["notice_required"] is True and row.licence_meta["attribution_required"] is False
    row = _row("t", "cc0-1.0")
    assert chain.run(row, RunContext()).verdict == Verdict.KEEP and row.licence_meta["notice_required"] is False


# -- hygiene

def test_c4_hygiene_size_cap_counts_utf8_bytes():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseHygieneGate
    text = prose(40) + NL + ("caf" + chr(0xE9) + " ") * 100
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["max_bytes"] = len(text) + 10
    assert len(text) <= raw["families"]["qa"]["max_bytes"] < len(text.encode("utf-8"))
    out = _gate_chain(ProseHygieneGate(pq.ProseConfig(raw))).run(_row(text, "cc0-1.0", family="qa"), RunContext())
    assert out.verdict == Verdict.DROP and out.reason == "too_large", out.reason


def test_c4_hygiene_home_name_the_redactor_cannot_remove_is_a_hit():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseHygieneGate, credential_hit, redact_home_paths
    bs = chr(92)
    path = "C:" + bs + "Users" + bs + "a" * 200 + bs + "x"
    red, n = redact_home_paths(path)
    assert n == 1 and "a" * 72 in red  # the name window is 128 characters: part of the name survives
    assert credential_hit(path)
    out = _gate_chain(ProseHygieneGate(CFG)).run(_row(prose(40) + NL + path, "cc0-1.0", family="qa"), RunContext())
    assert out.verdict == Verdict.DROP and out.reason == "secret", out.reason


def test_c4_hygiene_pins_user_colon_password_in_a_home_path():
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseHygieneGate, credential_hit, redact_home_paths
    S = "/"
    secret = "hunter" + "2"
    path = "C:" + S + "Users" + S + "bob:" + secret + "@host"
    assert redact_home_paths(path) == ("C:" + S + "Users" + S + "user", 1)
    assert not credential_hit(path)  # the whole name segment, password included, is redacted
    row = _row(prose(40) + NL + "see " + path + " for the log", "cc0-1.0", family="qa")
    out = _gate_chain(ProseHygieneGate(CFG)).run(row, RunContext())
    assert out.verdict == Verdict.KEEP, out.reason
    assert secret not in row.text and "bob" not in row.text and "home_path_redacted" in row.tags


# -- cycle 4: tests for the survivors of the cycle-5 mutation pass

@pytest.mark.parametrize("fam", ["qa", "textbooks", "papers"])
def test_c4_remainder_one_word_under_the_floor_is_prose_too_short_before_the_cap(fam):
    floor = pq.prose_floor(prof(fam))
    under = " ".join(prose(60, seed=9).split()[:floor - 1]) + "."
    assert len(pq.words_of(under)) == floor - 1
    res = pq.evaluate_document(under + NL + NL + HEX2000, fam, CFG)
    assert not res.keep and res.reason == "prose_too_short", (fam, res.reason)


def test_c4_word_floor_comes_before_english_without_spans():
    for fam, doc in (("wiki", "Bonjour mes amis, merci beaucoup pour tout."), ("qa", "Merci beaucoup.")):
        res = pq.evaluate_document(doc, fam, CFG)
        assert not res.keep and res.reason == "gopher_too_few_words", (fam, res.reason)


def test_c4_or_carries_only_the_elected_obligations():
    lp = LicencePolicyV5.load()
    for raw in ("CC0-1.0 OR CC-BY-4.0", "CC-BY-4.0 OR CC0-1.0"):  # whichever side the elected term is on
        d = lp.decide(raw)
        assert (d.cls, d.obligations, d.attribution_required) == ("public_domain", ("public_domain",), False), raw
        assert lp.required_groups_for(d) == [], raw


def test_c4_attribution_flag_comes_from_any_and_obligation():
    # with a permissive class that needs no attribution, an AND with CC-BY still does (the obligation decides)
    raw = copy.deepcopy(dict(LicencePolicyV5.load().raw))
    raw["classes"]["permissive"]["attribution_required"] = False
    lp = LicencePolicyV5(raw)
    d = lp.decide("MIT AND CC-BY-4.0")
    assert d.cls == "permissive" and d.attribution_required
    assert not lp.decide("MIT").attribution_required


@pytest.mark.parametrize("raw", ["gpl-3.0-research", "GPL-3.0 proprietary", "gnu-whatever", "mpl-2.0-foo",
                                 "odbl-research"])
def test_c4_copyleft_is_a_full_match_too(raw):
    assert normalize_licence(raw, "text") == "unknown"


def test_c4_cc_url_with_a_stray_licence_word_is_unknown():
    assert normalize_licence("BY " + CC_BY_URL, "text") == "unknown"
    assert normalize_licence("Creative Commons " + CC_BY_URL, "text") == "attribution"


def test_c4_recursion_error_is_unknown_even_without_the_depth_limit(monkeypatch):
    import v5.licence_v5 as lv
    monkeypatch.setattr(lv, "_MAX_DEPTH", 10 ** 9)  # defence in depth: RecursionError itself is unknown
    assert lv.parse_licence("(" * 5000 + "MIT" + ")" * 5000).cls == "unknown"


def test_c4_merged_profiles_need_every_required_key():
    for key in ("max_hash_ratio", "min_words", "english"):
        raw = copy.deepcopy(dict(CFG.raw))
        del raw["base"][key]
        if key == "min_words":
            for over in raw["families"].values():
                over.pop("min_words", None)
        with pytest.raises(ValueError, match=key):
            pq.ProseConfig(raw)


# ---- Hugging Face licence tags: whole-term aliases (Wikipedia "gfdl", FineWeb "odc-by"); each tag names a licence
# family and is MAPPED to one id of it (GFDL-1.3, ODC-By-1.0) for classification: a mapping, not an identity --------

@pytest.mark.parametrize("raw", ["odc-by", "ODC-By", "ODC BY", "odc_by"])
def test_hf_tag_odc_by_is_odc_by_1_0(raw):
    d = LicencePolicyV5.load().decide(raw)
    assert (d.cls, d.decision, d.attribution_required) == ("attribution", "allow", True), raw
    assert normalize_licence(raw, "code") == "attribution"


@pytest.mark.parametrize("raw", ["gfdl", "GFDL", "Gfdl"])
def test_hf_tag_gfdl_is_gfdl_1_3(raw):
    assert normalize_licence(raw, "text") == "share_alike_text"
    assert normalize_licence(raw, "code") == "copyleft"


def test_hf_tags_in_an_and_expression_carry_attribution():
    lp = LicencePolicyV5.load()
    d = lp.decide("cc-by-sa-3.0 AND gfdl")
    assert (d.cls, d.decision, d.attribution_required) == ("share_alike_text", "allow", True)
    # obligations are per class: both terms are share_alike_text, whose url + source-id groups are required
    assert d.obligations == ("share_alike_text",) and d.elected == "cc-by-sa-3.0 and gfdl"
    assert lp.required_groups_for(d) == lp.required_groups("share_alike_text") != []


@pytest.mark.parametrize("raw", ["GFDL proprietary", "odc-by proprietary", "gfdl-1.3-proprietary", "odc-by-nc",
                                 "OpenStreetMap ODC-By", "gfdl only"])
def test_hf_tag_aliases_never_match_inside_a_longer_term(raw):
    d = LicencePolicyV5.load().decide(raw)
    assert d.decision != "allow", (raw, d.cls)
    assert d.cls in ("unknown", "restricted_nc_nd"), (raw, d.cls)


def test_hf_tag_aliases_live_in_json_and_are_strict():
    lp = LicencePolicyV5.load()
    assert lp.raw["term_aliases"] == {"gfdl": "GFDL-1.3", "odc-by": "ODC-By-1.0"}
    raw = copy.deepcopy(dict(lp.raw))
    raw["term_aliases"] = {"gfdl": 13}
    with pytest.raises(ValueError, match="term_aliases"):
        LicencePolicyV5(raw)
    raw["term_aliases"] = {}
    assert LicencePolicyV5(raw).decide("gfdl").cls == "unknown"  # without the alias the bare tag is unknown


def _hf_row(tags, key="detected_licenses", **up):
    from import_external.framework import Row
    return Row(row_id="w1", source="wiki", text="t", upstream={"v5_family": "wiki", **up}, licence_meta={key: tags})


@pytest.mark.parametrize("key", ["detected_licenses", "license"])
def test_hf_wikipedia_tag_list_through_the_row_licence_gate(key):
    # The import_external metadata path does not join tags into one string: licence_meta["detected_licenses"]
    # (or "license") is a list and the row_licence gate decides every tag on its own; all must pass (AND semantics:
    # any drop drops, any unknown quarantines, the attribution fields of every tag are required).
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    chain = _gate_chain(ProseLicenceGate(LicencePolicyV5.load()))
    tags = ["cc-by-sa-3.0", "gfdl"]
    row = _hf_row(tags, key, url="https://en.example.org/wiki/River", upstream_id="12345")
    out = chain.run(row, RunContext())
    assert out.verdict == Verdict.KEEP, out.reason
    meta = row.licence_meta
    assert meta["licence_class"] == "share_alike_text" and meta["attribution_required"] and meta["notice_required"]
    assert [(e["expression"], e["class"]) for e in meta["licence_expressions"]] == [
        ("cc-by-sa-3.0", "share_alike_text"), ("gfdl", "share_alike_text")]
    out = chain.run(_hf_row(tags, key), RunContext())  # no url / source id
    assert out.verdict == Verdict.QUARANTINE and out.reason == "attribution_missing"
    out = chain.run(_hf_row(["cc-by-sa-3.0", "gfdl proprietary"], key, url="u", upstream_id="1"), RunContext())
    assert out.verdict == Verdict.QUARANTINE and out.reason == "licence_unknown"
    fineweb = _hf_row(["odc-by"], key, url="https://example.org/p", upstream_id="fw1")  # FineWeb's tag
    out = chain.run(fineweb, RunContext())
    assert out.verdict == Verdict.KEEP and fineweb.licence_meta["licence_class"] == "attribution"


# ---- review cycle 6 ----------------------------------------------------------------------------------------------

UNFENCED_HEX = HEX2000.replace("```" + NL, "").replace(NL + "```", "")  # the same dump with its fences removed
INDENTED_HEX = NL.join("    " + ln for ln in UNFENCED_HEX.split(NL))  # an indented block: never removed
HEX10 = " ".join(f"0x{(i * 2654435761) % (1 << 32):08x}" for i in range(10))
SIX = "Here is the dump we saw."


# -- B1: near-code tokens never count as prose (all families)

@pytest.mark.parametrize("fam", CODE_FAMS)
@pytest.mark.parametrize("dump", ["unfenced", "indented"])
@pytest.mark.parametrize("lead", ["prose260", "S20"])
def test_c6_b1_unfenced_or_indented_hex_dump_drops(fam, dump, lead):
    body = UNFENCED_HEX if dump == "unfenced" else INDENTED_HEX
    head = prose(260, seed=11) if lead == "prose260" else S20
    doc = head + NL + NL + body
    assert pq.split_exempt(doc, prof(fam)["exempt"]).exempt_chars == 0  # nothing is removed: all judged as prose
    res = pq.evaluate_document(doc, fam, CFG)
    assert not res.keep, (fam, dump, lead, res.reason)
    # S20 is under the textbooks/papers floor (hex never counts); otherwise the stop-word fraction, which divides by
    # every non-symbol token, hex included, drops it first
    want = "gopher_too_few_words" if lead == "S20" and fam != "qa" else "english_stopword_frac"
    assert res.reason == want, (fam, dump, lead, res.reason)


@pytest.mark.parametrize("fam", CODE_FAMS)
def test_c6_b1_six_word_line_plus_hex_never_reaches_the_floor(fam):
    assert len(pq.words_of(SIX + " " + HEX10)) == 16 and len(pq.alpha_words_of(SIX + " " + HEX10)) == 6
    for doc in (SIX + NL + HEX10, SIX + " " + HEX10, "This is the dump of the log." + NL + HEX10):
        res = pq.evaluate_document(doc, fam, CFG)
        assert not res.keep and res.reason == "gopher_too_few_words", (fam, doc, res.reason)


def test_c6_b1_remainder_floor_counts_alpha_words_only():
    # 15 prose words plus 10 hex tokens outside a fence: 25 tokens, but only 15 alpha words for the qa floor of 20
    lead = "I think the problem is that you call the function before the list is full."
    assert len(pq.alpha_words_of(lead)) == 15 and pq.prose_floor(prof("qa")) == 20
    doc = lead + " " + HEX10 + NL + NL + "```" + NL + "v = q(1);" + NL + "```" + NL
    res = pq.evaluate_document(doc, "qa", CFG)
    assert not res.keep and res.reason == "prose_too_short" and res.stats["prose_words"] == 15, res.reason
    assert pq.english_for_document(doc, prof("qa"))[1] == "prose_too_short"


def test_c6_b1_alpha_word_definition_and_gopher_fraction():
    for w in ("0x1f", "v2", "COVID-19", "3D", "2.4", "H2O", "abc123", "1999"):
        assert not pq.is_alpha_word(w), w
    for w in ("river", "don't", "(the", "e.g.", "naïve", "x"):
        assert pq.is_alpha_word(w), w
    p = prof("qa")
    text = prose(6, seed=3) + " " + " ".join(f"x{i}" for i in range(60))  # identifiers: a letter and a digit
    ok, reason, st = pq.gopher_quality(text, p)
    assert reason == "gopher_alpha_word_frac" and st["alpha_word_frac"] < p["min_alpha_word_frac"], (reason, st)


def test_c6_b1_stopword_denominator_counts_digit_tokens():
    e = prof("qa")["english"]
    words = "the cat sat on the mat"  # 6 tokens, 3 stop words (the, on, the): 0.5
    assert pq.english_check(words, e)[2]["stopword_frac"] == 0.5
    ok, reason, st = pq.english_check(words + " " + " ".join(["0x1f"] * 24), e)  # 3 / 30
    assert not ok and reason == "english_stopword_frac" and st["stopword_frac"] == 0.1, st
    ok, reason, st = pq.english_check(words + " " + " ".join(["1999"] * 24), e)  # pure numbers count too
    assert not ok and reason == "english_stopword_frac", st
    # symbol-only tokens are still not tokens
    assert pq.english_check(words + " " + " ".join(["--"] * 24), e)[2]["stopword_frac"] == 0.5


NUM_PROSE = ("In 2019 the town opened a new library, and by 2021 it had more than 3000 members. During the COVID-19 "
             "years the staff moved most of the events online, and the 3D printer in the basement was used to make "
             "face shields for the local hospital. The catalogue software was upgraded from version 2.4 to version "
             "3.1 in March 2022, which made it much easier for the readers to find the books that they wanted. On "
             "the 1st of May the library held its 50th open day, and the mayor said that it was the best one so far.")


@pytest.mark.parametrize("fam", pq.FAMILIES)
def test_c6_b1_normal_prose_with_a_few_numbers_is_kept(fam):
    n = {"books_pd": 200, "papers": 22, "textbooks": 12, "web_rule": 8}.get(fam, 4)
    doc = prose(n, seed=21) + NL + NL + NUM_PROSE
    assert sum(not pq.is_alpha_word(w) for w in pq.words_of(NUM_PROSE)) >= 10
    res = pq.evaluate_document(doc, fam, CFG)
    assert res.keep, (fam, res.reason)
    if fam == "qa":
        assert pq.evaluate_document(NUM_PROSE, "qa", CFG).keep


def test_c6_b1_reviewer_short_prose_plus_hex_runs():
    s39 = ("The idea is that the reader can see how the method works and why it was chosen for this kind of problem, "
           "and what happens when the input is not what we expect it to be at the start.")
    for n in (300, 1000, 3000):
        hx = " ".join(f"0x{(i * 40503) % 256:02x}" for i in range(n))
        res = pq.evaluate_document(s39 + NL + hx, "qa", CFG)
        assert not res.keep, (n, res.reason)


# -- B2: a CC URL plus surrounding licence text combine like AND

@pytest.mark.parametrize("raw", ["MIT " + CC_BY_URL, CC_BY_URL + " MIT"])
def test_c6_b2_cc_url_with_mit_carries_attribution(raw):
    lp = LicencePolicyV5.load()
    d = lp.decide(raw)
    assert (d.cls, d.decision, d.attribution_required) == ("permissive", "allow", True), (raw, d)
    assert d.obligations == ("attribution", "permissive"), d.obligations
    groups = lp.required_groups_for(d)
    assert all(g in groups for g in lp.required_groups("attribution")) and groups, groups


def test_c6_b2_cc_url_surrounding_text_rules():
    lp = LicencePolicyV5.load()
    d = lp.decide("CC BY 4.0 " + CC_BY_URL)  # restating the same licence changes nothing
    assert (d.cls, d.obligations) == ("attribution", ("attribution",))
    for raw in ("proprietary " + CC_BY_URL, CC_BY_URL + " research only", "Creative Commons Attribution 4.0 "
                + CC_BY_URL + " MIT"):
        assert lp.decide(raw).cls == "unknown", raw  # unknown surrounding text: unknown
    d = lp.decide("https://creativecommons.org/licenses/by-sa/4.0/ Apache-2.0")
    assert d.cls == "share_alike_text" and d.obligations == ("permissive", "share_alike_text")
    assert lp.decide("GPL-3.0 " + CC_BY_URL).cls == "copyleft"  # the most restrictive class decides
    d = lp.decide("https://creativecommons.org/publicdomain/zero/1.0/ MIT")
    assert d.cls == "permissive" and d.obligations == ("public_domain", "permissive")
    for raw in ("https://creativecommons.org/publicdomain/zero/1.0/ " + CC_BY_URL,
                CC_BY_URL + " https://creativecommons.org/publicdomain/zero/1.0/"):  # two URLs: AND of both
        d = lp.decide(raw)
        assert d.cls == "attribution" and d.obligations == ("public_domain", "attribution"), (raw, d)


@pytest.mark.parametrize("raw", ["MIT " + CC_BY_URL, CC_BY_URL + " MIT"])
def test_c6_b2_gate_needs_attribution_fields_for_mit_plus_cc_url(raw):
    from import_external.framework import RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    chain = _gate_chain(ProseLicenceGate(LicencePolicyV5.load()))
    for up in ({}, {"url": "https://example.org/q/1"}, {"upstream_id": "q1"}):
        out = chain.run(_row("t", raw, **up), RunContext())
        assert out.verdict == Verdict.QUARANTINE and out.reason == "attribution_missing", (raw, up, out.reason)
    row = _row("t", raw, url="https://example.org/q/1", upstream_id="q1")
    out = chain.run(row, RunContext())
    assert out.verdict == Verdict.KEEP and row.licence_meta["attribution_required"], out.reason


# -- SHOULD 3: linear fence scan

class _CountingRx:
    def __init__(self, rx):
        self.rx, self.calls = rx, 0

    def match(self, s):
        self.calls += 1
        return self.rx.match(s)


def test_c6_fence_scan_is_linear_on_the_reviewer_input(monkeypatch):
    import time
    lines = ["`" * k for k in range(600, 2, -1)] + ["."] * 390000
    counter = _CountingRx(pq._FENCE_LINE)
    monkeypatch.setattr(pq, "_FENCE_LINE", counter)
    t0 = time.perf_counter()
    assert pq._fenced_spans(lines) == []
    dt = time.perf_counter() - t0
    assert counter.calls <= 3 * len(lines), counter.calls  # each line is matched at most three times
    assert dt < 15.0, dt  # generous: the call count above is the real check


def test_c6_fence_scan_is_linear_with_closed_fences_too(monkeypatch):
    lines = []
    for k in range(3, 300):
        lines += ["`" * k, "code", "`" * k]  # each opener closes right away
    lines += ["~" * k for k in range(300, 2, -1)] + ["x"] * 50000  # tilde openers without closers
    counter = _CountingRx(pq._FENCE_LINE)
    monkeypatch.setattr(pq, "_FENCE_LINE", counter)
    spans = pq._fenced_spans(lines)
    assert len(spans) == 297 and spans[0] == (0, 2) and spans[-1] == (888, 890)
    assert counter.calls <= 3 * len(lines), counter.calls


def test_c6_fence_scan_results():
    tab = chr(9)
    assert pq._fenced_spans(["```", "a", "````", "b", "```"]) == [(0, 2)]  # the trailing opener never closes
    assert pq._fenced_spans(["````", "```", "x", "`````"]) == [(0, 3)]  # a shorter line inside is content
    assert pq._fenced_spans(["~~~", "```", "~~~"]) == [(0, 2)]  # a closer is of the opener's character
    assert pq._fenced_spans(["````", "x", "```", "y", "```"]) == [(2, 4)]  # unclosed, then a fence that closes
    assert pq._fenced_spans(["```", "x", "    ```"]) == []  # a closer is indented at most 3 spaces
    assert pq._fenced_spans(["```", "x", "        ```"]) == []
    assert pq._fenced_spans(["```", "x", tab + "```"]) == []
    assert pq._fenced_spans(["```", "x", "   ```"]) == [(0, 2)]
    assert pq._fenced_spans(["```", "x", "```  " + tab]) == [(0, 2)]  # trailing spaces and tabs are allowed
    assert pq._fenced_spans(["```", "x", "``` x"]) == []  # trailing text: not a closer
    assert pq._fenced_spans(["``` a`b", "x", "```"]) == []  # backtick in a backtick info string: not an opener
    assert pq._fenced_spans(["~~~ a`b", "x", "~~~"]) == [(0, 2)]  # allowed after tildes (CommonMark)
    assert pq._fenced_spans(["```python", "x", "```"]) == [(0, 2)]


def test_c6_reviewer_fence_probes_remove_nothing():
    ex = prof("qa")["exempt"]
    s39 = ("The idea is that the reader can see how the method works and why it was chosen for this kind of problem, "
           "and what happens when the input is not what we expect it to be at the start.")
    d = s39 + NL + NL + "```" + NL + NL.join(f"x{i}=1" for i in range(5)) + NL + "        ```" + NL + s39
    assert pq.split_exempt(d, ex).exempt_chars == 0  # 8-space closer
    assert pq.split_exempt(s39 + NL + NL + "```" + NL + "x=1" + NL + chr(9) + "```" + NL + s39, ex).exempt_chars == 0
    assert pq.split_exempt(s39 + NL + NL + "``` a`b" + NL + "x=1" + NL + "```" + NL + s39, ex).exempt_chars == 0


def test_c6_hygiene_gate_on_the_reviewer_fence_input_is_fast():
    import time
    from import_external.framework import Row, RunContext
    from v5.prose_gates import ProseHygieneGate
    text = NL.join(["`" * k for k in range(600, 2, -1)] + ["."] * 390000)
    assert len(text.encode("utf-8")) < prof("qa")["max_bytes"]
    t0 = time.perf_counter()
    res = ProseHygieneGate(CFG).check(Row(row_id="r", source="s", text=text, upstream={"v5_family": "qa"}),
                                      RunContext())
    assert res.reason == "gopher_too_few_words" and time.perf_counter() - t0 < 10.0


# -- SHOULD 4: the licence, hygiene and English gates never raise for row data

@pytest.mark.parametrize("meta,reason", [
    ({"license": 5}, "licence_value_invalid"), ({"license": True}, "licence_value_invalid"),
    ({"license": False}, "licence_value_invalid"), ({"license": 0}, "licence_value_invalid"),
    ({"license": {"MIT": 1}}, "licence_value_invalid"), ({"detected_licenses": ["MIT", None]}, "licence_value_invalid"),
    ({"detected_licenses": [["MIT"]]}, "licence_value_invalid"), ({"detected_licenses": [5]}, "licence_value_invalid"),
    ({"detected_licenses": {"MIT"}}, "licence_value_invalid"), ({"license": None}, "licence_unknown"),
    ({"detected_licenses": []}, "licence_unknown"), ({"license": []}, "licence_unknown"),
    ({"license": ""}, "licence_unknown"), ({"license": "  "}, "licence_unknown"), ({}, "licence_unknown"),
    ({"detected_licenses": [], "license": []}, "licence_unknown"), ({"detected_licenses": ("",)}, "licence_unknown")])
def test_c6_licence_gate_quarantines_bad_licence_values(meta, reason):
    from import_external.framework import Row, RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    row = Row(row_id="r", source="s", text="x", upstream={"v5_family": "qa", "url": "u", "upstream_id": "1"},
              licence_meta=dict(meta))
    res = ProseLicenceGate(LicencePolicyV5.load()).check(row, RunContext())
    assert res.verdict == Verdict.QUARANTINE and res.reason == reason, (meta, res)


def test_c6_licence_gate_value_forms_that_are_fine():
    from import_external.framework import Row, RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    gate = ProseLicenceGate(LicencePolicyV5.load())
    for meta in ({"detected_licenses": ("MIT",)}, {"detected_licenses": [], "license": "MIT"},
                 {"detected_licenses": "MIT"}, {"license": ["MIT", "ISC"]}):
        row = Row(row_id="r", source="s", text="x", upstream={"v5_family": "qa"}, licence_meta=dict(meta))
        assert gate.check(row, RunContext()).verdict == Verdict.KEEP, meta
    row = Row(row_id="r", source="s", text="x", upstream={"v5_family": "qa"}, licence_meta=None)
    assert gate.check(row, RunContext()).reason == "licence_unknown"
    row = Row(row_id="r", source="s", text="x", upstream={"v5_family": "qa"}, licence_meta=["MIT"])
    assert gate.check(row, RunContext()).reason == "licence_meta_invalid"
    row = Row(row_id="r", source="s", text="x", upstream={"v5_family": "qa", "content_kind": ["text"]},
              licence_meta={"license": "MIT"})
    assert gate.check(row, RunContext()).reason == "content_kind_unknown"


@pytest.mark.parametrize("fam", [["qa"], {"qa": 1}, 5, ("qa",), b"qa"])
def test_c6_family_that_is_not_a_string_quarantines(fam):
    from import_external.framework import Row, RunContext, Verdict
    from v5.prose_gates import ProseEnglishGate, ProseHygieneGate
    for gate in (ProseHygieneGate(CFG), ProseEnglishGate(CFG)):
        row = Row(row_id="r", source="s", text=prose(5), upstream={"v5_family": fam}, licence_meta={"license": "MIT"})
        res = gate.check(row, RunContext())
        assert res.verdict == Verdict.QUARANTINE and res.reason == "family_invalid", (gate.id, fam, res)
        ctx = RunContext()
        ctx.extra["v5_family"] = fam
        res = gate.check(Row(row_id="r", source="s", text=prose(5)), ctx)
        assert res.verdict == Verdict.QUARANTINE and res.reason == "family_invalid", (gate.id, fam, res)


# -- SHOULD 5: the licence policy refuses unsafe values

def _policy_raw():
    return copy.deepcopy(dict(LicencePolicyV5.load().raw))


@pytest.mark.parametrize("aliases", [{"gpl-3.0": "MIT"}, {"proprietary": "mit"}, {"gfdl": "gfdl"},
                                     {"x": "y", "y": "MIT"}, {"": "MIT"}, {"cc-by-nc-4.0": "MIT"},
                                     {"gfdl": "not-a-licence"}, {"gfdl": "GPL-3.0"}, {"odc-by": "CC-BY-SA-4.0"},
                                     {"mit": "MIT"}, {"cc0": "CC0-1.0"}, {"gfdl": "GFDL-1.3-or-later-x"},
                                     # keys the classifier already knows, with an allowed target of their family
                                     {"cc-by": "CC-BY-4.0"}, {"gfdl-1.2": "GFDL-1.2-invariants-only"}])
def test_c6_policy_refuses_unsafe_aliases(aliases):
    raw = _policy_raw()
    raw["term_aliases"] = aliases
    with pytest.raises(ValueError, match="term_aliases"):
        LicencePolicyV5(raw)


def test_c6_policy_accepts_family_aliases():
    raw = _policy_raw()
    raw["term_aliases"] = {"gfdl": "GFDL-1.2", "odc-by": "ODC-By-1.0", "apache": "Apache-2.0", "cc-by-x": "CC-BY-x"}
    with pytest.raises(ValueError, match="term_aliases"):
        LicencePolicyV5(raw)  # CC-BY-x is not a CC-BY id
    del raw["term_aliases"]["cc-by-x"]
    lp = LicencePolicyV5(raw)
    assert lp.decide("gfdl").cls == "share_alike_text" and lp.decide("apache").cls == "permissive"


@pytest.mark.parametrize("mutate,key", [
    (lambda r: r["permissive_ids"].append("GPL-3.0"), "permissive_ids"),
    (lambda r: r["permissive_ids"].append("MPL-2.0"), "permissive_ids"),
    (lambda r: r.__setitem__("permissive_ids", "MIT"), "permissive_ids"),
    (lambda r: r["permissive_ids"].append(5), "permissive_ids"),
    (lambda r: r.__setitem__("long_names", ["The MIT License"]), "long_names"),
    (lambda r: r["long_names"].__setitem__("The X License", 5), "long_names"),
    (lambda r: r.__setitem__("with_exceptions_allowed", "LLVM-exception"), "with_exceptions_allowed"),
    (lambda r: r["classes"]["attribution"].__setitem__("require_groups", ["url"]), "require_groups"),
    (lambda r: r["classes"]["attribution"].__setitem__("require_groups", "url"), "require_groups"),
    (lambda r: r["classes"]["attribution"].__setitem__("require_groups", [[]]), "require_groups"),
    (lambda r: r["classes"]["attribution"].__setitem__("require_groups", [["url", 1]]), "require_groups"),
    (lambda r: r["classes"]["unknown"].__setitem__("decision", "allow"), "unknown"),
    (lambda r: r["classes"]["copyleft"].pop("attribution_required"), "attribution_required")])
def test_c6_policy_refuses_malformed_values(mutate, key):
    raw = _policy_raw()
    mutate(raw)
    with pytest.raises(ValueError, match=key):
        LicencePolicyV5(raw)


def test_c6_copyleft_is_checked_before_the_permissive_list():
    import v5.licence_v5 as lv
    raw = _policy_raw()
    rules = lv._rules_from({**raw, "permissive_ids": raw["permissive_ids"] + ["GPL-3.0", "LGPL-2.1"]})  # unvalidated
    assert lv.parse_licence("GPL-3.0", rules=rules).cls == "copyleft"
    assert lv.parse_licence("LGPL-2.1", rules=rules).cls == "copyleft"


# -- SHOULD 6: survivors of the cycle-5 mutation pass

def test_c6_homoglyph_in_an_or_alternative_makes_the_whole_string_unknown():
    assert normalize_licence("CC-BY-4.0 OR \u041cIT", "text") == "unknown"
    assert normalize_licence("MIT OR CC-BY-4.0 \u0430nd", "text") == "unknown"


def test_c6_frac_cap_is_inclusive_at_the_boundary():
    import math
    small = S20 + NL + "```" + NL + NL.join(f"v{i} = q({i});" for i in range(8)) + NL + "```"
    removed = pq.split_exempt(small, prof("qa")["exempt"]).exempt_chars
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["exempt"]["max_exempt_frac"] = removed / len(small)  # exactly the share
    assert pq.evaluate_document(small, "qa", pq.ProseConfig(raw)).keep
    raw["families"]["qa"]["exempt"]["max_exempt_frac"] = math.nextafter(removed / len(small), 0.0)
    assert pq.evaluate_document(small, "qa", pq.ProseConfig(raw)).reason == "exempt_share_too_high"


def test_c6_pre_tag_attribute_bound_is_500_characters():
    ex = prof("qa")["exempt"]
    ok = "one<pre " + "a" * 499 + ">x y</pre>two"  # " " + 499 = 500 characters of attributes: an opener
    assert pq.split_exempt(ok, ex).exempt_chars == len(ok) - len("onetwo")
    over = "one<pre " + "a" * 500 + ">x y</pre>two"  # 501 characters: not an opener, nothing removed
    assert pq.split_exempt(over, ex).exempt_chars == 0


def test_c6_fence_scan_has_no_memo():
    assert "failed_min" not in pq._fenced_spans.__code__.co_varnames


# -- NITs: licence term edges, "-only"/"-or-later", CC public-domain versions, aliases before phrase rewriting

@pytest.mark.parametrize("raw", ["MIT\x00", "\x00MIT", "MIT\x7f", "M\x01IT", "MIT\x1b[0m", "MIT*", "*MIT", "MIT^",
                                 "^MIT", "MIT#", "#MIT", "gfdl*", "gfdl\x00", "(MIT*)", "MIT WITH LLVM-exception*",
                                 "MIT* WITH LLVM-exception", "MIT WITH *LLVM-exception", "MIT WITH ^LLVM-exception",
                                 CC_BY_URL + "#", "odc-by^"])
def test_c6_control_and_edge_characters_are_unknown(raw):
    assert normalize_licence(raw, "text") == "unknown", raw


@pytest.mark.parametrize("raw,cls", [
    ("MIT.", "permissive"), ("MIT!", "permissive"), ("MIT?", "permissive"), ("'MIT'", "permissive"),
    ('"MIT"', "permissive"), (" MIT ", "permissive"), ("MIT\t", "permissive"), ("(MIT)", "permissive"),
    ("_gfdl_", "share_alike_text"), ("gfdl.", "share_alike_text"), ("CC-BY-NC*", "restricted_nc_nd"),
    ("MIT\x00 AND GPL-3.0", "copyleft")])
def test_c6_edge_whitespace_and_punctuation_still_fold(raw, cls):
    assert normalize_licence(raw, "text") == cls, raw


@pytest.mark.parametrize("raw", ["MIT-only", "Apache-2.0-only", "MIT or later", "MIT and any later version",
                                 "Apache-2.0-or-later", "MIT or newer", "gfdl-only", "gfdl or later", "gfdl-or-later",
                                 "odc-by-only", "CC-BY-4.0-or-later", "ODC-By-1.0-or-later", "cc0-only",
                                 "MIT WITH LLVM-exception-only", "BSD-3-Clause-only"])
def test_c6_only_and_or_later_on_non_gnu_ids_are_unknown(raw):
    assert normalize_licence(raw, "text") == "unknown", raw


@pytest.mark.parametrize("raw,cls", [
    ("GPL-2.0-only", "copyleft"), ("GPL-3.0-or-later", "copyleft"), ("LGPL-2.1-only", "copyleft"),
    ("AGPL-3.0-or-later", "copyleft"), ("GPL-2.0 or later", "copyleft"), ("GPLv3 or any later version", "copyleft"),
    ("GNU General Public License v2 or later", "copyleft"), ("GPL-2.0-or-later WITH Classpath-exception-2.0", "copyleft"),
    ("GFDL-1.3-only", "share_alike_text"), ("GFDL-1.2-or-later", "share_alike_text"),
    ("GFDL-1.3 or later", "share_alike_text"), ("GFDL-1.3-invariants-or-later", "share_alike_text"),
    ("cc-by-nd-only", "restricted_nc_nd")])
def test_c6_only_and_or_later_on_gnu_ids(raw, cls):
    assert normalize_licence(raw, "text") == cls, raw


@pytest.mark.parametrize("url,cls", [
    ("https://creativecommons.org/publicdomain/zero/1.0/", "public_domain"),
    ("creativecommons.org/publicdomain/mark/1.0", "public_domain"),
    ("https://creativecommons.org/publicdomain/zero/9.0/", "unknown"),
    ("creativecommons.org/publicdomain/mark/7.5", "unknown"), ("creativecommons.org/publicdomain/zero/", "unknown"),
    ("creativecommons.org/publicdomain/zero/2.0", "unknown"), ("creativecommons.org/publicdomain/mark", "unknown")])
def test_c6_cc_public_domain_tool_versions_are_anchored(url, cls):
    assert normalize_licence(url, "text") == cls, url


@pytest.mark.parametrize("raw", ["gfdl license", "GFDL Licence", "gfdl version", "gfdl international",
                                 "gfdl unported", "gfdl dedication", "odc-by license", "odc-by licence",
                                 "odcby", "odc.by", "g.f.d.l", "gfdl gfdl", "gfdl-1.3 gfdl"])
def test_c6_aliases_match_the_whole_folded_term_before_phrase_rewriting(raw):
    assert normalize_licence(raw, "text") == "unknown", raw


@pytest.mark.parametrize("raw", ["odc-by", "odc_by", "odc by", "ODC-BY", "odc--by", " odc-by "])
def test_c6_alias_separator_rule(raw):
    # separators fold (space, "_", "-" and runs of them are one separator); their presence does not ("odcby")
    assert normalize_licence(raw, "text") == "attribution", raw


# -- cycle 7: alias and long_names validation, CC zero URL, survivor mutants

@pytest.mark.parametrize("aliases", [{"cc": "CC-BY-4.0"}, {"odc": "ODC-By-1.0"}])
def test_c7_ambiguous_alias_keys_are_refused(aliases):
    raw = _policy_raw()
    raw["term_aliases"] = aliases
    with pytest.raises(ValueError, match="term_aliases"):
        LicencePolicyV5(raw)


def test_c7_shipped_aliases_still_validate():
    raw = _policy_raw()
    assert raw["term_aliases"] == {"gfdl": "GFDL-1.3", "odc-by": "ODC-By-1.0"}
    LicencePolicyV5(raw)


@pytest.mark.parametrize("name,target", [
    ("GNU General Public License v3.0", "MIT"), ("GNU Affero General Public License v3.0", "Apache-2.0"),
    ("GNU General Public License v3.0", "GPL-3.0-x"), ("Some Unlisted Licence Name", "not-a-licence"),
    ("CC BY 4.0", "CC-BY-SA-4.0"), ("Apache 2.0", "CC-BY-4.0"), ("cc-by-nc-4.0", "MIT")])
def test_c7_long_names_are_validated(name, target):
    raw = _policy_raw()
    raw["long_names"][name] = target
    with pytest.raises(ValueError, match="long_names"):
        LicencePolicyV5(raw)


def test_c7_shipped_long_names_validate_and_a_good_one_is_accepted():
    raw = _policy_raw()
    LicencePolicyV5(raw)
    raw["long_names"]["Some Permissive Words Licence"] = "MIT"
    assert LicencePolicyV5(raw).decide("some permissive words licence").cls == "permissive"


@pytest.mark.parametrize("url,cls", [
    ("creativecommons.org/licenses/zero", "unknown"), ("creativecommons.org/licenses/zero/1.0", "unknown"),
    ("creativecommons.org/licenses/mark/1.0", "unknown"),
    ("creativecommons.org/publicdomain/zero/1.0", "public_domain")])
def test_c7_cc_zero_url_is_public_domain_only_under_publicdomain_1_0(url, cls):
    assert normalize_licence(url, "text") == cls, url


def test_c7_superscript_digits_are_digits():
    assert "²".isdigit() and not pq.is_alpha_word("m/s²")
    assert pq.alpha_words_of("m/s² speed") == ["speed"]


def test_c7_no_span_word_floor_boundary_at_exactly_min_words():
    assert len(pq.words_of(PROSE37)) == 37 and len(pq.alpha_words_of(PROSE37)) == 37
    for n, keep_floor in ((37, True), (38, False)):
        raw = copy.deepcopy(dict(CFG.raw))
        raw["families"]["qa"]["min_words"] = n
        res = pq.evaluate_document(PROSE37, "qa", pq.ProseConfig(raw))
        assert res.stats["prose_words"] == 37
        assert (res.reason != "gopher_too_few_words") == keep_floor, (n, res.reason)
        if not keep_floor:
            assert not res.keep


def test_c7_gopher_alpha_fraction_denominator_is_all_words():
    p = prof("web_rule")
    words = ("the " + "quick brown fox jumps over a lazy dog and the cat ") * 13
    good = words.strip()
    assert pq.gopher_quality(good, p)[0], pq.gopher_quality(good, p)
    padded = good + " " + " ".join(["***"] * 40)
    ok, reason, st = pq.gopher_quality(padded, p)
    assert not ok and reason == "gopher_alpha_word_frac", (reason, st)


@pytest.mark.parametrize("raw", ["GPL-3.0 AND MIT", "CC-BY-NC-4.0 AND Apache-2.0", "GPL-3.0 AND CC-BY-4.0"])
def test_c7_attribution_flag_is_never_set_on_a_drop_class(raw):
    d = LicencePolicyV5.load().decide(raw)
    assert d.decision == "drop" and d.attribution_required is False, d
    assert any(c in ("permissive", "attribution") for c in d.obligations), d.obligations


def test_c7_non_ascii_with_exception_is_unknown():
    assert normalize_licence("MIT WITH LLVM-exception", "text") == "permissive"
    assert normalize_licence("MIT WITH LLVM-exception©", "text") == "unknown"


def test_c7_gate_reads_attribution_fields_from_licence_meta():
    from import_external.framework import Row, RunContext, Verdict
    from v5.prose_gates import ProseLicenceGate
    gate = ProseLicenceGate(LicencePolicyV5.load())
    row = Row(row_id="r", source="s", text="x", upstream={"v5_family": "qa"},
              licence_meta={"detected_licenses": ["CC-BY-4.0"], "url": "https://example.org/a", "upstream_id": "a1"})
    assert gate.check(row, RunContext()).verdict == Verdict.KEEP
    row = Row(row_id="r", source="s", text="x", upstream={"v5_family": "qa"},
              licence_meta={"detected_licenses": ["CC-BY-4.0"], "url": "https://example.org/a"})
    res = gate.check(row, RunContext())
    assert res.verdict == Verdict.QUARANTINE and res.reason == "attribution_missing"


# ---- lane C2: policy-JSON hardening (cycle-7 review) ---------------------------------------------------------------

@pytest.mark.parametrize("aliases", [{"cdla": "CDLA-Permissive-2.0"}, {"bsl": "BSL-1.0"}, {"busl": "BUSL-1.1"},
                                     {"cdla-sharing": "CDLA-Sharing-1.0"}, {"cdla": "CDLA-Permissive-1.0"},
                                     {"cc": "CC-BY-4.0"}, {"odc": "ODC-By-1.0"}])
def test_c2_ambiguous_family_alias_keys_are_refused(aliases):
    # "bsl" is Boost or Business Source, "cdla" CDLA-Permissive or CDLA-Sharing: only allow-listed keys may alias
    raw = _policy_raw()
    raw["term_aliases"] = aliases
    with pytest.raises(ValueError, match="term_aliases"):
        LicencePolicyV5(raw)


def test_c2_alias_allow_list_keeps_the_unambiguous_families():
    import v5.licence_v5 as lv
    assert lv._ALIAS_KEYS_ALLOWED == frozenset({"gfdl", "odc-by", "apache"})
    raw = _policy_raw()
    raw["term_aliases"] = {"gfdl": "GFDL-1.3", "odc-by": "ODC-By-1.0", "apache": "Apache-2.0"}
    lp = LicencePolicyV5(raw)
    assert lp.decide("apache").cls == "permissive" and lp.decide("bsl").cls == "unknown"


@pytest.mark.parametrize("aliases", [{"mi": "MIT"}, {"gfd": "GFDL-1.3"}, {"odc-b": "ODC-By-1.0"},
                                     {"apach": "Apache-2.0"}])
def test_c2_alias_key_must_be_the_family_part_before_a_dash(aliases):
    raw = _policy_raw()
    raw["term_aliases"] = aliases
    with pytest.raises(ValueError, match="family part"):
        LicencePolicyV5(raw)


@pytest.mark.parametrize("name,target", [
    ("Mozilla Public License 2.0", "MIT"), ("Eclipse Public License 2.0", "Apache-2.0"),
    ("Affero General Public License 3.0", "MIT"), ("GNU Classpath Licence", "BSD-3-Clause"),
    ("Server Side Public License, Version 1", "MIT"), ("European Union Public Licence 1.2", "MIT"),
    ("Business Source License 1.1", "Apache-2.0"), ("Community Data License Agreement - Sharing - Version 1.0",
                                                    "CDLA-Permissive-2.0"),
    ("CDLA-Sharing 1.0 terms", "CDLA-Permissive-2.0"), ("ODbL Open Database Licence v1", "MIT"),
    ("Open Database Licence", "ODC-By-1.0"), ("Some ShareAlike Licence", "CC-BY-4.0"),
    ("BY-SA Licence Text", "CC-BY-4.0"), ("GNU Free Documentation Licence (any edition)", "CC-BY-4.0"),
    ("NonCommercial Use Terms", "CC-BY-4.0"), ("No Derivatives Terms", "MIT")])
def test_c2_long_names_with_copyleft_or_restrictive_markers_need_a_matching_target(name, target):
    raw = _policy_raw()
    raw["long_names"][name] = target
    with pytest.raises(ValueError, match="long_names"):
        LicencePolicyV5(raw)


@pytest.mark.parametrize("name,target", [
    ("Mozilla Public License 2.0", "MPL-2.0"), ("Eclipse Public License 2.0", "EPL-2.0"),
    ("Some ShareAlike Licence", "CC-BY-SA-4.0"), ("GNU Free Documentation Licence (any edition)", "GFDL-1.3"),
    ("Business Source License 1.1", "CC-BY-NC-4.0"), ("NonCommercial Use Terms", "CC-BY-NC-4.0")])
def test_c2_long_names_with_markers_and_matching_targets_are_accepted(name, target):
    raw = _policy_raw()
    raw["long_names"][name] = target
    LicencePolicyV5(raw)


def test_c2_long_names_are_also_classified_with_the_other_long_names_on():
    raw = _policy_raw()
    raw["long_names"]["Example Restricted Terms"] = "CC-BY-NC-4.0"
    LicencePolicyV5(raw)  # alone: fine
    raw["long_names"]["Example Restricted Terms and Notes"] = "MIT"  # holds the other name: restricted AND unknown
    with pytest.raises(ValueError, match="long_names"):
        LicencePolicyV5(raw)
    del raw["long_names"]["Example Restricted Terms"]
    LicencePolicyV5(raw)  # without the other name it classifies as unknown, so MIT is accepted


# ---- lane C2: unfenced code (CommonMark indented blocks and code runs) -------------------------------------------

C2_FAMS = ("wiki", "textbooks", "qa", "papers")


def _c2_sql(n=80, seed=5):
    """Lower-case SQL whose keywords are English stop words (from, in, is, not, and, or, as, on, by, all, with): the
    F135 case that passed the stop-word check before lane C2. Seeded, varied (no repetition rule fires)."""
    import random
    rng = random.Random(seed)
    tables = "users orders items invoices payments shipments carts reviews tags posts authors comments".split()
    cols = "id name email status total created_at user_id order_id price qty title body score kind region".split()
    out = []
    for _ in range(n):
        t1, t2 = rng.sample(tables, 2)
        a, b, c, d = rng.sample(cols, 4)
        k = rng.randint(1, 99)
        out.append(rng.choice([
            f"select {a}, {b} from {t1} where {c} is not null and {d} in (select {d} from {t2} where {a} is null) "
            f"or {b} = {k}",
            f"select {a} as {b} from {t1} join {t2} on {t1}.{c} = {t2}.{c} where {d} is not null and {a} > {k}",
            f"select all {a} from {t1} where {b} in ({k}, {k + 7}) and not {c} = {d} order by {a}",
            f"with recent as (select {a}, {b} from {t1} where {c} > {k}) select {a} from recent where {b} is not null",
            f"update {t1} set {a} = {b} where {c} in (select {c} from {t2} where {d} is null) and {a} <> {k}",
            f"delete from {t1} where {a} not in (select {a} from {t2}) and {b} is null or {c} = {k}"]))
    return NL.join(out)


def _c2_stdlib_source():
    """A raw Python module (a committed fixture written for these tests, about 160 lines: docstring, imports,
    dataclasses, functions and comments), so the test does not depend on the interpreter's own stdlib files."""
    return (Path(__file__).resolve().parent / "fixture_python_module.txt").read_text(encoding="utf-8")


def _c2_detection_off():
    raw = copy.deepcopy(dict(CFG.raw))
    for over in [raw["base"], *raw["families"].values()]:
        for k in ("indented_code", "code_runs"):
            if k in over.get("exempt", {}):
                over["exempt"][k] = False
    return pq.ProseConfig(raw)


C2_OFF = _c2_detection_off()

C2_SE_JAVA = NL.join([
    "I am trying to read a file line by line in Java, but the loop never stops and the program keeps running until I",
    "kill it from the task manager. Here is what I have written so far, and I cannot see what is wrong with it:",
    "",
    "    BufferedReader reader = new BufferedReader(new FileReader(\"data.txt\"));",
    "    String line = reader.readLine();",
    "    while (line != null) {",
    "        System.out.println(line);",
    "    }",
    "",
    "What am I doing wrong here? The file only has ten lines in it and they are all short.",
    "",
    "You never read the next line inside the loop, so the condition stays true for ever. Move the call to the end of",
    "the loop body, like this:",
    "",
    "    while (line != null) {",
    "        System.out.println(line);",
    "        line = reader.readLine();",
    "    }",
    "",
    "It is also a good idea to close the reader when you are done with it, for example with a try block that has",
    "a resource in it, so that the file handle is released even when an exception is thrown.",
])


@pytest.mark.parametrize("fam", C2_FAMS)
def test_c2_unfenced_lowercase_sql_drops(fam):
    sql = _c2_sql()
    res = pq.evaluate_document(sql, fam, CFG)
    assert not res.keep and res.reason == "prose_too_short", res.reason
    assert pq.evaluate_document(sql, fam, C2_OFF).keep  # the F135 hole: SQL keywords are English stop words
    sp = pq.split_exempt(sql, prof(fam)["exempt"])
    assert sp.code_chars == len(sql) and sp.code_spans == 1
    intro = prose(8, seed=4) + NL + NL  # a short English note does not carry it either
    res = pq.evaluate_document(intro + sql, fam, CFG)
    assert not res.keep and res.reason in ("prose_too_short", "exempt_share_too_high"), res.reason


@pytest.mark.parametrize("fam", C2_FAMS)
def test_c2_raw_stdlib_python_drops(fam):
    src = _c2_stdlib_source()
    res = pq.evaluate_document(src, fam, CFG)
    assert not res.keep and res.reason == "exempt_share_too_high", res.reason
    assert pq.evaluate_document(src, fam, C2_OFF).keep  # kept as prose before lane C2
    sp = pq.split_exempt(src, prof(fam)["exempt"])
    assert sp.code_chars / len(src) > 0.7, sp.code_chars / len(src)


def test_c2_indented_block_is_a_removed_span_that_counts_toward_the_share():
    assert pq.split_exempt(C2_SE_JAVA, prof("qa")["exempt"]).exempt_chars > 0  # removed, like a fenced block
    sp = pq.split_exempt(C2_SE_JAVA, prof("qa")["exempt"])
    assert sp.code_spans == 2 and "BufferedReader" not in sp.prose and "readLine" not in sp.prose
    assert "What am I doing wrong here?" in sp.prose
    res = pq.evaluate_document(C2_SE_JAVA, "qa", CFG)
    assert res.keep and res.stats["code_spans"] == 2, res.reason
    # the same answer drowned in its own code: the share cap drops it, exactly as for a fenced block
    body = NL.join(f"    total{i} = compute(values[{i}], weights[{i}]);" for i in range(120))
    heavy = C2_SE_JAVA + NL + NL + body + NL
    res = pq.evaluate_document(heavy, "qa", CFG)
    assert not res.keep and res.reason == "exempt_share_too_high", res.reason
    fenced = C2_SE_JAVA + NL + NL + "```" + NL + body.replace("    total", "total") + NL + "```" + NL
    assert pq.evaluate_document(fenced, "qa", CFG).reason == "exempt_share_too_high"
    # web_rule and books_pd detect nothing
    for fam in ("web_rule", "books_pd"):
        assert pq.split_exempt(C2_SE_JAVA, prof(fam)["exempt"]).code_chars == 0, fam


def test_c2_list_continuation_is_not_an_indented_block():
    code = "    import os" + NL + "    x = 1"
    in_list = "1. Open a terminal and install the package first:" + NL + NL + code + NL + NL + "2. Then run it."
    plain = "Open a terminal and install the package first:" + NL + NL + code + NL + NL + "Then run it."
    ex = prof("qa")["exempt"]
    assert pq.split_exempt(plain, ex).exempt_chars == len(code) + 1
    assert pq.split_exempt(plain, ex).code_chars == len(code) + 1  # its two lines and one newline
    assert pq.split_exempt(in_list, ex).code_chars == 0
    bullet = "- Open a terminal and install the package first:" + NL + NL + code + NL
    assert pq.split_exempt(bullet, ex).code_chars == 0
    # after the list ends (a less indented paragraph after a blank line) an indented block counts again
    after = in_list + NL + NL + "That is all for the setup part." + NL + NL + code + NL
    assert pq.split_exempt(after, ex).code_chars == len(code) + 1


def test_c2_indented_lists_definitions_and_verse_are_not_code():
    ex = prof("papers")["exempt"]
    for doc in (
            # extracted nested bullets and tab-indented lists (sampled arXiv and DOAB layouts)
            "  5. Guidelines:" + NL + NL + "     * •" + NL + NL + "The answer NA means that the paper has none.",
            "To help you plan, you will learn:" + NL + NL + "\t- How to adopt a holistic approach to the patient"
            + NL + "\t- How to write down the plan of care",
            # a definition list
            "KB" + NL + NL + "    Knowledge Base" + NL + "CNN" + NL + NL + "    Convolutional Neural Network",
            # indented verse
            "The poem opens quietly." + NL + NL + "    The river bends below the hill," + NL
            + "    and all the town is sleeping still."):
        assert pq.split_exempt(doc, ex).code_chars == 0, doc


C2_TEXTBOOK = NL.join([
    "The acidity of a solution is measured on the pH scale, which is defined as the negative logarithm of the",
    "hydrogen ion concentration. For a solution in which \\([H^+] = 1.0 \\times 10^{-4}\\,M\\), the pH is 4.0, and a",
    "change of one unit corresponds to a tenfold change in concentration.",
    "",
    "\\[pH = -\\log [H^+]\\]",
    "",
    "pH = – log [H+] = – log (1.0 × 10−4) = 4.0",
    "",
    "In the laboratory we add 5 mL of the acid to 50 mL of water, and the blood pressure of the volunteer stays near",
    "120 mmHg during the whole of the session. The table below gives the readings that were taken:",
    "",
    "| Trial | Volume (mL) | pH |",
    "| 1 | 5.0 | 4.02 |",
    "| 2 | 10.0 | 3.71 |",
    "| 3 | 15.0 | 3.55 |",
    "",
    "For a function such as f(x) = 3x + 2 the slope is the same everywhere, while y = sin(x) and E = mc^2 behave in",
    "very different ways. We write $v = d/t$ for the speed, and the result $x_2 \\le 4$ follows from the bound.",
    "",
    "Each of these results was checked twice by the students, who then wrote a short report on what they had found",
    "and how the method could be improved in the next year of the course.",
])


@pytest.mark.parametrize("fam", ("textbooks", "papers", "wiki"))
def test_c2_realistic_textbook_paragraph_with_math_still_passes(fam):
    assert pq.split_exempt(C2_TEXTBOOK, prof(fam)["exempt"]).code_chars == 0
    doc = prose(14, seed=31) + NL + NL + C2_TEXTBOOK  # long enough for the textbooks and papers word floors
    res = pq.evaluate_document(doc, fam, CFG)
    assert res.keep and res.stats["code_chars"] == 0, res.reason


def test_c2_prose_with_inline_formula_and_inline_code_is_not_code():
    doc = NL.join([
        "The energy is $E = mc^2$, and for the case $n = 2$ the bound $x_2 \\le 4$ holds as the appendix shows.",
        "You can call os.path.join() to build the path, which is what the docs for the module suggest you do.",
        "If the value is not in the list, the function returns None and the caller has to handle that case.",
        "select the option that fits your case from the list in the settings menu and save it.",
        "return to the main page when you are done, and then open the report from the menu at the top.",
        "for each item in the list: count it once and write the total down at the end of the page.",
    ])
    for fam in C2_FAMS:
        assert pq.split_exempt(doc, prof(fam)["exempt"]).code_chars == 0, fam
    for ln in doc.split(NL):
        assert pq.code_line_kind(ln, prof("qa")["exempt"]) == pq.PROSE, ln


# De-identified, real-like rows: written for these tests, modelled on layouts seen in the lane C2 samples (no row is
# copied). (family, text, code expected, keep expected or None when the verdict does not matter here). A row without
# detected code must get exactly the verdict it got before lane C2.
C2_FIXTURE = [
    ("wiki", NL.join([
        "The club finished third in the league that season, and the coach said that the team had played its best",
        "football in the second half of the year, when the young players were given more time on the field.",
        "",
        "== Career statistics ==",
        "",
        "* 31 || 12.4 || .412 || .301 || .688 || 3.1 || 2.2 || 0.9 || 0.1 || 6.3",
        "* 64 || 22.8 || .447 || .352 || .741 || 4.4 || 3.9 || 1.2 || 0.2 || 11.9",
        "* 58 || 25.1 || .430 || .337 || .802 || 4.0 || 4.6 || 1.4 || 0.3 || 13.2",
        "",
        "== Personal life ==",
        "",
        "He lives in the city with his family and has said that he would like to coach a youth team when he retires",
        "from the game, because he was helped by a coach of that kind when he was a boy.",
    ]), False, None),
    ("wiki", NL.join([
        "A query language lets the user ask the database for rows that match a condition. A simple query that",
        "returns every row of a table whose field has a given value looks like this:",
        "",
        "SELECT * FROM my_table WHERE my_field = 95",
        "",
        "The language also has statements for adding, changing and removing rows, and for defining the tables in",
        "the first place, and most systems add their own extensions to the standard on top of that.",
    ]), False, None),
    ("qa", NL.join([
        "My script crashes on start and prints the trace below. I have reinstalled the package twice and it is",
        "still the same, so I think that the problem is in my own code and not in the library itself:",
        "",
        "    Traceback (most recent call last):",
        "      File \"main.py\", line 12, in <module>",
        "        result = parser.parse_args(sys.argv[1:])",
        "      File \"cli.py\", line 40, in parse_args",
        "        return self._handle(value.strip())",
        "    AttributeError: 'NoneType' object has no attribute 'strip'",
        "",
        "Does anyone know what this means and how I can find out which value is missing when it runs?",
    ]), True, True),
    ("papers", NL.join([
        "We implement the update in a few lines on top of the existing library, as the listing below shows.",
        "",
        "1 def step(model, batch, optimizer):",
        "2     loss = model.loss(batch.inputs, batch.targets)",
        "3     loss.backward()",
        "4     optimizer.step()",
        "5     return loss.item()",
        "",
        "The step function is called once for every batch, and the loss is logged after each epoch of training.",
    ]), True, None),
    ("papers", NL.join([
        "The construction is shown in the figure, which was produced from the source of the paper.",
        "}\\pgfsys@endscope}}} \\pgfsys@invoke{\\lxSVG@closescope }\\pgfsys@endscope}}}",
        "{}{}}{}{}{{}{}}}}}{{}}{}{}{}{}\\pgfsys@moveto{118.4pt}{-28.4pt}\\pgfsys@lineto{139.8pt}{-28.4pt}",
        "} \\pgfsys@invoke{\\lxSVG@closescope }\\pgfsys@endscope}}} \\pgfsys@invoke{ }\\hbox{}",
        "The two halves of the graph are joined at the vertex on the right.",
    ]), False, None),
    ("textbooks", NL.join([
        "Style sheets control how a page looks. The rule below makes every table on the page take the full width",
        "and sets the padding of its cells, which is easier to maintain than setting it on each table by hand.",
        "",
        "table.wide {",
        "  width: 100%;",
        "  border-collapse: collapse;",
        "}",
        "td, th {",
        "  padding: 4px 8px;",
        "}",
        "",
        "Try changing the values and reload the page to see what each of the properties does to the layout.",
    ]), True, None),
]


@pytest.mark.parametrize("i", range(len(C2_FIXTURE)))
def test_c2_regression_fixture_of_real_like_rows(i):
    fam, text, want_code, want_keep = C2_FIXTURE[i]
    sp = pq.split_exempt(text, prof(fam)["exempt"])
    assert (sp.code_chars > 0) == want_code, (i, sp.code_chars)
    res = pq.evaluate_document(text, fam, CFG)
    if want_keep is not None:
        assert res.keep == want_keep, (i, res.reason)
    if not want_code:
        before = pq.evaluate_document(text, fam, C2_OFF)
        assert (res.keep, res.reason) == (before.keep, before.reason), i


def test_c2_line_kinds():
    ex = prof("qa")["exempt"]
    code = ["def parse(self, value):", "import os.path", "from collections import Counter",
            "#include <stdio.h>", "class Node:", "for key, value in items.items():", "if x is not None and y in z:",
            "return self._data[key]", "select name, email from users where id in (1, 2)",
            "delete from t where a is null", "width: 100%;", "if (count == 0) {", "System.out.println(line);", "Dim total As Integer", "End Sub",
            "<groupId>org.example</groupId>", "x = compute(a, b)"]
    for ln in code:
        assert pq.code_line_kind(ln, ex) == pq.CODE, ln
    weak = ["}", "x = 1", "// read the file", "# step two of the plan", "where a.id = b.id", "end"]
    for ln in weak:
        assert pq.code_line_kind(ln, ex) == pq.WEAK, ln
    prose_lines = ["The river runs to the sea and the people that live there have a market.", "== History ==",
                   "* 287 || 24.5 || .404 || .282 || .709 || 4.7", "yield on large field trials. Theor Appl Genet,",
                   "**Cover design: A. Person, BA(Hons), DipEd, BFA(Hons), PhD.**", "\\[v_x = v \\cos \\theta\\]",
                   "<sup>1</sup> Department of Physics, University of Somewhere", "pH = – log [H+]",
                   "Q}_{\\rm a}^{t}$ (hidden state),", "https://example.org/path/to_page?featureId=1"]
    for ln in prose_lines:
        assert pq.code_line_kind(ln, ex) != pq.CODE, ln


def test_c2_scoring_is_linear_each_line_scored_once(monkeypatch):
    calls = []
    real = pq.code_line_kind

    def counting(line, ex):
        calls.append(1)
        return real(line, ex)

    monkeypatch.setattr(pq, "code_line_kind", counting)
    doc = NL.join(("    x = f(a);" if i % 3 else "") for i in range(3000)) + NL + _c2_sql(200)
    sp = pq.split_exempt(doc, prof("qa")["exempt"])
    assert len(calls) == sum(1 for ln in doc.split(NL) if ln.strip())
    assert sp.code_chars > 0
    # a single huge line is cut to _SCAN_CHARS before any regex sees it
    calls.clear()
    pq.split_exempt("a" * 2_000_000 + "(" * 100_000, prof("qa")["exempt"])
    assert len(calls) == 1


@pytest.mark.parametrize("doc", ["", NL * 50, "\t" * 1000, "    " + NL + "    ", "\r\n".join(["    x = 1;"] * 5),
                                 "\x00\x01\x02 select * from t where a = 1;", "$" * 5000, "\\(" * 3000 + "x",
                                 "[latex]" * 2000, "<" * 5000 + ">" * 5000, "`" * 3000 + "\"" * 3000])
def test_c2_detector_never_raises(doc):
    for fam in pq.FAMILIES:
        pq.split_exempt(doc, prof(fam)["exempt"])
        pq.evaluate_document(doc, fam, CFG)


@pytest.mark.parametrize("key,value", [
    ("code_min_run_lines", 0), ("code_min_run_lines", True), ("code_min_run_lines", 2.5),
    ("code_min_run_frac", 1.5), ("code_min_run_frac", -0.1), ("code_min_run_frac", "0.5"),
    ("indented_min_code_frac", None), ("code_max_line_stopword_frac", float("nan")), ("code_runs", 1),
    ("indented_code", "yes"), ("code_max_blank_gap", -1), ("code_min_symbol_tokens", 0),
    ("code_max_noncode_gap", -1), ("code_max_noncode_gap", 1.5), ("code_max_noncode_gap", False),
    ("code_prose_min_tokens", 0), ("code_min_symbol_frac", -1.0)])
def test_c2_code_detection_values_are_validated(key, value):
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["exempt"][key] = prof("qa")["exempt"][key]  # the shipped value is accepted
    pq.ProseConfig(raw)
    raw["families"]["qa"]["exempt"][key] = value
    with pytest.raises(ValueError, match=key):
        pq.ProseConfig(raw)


def test_c2_code_detection_keys_are_strict_and_required():
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["exempt"]["code_min_run_linez"] = 3
    with pytest.raises(ValueError, match="code_min_run_linez"):
        pq.ProseConfig(raw)
    raw = copy.deepcopy(dict(CFG.raw))
    del raw["base"]["exempt"]["code_min_run_frac"]
    with pytest.raises(ValueError, match="code_min_run_frac"):
        pq.ProseConfig(raw)
    old = copy.deepcopy(dict(CFG.raw))
    old["schema"] = "orrery-prose-quality-v3"
    with pytest.raises(ValueError, match="schema"):
        pq.ProseConfig(old)


def test_c2_shipped_detection_settings():
    for fam in C2_FAMS:
        ex = prof(fam)["exempt"]
        assert ex["indented_code"] and ex["code_runs"], fam
        assert ex["max_exempt_frac"] == 0.7, fam
    for fam in ("web_rule", "books_pd"):
        ex = prof(fam)["exempt"]
        assert not ex["indented_code"] and not ex["code_runs"], fam


# ---- lane C3: block recognisers, run splitting, linear call scanner, licence markers -----------------------------

C3_FAMS = ("wiki", "textbooks", "qa", "papers")


def _c3_sql_multiline(n=40, seed=3, upper=False):
    """Seeded SQL queries written one clause per line (the original F135 layout), separated by blank lines."""
    import random
    rng = random.Random(seed)
    tables = "users orders items invoices payments shipments carts reviews tags posts authors comments".split()
    cols = "id name email status total created_at user_id order_id price qty title body score kind region".split()
    out = []
    for _ in range(n):
        t1, t2 = rng.sample(tables, 2)
        a, b, c, d = rng.sample(cols, 4)
        k = rng.randint(1, 99)
        out.append(NL.join([f"select {t1}.{a}, {t2}.{b}", f"from {t1}", f"join {t2} on {t2}.{c} = {t1}.{c}",
                            f"where {t1}.{d} is not null", f"and {t2}.{a} > {k}", f"order by {t1}.{a}",
                            f"limit {k};"]))
    doc = (NL + NL).join(out)
    return doc.upper() if upper else doc


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("fam", C3_FAMS)
def test_lane_c3_multiline_sql_document_is_code(fam, upper):
    # per-line scoring saw C,W,W,W,W,W,W (one CODE line per statement) and found no run; a 40-query document was
    # KEPT in qa before lane C3
    sql = _c3_sql_multiline(upper=upper)
    sp = pq.split_exempt(sql, prof(fam)["exempt"])
    assert sp.code_chars == len(sql), (sp.code_chars, len(sql))
    res = pq.evaluate_document(sql, fam, CFG)
    assert not res.keep and res.reason == "prose_too_short", res.reason


def test_lane_c3_sql_statement_recogniser_forms():
    ex = prof("qa")["exempt"]
    stmts = [
        ["SELECT u.name, o.total", "FROM users u", "JOIN orders o ON o.user_id = u.id", "WHERE o.total > 100",
         "ORDER BY o.total DESC", "LIMIT 10;"],
        ["select", "    count(*)", "from orders", "where status = 'open'"],
        ["with recent as (", "  select id, total from orders where total > 5", ")", "select id from recent;"],
        ["insert into archive (id, total)", "select id, total", "from orders", "where status = 'closed';"],
        ["update orders", "set status = 'closed'", "where total = 0;"],
        ["delete from sessions", "where expired = 1;"],
        ["create table invoice (", "  id integer primary key,", "  total numeric", ");"],
        # no ";", no operator: column types (create) and a T-SQL variable are the SQL structure
        ["create table invoice (", "  id integer", "  total numeric", ")"],
        ["insert into @t", "select 168, 1, 'open' union", "select 164, 2, 'closed'"],
    ]
    for st in stmts:
        kinds = [pq.code_line_kind(ln, ex) for ln in st]
        pq._mark_sql_statements(st, kinds)
        assert kinds == [pq.CODE] * len(st), (st, kinds)
        if len(st) >= ex["code_min_run_lines"]:  # a statement of three or more lines is a run on its own
            block = NL.join(st)
            doc = prose(8, seed=2) + NL + NL + block + NL + NL + prose(8, seed=3)
            sp = pq.split_exempt(doc, ex)
            assert sp.code_chars == len(block) + 1 and sp.code_spans == 1, (st, sp.code_chars)
    # a statement needs its companion keyword, SQL syntax and an end (";", a blank line or the end of the text); each
    # of these has the other two
    for st in (["select name", "where id = 1;"], ["select t.id, t.name", "from t", "This query returns every row."],
               ["update t", "where a = 1;"]):
        kinds = [pq.code_line_kind(ln, ex) for ln in st]
        pq._mark_sql_statements(st, kinds)
        assert kinds[0] != pq.CODE or pq.code_line_kind(st[0], ex) == pq.CODE, st
        assert pq.CODE not in kinds[1:], (st, kinds)


def test_lane_c3_sql_statement_recogniser_keeps_prose():
    ex = prof("qa")["exempt"]
    for doc in (
            # wrapped sentences that start with SQL keywords
            "select the cells that you want to change" + NL + "from the menu at the top of the page, and" + NL
            + "where it says format choose the style;",
            "Select a color" + NL + "from the list" + NL + "where it fits.",
            # capitalised headings: no SQL syntax, no statement end
            "SELECT BIBLIOGRAPHY" + NL + "FROM ARCHIVES" + NL + "WHERE POSSIBLE",
            "SELECT COMMITTEE" + NL + "ON TRADE, INDUSTRY" + NL + "AND ENERGY;",
            # a capitalised head is a heading, not a keyword ("Select", "From": neither lower nor upper case)
            "Select Committee Reports," + NL + "From Regional Archives," + NL + "Where Available;",
            # verse and a status note
            "With every step" + NL + "from dawn to dusk" + NL + "where rivers run" + NL + "and grasses grow;",
            "update:" + NL + "fixed it, thanks" + NL + "set the flag",
            # commas, bracketed words and an initialism are not SQL structure
            "select, gather" + NL + "from fields, rivers" + NL + "and hills, valleys" + NL + "where rain, snow" + NL
            + "or wind, falls",
            "delete, erase" + NL + "from memory, mind" + NL + "where grief (once) lived",
            "SELECT COMMITTEE ON INTELLIGENCE (1976)" + NL + "FROM SENATE, HOUSE" + NL + "WHERE: WASHINGTON, D.C"):
        lines = doc.split(NL)
        kinds = [pq.code_line_kind(ln, ex) for ln in lines]
        pq._mark_sql_statements(lines, kinds)
        assert pq.CODE not in kinds[1:], doc
        assert pq.split_exempt((doc + NL + NL) * 3, ex).code_chars == 0, doc


def test_lane_c3_json_yaml_makefile_and_minified_blocks_are_code():
    ex = prof("qa")["exempt"]
    blocks = {
        "json": NL.join(["{", '  "name": "orrery",', '  "version": "1.0.0",', '  "dependencies": {',
                         '    "left-pad": "^1.3.0",', '    "flags": [1, 2, true, null]', "  }", "}"]),
        "yaml": NL.join(["version: 2", "services:", "  web:", "    image: nginx", "    ports:", '      - "80:80"',
                         "  db:", "    image: postgres"]),
        "yaml_ci": NL.join(["name: build", "on: push", "jobs:", "  test:", "    runs-on: ubuntu-latest", "    steps:",
                            "      - uses: actions/checkout", "        with:", "          depth: 1",
                            "      - run: make test"]),
        "makefile": NL.join(["CC=gcc", "CFLAGS=-O2 -Wall", "all: main.o util.o",
                             "\t$(CC) $(CFLAGS) -o app main.o util.o", "clean:", "\trm -f *.o app"]),
        "minified": "function a(b){var c=0;for(var d=0;d<b.length;d++){c+=b[d]}return c}var e=a([1,2,3]);"
                    + "if(e>5){console.log('big')}else{console.log('small')}" * 6,
    }
    for name, block in blocks.items():
        doc = prose(8, seed=5) + NL + NL + block + NL + NL + prose(8, seed=6)
        sp = pq.split_exempt(doc, ex)
        assert sp.code_chars == len(block) + 1, (name, sp.code_chars, len(block) + 1)  # the block and one newline
        assert sp.code_spans == 1, name
        off = pq.split_exempt(doc, prof("web_rule")["exempt"])
        assert off.code_chars == 0, name  # web_rule and books_pd detect nothing


def test_lane_c3_json_blocks_need_three_lines():
    assert pq._JSON_MIN_LINES == 3
    two = ['{"a": 1,', '"b": 2}']
    three = ['{"a": 1,', '"b": 2,', '"c": 3}']
    kinds = [pq.PROSE] * 2
    pq._mark_json_blocks(two, kinds)
    assert kinds == [pq.PROSE] * 2  # a two-line block is left to per-line scoring
    kinds = [pq.PROSE] * 3
    pq._mark_json_blocks(three, kinds)
    assert kinds == [pq.CODE] * 3


def test_lane_c3_yaml_needs_configuration_syntax():
    # the same outline becomes YAML once one line has configuration syntax (a snake_case key, a quoted string, a
    # boolean, a version, a path, a camelCase key, a template)
    base = ["server:", "  host: localhost", "  port: 8080", "database:", "  user: admin"]
    kinds = [pq.PROSE] * len(base)
    pq._mark_yaml_blocks(base, kinds)
    assert kinds == [pq.PROSE] * len(base)
    for line in ("  max_conn: 10", '  name: "main"', "  debug: true", "  version: 1.2.0", "  root: srv/data",
                 "  apiVersion: v1", "  root: <%= storage_root %>"):
        lines = base + [line]
        kinds = [pq.PROSE] * len(lines)
        pq._mark_yaml_blocks(lines, kinds)
        assert kinds == [pq.CODE] * len(lines), line
    # configuration syntax does not replace the structural rules: flat key lists (no nesting), fewer than three keys
    # and sentence values are still left alone
    for lines in (["name: my_app", "version: 1.2.0", "debug: true", "port: 8080"],
                  ["pros:", '- "cheap"', '- "fast"', "cons:", '- "slow"'],
                  ["notes:", "  first_note: The town grew.", "  second: It burned down.", "other:", "  x: 1"]):
        kinds = [pq.PROSE] * len(lines)
        pq._mark_yaml_blocks(lines, kinds)
        assert kinds == [pq.PROSE] * len(lines), lines


def test_lane_c3_block_recognisers_keep_prose_lists_and_notes():
    ex = prof("qa")["exempt"]
    docs = {
        "notes": "Note: the bridge was closed in winter." + NL + "Warning: the river floods in spring." + NL
                 + "Tip: take the lower path." + NL + "See also: the old mill.",
        "infobox": NL.join(["Name: John Smith", "Born: 1901", "Occupation: Farmer", "Spouse: Mary Smith"]),
        "flat_lower": NL.join(["name: john", "born: 1901", "occupation: farmer", "children: 3"]),
        "pros_cons": NL.join(["pros:", "- cheap", "- fast", "cons:", "- slow", "- loud"]),
        "bullets": NL.join(["- apples", "- pears", "- bread", "- milk"]),
        "nested_bullets": NL.join(["- fruit", "  - apples", "  - pears", "- bread", "  - rye"]),
        "address": NL.join(["address:", "  street: 1 Main St", "  city: Springfield", "  zip: 12345"]),
        "sentences": NL.join(["config:", "  first: The town grew around the mill.", "  second: It burned down.",
                              "  third: It was rebuilt."]),
        "nested_sentences": NL.join(["notes:", "  first:", "    text: The town grew.", "  second:",
                                     "    text: It burned down."]),
        "recipe_tabs": NL.join(["Ingredients:", "\t2 cups flour", "\t1 cup sugar", "\t3 eggs"]),
        "steps_tabs": NL.join(["Method:", "\tMix the flour and the sugar.", "\tAdd the eggs one by one."]),
        "chapter_tabs": NL.join(["Chapter one:", "\tThe beginning of the story.", "\tA dark night."]),
        "tab_comments": NL.join(["Contents:", "\t# part one", "\t# part two"]),
        "quoted_lines": NL.join(["{", '"Come here," he said.', '"No," she said.', "}"]),
        "brackets_no_key": NL.join(["[", '"To be or not to be",', '"that is the question"', "]"]),
        "citations": NL.join(["[1]", "[2]", "[3]", "[4]"]),
        "long_prose_line": ("The town (founded 1820) grew; its mills (three) ran day and night; the river gave "
                            "power; ") * 4,
        "wiki_template": "{{Infobox settlement|name=Foo|population=1234|area=12|elevation=100|website=x}}" * 3,
        # a long line dense in "{};" with ordinary word spacing: set notation, not a bundle
        "set_notation": "Each set {a, b} is closed; " * 10,
        # a long line dense in "();" but with ordinary word spacing (more than 200 characters)
        "enumeration": "The kit holds " + " ".join(f"({r}) a {w};" for r, w in zip(
            "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi".split(),
            "hammer handsaw file drill chisel plane ruler clamp vice brace level punch mallet square gauge awl"
            .split())),
        # a sentence ending in a colon before tab-indented code is an introduction, not a Makefile rule
        "intro_tab_code": NL.join(["Here is the fix:", "\tx = foo(y);", "\tz = bar(x);"]),
        # nested lower-case outlines: YAML structure, but no configuration syntax on any line
        "pros_outline": NL.join(["pros:", "  price: cheap for what you get", "  size: fits in a pocket", "cons:",
                                 "  battery: dies after a day"]),
        "terms_outline": NL.join(["terms:", "  river: a large natural stream of water", "  brook: a small stream",
                                  "places:", "  ford: a shallow place in a river"]),
        "recipe_outline": NL.join(["ingredients:", "  flour: 2 cups", "  sugar: 1 cup", "method:", "  bake: 30 minutes",
                                   "  cool: overnight"]),
        "schedule_outline": NL.join(["monday:", "  open: 9:00", "  close: 17:00", "tuesday:", "  open: 9:00"]),
        # chemical notation: dense in "();=" with few spaces, but no braces
        "smiles": "SMILES=CC(C)CC1=CC=C(C=C1)C(C)C(=O)O;InChI=1S/C13H18O2/c1-9(2)8-11-4-6-12(7-5-11)10(3)13(14)15"
                  "/h4-7,9-10H,8H2,1-3H3,(H,14,15);Formula=C13H18O2;Mass=206.28;Ring=(C1=CC=CC=C1);Chain=(CC(C)C)"
                  ";Cas=15687-27-1;Index=3672;Key=HEFNNWSXXWATRW",
    }
    for name, d in docs.items():
        lines = d.split(NL)
        kinds = [pq.code_line_kind(ln, ex) for ln in lines]
        before = list(kinds)
        for mark in (pq._mark_sql_statements, pq._mark_json_blocks, pq._mark_yaml_blocks, pq._mark_makefile_rules):
            mark(lines, kinds)
        assert kinds == before, (name, before, kinds)  # no recogniser fires
        assert not any(pq._is_minified(ln.strip()) for ln in lines), name
        assert pq.split_exempt(prose(6, seed=8) + NL + NL + d + NL + NL + prose(6, seed=9), ex).code_chars == 0, name


def test_lane_c3_long_run_of_weak_lines_splits_the_run():
    ex = prof("textbooks")["exempt"]
    code = ["x = foo(y);", "total = compute(a, b);", "result.append(total);", "if (x == y) {", "printf(\"%d\", x);"]
    weak = ["}", "// done here", "}", "# next", "}", "-- note", "}", "end", "}", "// more", "}", "// tail"]
    assert [pq.code_line_kind(ln, ex) for ln in code] == [pq.CODE] * 5
    assert {pq.code_line_kind(ln, ex) for ln in weak} == {pq.WEAK}
    # 5 CODE, 12 WEAK, 1 CODE: the whole run is diluted (6 of 18), so it is cut at the gap and the first part stands
    doc = NL.join(code + weak + ["z = bar(q);"])
    sp = pq.split_exempt(doc, ex)
    assert sp.code_chars == len(NL.join(code)) + 1 and sp.code_spans == 1, sp
    # a run that passes as a whole is never cut: 5 CODE, 4 WEAK, 1 CODE is removed in one piece
    doc4 = NL.join(code + weak[:4] + ["z = bar(q);"])
    assert pq.split_exempt(doc4, ex).code_chars == len(doc4)
    # 5 CODE, 7 WEAK, 1 CODE fails as a whole (6 of 13) and the gap of 7 is over the limit of 6
    assert ex["code_max_noncode_gap"] == 6
    doc7 = NL.join(code + weak[:7] + ["z = bar(q);"])
    assert pq.split_exempt(doc7, ex).code_chars == len(NL.join(code)) + 1
    # the limit is exact on a failing run too: 3 CODE, 6 WEAK, 1 CODE (4 of 10) is not cut at a gap of 6 (nothing is
    # removed), while 3 CODE, 7 WEAK, 1 CODE is cut and its first part stands
    doc3_6 = NL.join(code[:3] + weak[:6] + ["z = bar(q);"])
    assert pq.split_exempt(doc3_6, ex).code_chars == 0
    doc3_7 = NL.join(code[:3] + weak[:7] + ["z = bar(q);"])
    assert pq.split_exempt(doc3_7, ex).code_chars == len(NL.join(code[:3])) + 1
    # the limit is a setting: with 20 the diluted run is one piece again and nothing is removed
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["textbooks"]["exempt"]["code_max_noncode_gap"] = 20
    assert pq.split_exempt(doc, pq.ProseConfig(raw).profile("textbooks")["exempt"]).code_chars == 0
    # blank lines count toward the gap too: 3 CODE, then WEAK and blank lines alternating (5 WEAK, so 4 of 9 is
    # CODE and the whole fails), then 1 CODE
    alt = NL.join(code[:3] + ["}", ""] * 5 + ["z = bar(q);"])
    assert pq.split_exempt(alt, ex).code_chars == len(NL.join(code[:3])) + 1


def test_lane_c3_blank_gap_limit_is_exact():
    # code_max_blank_gap 1: one blank line keeps a run together, two blank lines end it
    ex = prof("qa")["exempt"]
    assert ex["code_max_blank_gap"] == 1
    part = NL.join(["x = foo(y);", "total = compute(a, b);", "result.append(total);"])
    one = part + NL + NL + part
    two = part + NL + NL + NL + part
    assert pq.split_exempt(one, ex).code_spans == 1
    sp = pq.split_exempt(two, ex)
    assert sp.code_spans == 2 and sp.prose.strip() == "" and sp.code_chars == 2 * len(part) + 1, sp


def test_lane_c3_run_fraction_floor_is_enforced():
    # 3 CODE lines among 8 non-blank lines (0.375 < code_min_run_frac 0.5), no gap over the split limit: no span
    ex = prof("qa")["exempt"]
    lines = ["x = foo(y);", "}", "}", "total = compute(a, b);", "}", "// next", "}", "result.append(total);"]
    kinds = [pq.code_line_kind(ln, ex) for ln in lines]
    assert kinds.count(pq.CODE) == 3 and kinds.count(pq.WEAK) == 5, kinds
    assert ex["code_min_run_frac"] == 0.5 and ex["code_min_run_lines"] == 3
    assert pq.split_exempt(NL.join(lines), ex).code_chars == 0


def test_lane_c3_string_literals_and_comments_do_not_make_code_prose():
    ex = prof("qa")["exempt"]
    for ln in ['x = compute("the value that we have to check at the end of it")',
               "total = sum(values)  # add up all of the values that we have in the list",
               "msg = format_error('it was not the one that they asked for at the time')"]:
        assert pq.code_line_kind(ln, ex) == pq.CODE, ln
    # without code syntax the stop-word test reads the raw tokens: the literal dilutes the stop words (2 of 14), so
    # this SQL clause line stays WEAK although its tokens outside the literal are half stop words
    ln = 'where "alpha beta gamma delta epsilon zeta eta theta iota kappa" at the end'
    assert pq.code_line_kind(ln, ex) == pq.WEAK, ln


def test_lane_c3_indented_code_without_code_runs():
    raw = copy.deepcopy(dict(CFG.raw))
    raw["families"]["qa"]["exempt"]["code_runs"] = False
    ex = pq.ProseConfig(raw).profile("qa")["exempt"]
    assert ex["indented_code"] and not ex["code_runs"]
    body = NL.join(["x = foo(y);", "total = compute(a, b);", "result.append(total);"])
    indented = NL.join("    " + ln for ln in body.split(NL))
    intro = "Here is the loop that I wrote for the report, and it does not work:"
    sp = pq.split_exempt(intro + NL + NL + indented + NL, ex)
    assert sp.code_chars == len(indented) + 1 and sp.code_spans == 1  # the indented block is removed
    assert pq.split_exempt(intro + NL + NL + body + NL, ex).code_chars == 0  # unindented code runs are not
    assert pq.split_exempt(intro + NL + NL + body + NL, prof("qa")["exempt"]).code_chars > 0


# The C2 call expression, kept here as the oracle of the linear scanner (it backtracked on long dotted runs).
_C2_CALL = __import__("re").compile(
    r"\b(?!(?:sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|arcsin|arccos|arctan|log|ln|lg|exp|max|min|det"
    r"|arg|deg|gcd|lcm|mod|var|cov|corr|sup|inf|lim|dim|ker|tr|rank|Pr|E|P|Var|Cov)\()"
    r"(?=[\w.]{0,80}[a-z_])[A-Za-z_][\w.]*[A-Za-z_]\((?!s\))(?=[\w\"'\[\]()*&@:$-]|\s*\))")


def test_lane_c3_call_scanner_matches_the_c2_expression():
    import random
    fixed = ["os.path.join(a, b)", "sin(x) + np.sin(x)", "word(s) and Sens(%)", "BA(Hons) HD95(mm) Sc22.3(5)",
             "f(x) g (y) foo( ) foo()", "a.b.c.d(e) x._y(1) __init__(self)", "Var(X) var(x) cov(a,b) E(x) P(A)",
             "A" * 90 + "a(" + "x)", "a" + "B" * 85 + "(x)", "é.foo(x) 9abc(x) ab9(x) _x(y)", "a." * 250 + "a(x)",
             "max(a, b).min(c) log10(x) ln(y)", "x(\"s\") y('t') z([1]) w(*a) v(&p) u(@d) t(:k) s($x) r(-1)"]
    for s in fixed:
        assert pq._count_calls(s) == len(_C2_CALL.findall(s)), s
    rng = random.Random(11)
    alphabet = list("aAbZ_.(0)s9 é\"'[]*&@:$-x\t") + ["sin", "log", "Var", "E", "os.path.join", "a" * 85, "."]
    for _ in range(4000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        assert pq._count_calls(s) == len(_C2_CALL.findall(s)), s
    assert not hasattr(pq, "_CALL")


def test_lane_c3_long_dotted_lines_are_scored_in_linear_time():
    import time
    ex = prof("textbooks")["exempt"]
    doc = NL.join(["a." * 250] * 4000)  # the C2 expression needed about 4.5 s for these lines
    t0 = time.perf_counter()
    pq.split_exempt(doc, ex)
    assert time.perf_counter() - t0 < 2.0


def test_lane_c3_sql_evidence_is_linear_on_long_word_runs():
    import time
    ex = prof("qa")["exempt"]
    hexrun = "0x" + "a1b2c3d4" * 7500  # 60k word characters with no dot: d94f67f took about 6 s here
    doc = NL.join(["How do I store a blob in this table?", "", "insert into blobs", "values (" + hexrun + ")", ""])
    words = NL.join(["select " + "a" * 40000, "from t", ""])  # one 40k identifier: ~3.5 s at d94f67f
    t0 = time.perf_counter()
    pq.split_exempt(doc, ex)
    pq.split_exempt(words, ex)
    assert time.perf_counter() - t0 < 1.0
    assert pq._SQL_EVIDENCE.search("select u.id from users u") is not None  # a dotted name still counts
    assert pq._SQL_EVIDENCE.search("count(x)") is not None


def test_lane_c3_fixture_has_no_copied_stdlib_text():
    src = _c2_stdlib_source()
    assert 150 <= len(src.splitlines()) <= 220
    assert "Python Software Foundation" not in src and "textwrap" not in src


@pytest.mark.parametrize("name,target", [
    ("General Public License v3", "MIT"), ("Lesser General Public License", "MIT"),
    ("CeCILL Free Software License Agreement 2.1", "MIT"), ("Open Software License 3.0", "MIT"),
    ("OSL 3.0 Terms", "MIT"), ("Common Development and Distribution License", "MIT"), ("CDDL Terms", "MIT"),
    ("Reciprocal Public License 1.5", "MIT"), ("RPL Terms", "MIT"), ("Microsoft Reciprocal License", "MIT"),
    ("MS-RL Terms", "MIT"), ("Sleepycat License", "MIT"), ("Copyleft Free Licence", "MIT"), ("GPLv3 Terms", "MIT"),
    ("Personal Use Only Licence", "MIT"), ("Academic Research Only License", "MIT"),
    ("Research Use Only Terms", "MIT"),
    # "GNU" glued to an id (the classifier reads these as unknown, so only the floor refuses them)
    ("GNUFDL", "MIT"), ("GNUFDL 1.3", "MIT"), ("XGNUGPL", "MIT"), ("TheGNUGPLv3", "MIT"), ("ProjectGNUGPL", "MIT"),
    ("GNULGPL Terms", "MIT"), ("GNUAGPL Terms", "MIT"), ("GNUFDL", "CC-BY-4.0"),
    ("MS_RL Terms", "MIT"), ("GPLv2orlater", "MIT"), ("GPLv2only License", "MIT"), ("LGPLv2.1plus Terms", "MIT"),
    ("TheGNULesserGPL", "MIT"), ("ProjectGNUGeneralPublic", "MIT"), ("XLGPLv3", "MIT"), ("XAGPL", "MIT")])
def test_lane_c3_long_names_with_new_copyleft_or_restrictive_markers_are_refused(name, target):
    raw = _policy_raw()
    raw["long_names"][name] = target
    with pytest.raises(ValueError, match="long_names"):
        LicencePolicyV5(raw)


@pytest.mark.parametrize("name,target", [
    ("Non-Commercial Terms", "MIT"), ("NonCommercial Terms", "MIT"), ("Non Commercial Terms", "MIT"),
    ("Not For Commercial Use", "MIT"), ("Example Terms (ND)", "MIT"), ("Example Terms (NC)", "MIT"),
    ("Eclipse Distribution License 1.0", "BSD-3-Clause")])
def test_lane_c3_restrictive_and_eclipse_long_names_stay_refused(name, target):
    # "Example Terms (ND)" classifies as unknown (trailing tokens), so only the NC/ND floor refuses it; the Eclipse
    # Distribution License needs an explicit allow in licence_v5 ("eclipse" is a copyleft marker)
    raw = _policy_raw()
    raw["long_names"][name] = target
    with pytest.raises(ValueError, match="long_names"):
        LicencePolicyV5(raw)


@pytest.mark.parametrize("name,target", [
    ("Magnus Permissive License", "MIT"), ("Gnuplot Permissive Terms", "MIT"), ("Oslo Permissive License", "MIT"),
    ("Sleepycat License", "GPL-3.0"), ("General Public License v3", "GPL-3.0"),
    ("Personal Use Only Licence", "CC-BY-NC-4.0"),
    # a word that ends in a marker holds no marker either ("Vosl", "Bagnu")
    ("Vosl Permissive License", "MIT"), ("Bagnu Permissive License", "MIT"),
    # a glued GFDL name may still map to a GFDL id
    ("GNUFDL", "GFDL-1.3"), ("XGNUGPL", "GPL-3.0")])
def test_lane_c3_long_names_with_words_containing_markers_or_matching_targets_are_accepted(name, target):
    # "gnu" and the short ids are whole-word markers: "Magnus" and "Gnuplot" hold no "GNU"
    raw = _policy_raw()
    raw["long_names"][name] = target
    LicencePolicyV5(raw)


def test_lane_c3_licence_markers_change_no_classification():
    import v5.licence_v5 as lv
    assert lv.NORMALIZER_VERSION == "9"
    LicencePolicyV5.load()  # the shipped policy still validates
    for raw, cls in [("General Public License", "unknown"), ("Magnus Permissive License", "unknown"),
                     ("Personal Use Only", "unknown"), ("Sleepycat", "unknown"), ("Copyleft", "copyleft"),
                     ("CDDL-1.0", "copyleft"), ("OSL-3.0", "copyleft"), ("MIT", "permissive")]:
        assert normalize_licence(raw, "text") == cls, raw


# ---------------------------------------------------------------------------------------------------------------
# E4 cycle 3: the per-term structure (``LicenceDecision.terms``) the NOTICE compiler reads instead of re-parsing labels
# ---------------------------------------------------------------------------------------------------------------
_BYSA4 = "https://creativecommons.org/licenses/by-sa/4.0/"
_BY4 = "https://creativecommons.org/licenses/by/4.0/"
_TERM_LABELS = [
    "mit", "MIT", "Apache-2.0", "apache-2.0 with llvm-exception", "BSD-3-Clause", "isc", "gpl-3.0", "GPL-2.0-or-later",
    "cc-by-4.0", "CC-BY-SA-3.0", "cc-by", "ccby", "CCBY", "cc-by-sa", "gfdl", "gfdl-1.3", "GFDL-1.2-or-later",
    "GFDL-1.3-invariants-only", "odc-by", "odc-by-1.0", "cc0-1.0", "Public Domain", "public-domain-us", "pddl",
    "unlicense", "cc-pdm-1.0", "CC-BY-NC-4.0", "proprietary", "", _BYSA4, _BY4,
    "https://creativecommons.org/licenses/by/4.0/legalcode.de", "http://www.creativecommons.org/licenses/by_sa/3.0/deed.en",
    "https://creativecommons.org/publicdomain/zero/1.0/", "https://creativecommons.org/licenses/by-nc-nd/4.0/",
    f"Creative Commons - Attribution Share-Alike - {_BYSA4}", f"Creative Commons - Attribution - {_BY4}",
    f"gfdl-1.3 {_BYSA4}", f"odc-by-1.0 {_BY4}", f"cc-by-sa-3.0 {_BYSA4}", f"cc by 4.0 {_BY4}", f"MIT {_BY4}",
    "Public Domain https://creativecommons.org/publicdomain/zero/1.0/", "MIT AND cc-by-sa-4.0", "mit AND MIT",
    "cc-by-4.0 AND ccby", f"ccby AND {_BY4}", "MIT, CC-BY-4.0", "MIT; GFDL-1.3", "(mit AND cc-by-4.0) OR gpl-3.0",
    "mit OR cc-by-sa-4.0", f"MIT OR {_BYSA4}", f"cc0-1.0 OR {_BYSA4}", f"{_BYSA4} OR cc-by-4.0",
    "mit OR https://creativecommons.org/licenses/by-nc/4.0/", "MIT OR https://www.gnu.org/licenses/gpl-3.0.html",
    "LicenseRef-scancode-gpl-2.0", "GNU Free Documentation License v1.3 or later AND MIT", "Apache-2.0 OR MIT"]


@pytest.mark.parametrize("kind", ["text", "code"])
@pytest.mark.parametrize("raw", _TERM_LABELS)
def test_terms_match_decision(raw, kind):
    """Every admitted decision is explained by its terms: non-empty, their classes are exactly the obligations, every
    one is an allow class and the worst is the decision's class. ``parse_licence`` and ``decide`` carry the same terms."""
    import v5.licence_v5 as lv
    lp = LicencePolicyV5.load()
    d = lp.decide(raw, kind)
    assert d.terms == lv.parse_licence(raw, kind).terms
    assert all(isinstance(t, lv.LicenceTerm) for t in d.terms)
    if d.decision != "allow":
        return
    classes = {t.cls for t in d.terms}
    allow = {c for c, e in lp.raw["classes"].items() if e["decision"] == "allow"}
    assert d.terms and classes == set(d.obligations) and classes <= allow, (raw, kind, d)
    assert max(classes, key=lv._ORDER.index) == d.cls
    assert len({(t.licence_id.lower() or t.text, t.exception, t.cls) for t in d.terms}) == len(d.terms)  # distinct


_GOLDEN = [
    # (label, kind, [(text, cls, family, licence_id, exception, url), ...])
    (f"gfdl-1.3 {_BYSA4}", "text", [(_BYSA4, "share_alike_text", "cc-by-sa", "CC-BY-SA-4.0", "", _BYSA4),
                                    ("gfdl 1.3", "share_alike_text", "gfdl", "GFDL-1.3", "", "")]),
    (f"odc-by-1.0 {_BY4}", "text", [(_BY4, "attribution", "cc-by", "CC-BY-4.0", "", _BY4),
                                   ("odc by 1.0", "attribution", "odc-by", "ODC-By-1.0", "", "")]),
    (f"Creative Commons - Attribution Share-Alike - {_BYSA4}", "text",
     [(_BYSA4, "share_alike_text", "cc-by-sa", "CC-BY-SA-4.0", "", _BYSA4)]),
    ("http://www.creativecommons.org/licenses/by_sa/3.0/deed.en", "text",
     [("http://www.creativecommons.org/licenses/by_sa/3.0/deed.en", "share_alike_text", "cc-by-sa", "CC-BY-SA-3.0", "",
       "https://creativecommons.org/licenses/by-sa/3.0/")]),
    (f"cc by 4.0 {_BY4}", "text", [(_BY4, "attribution", "cc-by", "CC-BY-4.0", "", _BY4)]),
    (f"MIT {_BY4}", "text", [(_BY4, "attribution", "cc-by", "CC-BY-4.0", "", _BY4),
                             ("mit", "permissive", "mit", "MIT", "", "")]),
    (f"MIT OR {_BYSA4}", "text", [("mit", "permissive", "mit", "MIT", "", "")]),
    (f"{_BYSA4} OR cc-by-4.0", "text", [("cc-by-4.0", "attribution", "cc-by", "CC-BY-4.0", "", "")]),
    (f"cc0-1.0 OR {_BYSA4}", "text", [("cc0-1.0", "public_domain", "public-domain", "CC0-1.0", "", "")]),
    ("MIT AND cc-by-sa-4.0", "text", [("mit", "permissive", "mit", "MIT", "", ""),
                                      ("cc-by-sa-4.0", "share_alike_text", "cc-by-sa", "CC-BY-SA-4.0", "", "")]),
    ("mit AND MIT", "code", [("mit", "permissive", "mit", "MIT", "", "")]),
    ("cc-by-4.0 AND ccby", "text", [("cc-by-4.0", "attribution", "cc-by", "CC-BY-4.0", "", ""),
                                    ("ccby", "attribution", "cc-by", "", "", "")]),
    ("CCBY", "text", [("ccby", "attribution", "cc-by", "", "", "")]),
    ("gfdl", "text", [("gfdl", "share_alike_text", "gfdl", "", "", "")]),  # alias tag: family only, no version
    ("odc-by", "text", [("odc-by", "attribution", "odc-by", "", "", "")]),
    ("GFDL-1.3-or-later", "text", [("gfdl-1.3-or-later", "share_alike_text", "gfdl", "GFDL-1.3-or-later", "", "")]),
    ("GFDL-1.3-invariants-only", "text",
     [("gfdl-1.3-invariants-only", "share_alike_text", "gfdl", "GFDL-1.3-invariants-only", "", "")]),
    ("GNU Free Documentation License v1.3 or later AND MIT", "text",
     [("gfdl-1.3-or-later", "share_alike_text", "gfdl", "GFDL-1.3-or-later", "", ""),
      ("mit", "permissive", "mit", "MIT", "", "")]),
    ("apache-2.0 with llvm-exception", "code",
     [("apache-2.0", "permissive", "apache-2.0", "Apache-2.0", "LLVM-exception", "")]),
    ("Public Domain", "text", [("public domain", "public_domain", "public-domain", "", "", "")]),
    ("unlicense", "code", [("unlicense", "public_domain", "public-domain", "Unlicense", "", "")]),
    ("pddl", "text", [("pddl", "public_domain", "public-domain", "PDDL-1.0", "", "")]),
    ("cc-pdm-1.0", "text", [("cc-pdm-1.0", "public_domain", "public-domain", "CC-PDM-1.0", "", "")]),
    ("https://creativecommons.org/publicdomain/zero/1.0/", "text",
     [("https://creativecommons.org/publicdomain/zero/1.0/", "public_domain", "public-domain", "CC0-1.0", "",
       "https://creativecommons.org/publicdomain/zero/1.0/")]),
    # not admitted: an OR that elects nothing carries every alternative's terms; refused classes have no family
    ("mit OR https://creativecommons.org/licenses/by-nc/4.0/", "text",
     [("mit", "permissive", "mit", "MIT", "", ""),
      ("https://creativecommons.org/licenses/by-nc/4.0/", "restricted_nc_nd", "", "", "",
       "https://creativecommons.org/licenses/by-nc/4.0/")]),
    ("gpl-3.0", "code", [("gpl-3.0", "copyleft", "", "", "", "")]),
    ("", "text", []),
]


@pytest.mark.parametrize("raw,kind,want", _GOLDEN)
def test_terms_golden(raw, kind, want):
    assert [tuple(t) for t in LicencePolicyV5.load().decide(raw, kind).terms] == want


def test_terms_change_no_classification_and_keep_the_normalizer_version():
    """The per-term structure is read-only metadata: the normalizer version and the policy hash are unchanged, and the
    first six decision fields are the ones the classifier gave before ``terms`` existed (pinned by the tests above)."""
    import v5.licence_v5 as lv
    assert lv.NORMALIZER_VERSION == "9"
    lp = LicencePolicyV5.load()
    assert lp.raw["normalizer_version"] == "9"
    assert lv.LicenceDecision._fields == ("cls", "decision", "attribution_required", "canonical", "elected",
                                          "obligations", "terms")
    assert lv.LicenceParse._fields == ("cls", "elected", "obligations", "terms")
    assert lv.LicenceTerm._fields == ("text", "cls", "family", "licence_id", "exception", "url")


# ---------------------------------------------------------------------------------------------------------------
# E4 cycle 4: read-only shared rules, the decide cache
# ---------------------------------------------------------------------------------------------------------------
def test_shared_rules_maps_are_read_only():
    import v5.licence_v5 as lv
    for rules in (lv._default_rules(), LicencePolicyV5.load()._rules):
        for m in (rules.exceptions, rules.permissive, rules.long_map, rules.aliases):
            with pytest.raises(TypeError):
                m["mit"] = "GPL-3.0"  # type: ignore[index]
        assert rules.permissive["mit"] == "MIT" and "mit" in rules.permissive


def test_decide_cache_is_bounded_exact_and_never_keeps_a_failure(monkeypatch):
    import pickle
    import v5.licence_v5 as lv
    lp = LicencePolicyV5.load()
    a, b = lp.decide("MIT", "code"), lp.decide("MIT", "code")
    assert a is b and a.cls == "permissive"  # served from the cache
    assert lp.decide("MIT", "text") is not a and lp.decide(None) == lp.decide("")
    assert lp._cached.cache_info().maxsize == lv.DECIDE_CACHE_SIZE
    long = "MIT" + " " * lv.DECIDE_CACHE_MAX_CHARS
    hits = lp._cached.cache_info().currsize
    assert lp.decide(long).cls == "permissive" and lp._cached.cache_info().currsize == hits  # long strings: not kept
    odd = ["MIT"]  # not a string (unhashable): decided like before, never cached, never raises
    assert lp.decide(odd) == lp._decide_strict(odd, "text") and lp._cached.cache_info().currsize == hits

    def boom(*a, **k):
        raise RuntimeError("parser bug")

    monkeypatch.setattr(lv, "_parse", boom)
    assert lp.decide("Apache-2.0", "code").cls == "unknown"  # a failure gives unknown...
    monkeypatch.undo()
    assert lp.decide("Apache-2.0", "code").cls == "permissive"  # ...and is not kept
    # in-process round trip of our own object (no untrusted data): pickle / copy rebuild from raw, fresh cache
    other = pickle.loads(pickle.dumps(lp))
    assert other.decide("MIT", "code") == a and other._cached is not lp._cached
    assert copy.deepcopy(lp).decide("cc-by-4.0").cls == "attribution"
