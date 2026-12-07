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
    assert pq.english_check("Hi there", e)[1] == "unjudged"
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


def test_qa_indented_code_exempt_but_not_in_wiki():
    block = "\n".join(f"    for i in range({i}): print(i, i * i, i ** 3, '#' * i)" for i in range(30))
    post = "The answer is to loop over the range and print the values, as the example shows for the case.\n\n" + block + "\n"
    assert pq.evaluate_document(post, "qa", CFG).keep
    p_wiki = prof("wiki")
    prose_only, removed = pq.split_exempt(post, p_wiki["exempt"])
    assert removed == 0
    _, removed_qa = pq.split_exempt(post, prof("qa")["exempt"])
    assert removed_qa > 0


def test_papers_math_exempt():
    math = "\n".join(f"$$ \\sum_{{i={i}}}^{{n}} x_i^2 \\# \\ldots = y_{i} $$" for i in range(40))
    doc = prose(25) + "\n\n" + math
    assert pq.evaluate_document(doc, "papers", CFG).keep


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


def test_b3_fineweb_runs_on_raw_text():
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
    post = ("Try groupby then sum, reset index afterwards, done quickly now." + chr(10) + "```python" + chr(10)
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
