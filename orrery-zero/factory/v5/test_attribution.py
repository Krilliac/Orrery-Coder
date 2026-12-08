"""Offline tests for the v5 NOTICE compiler (real shard_writer generations in tmp dirs, no network)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v5 import attribution as at  # noqa: E402
from v5 import shard_writer as sw  # noqa: E402
from orrery import formats  # noqa: E402

GATE = "b" * 64
SA = "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"
BY = "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"
WIKI = {"name": "wiki_src", "dataset_id": "org/wiki", "revision": "a" * 40, "licence": None,
        "licence_field": "metadata.license", "licence_url": "https://huggingface.co/datasets/org/wiki",
        "attribution_text": "Text from Wikimedia projects, (c) the individual contributors."}
PD = {"name": "pd_src", "dataset_id": "org/pd", "revision": "b" * 40, "licence": None, "licence_field": "l",
      "licence_url": None, "attribution_text": ""}
FIXED = {"name": "fixed_src", "dataset_id": "org/fixed", "revision": "c" * 40, "licence": "cc-by-4.0",
         "licence_url": "https://creativecommons.org/licenses/by/4.0/", "attribution_text": "Fixed Data authors."}


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    monkeypatch.setattr(sw, "_free_bytes", lambda _p: 1 << 50)


@pytest.fixture(scope="module")
def sep_tok(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tok_sep_attr")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, min_frequency=2, special_tokens=list(formats.SPECIAL_TOKENS),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([f"def f{i}(x):\n    return x + {i}\n" for i in range(200)], trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    tok.save(str(d / "tokenizer.json"))
    PreTrainedTokenizerFast(tokenizer_file=str(d / "tokenizer.json"), bos_token="<bos>", eos_token="<eos>",
                            pad_token="<pad>", unk_token="<unk>", clean_up_tokenization_spaces=False).save_pretrained(d)
    return d, PreTrainedTokenizerFast.from_pretrained(str(d), local_files_only=True)


def _make(root: Path, sep_tok, family: str, source: dict, licence: str, n: int = 40, url: bool = True,
          prefix: str = "d") -> Path:
    tok_dir, tok = sep_tok
    docs = [{"doc_id": f"{prefix}/{i}", "text": f"Document {i} of {source['name']}: the quick brown fox {i}.\n",
             "source_id": source["name"], "licence": licence[i % len(licence)] if isinstance(licence, list) else licence,
             "family": family,
             "url": f"https://example.org/{prefix}/{i}" if url else None,
             "path": f"pkg/{prefix}_{i}.py" if family == sw.CODE_FAMILY else None} for i in range(n)]
    fam = root / family
    with sw.FamilyShardWriter(fam, tok, tok_dir, family, sources=[source], gate_config_sha256=GATE, shard_tokens=400,
                              val_frac=0.2, sft_reserve_pct=0) as w:
        bodies = sw.encode_bodies(tok, family, [(d["path"], d["text"]) for d in docs])
        for b, d in zip(bodies, docs):
            w.add_document(b, d)
        w.close()
    return fam


def _empty_registry(tmp_path: Path) -> Path:
    d = tmp_path / "registry"
    d.mkdir(exist_ok=True)
    return d


def _compile(paths, tmp_path, **kw):
    kw.setdefault("sources_dir", _empty_registry(tmp_path))
    return at.compile_attribution(paths, **kw)


def _tamper(gen: Path, column: str, fn) -> None:
    """Rewrite one doc_meta column in every sidecar and keep the manifest's sha256 consistent (so only the data lies)."""
    man = json.loads((gen / "manifest.json").read_text())
    for info in [man["shards"]["val"], *man["shards"]["train_shards"]]:
        path = gen / info["doc_meta"]["filename"]
        t = pq.read_table(path)
        idx = t.schema.get_field_index(column)
        t = t.set_column(idx, column, pa.array([fn(v) for v in t[column].to_pylist()], type=pa.string()))
        pq.write_table(t, path)
        info["doc_meta"]["sha256"] = sw._file_sha256(path)
    (gen / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True))


@pytest.fixture()
def release(tmp_path, sep_tok):
    root = tmp_path / "families"
    _make(root, sep_tok, "wiki", WIKI, SA, prefix="w")
    _make(root, sep_tok, "books_pd", PD, "Public Domain", url=False, prefix="b")
    _make(root, sep_tok, "web_rule", FIXED, "cc-by-4.0", prefix="f")
    return root


def test_sample_notice_lists_every_source_and_share_alike_block(release, tmp_path):
    text = _compile([release], tmp_path)
    fams = [text.index(f"## Family: {f}") for f in sw.FAMILIES if f"## Family: {f}" in text]
    assert len(fams) == 3 and fams == sorted(fams)  # shard_writer.FAMILIES order
    for needle in ("### wiki_src", "- Dataset: org/wiki", f"- Revision: {'a' * 40}", "- Documents: 40",
                   "CC-BY-SA-4.0 (share-alike text, attribution required); https://creativecommons.org/licenses/by-sa/4.0/",
                   "Required attribution:", "> Text from Wikimedia projects, (c) the individual contributors.",
                   "> Share-alike text: CC-BY-SA-4.0 (https://creativecommons.org/licenses/by-sa/4.0/)",
                   "### fixed_src", f"- Revision: {'c' * 40}", "> Fixed Data authors.", "### pd_src",
                   "public domain"):
        assert needle in text, needle
    # public domain needs no attribution block, and fixed CC-BY is not described as share-alike
    pd_block = text[text.index("### pd_src"):]
    assert "Required attribution" not in pd_block
    fixed_block = text[text.index("### fixed_src"): text.index("## Family: wiki")]
    assert "Share-alike text" not in fixed_block and "> Licence: CC-BY-4.0" in fixed_block
    assert text.isascii() and "\r" not in text and text.endswith("\n")


def test_counts_match_the_manifests(release, tmp_path):
    text = _compile([release], tmp_path)
    man = json.loads((sw.current_generation(release / "wiki") / "manifest.json").read_text())
    assert f"- Tokens: {man['total_tokens']:,} (token bytes: {man['total_tokens'] * 2:,})" in text
    assert "documents: 120;" in text


def test_deterministic_across_order_location_and_runs(release, tmp_path):
    a = _compile([release], tmp_path)
    b = _compile([release / "wiki", release / "web_rule", release / "books_pd"], tmp_path)
    assert a == b == _compile([release], tmp_path)
    assert "20" not in a.split("Schema:")[0]  # no timestamp in the header
    labelled = _compile([release], tmp_path, generated_for="orrery-v5-test")
    assert "Release: orrery-v5-test" in labelled and labelled != a


def test_cli_writes_notice_lf_utf8_and_nothing_on_failure(release, tmp_path, capsys):
    out = tmp_path / "out"
    rc = at.main(["--manifests", str(release), "--out", str(out), "--sources", str(_empty_registry(tmp_path))])
    assert rc == 0
    raw = (out / "NOTICE.md").read_bytes()
    assert raw and not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    assert raw.decode("utf-8") == _compile([release], tmp_path)
    out2 = tmp_path / "out2"
    rc = at.main(["--manifests", str(tmp_path / "missing"), "--out", str(out2)])
    assert rc == 2 and not (out2 / "NOTICE.md").exists()
    assert "not a directory" in capsys.readouterr().err


@pytest.mark.parametrize("licence", ["Proprietary - all rights reserved", "gpl-3.0", "CC-BY-NC-4.0"])
def test_unadmitted_licence_is_an_error_naming_it(tmp_path, sep_tok, licence):
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", WIKI, licence, prefix="x")
    with pytest.raises(at.AttributionError) as e:
        _compile([root], tmp_path)
    msg = str(e.value)
    assert "wiki_src" in msg and repr(licence) in msg and "not admitted" in msg and "x/" in msg


def test_empty_licence_is_unknown_not_admitted(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", WIKI, " ", prefix="x")
    with pytest.raises(at.AttributionError, match="not admitted"):
        _compile([root], tmp_path)


def test_document_without_source_id_is_an_error(release, tmp_path):
    gen = sw.current_generation(release / "wiki")
    _tamper(gen, "source", lambda v: None)
    with pytest.raises(at.AttributionError, match="no source id") as e:
        _compile([gen], tmp_path)
    assert "w/" in str(e.value)  # a document id is named
    _tamper(gen, "source", lambda v: "")
    with pytest.raises(at.AttributionError, match="no source id"):
        _compile([gen], tmp_path)


def test_source_missing_from_manifest_is_an_error(release, tmp_path):
    gen = sw.current_generation(release / "wiki")
    _tamper(gen, "source", lambda v: "ghost_src")
    with pytest.raises(at.AttributionError, match="ghost_src.*no entry in the manifest sources"):
        _compile([gen], tmp_path)


def test_fixed_licence_mismatch_and_family_mismatch_are_errors(release, tmp_path):
    gen = sw.current_generation(release / "web_rule")
    _tamper(gen, "licence", lambda v: "mit")
    with pytest.raises(at.AttributionError, match="fixed licence 'cc-by-4.0' but documents carry 'mit'"):
        _compile([gen], tmp_path)
    gen = sw.current_generation(release / "wiki")
    _tamper(gen, "family", lambda v: "qa")
    with pytest.raises(at.AttributionError, match="carry family 'qa', not 'wiki'"):
        _compile([gen], tmp_path)


def test_attribution_required_without_text_is_an_error(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", {**WIKI, "attribution_text": ""}, SA)
    with pytest.raises(at.AttributionError, match="requires attribution but no attribution text is available"):
        _compile([root], tmp_path)


def test_overrides_supply_missing_text_and_url(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", {**WIKI, "name": "pes2o_like", "attribution_text": ""}, "CCBY")
    with pytest.raises(at.AttributionError) as e:
        _compile([root], tmp_path)
    assert "no attribution text" in str(e.value) and "no licence URL" in str(e.value)
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls": {"CCBY": "https://creativecommons.org/licenses/by/4.0/"},
                              "attribution_text": {"pes2o_like": "Open-access papers, authors credited."}}))
    text = _compile([root], tmp_path, overrides=ov)
    assert "> Open-access papers, authors credited." in text
    ov.write_text(json.dumps({"surprise": {}}))
    with pytest.raises(at.AttributionError, match="unknown keys"):
        _compile([root], tmp_path, overrides=ov)


def test_attribution_required_document_without_url_is_an_error(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", WIKI, SA, url=False, prefix="nu")
    with pytest.raises(at.AttributionError, match="carry no url") as e:
        _compile([root], tmp_path)
    assert "nu/" in str(e.value)


def test_registry_disagreement_is_an_error_and_registry_fills_text(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", {**WIKI, "attribution_text": ""}, SA)
    reg = tmp_path / "reg"
    reg.mkdir()
    spec = {"schema": "orrery-v5-source-v1", "name": "wiki_src", "dataset_id": "org/wiki", "revision": "a" * 40,
            "file_globs": ["*.json.gz"], "text_field": "text", "family": "wiki", "provenance": "human",
            "licence": None, "licence_field": "metadata.license", "licence_url": "https://huggingface.co/datasets/org/wiki",
            "attribution_text": "Registry credit line."}
    (reg / "wiki_src.json").write_text(json.dumps(spec))
    assert "> Registry credit line." in at.compile_attribution([root], sources_dir=reg)
    (reg / "wiki_src.json").write_text(json.dumps({**spec, "revision": "d" * 40}))
    with pytest.raises(at.AttributionError, match="in the registry"):
        at.compile_attribution([root], sources_dir=reg)


def test_tampered_doc_meta_is_refused(release, tmp_path):
    gen = sw.current_generation(release / "wiki")
    man = json.loads((gen / "manifest.json").read_text())
    path = gen / man["shards"]["val"]["doc_meta"]["filename"]
    t = pq.read_table(path)
    pq.write_table(t.set_column(t.schema.get_field_index("licence"), "licence",
                                pa.array(["mit"] * t.num_rows, type=pa.string())), path)
    with pytest.raises(at.AttributionError, match="cannot be trusted"):
        _compile([gen], tmp_path)


def test_no_generation_found_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(at.AttributionError, match="no v5 generation"):
        at.find_generations([tmp_path / "empty"])


def test_all_problems_are_reported_together(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", WIKI, "gpl-3.0", prefix="g")
    _make(root, sep_tok, "qa", {**WIKI, "name": "qa_src", "attribution_text": ""}, SA, prefix="q")
    with pytest.raises(at.AttributionError) as e:
        _compile([root], tmp_path)
    assert "wiki_src" in str(e.value) and "qa_src" in str(e.value) and "2 problem(s)" in str(e.value)


# ---------------------------------------------------------------------------------------------------------------
# cycle 2: licence URLs, registry integration, fail-closed edges
# ---------------------------------------------------------------------------------------------------------------
from v5.licence_v5 import LicencePolicyV5  # noqa: E402

_POLICY = LicencePolicyV5.load()
REAL_SOURCES = Path(at.default_sources_dir())


def _decide(raw: str, kind: str = "text"):
    return _POLICY.decide(raw, kind)


def _real_entry(name: str) -> dict:
    """The manifest source dict a real cp_* registry entry produces, with the attribution text left out."""
    spec = json.loads((REAL_SOURCES / f"{name}.json").read_text(encoding="utf-8"))
    return {"name": spec["name"], "dataset_id": spec["dataset_id"], "revision": spec["revision"],
            "licence": spec["licence"], "licence_field": spec["licence_field"], "licence_url": spec["licence_url"],
            "attribution_text": ""}


@pytest.mark.parametrize("raw,url", [
    ("GFDL-1.1", "https://www.gnu.org/licenses/old-licenses/fdl-1.1.html"),
    ("GFDL-1.1-only", "https://www.gnu.org/licenses/old-licenses/fdl-1.1.html"),
    ("GFDL-1.1-or-later", "https://www.gnu.org/licenses/old-licenses/fdl-1.1.html"),
    ("GFDL-1.2", "https://www.gnu.org/licenses/old-licenses/fdl-1.2.html"),
    ("GFDL-1.2-only", "https://www.gnu.org/licenses/old-licenses/fdl-1.2.html"),
    ("GFDL-1.2-or-later", "https://www.gnu.org/licenses/old-licenses/fdl-1.2.html"),
    ("GFDL-1.3", "https://www.gnu.org/licenses/fdl-1.3.html"),
    ("GFDL-1.3-only", "https://www.gnu.org/licenses/fdl-1.3.html"),
    ("GFDL-1.3-or-later", "https://www.gnu.org/licenses/fdl-1.3.html"),
    ("GFDL-1.3-invariants-only", "https://www.gnu.org/licenses/fdl-1.3.html"),
])
def test_gfdl_urls_are_exact_per_version(raw, url):
    d = _decide(raw)
    assert d.decision == "allow" and len(d.terms) == 1, raw
    assert at.canonical_url(d.terms[0]) == url
    assert at.display_id(d.terms[0]) == raw  # the exact SPDX id, -only / -or-later / -invariants kept


@pytest.mark.parametrize("raw,canon", [
    ("mit", "MIT"), ("MIT", "MIT"), ("Mit", "MIT"), ("apache-2.0", "Apache-2.0"), ("APACHE-2.0", "Apache-2.0"),
    ("Apache-2.0", "Apache-2.0"), ("bsd-3-clause", "BSD-3-Clause"), ("Bsd-2-Clause", "BSD-2-Clause"),
    (" isc ", "ISC")])
def test_spdx_url_and_id_use_the_canonical_case(raw, canon):
    d = _decide(raw, "code")
    assert d.decision == "allow" and d.cls == "permissive" and len(d.terms) == 1
    assert at.canonical_url(d.terms[0]) == f"https://spdx.org/licenses/{canon}.html"
    assert at.display_id(d.terms[0]) == canon


def test_bare_gfdl_tag_has_no_version_so_no_url():
    d = _decide("gfdl")
    assert d.decision == "allow" and len(d.terms) == 1
    assert at.canonical_url(d.terms[0]) == "" and at.display_id(d.terms[0]) == "gfdl"


def test_spdx_id_outside_permissive_ids_gets_no_url():
    foo = _decide("Foo-1.0", "code")
    assert foo.decision != "allow" and [at.canonical_url(t) for t in foo.terms] == [""]
    ccby = _decide("CCBY")
    assert ccby.decision == "allow" and at.canonical_url(ccby.terms[0]) == "" and at.display_id(ccby.terms[0]) == "ccby"


def test_display_id_carries_the_exception_once():
    d = _decide("apache-2.0 with llvm-exception", "code")
    assert [at.display_id(t) for t in d.terms] == ["Apache-2.0 WITH LLVM-exception"]
    assert at.canonical_url(d.terms[0]) == "https://spdx.org/licenses/Apache-2.0.html"


@pytest.mark.parametrize("label,canon", [("mit", "MIT"), ("apache-2.0", "Apache-2.0"), ("Apache-2.0", "Apache-2.0")])
def test_notice_shows_canonical_spdx_id_and_url(tmp_path, sep_tok, label, canon):
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "perm_src"}, label)
    text = _compile([root], tmp_path)
    assert f"  - {canon} (permissive, notice kept); https://spdx.org/licenses/{canon}.html: " in text
    assert f"> Licence: {canon} (https://spdx.org/licenses/{canon}.html)" in text


def test_registry_licence_urls_come_first_then_derived_then_overrides_win(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", {**WIKI, "name": "reg_src", "attribution_text": ""}, "CCBY")
    reg = tmp_path / "reg"
    reg.mkdir()
    spec = {"schema": "orrery-v5-source-v1", "name": "reg_src", "dataset_id": "org/wiki", "revision": "a" * 40,
            "file_globs": ["*.json.gz"], "text_field": "text", "family": "papers", "provenance": "human",
            "licence": None, "licence_field": "metadata.license",
            "licence_url": "https://huggingface.co/datasets/org/wiki", "attribution_text": "Registry credit.",
            "attribution_licence_urls": {"CCBY": "https://creativecommons.org/licenses/by/3.0/"}}
    (reg / "reg_src.json").write_text(json.dumps(spec))
    text = at.compile_attribution([root], sources_dir=reg)
    assert "https://creativecommons.org/licenses/by/3.0/" in text and "> Registry credit." in text
    assert "huggingface.co" in text.split("- Source page: ")[1].splitlines()[0]  # the dataset page, as a page only
    assert "licenses/by/4.0" not in text
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls": {"CCBY": "https://creativecommons.org/licenses/by/2.0/"}}))
    text = at.compile_attribution([root], sources_dir=reg, overrides=ov)
    assert "licenses/by/2.0/" in text and "licenses/by/3.0/" not in text


def test_dataset_page_licence_url_is_never_used_as_a_licence_link(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", {**WIKI, "name": "page_src"}, "CCBY")  # licence_url is the HF dataset page
    with pytest.raises(at.AttributionError, match="has no licence URL for term 'ccby'"):
        _compile([root], tmp_path)


@pytest.mark.parametrize("name,family,label,url", [
    ("cp_wikimedia", "wiki", "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
     "https://creativecommons.org/licenses/by-sa/4.0/"),
    ("cp_stackexchange", "qa", "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/3.0/",
     "https://creativecommons.org/licenses/by-sa/3.0/")])
def test_real_registry_entries_compile_with_their_attribution_text(tmp_path, sep_tok, name, family, label, url):
    spec = json.loads((REAL_SOURCES / f"{name}.json").read_text(encoding="utf-8"))
    assert spec["attribution_licence_urls"][label] == url  # the registry maps the exact label
    root = tmp_path / "f"
    _make(root, sep_tok, family, _real_entry(name), label, prefix="r")
    text = at.compile_attribution([root], sources_dir=REAL_SOURCES)
    assert spec["attribution_text"] in text and url in text and f"### {name}" in text
    assert text.count("huggingface.co/datasets") == 1 and f"- Source page: {spec['licence_url']}" in text
    assert "\r" not in text
    # every non-ASCII character of the notice comes from the registry's attribution text (NFC, one line)
    assert {c for c in text if not c.isascii()} == {c for c in at._one_line(spec["attribution_text"]) if not c.isascii()}


def test_real_registry_pes2o_ccby_still_fails_closed_without_an_override(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", _real_entry("cp_pes2o"), "CCBY", prefix="p")
    with pytest.raises(at.AttributionError, match="'CCBY' requires attribution but has no licence URL for term 'ccby'"):
        at.compile_attribution([root], sources_dir=REAL_SOURCES)
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls": {"CCBY": "https://creativecommons.org/licenses/by/4.0/"}}))
    assert "licenses/by/4.0/" in at.compile_attribution([root], sources_dir=REAL_SOURCES, overrides=ov)


def test_registry_text_wins_over_the_manifest_copy(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", WIKI, SA)  # manifest carries its own text
    reg = tmp_path / "reg"
    reg.mkdir()
    spec = {"schema": "orrery-v5-source-v1", "name": "wiki_src", "dataset_id": "org/wiki", "revision": "a" * 40,
            "file_globs": ["*.json.gz"], "text_field": "text", "family": "wiki", "provenance": "human",
            "licence": None, "licence_field": "metadata.license", "licence_url": "https://huggingface.co/datasets/org/wiki",
            "attribution_text": "Registry line."}
    (reg / "wiki_src.json").write_text(json.dumps(spec))
    text = at.compile_attribution([root], sources_dir=reg)
    assert "> Registry line." in text and "individual contributors" not in text


def test_explicit_missing_sources_dir_is_an_error(release, tmp_path):
    with pytest.raises(at.AttributionError, match="does not exist"):
        at.compile_attribution([release], sources_dir=tmp_path / "no_such_registry")
    assert at.main(["--manifests", str(release), "--out", str(tmp_path / "o"), "--sources",
                    str(tmp_path / "no_such_registry")]) == 2


def test_registry_fixed_licence_must_match_the_manifest(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "web_rule", FIXED, "cc-by-4.0")
    reg = tmp_path / "reg"
    reg.mkdir()
    spec = {"schema": "orrery-v5-source-v1", "name": "fixed_src", "dataset_id": "org/fixed", "revision": "c" * 40,
            "file_globs": ["*.json.gz"], "text_field": "text", "family": "web_rule", "provenance": "human",
            "licence": "cc-by-4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution_text": "Fixed Data authors."}
    (reg / "fixed_src.json").write_text(json.dumps(spec))
    assert "Fixed Data authors." in at.compile_attribution([root], sources_dir=reg)
    (reg / "fixed_src.json").write_text(json.dumps({**spec, "licence": "mit",
                                                    "licence_url": "https://spdx.org/licenses/MIT.html"}))
    with pytest.raises(at.AttributionError, match="in the registry"):
        at.compile_attribution([root], sources_dir=reg)
    # licence_url alone is not compared (on a cp_* entry it is the dataset page)
    (reg / "fixed_src.json").write_text(json.dumps({**spec, "licence_url": "https://example.org/other"}))
    at.compile_attribution([root], sources_dir=reg)


def test_manifest_dtype_other_than_uint16_is_refused(release, tmp_path):
    gen = sw.current_generation(release / "wiki")
    path = gen / "manifest.json"
    man = json.loads(path.read_text())
    assert man["dtype"] == "uint16"
    path.write_text(json.dumps({**man, "dtype": "uint32"}, indent=2, sort_keys=True))
    with pytest.raises(at.AttributionError, match="dtype 'uint32' is not 'uint16'"):
        _compile([gen], tmp_path)
    path.write_text(json.dumps({k: v for k, v in man.items() if k != "dtype"}, indent=2, sort_keys=True))
    with pytest.raises(at.AttributionError, match="dtype None"):
        _compile([gen], tmp_path)


@pytest.mark.parametrize("blank", ["   ", "\t\n", " "])
def test_whitespace_only_url_counts_as_missing(release, tmp_path, blank):
    gen = sw.current_generation(release / "wiki")
    _tamper(gen, "url", lambda v: blank)
    with pytest.raises(at.AttributionError, match="carry no url"):
        _compile([gen], tmp_path)


def test_notice_is_utf8_nfc_without_control_or_format_characters(tmp_path, sep_tok):
    decomposed = "Jose\u0301 Mu\u0308ller\u200b and \u202eEve\x07\x1b[31m"  # combining marks, ZWSP, bidi, controls
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", {**WIKI, "attribution_text": f"Credit: {decomposed}"}, SA)
    out = tmp_path / "out"
    rc = at.main(["--manifests", str(root), "--out", str(out), "--sources", str(_empty_registry(tmp_path))])
    assert rc == 0
    raw = (out / "NOTICE.md").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    body = raw.decode("utf-8")
    assert "Credit: Jos\u00e9 M\u00fcller and Eve[31m" in body  # NFC, accents kept, controls and Cf dropped
    assert body.count("\\u") == 0  # no backslash escapes
    assert not any(ord(c) < 32 and c != "\n" for c in body) and not any(c in body for c in "\u200b\u202e\x1b")


def test_and_expression_lists_every_term_and_never_swaps_in_a_url_from_the_string(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "and_src"}, "cc-by-4.0 AND mit")
    text = _compile([root], tmp_path)
    assert "  - CC-BY-4.0 AND MIT: 40 documents, " in text
    assert "    - CC-BY-4.0 (attribution required); https://creativecommons.org/licenses/by/4.0/\n" in text
    assert "    - MIT (permissive, notice kept); https://spdx.org/licenses/MIT.html\n" in text
    # a CC URL beside MIT must not replace MIT: both terms stay, the URL-read licence first
    root2 = tmp_path / "g"
    _make(root2, sep_tok, "open_licensed", {**WIKI, "name": "and_src"}, "MIT https://creativecommons.org/licenses/by/4.0/")
    text2 = _compile([root2], tmp_path)
    assert "  - CC-BY-4.0 AND MIT: 40 documents, " in text2 and "https://spdx.org/licenses/MIT.html" in text2


@pytest.mark.parametrize("label", ["cc-by-4.0 AND ccby", "ccby AND https://creativecommons.org/licenses/by/4.0/"])
def test_and_expression_with_a_term_without_url_fails_closed(tmp_path, sep_tok, label):
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "and_src"}, label)
    with pytest.raises(at.AttributionError, match="no licence URL for term.*'ccby'"):
        _compile([root], tmp_path)
    ov = tmp_path / "ov.json"
    # a key naming the whole two-term label is refused: it cannot say which term the URL belongs to
    ov.write_text(json.dumps({"licence_urls": {label: "https://creativecommons.org/licenses/by/4.0/"}}))
    with pytest.raises(at.AttributionError, match="names a licence of 2 terms; key each term instead"):
        _compile([root], tmp_path, overrides=ov)
    # keyed by the term, it compiles and each term keeps its own URL
    ov.write_text(json.dumps({"licence_urls": {"ccby": "https://creativecommons.org/licenses/by/3.0/"}}))
    text = _compile([root], tmp_path, overrides=ov)
    assert "    - ccby (attribution required); https://creativecommons.org/licenses/by/3.0/\n" in text
    assert "    - CC-BY-4.0 (attribution required); https://creativecommons.org/licenses/by/4.0/\n" in text


def test_gate_accepts_a_compiled_notice(release, tmp_path):
    from orrery import push_to_hf

    assert push_to_hf.NOTICE_SCHEMA_LINE == f"Schema: {at.NOTICE_SCHEMA}"
    rel = tmp_path / "rel"
    rel.mkdir()
    (rel / "LICENSE").write_text("MIT licence text\n", encoding="utf-8")
    at.write_attribution([release], rel, sources_dir=_empty_registry(tmp_path))
    assert push_to_hf.check_release_notice(rel) == ["NOTICE.md"]


def test_compiled_notice_and_the_gate_fixture_pass_the_same_structure_check(release, tmp_path):
    from orrery.release_notice import NOTICE_TITLE, check_notice_structure
    from orrery.tests.notice_fixture import MINIMAL_NOTICE

    text = _compile([release], tmp_path)
    assert check_notice_structure(text) == []
    assert check_notice_structure(MINIMAL_NOTICE) == []
    assert text.splitlines()[0] == MINIMAL_NOTICE.splitlines()[0] == NOTICE_TITLE
    assert at.NOTICE_SCHEMA_LINE in text.splitlines() and at.NOTICE_SCHEMA_LINE in MINIMAL_NOTICE.splitlines()


def test_compile_refuses_its_own_malformed_output(release, tmp_path, monkeypatch):
    monkeypatch.setattr(at, "_render", lambda *a, **k: "Schema: orrery-v5-notice-v1\n")
    with pytest.raises(at.AttributionError, match="fails the notice structure check"):
        _compile([release], tmp_path)
    out = tmp_path / "o"
    with pytest.raises(at.AttributionError, match="fails the notice structure check"):
        at.write_attribution([release], out, sources_dir=_empty_registry(tmp_path))
    assert not (out / "NOTICE.md").exists()


# ---------------------------------------------------------------------------------------------------------------
# cycle 3: what is shown is exactly the policy's terms (DESIGN tests 1-10)
# ---------------------------------------------------------------------------------------------------------------
def _section(text: str, name: str) -> str:
    return text[text.index(f"### {name}"):]


def _reg_spec(name: str, family: str, **extra) -> dict:
    return {"schema": "orrery-v5-source-v1", "name": name, "dataset_id": "org/wiki", "revision": "a" * 40,
            "file_globs": ["*.json.gz"], "text_field": "text", "family": family, "provenance": "human",
            "licence": None, "licence_field": "metadata.license",
            "licence_url": "https://huggingface.co/datasets/org/wiki", **extra}


@pytest.mark.parametrize("label,terms", [
    ("gfdl-1.3 https://creativecommons.org/licenses/by-sa/4.0/",
     [("CC-BY-SA-4.0", "share-alike text, attribution required", "https://creativecommons.org/licenses/by-sa/4.0/"),
      ("GFDL-1.3", "share-alike text, attribution required", "https://www.gnu.org/licenses/fdl-1.3.html")]),
    ("odc-by-1.0 https://creativecommons.org/licenses/by/4.0/",
     [("CC-BY-4.0", "attribution required", "https://creativecommons.org/licenses/by/4.0/"),
      ("ODC-By-1.0", "attribution required", "https://opendatacommons.org/licenses/by/1-0/")]),
    ("cc-by-sa-3.0 https://creativecommons.org/licenses/by-sa/4.0/",
     [("CC-BY-SA-4.0", "share-alike text, attribution required", "https://creativecommons.org/licenses/by-sa/4.0/"),
      ("CC-BY-SA-3.0", "share-alike text, attribution required", "https://creativecommons.org/licenses/by-sa/3.0/")]),
])
def test_licence_beside_a_cc_url_is_listed_with_its_own_url(tmp_path, sep_tok, label, terms):
    """DESIGN 1: text beside a CC URL that names another licence (GFDL, ODC-By, another CC version) is a term of its
    own, listed with its own URL and credited on its own line; it is never hidden behind the URL's licence."""
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", WIKI, label)
    sec = _section(_compile([root], tmp_path), "wiki_src")
    assert f"  - {' AND '.join(t[0] for t in terms)}: 40 documents, " in sec
    for tid, cls_label, url in terms:
        assert f"    - {tid} ({cls_label}); {url}\n" in sec
        assert f"> Share-alike text: {tid} ({url})." in sec or f"> Licence: {tid} ({url})." in sec


_OR_LABELS = ["mit OR https://creativecommons.org/licenses/by-nc/4.0/",
              "https://creativecommons.org/licenses/by-nc-nd/4.0/ OR cc-by-4.0",
              "https://creativecommons.org/licenses/by-sa/4.0/ OR cc-by-4.0",
              "MIT OR https://www.gnu.org/licenses/gpl-3.0.html",
              "cc0-1.0 OR https://creativecommons.org/licenses/by-sa/4.0/",
              "mit OR https://creativecommons.org/licenses/by-nc-nd/4.0/",
              "mit OR cc-by-sa-4.0", "MIT OR https://creativecommons.org/licenses/by-sa/4.0/"]


@pytest.mark.parametrize("kind", ["text", "code"])
@pytest.mark.parametrize("label", _OR_LABELS)
def test_or_never_shows_the_unelected_alternative(tmp_path, sep_tok, label, kind):
    """DESIGN 2: an OR shows only the elected alternative, or is not admitted at all."""
    family = "code" if kind == "code" else "open_licensed"
    root = tmp_path / "f"
    _make(root, sep_tok, family, {**WIKI, "name": "or_src"}, label)
    d = _decide(label, kind)
    if d.decision != "allow":
        with pytest.raises(at.AttributionError, match="not admitted"):
            _compile([root], tmp_path)
        return
    sec = _section(_compile([root], tmp_path), "or_src")
    for bad in ("NC", "by-nc", "gpl", "GPL"):
        assert bad not in sec, (label, kind, bad)
    elected = {t.licence_id for t in d.terms}
    if "MIT" in elected:
        assert "  - MIT (permissive, notice kept); https://spdx.org/licenses/MIT.html: " in sec
        assert "by-sa" not in sec and "BY-SA" not in sec  # the share-alike alternative was not elected
    if elected == {"CC-BY-4.0"}:
        assert "by-sa" not in sec and "BY-SA" not in sec
    if elected == {"CC0-1.0"}:
        assert "  - CC0-1.0 (public domain); https://creativecommons.org/publicdomain/zero/1.0/: " in sec
        assert "by-sa" not in sec and "Required attribution" not in sec


def test_or_label_cases_cover_admitted_and_refused():
    """The OR parametrization exercises both outcomes, including an elected MIT (otherwise test 2 proves nothing)."""
    outcomes = {(label, kind): _decide(label, kind) for label in _OR_LABELS for kind in ("text", "code")}
    assert any(d.decision == "allow" for d in outcomes.values())
    assert any(d.decision != "allow" for d in outcomes.values())
    assert any(d.decision == "allow" and [t.licence_id for t in d.terms] == ["MIT"] for d in outcomes.values())
    assert outcomes[("mit OR https://creativecommons.org/licenses/by-nc-nd/4.0/", "text")].decision != "allow"


_INVISIBLE_TEXTS = ["\u200b", "\ufeff", "\u3164", "\u2800", "\u2060\u200d"]


@pytest.mark.parametrize("origin", ["manifest", "registry", "overrides"])
@pytest.mark.parametrize("blank", _INVISIBLE_TEXTS)
def test_invisible_attribution_text_counts_as_none(tmp_path, sep_tok, origin, blank):
    """DESIGN 3: attribution text that shows nothing (zero-width, BOM, Hangul filler, blank Braille, word joiner + ZWJ)
    is no attribution text, wherever it comes from."""
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", {**WIKI, "attribution_text": blank if origin == "manifest" else ""}, SA)
    reg = _empty_registry(tmp_path)
    if origin == "registry":
        (reg / "wiki_src.json").write_text(json.dumps(_reg_spec("wiki_src", "wiki", attribution_text=blank)))
    kw = {}
    if origin == "overrides":
        ov = tmp_path / "ov.json"
        ov.write_text(json.dumps({"attribution_text": {"wiki_src": blank}}))
        kw["overrides"] = ov
    with pytest.raises(at.AttributionError, match="no attribution text"):
        at.compile_attribution([root], sources_dir=reg, **kw)


@pytest.mark.parametrize("key", ["licence_urls", "licence_urls_noncanonical"])
@pytest.mark.parametrize("bad", [" ", "TODO", "see card", "https://\u200b/", "http://localhost/x", "ftp://spdx.org/x",
                                 "https://1.2.3.4/x", "https://user@spdx.org/x", "https://spdx.org:99999/x"])
def test_bad_override_urls_are_refused(tmp_path, sep_tok, key, bad):
    """DESIGN 4: an override URL that is not a plain http(s) link with a DNS host name is refused when read."""
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", {**WIKI, "name": "p"}, "CCBY")
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({key: {"CCBY": bad}}))
    with pytest.raises(at.AttributionError, match="unusable licence URLs"):
        _compile([root], tmp_path, overrides=ov)


def test_url_problem_accepts_plain_licence_links():
    for good in ("https://creativecommons.org/licenses/by/4.0/", "http://www.creativecommons.org/licenses/by_sa/3.0/deed.en",
                 "https://spdx.org/licenses/MIT.html", "https://www.gnu.org/licenses/fdl-1.3.html#section1"):
        assert at.url_problem(good) is None, good
    assert at.url_key("http://www.creativecommons.org/licenses/by_sa/3.0/legalcode.de") == \
        at.url_key("https://creativecommons.org/licenses/by-sa/3.0/")
    assert at.url_key("https://spdx.org/licenses/MIT.html") != at.url_key("https://spdx.org/licenses/mit.html")


def test_registry_url_that_contradicts_the_label_is_refused(tmp_path, sep_tok):
    """DESIGN 5a: a registry URL for a CC-BY-SA label that is not that licence's page is refused."""
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", {**WIKI, "attribution_text": ""}, SA)
    reg = _empty_registry(tmp_path)
    for url, expected in (
        ("https://example.invalid/not-a-licence", "is not on a licence host"),
        ("https://creativecommons.org/licenses/by-sa/3.0/", "names CC-BY-SA-3.0"),
    ):
        (reg / "wiki_src.json").write_text(json.dumps(_reg_spec(
            "wiki_src", "wiki", attribution_text="Reg.", attribution_licence_urls={SA: url})))
        with pytest.raises(at.AttributionError, match=expected):
            at.compile_attribution([root], sources_dir=reg)
    # the same page in another spelling (www, http, legalcode) is accepted and the canonical URL is printed
    (reg / "wiki_src.json").write_text(json.dumps(_reg_spec(
        "wiki_src", "wiki", attribution_text="Reg.",
        attribution_licence_urls={SA: "http://www.creativecommons.org/licenses/by-sa/4.0/legalcode"})))
    text = at.compile_attribution([root], sources_dir=reg)
    assert "CC-BY-SA-4.0 (share-alike text, attribution required); https://creativecommons.org/licenses/by-sa/4.0/:" in text
    assert "legalcode" not in text


def test_override_url_naming_another_licence_is_refused(tmp_path, sep_tok):
    """DESIGN 5b: a CC-BY-SA URL keyed to a CCBY label is refused (another family)."""
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", {**WIKI, "name": "p"}, "CCBY")
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls": {"CCBY": "https://creativecommons.org/licenses/by-sa/4.0/"}}))
    with pytest.raises(at.AttributionError, match="names CC-BY-SA-4.0 .*not ccby"):
        _compile([root], tmp_path, overrides=ov)


def test_noncanonical_url_needs_its_own_key_and_never_names_another_licence(tmp_path, sep_tok):
    """DESIGN 5c/5d: a non-canonical page for MIT fails under licence_urls, passes under licence_urls_noncanonical and
    is printed then; an NC URL fails even there."""
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "perm_src"}, "mit")
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls": {"mit": "https://opensource.org/license/mit"}}))
    with pytest.raises(at.AttributionError, match="differs from the canonical 'https://spdx.org/licenses/MIT.html'"):
        _compile([root], tmp_path, overrides=ov)
    ov.write_text(json.dumps({"licence_urls_noncanonical": {"mit": "https://opensource.org/license/mit"}}))
    text = _compile([root], tmp_path, overrides=ov)
    assert "  - MIT (permissive, notice kept); https://opensource.org/license/mit: " in text
    assert "> Licence: MIT (https://opensource.org/license/mit)." in text and "spdx.org" not in text
    ov.write_text(json.dumps({"licence_urls_noncanonical": {"mit": "https://creativecommons.org/licenses/by-nc/4.0/"}}))
    with pytest.raises(at.AttributionError, match="names .*not MIT"):
        _compile([root], tmp_path, overrides=ov)


def test_per_term_attribution_lines_are_worded_by_each_terms_class(tmp_path, sep_tok):
    """DESIGN 7: MIT AND CC-BY-SA-4.0 credits MIT as a licence and CC-BY-SA as share-alike text; never 'Share-alike
    text: MIT'."""
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "mix_src"}, "MIT AND cc-by-sa-4.0")
    sec = _section(_compile([root], tmp_path), "mix_src")
    assert "  - MIT AND CC-BY-SA-4.0: 40 documents, " in sec
    assert "> Licence: MIT (https://spdx.org/licenses/MIT.html)." in sec
    assert "> Share-alike text: CC-BY-SA-4.0 (https://creativecommons.org/licenses/by-sa/4.0/)." in sec
    assert "Share-alike text: MIT" not in sec and "Licence: CC-BY-SA" not in sec


PERSIAN = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"  # "mi-khaham", spelled with a ZWNJ


def test_zwnj_and_zwj_are_kept_inside_words_only(tmp_path, sep_tok):
    """DESIGN 8: a ZWNJ / ZWJ between two letters is part of the spelling and kept; elsewhere it is dropped."""
    assert at._one_line(PERSIAN) == PERSIAN
    assert at._one_line("a\u200c b \u200dc d\u200c\u200de \u200d") == "a b c de"
    assert at._one_line("\u0915\u094d\u200d\u0937") == "\u0915\u094d\u200d\u0937"  # Devanagari: mark + ZWJ + letter
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", {**WIKI, "attribution_text": f"Credit: {PERSIAN} \u200bauthors\u200d"}, SA)
    text = _compile([root], tmp_path)
    assert f"> Credit: {PERSIAN} authors\n" in text


def test_one_licence_in_two_spellings_is_one_row(tmp_path, sep_tok):
    """DESIGN 9: rows of one source that resolve to the same terms (mit / MIT) are merged, counts summed."""
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "perm_src"}, ["mit", "MIT"])
    sec = _section(_compile([root], tmp_path), "perm_src")
    rows = [ln for ln in sec.splitlines() if ln.startswith("  - ")]
    assert rows == [rows[0]] and rows[0].startswith("  - MIT (permissive, notice kept); https://spdx.org/licenses/MIT.html: 40 documents, ")
    assert sec.count("> Licence: MIT") == 1


# ---------------------------------------------------------------------------------------------------------------
# cycle 4: a curated URL is accepted only as a page of the term's own licence (review of 6fc8311)
# ---------------------------------------------------------------------------------------------------------------
CC = "https://creativecommons.org/licenses"
_CURATED_REPROS = [  # (label, key, url): each compiled on 6fc8311 with the URL printed for the term
    ("CCBY", "CCBY", f"{CC}/by-nc/4.0/legalcode.txt"),
    ("CCBY", "ccby", f"{CC}/by-sa/4.0/legalcode.txt"),
    ("gfdl", "gfdl", f"{CC}/by-nc-sa/4.0/legalcode.txt"),
    ("CCBY", "CCBY", f"{CC}/by-sa/9.9/"),
    ("CCBY", "CCBY", f"{CC}/by/4.0/deed.zz"),
    ("CCBY", "CCBY", "https://www.gnu.org/licenses/gpl-3.0.html"),
    ("CCBY", "CCBY", "https://spdx.org/licenses/MIT.html"),
    ("odc-by", "odc-by", "https://opendatacommons.org/licenses/odbl/1-0/"),
]
_ORIGINS = ["licence_urls", "licence_urls_noncanonical", "registry", "fixed"]


def _curated_case(tmp_path, sep_tok, origin, label, key, url):
    """Compile one source whose only licence is ``label`` with ``url`` curated through ``origin``."""
    root = tmp_path / "f"
    reg = _empty_registry(tmp_path)
    kw = {}
    if origin == "fixed":  # the fixed-licence source's own licence_url
        _make(root, sep_tok, "papers", {**FIXED, "name": "cur_src", "licence": label, "licence_url": url}, label)
    else:
        _make(root, sep_tok, "papers", {**WIKI, "name": "cur_src"}, label)
        if origin == "registry":
            (reg / "cur_src.json").write_text(json.dumps(_reg_spec(
                "cur_src", "papers", attribution_text="Reg.", attribution_licence_urls={key: url})))
        else:
            ov = tmp_path / "ov.json"
            ov.write_text(json.dumps({origin: {key: url}}))
            kw["overrides"] = ov
    return lambda: at.compile_attribution([root], sources_dir=reg, **kw)


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,key,url", _CURATED_REPROS)
def test_curated_url_of_another_or_unread_licence_is_refused(tmp_path, sep_tok, origin, label, key, url):
    """A curated URL that names another licence (NC, share-alike, GPL, MIT, ODbL) or a page the policy reads as unknown
    (version 9.9, deed.zz) is refused for a term without a canonical URL, from every origin; it is never printed."""
    run = _curated_case(tmp_path, sep_tok, origin, label, key, url)
    with pytest.raises(at.AttributionError, match=r"names .*, not (ccby|gfdl|odc-by)") as e:
        run()
    assert "cur_src" in str(e.value)


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,key,url,shown", [
    ("CCBY", "CCBY", f"{CC}/by/4.0/legalcode.txt", f"{CC}/by/4.0/"),
    ("CCBY", "ccby", f"{CC}/by/3.0/deed.de", f"{CC}/by/3.0/"),
    ("gfdl", "gfdl", "https://www.gnu.org/licenses/old-licenses/fdl-1.2.html",
     "https://www.gnu.org/licenses/old-licenses/fdl-1.2.html"),
    ("gfdl", "gfdl", "https://www.gnu.org/licenses/fdl-1.3.txt", "https://www.gnu.org/licenses/fdl-1.3.html"),
    ("odc-by", "odc-by", "https://opendatacommons.org/licenses/by/1-0/", "https://opendatacommons.org/licenses/by/1-0/"),
])
def test_curated_page_of_the_terms_family_is_accepted(tmp_path, sep_tok, origin, label, key, url, shown):
    """A term without a canonical URL takes a page of its own family on that family's licence host and always prints
    the clean canonical page of the named version, from every origin (licence_urls_noncanonical included)."""
    sec = _section(_curated_case(tmp_path, sep_tok, origin, label, key, url)(), "cur_src")
    assert f"; {shown}: 40 documents" in sec
    if url != shown:
        assert url not in sec


@pytest.mark.parametrize("url,expected", [
    ("https://example.org/cc-by", "is not on a licence host"),
    ("https://huggingface.co/datasets/org/x", "is not on a licence host"),
    (f"{CC}/by/", "names .*, not ccby"),
    ("https://www.gnu.org/licenses/licenses.html", "names .*, not ccby"),
])
def test_term_without_canonical_url_needs_a_family_licence_page(tmp_path, sep_tok, url, expected):
    """No family page (another host, an unversioned CC URL, an unread gnu.org page): refused, also as noncanonical."""
    for origin in ("licence_urls", "licence_urls_noncanonical"):
        (tmp_path / origin).mkdir()
        with pytest.raises(at.AttributionError, match=expected):
            _curated_case(tmp_path / origin, sep_tok, origin, "CCBY", "CCBY", url)()


@pytest.mark.parametrize("url", ["https://www.gnu.org/licenses/gpl-3.0.html", "https://spdx.org/licenses/Apache-2.0.html",
                                 f"{CC}/by/4.0/", "https://opensource.org/license/bsd-3-clause"])
def test_noncanonical_allowance_refuses_another_licences_page(tmp_path, sep_tok, url):
    """NB1: licence_urls_noncanonical may print a non-canonical page of the term's own licence, never another licence's
    page (GPL, the spdx page of another id, a CC page, another OSI page)."""
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "perm_src"}, "mit")
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls_noncanonical": {"mit": url}}))
    with pytest.raises(at.AttributionError, match="names .*, not MIT"):
        _compile([root], tmp_path, overrides=ov)


def test_cc_legalcode_txt_is_the_same_page_as_legalcode(tmp_path, sep_tok):
    """NB2: /legalcode.txt and /legalcode are the same CC page for the canonical comparison."""
    assert at.url_key(f"{CC}/by-sa/4.0/legalcode.txt") == at.url_key(f"{CC}/by-sa/4.0/legalcode") == \
        at.url_key(f"{CC}/by-sa/4.0/")
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", {**WIKI, "attribution_text": ""}, SA)
    reg = _empty_registry(tmp_path)
    (reg / "wiki_src.json").write_text(json.dumps(_reg_spec(
        "wiki_src", "wiki", attribution_text="Reg.", attribution_licence_urls={SA: f"{CC}/by-sa/4.0/legalcode.txt"})))
    text = at.compile_attribution([root], sources_dir=reg)
    assert f"CC-BY-SA-4.0 (share-alike text, attribution required); {CC}/by-sa/4.0/: " in text


@pytest.mark.parametrize("blank", _INVISIBLE_TEXTS + ["", "   "])
def test_invisible_attribution_override_is_a_problem_even_with_other_text(tmp_path, sep_tok, blank):
    """NB3: an attribution_text override that shows nothing is an error in the overrides file, not skipped (here the
    manifest has visible text, so the old code silently used it)."""
    root = tmp_path / "f"
    _make(root, sep_tok, "wiki", WIKI, SA)
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"attribution_text": {"wiki_src": blank}}))
    with pytest.raises(at.AttributionError, match="overrides attribution_text for source 'wiki_src' shows no visible"):
        _compile([root], tmp_path, overrides=ov)


def test_attribution_uses_the_public_class_order():
    """NB5: the compiler uses the policy's public ``worst_class`` / ``CLASS_ORDER``, not a private list."""
    import v5.licence_v5 as lv
    assert not hasattr(at, "_ORDER") and at.worst_class is lv.worst_class
    assert lv.CLASS_ORDER[0] == "public_domain" and lv.CLASS_ORDER[-1] == "restricted_nc_nd"
    assert lv.worst_class(["permissive", "attribution", "share_alike_text"]) == "share_alike_text"


# ---------------------------------------------------------------------------------------------------------------
# cycle 5: off-host and embedded licence pages, query/fragment, exact page spellings (review of e59f203)
# ---------------------------------------------------------------------------------------------------------------
_WAYBACK_NC = "https://web.archive.org/web/2020/https://creativecommons.org/licenses/by-nc/4.0/"
_EVIL_PATH_NC = "https://evil.com/creativecommons.org/licenses/by-nc/4.0/"
_EVIL_SUB = "https://evil.creativecommons.org/licenses/by/4.0/"
# Every (label, url) the review's probe found refused on 6fc8311 and printed on e59f203 (besides the intended CC
# legalcode.txt spelling): an archive or proxy path to another licence's page, or a sub-domain of a licence host.
_C5_MATRIX = (
    [("cc-by-4.0", _WAYBACK_NC), ("cc-by-4.0", _EVIL_PATH_NC)]
    + [(label, url) for label in ("CC-BY-SA-4.0", "gfdl-1.3", "MIT", "Apache-2.0", "odc-by-1.0", "cc-by-3.0")
       for url in (_EVIL_SUB, _WAYBACK_NC, _EVIL_PATH_NC)])
assert len(_C5_MATRIX) == 20


_OFF = "is not on a licence host"


def _refused(run, url):
    with pytest.raises(at.AttributionError) as e:
        run()
    msg = str(e.value)
    assert "cur_src" in msg and repr(url) in msg, msg
    return msg


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", _C5_MATRIX)
def test_offhost_url_naming_another_licence_is_refused(tmp_path, sep_tok, origin, label, url):
    """BLOCKING (regression of e59f203): a URL on a host outside the licence hosts is refused for a term with a
    canonical URL when it embeds another licence's page or sits on a licence host's sub-domain, from every origin
    (licence_urls_noncanonical included); it is never printed."""
    assert _OFF in _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)


@pytest.mark.parametrize("label,url", [
    ("cc-by-4.0", _WAYBACK_NC), ("cc-by-4.0", _EVIL_PATH_NC), ("mit", _EVIL_SUB)])
def test_review_repro_noncanonical_offhost_url_is_not_printed(tmp_path, sep_tok, label, url):
    """The review's repro (test_probe_nc_regr): each compiled on e59f203 with the URL printed."""
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", {**WIKI, "name": "p"}, label)
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls_noncanonical": {label: url}}))
    with pytest.raises(at.AttributionError) as e:
        _compile([root], tmp_path, overrides=ov)
    assert repr(url) in str(e.value) and _OFF in str(e.value)


@pytest.mark.parametrize("origin", _ORIGINS)
def test_cc_by_legalcode_txt_prints_the_canonical_page(tmp_path, sep_tok, origin):
    """The three intended differences from 6fc8311: cc-by-4.0 with /legalcode.txt is its canonical page, printed
    clean from every origin."""
    text = _curated_case(tmp_path, sep_tok, origin, "cc-by-4.0", "cc-by-4.0", f"{CC}/by/4.0/legalcode.txt")()
    assert f"; {CC}/by/4.0/: 40 documents" in _section(text, "cur_src")


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", [
    ("cc-by-4.0", "https://evil.creativecommons.org.attacker.com/licenses/by/4.0/"),
    ("cc-by-4.0", _EVIL_SUB),
    ("cc-by-4.0", "https://xn--creativecommns-8jb.org/licenses/by/4.0/"),  # a punycode look-alike host
    ("MIT", "https://xn--creativecommns-8jb.org/licenses/by/4.0/"),
    ("MIT", "https://example.com/licences/gpl-3.0"),  # an off-host path piece naming another family
    ("MIT", "https://example.com/l?licence=cc-by-nc-4.0"),
])
def test_offhost_host_imitation_or_another_family_in_the_path_is_refused(tmp_path, sep_tok, origin, label, url):
    """A host that contains a licence host's name or a punycode label, and an off-host URL whose path or query names
    a licence of another family, are refused from every origin (as off the licence hosts)."""
    assert _OFF in _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", [
    ("cc-by-4.0", f"{CC}/by/4.0/?x=1"), ("cc-by-4.0", f"{CC}/by/4.0/?"), ("cc-by-4.0", f"{CC}/by/4.0/#x"),
    ("CCBY", f"{CC}/by/4.0/?ref=gpl"), ("MIT", "https://spdx.org/licenses/MIT.html?x"),
    ("MIT", "https://spdx.org/licenses/MIT.html#text"), ("gfdl", "https://www.gnu.org/licenses/fdl-1.3.html#s1"),
    ("odc-by", "https://opendatacommons.org/licenses/by/1-0/?lang=de"),
])
def test_licence_host_url_with_query_or_fragment_is_refused(tmp_path, sep_tok, origin, label, url):
    """NB: on a licence host a query string or fragment (even an empty one) is refused, from every origin."""
    _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", [
    ("CCBY", f"{CC}/by/4.0/../"), ("CCBY", f"{CC}/by/4.0/../../../"),
    ("CCBY", f"{CC}/by/4.0/creativecommons.org/licenses/by/4.0/"), ("CCBY", f"{CC}//by/4.0/"),
    ("cc-by-4.0", f"{CC}/by/4.0/../"), ("cc-by-4.0", f"{CC}/by/4.0/creativecommons.org/licenses/by/4.0/"),
])
def test_cc_url_that_is_not_a_cc_page_is_refused(tmp_path, sep_tok, origin, label, url):
    """A creativecommons.org URL whose path is not a licence page (a dot segment that leaves it, an empty segment, a
    path repeated after it) is refused, also as noncanonical, where it used to be printed as spelt."""
    _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", [
    ("gfdl", "https://www.gnu.org/licenses/old-licenses/fdl-1.3.html"),  # a 404 (F164)
    ("gfdl-1.3", "https://www.gnu.org/licenses/old-licenses/fdl-1.3.html"),
    ("gfdl", "https://www.gnu.org/licenses/fdl-1.3.xx.html"), ("gfdl", "https://www.gnu.org/licenses/fdl-1.3.de.html"),
    ("gfdl-1.3", "https://www.gnu.org/licenses/fdl-1.3.xx.html"), ("gfdl", "https://www.gnu.org/licenses/FDL-1.3.HTML"),
    ("gfdl", "https://www.gnu.org/licenses/fdl-1.3/"),
])
def test_gnu_page_must_be_one_that_exists(tmp_path, sep_tok, origin, label, url):
    """NB: gnu.org pages are read only as .html, .en.html or .txt of a licence that exists at that path; no language
    variant other than English, no old-licenses/fdl-1.3."""
    _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)


@pytest.mark.parametrize("origin", _ORIGINS)
def test_gnu_english_page_is_read(tmp_path, sep_tok, origin):
    """The .en.html page of FDL 1.3 names GFDL-1.3; for the bare gfdl tag the clean canonical page is always printed."""
    url = "https://www.gnu.org/licenses/fdl-1.3.en.html"
    sec = _section(_curated_case(tmp_path, sep_tok, origin, "gfdl", "gfdl", url)(), "cur_src")
    assert "; https://www.gnu.org/licenses/fdl-1.3.html: 40 documents" in sec
    assert "fdl-1.3.en.html" not in sec


@pytest.mark.parametrize("url", ["https://spdx.org/licenses/MIT.json", "https://spdx.org/licenses/mit.html",
                                 "https://spdx.org/licenses/MIT+.html", "https://spdx.org/licenses/MIT.txt"])
def test_noncanonical_spdx_page_needs_the_exact_id_html(tmp_path, sep_tok, url):
    """NB: under licence_urls_noncanonical an spdx.org URL must be the .html page of the exact (case-sensitive) id."""
    _refused(_curated_case(tmp_path, sep_tok, "licence_urls_noncanonical", "MIT", "MIT", url), url)
    (tmp_path / "ok").mkdir()
    ok = "https://spdx.org/licenses/MIT.html"
    text = _curated_case(tmp_path / "ok", sep_tok, "licence_urls_noncanonical", "MIT", "MIT", ok)()
    assert f"; {ok}: 40 documents" in _section(text, "cur_src")


# ---------------------------------------------------------------------------------------------------------------
# cycles 6-7: no off-host URL is a licence link, from any origin (reviews of b77dbe9 and bce847c)
# ---------------------------------------------------------------------------------------------------------------
_WB05 = "https://web.archive.org/web/2005/"
_WB20 = "https://web.archive.org/web/2020/"
_GH = "https://github.com/o/r/blob/main/"
_GL = "https://gitlab.com/o/r/-/raw/main/"
_C6_TERMS = ("cc-by-4.0", "MIT", "GFDL-1.3", "Apache-2.0")
_OFF_FULL = ("is not on a licence host (creativecommons.org, gnu.org, opendatacommons.org, opensource.org, spdx.org); "
             "off-host licence links are not accepted")
# Each printed on b77dbe9 as the licence link of a term under licence_urls_noncanonical (cycle-5 review and its probe):
# an archive or proxy of another licence's page, another licence's file, a licence-page path on another host, or a
# page that names no licence at all.
_C6_LEAKS = (
    _WB05 + "http://creativecommons.org:80/licenses/by-sa/4.0/",
    _WB05 + "http://www.gnu.org:80/licenses/gpl-3.0.html",
    _WB05 + "https://creativecommons.org./licenses/by-sa/4.0/",
    _WB20 + "https://spdx.org:443/licenses/GPL-3.0-only.html",
    _WB20 + "https://www.gnu.org./licenses/agpl-3.0.html",
    _WB20 + "https://creativecommons.org%3A443/licenses/by-sa/4.0/",
    "https://github.com/x/y/blob/main/LICENSES/GPL-3.0-or-later.txt",
    "https://creativecommons-org.translate.goog/licenses/by-sa/4.0/",
    "https://www-gnu-org.translate.goog/licenses/agpl-3.0.html",
    "https://example.com/licenses/by-sa/4.0/legalcode",
    "https://github.com/spdx/license-list-data/blob/main/text/GPL-3.0-only.txt",
    "https://example.com/BYNC", "https://example.com/bync", "https://example.com/licenses/bync/4.0",
    "https://example.com/x?l=by%25252Dnc", "https://example.com/x/research-only",
    "https://example.com/x/academic-use-only", "https://archive.ph/abcd",
)
assert len(_C6_LEAKS) == 18


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label", _C6_TERMS)
@pytest.mark.parametrize("url", _C6_LEAKS)
def test_offhost_url_naming_another_or_no_licence_is_refused(tmp_path, sep_tok, origin, label, url):
    """BLOCKING (cycle-5 review): archive / proxy wrappers, licence-page paths on another host and pages that name
    nothing are refused for every term and from every origin as off the licence hosts, and are never printed."""
    msg = _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)
    assert _OFF_FULL in msg and f"; {url}" not in msg


# Licence files on a project's own host: printed under licence_urls_noncanonical on bce847c (the cycle-6 allowlist).
_C6_FILES = (
    [(label, base + name) for base in (_GH, _GL) for label in _C6_TERMS
     for name in ("LICENSE", "LICENSE.md", "COPYING.txt")]
    + [(label, base + name) for base in (_GH, _GL)
       for label, name in (("MIT", "LICENSE-MIT"), ("MIT", "LICENSES/MIT.txt"), ("Apache-2.0", "LICENSES/Apache-2.0.txt"),
                           ("MIT", "licence.rst"), ("Apache-2.0", "LICENSE-Apache-2.0.txt"))])
# BLOCKING (cycle-6 review): a generic licence file under a directory that spells another licence (the review's probe
# test_probe_c6 plus two of its findings); each printed under licence_urls_noncanonical on bce847c.
_C7_REPROS = [
    ("cc-by-4.0", "https://example.com/by-sa/4.0/LICENSE"),
    ("cc-by-4.0", "https://example.com/cc/by-sa/4.0/LICENSE"),
    ("cc-by-4.0", "https://github.com/o/r/blob/main/legal/by-sa-4.0/LICENSE"),
    ("cc-by-4.0", "https://example.com/zero/1.0/LICENSE"),
    ("CC-BY-SA-4.0", "https://example.com/by-sa/3.0/LICENSE"),
    ("CC-BY-SA-4.0", "https://example.com/by/4.0/LICENSE"),
    ("cc-by-3.0", "https://example.com/by/4.0/LICENSE"),
    ("MIT", "https://example.com/bsd/LICENSE"),
    ("MIT", "https://github.com/torvalds/linux/blob/master/COPYING"),
]


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", _C6_FILES + _C7_REPROS)
def test_offhost_licence_file_is_refused_from_every_origin(tmp_path, sep_tok, origin, label, url):
    """A LICENSE / COPYING / LICENSE-<id> / LICENSES/<id>.txt file on any host off the licence hosts is refused from
    every origin, licence_urls_noncanonical included: its directories can spell another licence (by-sa/4.0, bsd) and
    the file can be another project's (the Linux COPYING is GPL-2.0)."""
    msg = _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)
    assert _OFF_FULL in msg and f"; {url}" not in msg


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", [
    ("MIT", _GH + "LICENSES/mit.txt"), ("Apache-2.0", _GH + "LICENSES/apache-2.0.txt"),
    ("MIT", _GH + "LICENSES/GPL-3.0-only.txt"), ("cc-by-4.0", _GH + "LICENSES/CC-BY-SA-4.0.txt"),
    ("MIT", _GH + "LICENSES/MIT.html"),
    ("MIT", _GH + "LICENSE?x=1"), ("MIT", _GH + "LICENSE?"), ("MIT", _GH + "LICENSE#frag"), ("MIT", _GH + "LICENSE#"),
    ("MIT", _WB20 + _GH + "LICENSE"), ("MIT", _WB20 + "github.com/o/r/blob/main/LICENSE"),
    ("MIT", "https://example.com/mirror/www.gnu.org/LICENSE"),
    ("MIT", "https://example.com/mirror/spdx.org./LICENSE"),
    ("MIT", "https://example.com/mirror/creativecommons.org:80/LICENSE"),
    ("MIT", _GH + "LICENSE-APACHE"), ("MIT", _GH + "LICENSE-Apache-2.0"),
    ("cc-by-4.0", _GH + "LICENSE-CC-BY-SA-4.0"), ("MIT", _GH + "LICENSE-GPL-3.0"),
    ("MIT", _GH + "LICENSE/"), ("MIT", _GH + "LICENSE.html"), ("MIT", _GH + "LICENSE.txt.bak"),
    ("MIT", _GH + "licenses/LICENSE"), ("MIT", _GH + "old-licenses/LICENSE"), ("MIT", _GH + "Licences/x/LICENSE"),
    ("MIT", _GH + "docs/../LICENSE"), ("MIT", _GH + "docs//LICENSE"), ("MIT", _GH + "MY-LICENSE"),
    ("MIT", "https://example.com/"), ("MIT", "https://example.com"),
])
def test_offhost_licence_file_near_misses_are_refused(tmp_path, sep_tok, origin, label, url):
    """Shapes the cycle-6 allowlist refused one by one (another REUSE id or case, a query or fragment, an embedded host,
    an unread or other LICENSE-<X>, another extension, a licence-page directory, a dot or empty segment) stay refused,
    now as off the licence hosts, from every origin."""
    assert _OFF_FULL in _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)


def test_offhost_licence_file_is_refused_for_a_term_without_canonical_url(tmp_path, sep_tok):
    """CCBY has no canonical page: an off-host licence file is refused as off the licence hosts."""
    url = _GH + "LICENSE"
    msg = _refused(_curated_case(tmp_path, sep_tok, "licence_urls_noncanonical", "CCBY", "CCBY", url), url)
    assert _OFF_FULL in msg


def test_offhost_refusal_names_the_licence_hosts():
    """The refusal of an off-host URL names the licence hosts and says off-host links are never accepted."""
    t = _decide("MIT").terms[0]
    url = "https://example.com/licenses/by-sa/4.0/legalcode"
    shown, problem = at._check_curated(url, at._NONCANONICAL, t, "text", _POLICY)
    assert shown == "" and problem == f"{at._NONCANONICAL} URL {url!r} {_OFF_FULL}", problem


def test_archived_licence_page_is_refused_with_its_own_spelling():
    """NB (cycle-5 review): an archived spdx page of the term's own id was reported lower-cased ('mit.html, which is not
    MIT'). Any archived page is now refused as off the licence hosts, with the URL as spelt."""
    t = _decide("MIT").terms[0]
    for url in (_WB20 + "https://spdx.org/licenses/MIT.html", _WB20 + "https://spdx.org/licenses/Apache-2.0.html"):
        shown, problem = at._check_curated(url, at._NONCANONICAL, t, "text", _POLICY)
        assert shown == "" and "mit.html" not in problem and repr(url) in problem and _OFF_FULL in problem, problem


@pytest.mark.parametrize("label,url,shown", [
    ("MIT", "https://opensource.org/license/mit", "https://opensource.org/license/mit"),
    ("GFDL-1.3", "https://www.gnu.org/licenses/fdl-1.3.txt", "https://www.gnu.org/licenses/fdl-1.3.txt"),
    ("GFDL-1.3", "https://www.gnu.org/licenses/fdl-1.3.en.html", "https://www.gnu.org/licenses/fdl-1.3.en.html"),
    # a CC legalcode / deed / .txt tail is the canonical page itself (url_key): the clean page is printed
    ("cc-by-4.0", f"{CC}/by/4.0/legalcode", f"{CC}/by/4.0/"), ("cc-by-4.0", f"{CC}/by/4.0/deed.de", f"{CC}/by/4.0/"),
    ("CC-BY-SA-4.0", "http://www.creativecommons.org/licenses/by-sa/4.0/legalcode.txt", f"{CC}/by-sa/4.0/"),
])
def test_noncanonical_still_admits_a_licence_host_variant_of_the_terms_own_page(tmp_path, sep_tok, label, url, shown):
    """licence_urls_noncanonical keeps its one job: a non-canonical licence-host page of the term's own licence is
    printed as spelt; a spelling of the canonical page itself prints the canonical page."""
    text = _curated_case(tmp_path, sep_tok, "licence_urls_noncanonical", label, label, url)()
    assert f"; {shown}: 40 documents" in _section(text, "cur_src")


# ---------------------------------------------------------------------------------------------------------------
# E4 follow-ups (T15): family licence host + clean canonical page for terms without a canonical URL, no explicit ports
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url,want_host", [
    ("CCBY", "https://spdx.org/licenses/CC-BY-4.0.html", "creativecommons.org"),
    ("cc-by-sa", "https://spdx.org/licenses/CC-BY-SA-4.0.html", "creativecommons.org"),
    ("gfdl", "https://spdx.org/licenses/GFDL-1.3-only.html", "gnu.org"),
    ("gfdl", "https://spdx.org/licenses/GFDL-1.3-or-later.html", "gnu.org"),
    ("odc-by", "https://spdx.org/licenses/ODC-By-1.0.html", "opendatacommons.org"),
])
def test_term_without_canonical_url_refuses_other_licence_hosts(tmp_path, sep_tok, origin, label, url, want_host):
    """A term without a canonical URL accepts only a page on that family's own licence host, from every origin
    (licence_urls_noncanonical included); an spdx.org page for CCBY, cc-by-sa, gfdl or odc-by is refused."""
    msg = _refused(_curated_case(tmp_path, sep_tok, origin, label, label, url), url)
    assert f"family's licence host ({want_host})" in msg and f"; {url}" not in msg


@pytest.mark.parametrize("label,url,shown", [
    ("CCBY", f"{CC}/by/4.0/legalcode.txt", f"{CC}/by/4.0/"),
    ("CCBY", f"{CC}/by/3.0/deed.de", f"{CC}/by/3.0/"),
    ("cc-by-sa", f"{CC}/by-sa/4.0/legalcode", f"{CC}/by-sa/4.0/"),
    ("gfdl", "https://www.gnu.org/licenses/fdl-1.3.txt", "https://www.gnu.org/licenses/fdl-1.3.html"),
    ("gfdl", "https://www.gnu.org/licenses/fdl-1.3.en.html", "https://www.gnu.org/licenses/fdl-1.3.html"),
    ("odc-by", "https://opendatacommons.org/licenses/by/summary", "https://opendatacommons.org/licenses/by/1-0/"),
    ("odc-by", "https://opendatacommons.org/licenses/by/1-0/index.html", "https://opendatacommons.org/licenses/by/1-0/"),
])
def test_term_without_canonical_url_under_noncanonical_prints_clean_canonical_page(tmp_path, sep_tok, label, url, shown):
    """Even under licence_urls_noncanonical, a term without a canonical URL prints the clean canonical page of the
    version named on its family's licence host, never the uncleaned spelling."""
    sec = _section(_curated_case(tmp_path, sep_tok, "licence_urls_noncanonical", label, label, url)(), "cur_src")
    assert f"; {shown}: 40 documents" in sec
    assert url not in sec


@pytest.mark.parametrize("url", [
    "https://www.gnu.org:8443/licenses/fdl-1.3.txt",
    "https://www.gnu.org:443/licenses/fdl-1.3.html",
    "http://creativecommons.org:80/licenses/by/4.0/",
    "https://spdx.org:0/licenses/MIT.html",
    "https://www.gnu.org:/licenses/fdl-1.3.html",
    "https://opensource.org:443/license/mit",
    "https://opendatacommons.org:8443/licenses/by/1-0/",
])
def test_explicit_port_is_refused_by_url_problem(url):
    """Any explicit port (including standard ports 80/443, port 0, and an empty trailing colon) is refused."""
    assert at.url_problem(url) == "carries an explicit port"


@pytest.mark.parametrize("origin", _ORIGINS)
@pytest.mark.parametrize("label,url", [
    ("GFDL-1.3", "https://www.gnu.org:8443/licenses/fdl-1.3.txt"),
    ("gfdl", "https://www.gnu.org:8443/licenses/fdl-1.3.txt"),
    ("GFDL-1.3", "https://www.gnu.org:443/licenses/fdl-1.3.html"),
    ("cc-by-4.0", "https://creativecommons.org:8443/licenses/by/4.0/"),
    ("CCBY", "https://creativecommons.org:443/licenses/by/4.0/"),
    ("MIT", "https://spdx.org:443/licenses/MIT.html"),
    ("MIT", "https://opensource.org:8443/license/mit"),
    ("GFDL-1.3", "https://www.gnu.org:/licenses/fdl-1.3.html"),
])
def test_curated_url_with_explicit_port_is_refused_from_every_origin(tmp_path, sep_tok, origin, label, url):
    """Explicit ports in curated licence URLs are refused from every origin (never ignored by url_key or printed)."""
    with pytest.raises(at.AttributionError) as e:
        _curated_case(tmp_path, sep_tok, origin, label, label, url)()
    msg = str(e.value)
    assert f"; {url}" not in msg
    if origin in ("licence_urls", "licence_urls_noncanonical"):
        assert "unusable licence URLs" in msg and "carries an explicit port" in msg
    elif origin == "registry":
        assert "attribution_licence_urls must map licence labels to http(s) URLs" in msg
    else:
        assert "carries an explicit port" in msg and repr(url) in msg


def test_real_registry_curated_urls_are_on_licence_hosts_except_disabled_pg19():
    """Matches the module docstring: every enabled registry entry's curated licence URLs are on licence hosts with no
    explicit port; only the disabled pg19.json placeholder has an off-host fixed licence_url (unadmitted licence)."""
    off_host_fixed = []
    for path in sorted(REAL_SOURCES.glob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        for u in (spec.get("attribution_licence_urls") or {}).values():
            assert at.url_problem(u) is None and at.url_key(u)[0] in at._LICENCE_HOSTS, (path.name, u)
        if spec.get("licence") is not None and spec.get("licence_url"):
            u = spec["licence_url"]
            assert at.url_problem(u) is None, (path.name, u)
            if at.url_key(u)[0] not in at._LICENCE_HOSTS:
                off_host_fixed.append((path.name, spec.get("enabled"), spec.get("licence"), u))
    assert off_host_fixed == [
        ("pg19.json", False, "public-domain-us", "https://huggingface.co/datasets/deepmind/pg19")
    ]
    assert _decide("public-domain-us", "text").decision != "allow"
