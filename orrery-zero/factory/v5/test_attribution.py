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
             "source_id": source["name"], "licence": licence, "family": family,
             "url": f"https://example.org/{prefix}/{i}" if url else None, "path": None} for i in range(n)]
    fam = root / family
    with sw.FamilyShardWriter(fam, tok, tok_dir, family, sources=[source], gate_config_sha256=GATE, shard_tokens=400,
                              val_frac=0.2) as w:
        bodies = sw.encode_bodies(tok, family, [(None, d["text"]) for d in docs])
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


def test_cli_writes_notice_lf_ascii_and_nothing_on_failure(release, tmp_path, capsys):
    out = tmp_path / "out"
    rc = at.main(["--manifests", str(release), "--out", str(out), "--sources", str(_empty_registry(tmp_path))])
    assert rc == 0
    raw = (out / "NOTICE.md").read_bytes()
    assert raw and b"\r" not in raw and raw.decode("ascii") == _compile([release], tmp_path)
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
    assert d.decision == "allow", raw
    assert at.derive_licence_url(raw, d.elected, d.cls, _POLICY) == url
    assert at.derive_licence_url(raw, d.elected, d.cls) == url  # default policy


@pytest.mark.parametrize("raw,canon", [
    ("mit", "MIT"), ("MIT", "MIT"), ("Mit", "MIT"), ("apache-2.0", "Apache-2.0"), ("APACHE-2.0", "Apache-2.0"),
    ("Apache-2.0", "Apache-2.0"), ("bsd-3-clause", "BSD-3-Clause"), ("Bsd-2-Clause", "BSD-2-Clause"),
    (" isc ", "ISC")])
def test_spdx_url_and_id_use_the_canonical_case(raw, canon):
    d = _decide(raw, "code")
    assert d.decision == "allow" and d.cls == "permissive"
    assert at.derive_licence_url(raw, d.elected, d.cls, _POLICY) == f"https://spdx.org/licenses/{canon}.html"
    assert at.licence_id(raw, d.elected, _POLICY) == canon


def test_bare_gfdl_tag_has_no_version_so_no_url():
    d = _decide("gfdl")
    assert d.decision == "allow" and at.derive_licence_url("gfdl", d.elected, d.cls, _POLICY) == ""


def test_spdx_id_outside_permissive_ids_gets_no_url():
    assert at.derive_licence_url("Foo-1.0", "foo-1.0", "permissive", _POLICY) == ""
    assert at.derive_licence_url("CCBY", "ccby", "attribution", _POLICY) == ""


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
    with pytest.raises(at.AttributionError, match="no licence URL is available"):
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
    assert text.isascii() or "\r" not in text


def test_real_registry_pes2o_ccby_still_fails_closed_without_an_override(tmp_path, sep_tok):
    root = tmp_path / "f"
    _make(root, sep_tok, "papers", _real_entry("cp_pes2o"), "CCBY", prefix="p")
    with pytest.raises(at.AttributionError, match="'CCBY' requires attribution but no licence URL is available"):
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
    assert "CC-BY-4.0 AND MIT" in text
    assert "https://creativecommons.org/licenses/by/4.0/; https://spdx.org/licenses/MIT.html" in text
    # a CC URL beside MIT must not replace MIT: both terms stay
    root2 = tmp_path / "g"
    _make(root2, sep_tok, "open_licensed", {**WIKI, "name": "and_src"}, "MIT https://creativecommons.org/licenses/by/4.0/")
    text2 = _compile([root2], tmp_path)
    assert "MIT AND CC-BY-4.0" in text2 and "https://spdx.org/licenses/MIT.html" in text2


@pytest.mark.parametrize("label", ["cc-by-4.0 AND ccby", "ccby AND https://creativecommons.org/licenses/by/4.0/"])
def test_and_expression_with_a_term_without_url_fails_closed(tmp_path, sep_tok, label):
    root = tmp_path / "f"
    _make(root, sep_tok, "open_licensed", {**WIKI, "name": "and_src"}, label)
    with pytest.raises(at.AttributionError, match="no licence URL for term.*'ccby'"):
        _compile([root], tmp_path)
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"licence_urls": {label: "https://creativecommons.org/licenses/by/4.0/"}}))
    assert "https://creativecommons.org/licenses/by/4.0/" in _compile([root], tmp_path, overrides=ov)


def test_gate_accepts_a_compiled_notice(release, tmp_path):
    from orrery import push_to_hf

    assert push_to_hf.NOTICE_SCHEMA_LINE == f"Schema: {at.NOTICE_SCHEMA}"
    rel = tmp_path / "rel"
    rel.mkdir()
    (rel / "LICENSE").write_text("MIT licence text\n", encoding="utf-8")
    at.write_attribution([release], rel, sources_dir=_empty_registry(tmp_path))
    assert push_to_hf.check_release_notice(rel) == ["NOTICE.md"]
