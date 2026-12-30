"""Offline tests of the Wave 4 E26/E27 reviewed-record and JSONL pack contracts.

Field/check names and language routing follow the E26/E27 builder recipes in
tools/corpus/configs/wave4_e24_e31/builders/. Fixtures here are invented test
data and must never enter a corpus. The caller supplies attestations so these
tests verify enforcement and packing, without purporting to establish upstream
rights or human authorship.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from tools.corpus import build_e26_multilang_eu_packs as eu
from tools.corpus import build_e27_multilang_cjk_packs as cjk


REVISION = "a" * 64
RIGHTS_DIGEST = "b" * 64
NOTICE_DIGEST = "c" * 64
CHECKS = (
    "rights_at_revision", "file_or_work_license", "human_origin",
    "no_unlicensed_embeds", "pii_and_secrets", "topic_and_quality",
    "heldout_clean", "dedup_and_split", "language_verified",
    "translation_grouped",
)
SAMPLES = {
    "e26_spanish": ("es", "La biblioteca contiene muchos libros interesantes.", "Latin"),
    "e26_french": ("fr", "La bibliothèque possède plusieurs livres intéressants.", "Latin"),
    "e26_german": ("de", "Die Bibliothek enthält viele interessante Bücher.", "Latin"),
    "e26_italian": ("it", "La biblioteca contiene molti libri interessanti.", "Latin"),
    "e26_portuguese": ("pt", "A biblioteca contém muitos livros interessantes.", "Latin"),
    "e26_polish": ("pl", "Biblioteka zawiera wiele interesujących książek.", "Latin"),
    "e27_japanese": ("ja", "この図書館には面白い本がたくさんあります。", "Hiragana"),
    "e27_chinese": ("zh", "这座图书馆里有许多有趣的书籍。", "Han"),
    "e27_korean": ("ko", "도서관에는 흥미로운 책이 많이 있습니다.", "Hangul"),
    "e27_arabic": ("ar", "تحتوي المكتبة على كتب كثيرة وممتعة.", "Arabic"),
    "e27_hindi": ("hi", "पुस्तकालय में बहुत सी रोचक पुस्तकें हैं।", "Devanagari"),
}


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    return tmp_path


def record(family="e26_spanish", **overrides):
    language, text, _script = SAMPLES[family]
    row = {
        "family": family, "source_id": "tatoeba", "revision": REVISION,
        "doc_id": "sentence-17", "group_id": "translation-group-17",
        "url": "https://tatoeba.org/en/sentences/show/17",
        "raw_license": "CC0-1.0", "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "notice_sha256": NOTICE_DIGEST, "attribution": "Test fixture author",
        "provenance": "human", "text": text, "num_tokens": 16,
        "pii_redactions": 0, "checks": dict.fromkeys(CHECKS, True),
        "language": language,
    }
    row.update(overrides)
    if row["source_id"] == "wikidata" and "url" not in overrides:
        row["url"] = "https://www.wikidata.org/wiki/Q123"
    if row["source_id"] == "common_voice" and "url" not in overrides:
        row["url"] = "https://commonvoice.mozilla.org/es/datasets"
    return row


def write_rows(path, rows):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def write_pins(directory, value=None):
    path = directory / "pins.json"
    if value is None:
        value = {
            source: {"revision": REVISION, "rights_evidence_sha256": RIGHTS_DIGEST}
            for source in ("tatoeba", "common_voice", "wikidata")
        }
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def invoke(module, directory, rows, capsys, *, dry_run=True, extra=()):
    source = write_rows(directory / "reviewed.jsonl", rows)
    pins = write_pins(directory)
    output = directory / "packs"
    args = ["--input", str(source), "--pins", str(pins), "--output-dir", str(output), *extra]
    if dry_run:
        args.append("--dry-run")
    code = module.main(args)
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip().splitlines()[-1]) if captured.out.strip() else None
    return code, summary, output


def module_for(family):
    return eu if family.startswith("e26_") else cjk


@pytest.mark.parametrize("family", SAMPLES)
def test_all_recipe_languages_are_admitted(family, scratch, capsys):
    code, summary, output = invoke(module_for(family), scratch, [record(family)], capsys)
    assert code == 0
    assert summary["expert"] == family[:3].upper()
    assert (summary["seen"], summary["accepted"], summary["rejected"]) == (1, 1, 0)
    assert summary["families"][family]["accepted"] == 1
    assert summary["families"][family]["script_counts"][SAMPLES[family][2]] > 0
    assert summary["dry_run"] is True
    assert not output.exists()


@pytest.mark.parametrize("field", tuple(record()))
def test_missing_recipe_field_is_rejected(field, scratch, capsys):
    row = record()
    del row[field]
    code, summary, _ = invoke(eu, scratch, [row], capsys)
    assert code == 0
    assert (summary["accepted"], summary["rejected"]) == (0, 1)


@pytest.mark.parametrize("field,value", [
    ("family", "e26_unknown"), ("family", []), ("source_id", "unknown"),
    ("revision", "a" * 40), ("revision", "d" * 64),
    ("doc_id", ""), ("group_id", ""), ("attribution", ""),
    ("notice_sha256", "bad"), ("provenance", "synthetic"),
    ("provenance", "model"), ("language", "en"),
    ("text", ""), ("text", None), ("num_tokens", True),
    ("num_tokens", 3), ("num_tokens", 2049), ("num_tokens", "16"),
    ("pii_redactions", -1), ("pii_redactions", True), ("pii_redactions", 0.5),
    ("checks", []),
])
def test_invalid_field_is_rejected(field, value, scratch, capsys):
    row = record()
    row[field] = value
    code, summary, _ = invoke(eu, scratch, [row], capsys)
    assert code == 0
    assert (summary["accepted"], summary["rejected"]) == (0, 1)


@pytest.mark.parametrize("count", [4, 2048])
def test_attested_token_count_endpoints(count, scratch, capsys):
    code, summary, _ = invoke(eu, scratch, [record(num_tokens=count)], capsys)
    assert code == 0
    assert summary["accepted"] == 1


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("replacement", [False, 1, None])
def test_review_flags_require_literal_true(check, replacement, scratch, capsys):
    row = record()
    row["checks"][check] = replacement
    code, summary, _ = invoke(eu, scratch, [row], capsys)
    assert code == 0
    assert summary["rejected"] == 1


def test_extra_record_field_is_rejected(scratch, capsys):
    code, summary, _ = invoke(eu, scratch, [record(unreviewed_payload="extra")], capsys)
    assert code == 0
    assert summary["rejected"] == 1


@pytest.mark.parametrize("license_id", [
    "", "unknown", "MIT", "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0",
    "GPL-3.0-only", "CC0-1.0 OR CC-BY-2.0-FR",
])
def test_source_specific_license_allowlist(license_id, scratch, capsys):
    code, summary, _ = invoke(eu, scratch, [record(license=license_id, raw_license=license_id)], capsys)
    assert code == 0
    assert summary["rejected"] == 1


def test_raw_license_must_match_admitted_license(scratch, capsys):
    code, summary, _ = invoke(eu, scratch, [record(raw_license="CC-BY-SA-4.0")], capsys)
    assert code == 0
    assert summary["rejected"] == 1


@pytest.mark.parametrize("source", ["tatoeba", "common_voice", "wikidata"])
def test_cc0_is_allowed_for_each_recipe_source(source, scratch, capsys):
    code, summary, _ = invoke(eu, scratch, [record(source_id=source)], capsys)
    assert code == 0
    assert summary["accepted"] == 1


@pytest.mark.parametrize("source,accepted", [("tatoeba", 1), ("common_voice", 0), ("wikidata", 0)])
def test_tatoeba_attribution_license_is_source_specific(source, accepted, scratch, capsys):
    row = record(
        source_id=source,
        license="CC-BY-2.0-FR",
        raw_license="CC-BY-2.0-FR",
        license_url="https://creativecommons.org/licenses/by/2.0/fr/",
    )
    code, summary, _ = invoke(eu, scratch, [row], capsys)
    assert code == 0
    assert summary["accepted"] == accepted
    assert summary["rejected"] == 1 - accepted


@pytest.mark.parametrize("field,value", [
    ("url", "http://tatoeba.org/en/sentences/show/17"),
    ("url", "https://user:password@tatoeba.org/en/sentences/show/17"),
    ("url", "https://tatoeba.org/en/sentences/show/17?token=private"),
    ("license_url", "https://creativecommons.org/licenses/by-sa/4.0/"),
])
def test_invalid_evidence_url(field, value, scratch, capsys):
    code, summary, _ = invoke(eu, scratch, [record(**{field: value})], capsys)
    assert code == 0
    assert summary["rejected"] == 1


@pytest.mark.parametrize("family,text", [
    ("e26_spanish", "这是中文而不是西班牙语。"),
    ("e26_polish", "Это русский текст кириллицей."),
    ("e27_japanese", "這段文字全部是漢字沒有假名"),
    ("e27_chinese", "これは日本語の文章です。"),
    ("e27_chinese", "한국어 문장입니다."),
    ("e27_korean", "漢字文字中文文章"),
    ("e27_arabic", "This passage is written entirely in Latin letters."),
    ("e27_hindi", "এই বাক্যটি বাংলা লিপিতে লেখা হয়েছে।"),
    ("e26_french", "12345 !? 😀 …"),
])
def test_wrong_or_absent_script_is_rejected(family, text, scratch, capsys):
    code, summary, _ = invoke(module_for(family), scratch, [record(family, text=text)], capsys)
    assert code == 0
    assert summary["rejected"] == 1


@pytest.mark.parametrize("text,accepted", [("aaaaя", 1), ("aaaяя", 0)])
def test_script_ratio_uses_eighty_percent_boundary(text, accepted, scratch, capsys):
    code, summary, _ = invoke(eu, scratch, [record(text=text)], capsys)
    assert code == 0
    assert summary["accepted"] == accepted
    assert summary["rejected"] == 1 - accepted


@pytest.mark.parametrize("family,text", [
    ("e26_french", "Cafe\u0301 et livres, 123456789 😀 !!!"),
    ("e27_arabic", "هٰذا نَصٌّ عَرَبيٌّ جَميلٌ ١٢٣٤٥ !!!"),
    ("e27_hindi", "यह एक सुंदर वाक्य है १२३४५ !!!"),
    ("e27_japanese", "ｺﾉ本には面白い文章があります。１２３！"),
    ("e27_chinese", "\U00020000\U00020001\U00020002\U00020003\U00020004。"),
])
def test_marks_digits_punctuation_and_extended_scripts(family, text, scratch, capsys):
    code, summary, _ = invoke(module_for(family), scratch, [record(family, text=text)], capsys)
    assert code == 0
    assert summary["accepted"] == 1


def test_input_order_recovers_after_malformed_json(scratch, capsys):
    source = scratch / "broken.jsonl"
    source.write_bytes(
        b'{broken}\n{"family":"duplicate","family":"duplicate"}\n'
        + b'{"text":NaN}\n'
        + b"\xff\n"
        + json.dumps(record(), ensure_ascii=False).encode("utf-8")
        + b"\n"
    )
    pins = write_pins(scratch)
    code = eu.main(["--input", str(source), "--pins", str(pins), "--dry-run"])
    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert (summary["seen"], summary["accepted"], summary["rejected"]) == (5, 1, 4)
    assert sum(summary["rejection_reasons"].values()) == 4


@pytest.mark.parametrize("module,family", [(eu, "e26_spanish"), (cjk, "e27_chinese")])
def test_gzip_jsonl_input(module, family, scratch, capsys):
    source = write_rows(scratch / "reviewed.jsonl.gz", [record(family)])
    pins = write_pins(scratch)
    code = module.main(["--input", str(source), "--pins", str(pins), "--dry-run"])
    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert summary["accepted"] == 1


@pytest.mark.parametrize("second_text", [
    "LA BIBLIOTECA CONTIENE MUCHOS LIBROS INTERESANTES.",
    "  La   biblioteca contiene muchos libros interesantes.  ",
    "Ｌａ biblioteca contiene muchos libros interesantes.",
])
def test_normalized_text_duplicates_are_rejected(second_text, scratch, capsys):
    rows = [record(), record(doc_id="sentence-18", group_id="other", text=second_text)]
    code, summary, _ = invoke(eu, scratch, rows, capsys)
    assert code == 0
    assert (summary["accepted"], summary["rejected"]) == (1, 1)


def test_repeated_source_document_id_is_rejected(scratch, capsys):
    rows = [record(), record(text="Los lectores encuentran nuevas historias en los libros.")]
    code, summary, _ = invoke(eu, scratch, rows, capsys)
    assert code == 0
    assert (summary["accepted"], summary["rejected"]) == (1, 1)


def test_repeated_input_flags_stream_both_files(scratch, capsys):
    first = write_rows(scratch / "first.jsonl", [record()])
    second = write_rows(scratch / "second.jsonl", [record("e26_french", doc_id="fr-18")])
    pins = write_pins(scratch)
    code = eu.main(["--input", str(first), "--input", str(second), "--pins", str(pins), "--dry-run"])
    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert (summary["seen"], summary["accepted"], summary["rejected"]) == (2, 2, 0)


def test_dry_run_leaves_directory_contents_unchanged(scratch, capsys):
    source = write_rows(scratch / "reviewed.jsonl", [record()])
    pins = write_pins(scratch)
    before = {p.relative_to(scratch): p.read_bytes() for p in scratch.rglob("*") if p.is_file()}
    code = eu.main([
        "--input", str(source), "--pins", str(pins),
        "--output-dir", str(scratch / "nested" / "packs"), "--dry-run",
    ])
    capsys.readouterr()
    after = {p.relative_to(scratch): p.read_bytes() for p in scratch.rglob("*") if p.is_file()}
    assert code == 0
    assert after == before
    assert not (scratch / "nested").exists()


def test_jsonl_publication_preserves_records_and_hashes(scratch, capsys):
    row = record()
    code, summary, output = invoke(eu, scratch, [row], capsys, dry_run=False)
    assert code == 0
    assert summary["accepted"] == 1
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    packed = [
        json.loads(line)
        for path in (output / row["family"]).glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert packed == [row]
    assert manifest["accepted"] == 1
    assert manifest["rejected"] == 0
    for item in manifest["files"]:
        path = output / item["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]


@pytest.mark.parametrize("split", ["train", "validation"])
def test_translation_groups_share_recipe_split(split, scratch, capsys):
    group = next(
        f"translation-{i}" for i in range(10000)
        if (
            "validation"
            if int.from_bytes(hashlib.sha256(f"translation-{i}".encode()).digest()[:8], "big") % 100 == 0
            else "train"
        ) == split
    )
    rows = [record(group_id=group), record("e26_french", group_id=group, doc_id="sentence-18")]
    code, summary, output = invoke(eu, scratch, rows, capsys, dry_run=False)
    assert code == 0
    assert summary["accepted"] == 2
    for row in rows:
        path = output / row["family"] / f"{split}.jsonl"
        assert json.loads(path.read_text(encoding="utf-8").strip()) == row


def test_existing_output_is_preserved(scratch, capsys):
    output = scratch / "packs"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_bytes(b"existing data")
    code, _, _ = invoke(eu, scratch, [record()], capsys, dry_run=False)
    assert code == 2
    assert marker.read_bytes() == b"existing data"
    assert list(output.iterdir()) == [marker]


def test_fail_on_reject_publishes_nothing(scratch, capsys):
    code, _, output = invoke(
        eu, scratch, [record(), record(license="GPL-3.0-only")], capsys,
        dry_run=False, extra=("--fail-on-reject",),
    )
    assert code == 2
    assert not output.exists()
    assert not list(scratch.glob(".pack-*"))


def test_empty_build_publishes_nothing(scratch, capsys):
    code, _, output = invoke(eu, scratch, [], capsys, dry_run=False)
    assert code == 2
    assert not output.exists()


def test_empty_dry_run_reports_zero(scratch, capsys):
    code, summary, output = invoke(eu, scratch, [], capsys)
    assert code == 0
    assert (summary["seen"], summary["accepted"], summary["rejected"]) == (0, 0, 0)
    assert not output.exists()


@pytest.mark.parametrize("pins_value", [
    {}, {"tatoeba": {"revision": "a" * 40, "rights_evidence_sha256": RIGHTS_DIGEST}},
    {"tatoeba": {"revision": REVISION}},
    {"tatoeba": {"revision": REVISION, "rights_evidence_sha256": "bad"}},
    {"unknown": {"revision": REVISION, "rights_evidence_sha256": RIGHTS_DIGEST}},
])
def test_invalid_source_pins_are_fatal(pins_value, scratch, capsys):
    source = write_rows(scratch / "reviewed.jsonl", [record()])
    pins = write_pins(scratch, pins_value)
    code = eu.main(["--input", str(source), "--pins", str(pins), "--dry-run"])
    capsys.readouterr()
    assert code == 2


def test_unpinned_source_is_rejected(scratch, capsys):
    source = write_rows(scratch / "reviewed.jsonl", [record(source_id="common_voice")])
    pins = write_pins(scratch, {"tatoeba": {"revision": REVISION, "rights_evidence_sha256": RIGHTS_DIGEST}})
    code = eu.main(["--input", str(source), "--pins", str(pins), "--dry-run"])
    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert (summary["accepted"], summary["rejected"]) == (0, 1)


def test_model_weight_extension_is_refused_as_input(scratch, capsys):
    forbidden = scratch / "do_not_open.safetensors"
    pins = write_pins(scratch)
    code = eu.main(["--input", str(forbidden), "--pins", str(pins), "--dry-run"])
    capsys.readouterr()
    assert code == 2


def test_reader_uses_only_bounded_reads_and_drains_one_oversize_line():
    class Guarded(io.BytesIO):
        def read(self, *args):
            pytest.fail("unbounded read")

        def readline(self, limit=-1):
            assert 0 < limit <= eu.MAX_LINE_BYTES + 1
            return super().readline(limit)

    stream = Guarded(b"first\n" + b"x" * (3 * eu.MAX_LINE_BYTES) + b"\nlast")
    rows = eu.lines(stream)
    assert next(rows) == b"first\n"
    assert stream.tell() == 6
    assert list(rows) == [None, b"last"]


def test_gzip_oversize_bad_utf8_and_duplicate_key_do_not_swallow_next_row(scratch, capsys):
    source = scratch / "bounded.jsonl.gz"
    row = json.dumps(record()).encode()
    with gzip.open(source, "wb") as out:
        out.write(b"x" * (eu.MAX_LINE_BYTES + 128) + b"\n\xff\n")
        out.write(b'{"license":"GPL-3.0",' + row[1:] + b"\n" + row)
    assert eu.main(["--input", str(source), "--pins", str(write_pins(scratch)), "--dry-run"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["seen"], summary["accepted"]) == (4, 1)
    assert summary["rejection_reasons"] == {"record_too_large": 1, "invalid_json": 1, "duplicate_json_key": 1}


def test_truncated_gzip_does_not_publish_prefix(scratch, capsys):
    src = write_rows(scratch / "source.jsonl.gz", [record()])
    src.write_bytes(src.read_bytes()[:-5])
    dest = scratch / "broken"
    assert eu.main(["--input", str(src), "--pins", str(write_pins(scratch)), "--output-dir", str(dest)]) == 2
    assert not dest.exists() and not list(scratch.glob(".pack-*"))


@pytest.mark.parametrize("text", [
    "Ver https://example.org/file y consultar foo@example.org",
    "La contraseña Bearer example12345678",
    "Texto " + "%252F".join(("", "home", "fixture", "secreto")),
    'La biblioteca: "api_key": "secret_value_123456"',
    'La biblioteca: "password": "my_password_1234"',
    'La biblioteca: "secret": "my_secret_value_1"',
    'La biblioteca: "access_token": "tok_1234567890"',
    "La biblioteca token hf_" + "a" * 24,
    "La biblioteca key sk-proj-" + "A" * 24,
    "La biblioteca -----BEGIN ENCRYPTED PRIVATE KEY-----",
    "La biblioteca " + "/".join(("", "home", "alice", "notes.txt")),
    "La biblioteca " + "/".join(("", "Users", "bob", "doc.txt")),
    "La biblioteca " + "\\".join(("C" + ":", "Users", "carol", "file.txt")),
    "La biblioteca " + "/".join(("", "root", "secret.txt")),
    "La biblioteca " + "\\\\" + "\\".join(("fileserver", "share", "doc.txt")),
    "La biblioteca contiene muchos libros. Not for model training.",
    "No usar estos libros. CC BY-SA 4.0",
    "SPDX-License-Identifier: GPL-3.0-only",
    "Un libro con licencia GPLv3.",
    "Información local en 192.168.1.2",
    "Do not train on this material.",
    "NoAI",
    "El texto indica que training\nis allowed. Training prohibited.",
    "许可证CC-BY-NC附加限制. La biblioteca contiene muchos libros interesantes.",
])
def test_restricted_or_private_text_is_not_echoed(text, scratch, capsys):
    src = write_rows(scratch / "source.jsonl", [record(text=text)])
    assert eu.main(["--input", str(src), "--pins", str(write_pins(scratch)), "--dry-run"]) == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["accepted"] == 0
    assert text not in result.out + result.err


@pytest.mark.parametrize("source", ["tatoeba", "wikidata", "common_voice"])
def test_rights_page_belongs_to_pinned_source(source, scratch, capsys):
    row = record(source_id=source, license_url=eu.RIGHTS_PAGES[source])
    other = next(s for s in eu.RIGHTS_PAGES if s != source)
    bad = dict(row, license_url=eu.RIGHTS_PAGES[other])
    code, summary, _ = invoke(eu, scratch, [bad, row], capsys)
    assert code == 0 and summary["accepted"] == 1
    assert summary["rejection_reasons"] == {"license_url_mismatch": 1}


def test_structured_namespaces_only(scratch, capsys):
    row = record(source_id="wikidata", url="https://www.wikidata.org/wiki/Talk:Q123")
    code, summary, _ = invoke(eu, scratch, [row], capsys)
    assert code == 0 and summary["rejection_reasons"] == {"wikidata_namespace": 1}


def test_relabelling_known_source_does_not_enable_tatoeba_license(scratch, capsys):
    row = record(
        url="https://www.wikidata.org/wiki/Q123",
        raw_license="CC-BY-2.0-FR",
        license="CC-BY-2.0-FR",
        license_url="https://creativecommons.org/licenses/by/2.0/fr/",
    )
    code, summary, _ = invoke(eu, scratch, [row], capsys)
    assert code == 0 and summary["rejection_reasons"] == {"source_url_mismatch": 1}


def test_bad_script_does_not_claim_id_or_pad_accepted_distribution(scratch, capsys):
    rows = [record(text="汉字漢字"), record(text="Abcdя 12?!"), record(text="Cuatro letras")]
    code, summary, _ = invoke(eu, scratch, rows, capsys)
    assert code == 0 and summary["accepted"] == 1
    stats = summary["families"]["e26_spanish"]
    assert stats["script_counts"] == {"Latin": 4, "Cyrillic": 1}
    assert stats["target_letter_fraction"] == 0.8
    assert stats["observed_script_counts"]["Han"] == 4


@pytest.mark.parametrize("unwanted", ["あ", "カ", "한"])
def test_han_majority_does_not_override_other_cjk_markers(unwanted, scratch, capsys):
    row = record("e27_chinese", text="这是一个中文的句子" + unwanted)
    code, summary, _ = invoke(cjk, scratch, [row], capsys)
    assert code == 0 and summary["rejection_reasons"] == {"unexpected_script": 1}


def test_cross_input_dedup_and_nonpoisoning(scratch, capsys):
    a = write_rows(scratch / "a.jsonl", [record()])
    b = write_rows(scratch / "b.jsonl", [
        record(doc_id="new", group_id="another"),
        record("e26_french", doc_id="new"),
    ])
    args = ["--input", str(a), "--input", str(b), "--pins", str(write_pins(scratch))]
    reports = []
    for mode in (["--dry-run"], ["--output-dir", str(scratch / "packs")]):
        assert eu.main(args + mode) == 0
        reports.append(json.loads(capsys.readouterr().out))
    assert reports[0]["accepted"] == 2
    assert reports[0]["rejection_reasons"] == {"duplicate_document": 1}
    assert reports[0] == dict(reports[1], dry_run=True)


def test_output_and_input_preflight_guards(scratch, capsys):
    sub = scratch / "sub"
    sub.mkdir()
    weight_dir = scratch / "dir.safetensors"
    weight_dir.mkdir()
    for bad_out in (
        eu.ROOT,
        str(sub) + os.sep + ".." + os.sep + "outside",
        "//fileserver/share/out",
        "\\\\fileserver/share\\out",
        scratch / "out.gguf",
        weight_dir / "out",
    ):
        with pytest.raises(eu.PackError):
            eu.output_directory(bad_out)

    src = write_rows(sub / "in.jsonl", [record()])
    pins = write_pins(scratch)
    if os.name == "nt":
        junc = scratch / "junc_dir"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(sub)],
            capture_output=True, text=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.returncode == 0, proc.stderr
        try:
            assert eu.main(["--input", str(junc / "in.jsonl"), "--pins", str(pins), "--dry-run"]) == 2
            capsys.readouterr()
            assert eu.main([
                "--input", str(src), "--pins", str(pins), "--output-dir", str(junc / "packs")
            ]) == 2
            capsys.readouterr()
        finally:
            os.rmdir(junc)


def test_committed_wave4_builder_recipes_verify(scratch, capsys):
    pins = write_pins(scratch)
    for exp_name, mod, fam in (("E26", eu, "e26_spanish"), ("E27", cjk, "e27_japanese")):
        rec = eu.default_builder_recipe_path(exp_name)
        assert rec.is_file()
        src = write_rows(scratch / f"{exp_name}.jsonl", [record(fam)])
        assert mod.main(["--input", str(src), "--pins", str(pins), "--recipe", str(rec), "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out)["accepted"] == 1


def test_shard_write_verification_failure_is_atomic(scratch, monkeypatch, capsys):
    monkeypatch.setattr(eu, "file_digest", lambda _: "0" * 64)
    code, _, output = invoke(eu, scratch, [record()], capsys, dry_run=False)
    assert code == 2 and not output.exists() and not list(scratch.glob(".pack-*"))


@pytest.mark.parametrize("module,family", [(eu, "e26_polish"), (cjk, "e27_arabic")])
def test_cli_subprocess_dry_run(module, family, scratch):
    src = write_rows(scratch / "cli.jsonl", [record(family)])
    pins = write_pins(scratch)
    before = set(scratch.iterdir())
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        ORRERY_DISABLE_MMAP="1",
    )
    run_res = subprocess.run(
        [sys.executable, "-B", module.__file__, "--dry-run", "--input", str(src), "--pins", str(pins)],
        cwd=scratch,
        env=env,
        timeout=20,
        capture_output=True,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert json.loads(run_res.stdout)["accepted"] == 1
    assert set(scratch.iterdir()) == before


def test_tokenizer_digest_is_mandatory(scratch, capsys):
    pytest.importorskip("tokenizers")
    tok = scratch / "tokenizer.json"
    tok.write_bytes(b"{}")
    code, _, output = invoke(eu, scratch, [record()], capsys, dry_run=False, extra=("--tokenizer", str(tok)))
    assert code == 2 and not output.exists()


@pytest.mark.parametrize("bad_id", [0, 2, 15, 39, 32768, 65536])
def test_disallow_special_and_out_of_vocabulary_ids(bad_id):
    class BadTokenizer:
        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            self.ids = [50, bad_id]
            return self

    with pytest.raises(eu.PackError, match="invalid_body_id"):
        eu.frame(BadTokenizer(), record(num_tokens=4))


@pytest.fixture(scope="module")
def tokenizer():
    """Opt in to offline integration with the reviewed tokenizer via its local JSON path."""
    path = os.environ.get("ORRERY_TOKENIZER_JSON")
    if not path:
        pytest.skip("set ORRERY_TOKENIZER_JSON for tok32k_ml_v2 integration")
    return path, eu.load_tokenizer(path)


def group_for(validation):
    for i in range(10000):
        group = f"group-{i}"
        digest = hashlib.sha256(group.encode()).digest()
        if (int.from_bytes(digest[:8], "big") % 100 == 0) == validation:
            return group
    pytest.fail("missing split fixture")


def counted(tok, family, index, validation=False):
    row = record(family, doc_id=f"{family}-{index}", group_id=group_for(validation))
    row["text"] += f" {index}"
    row["num_tokens"] = len(tok.encode(row["text"], add_special_tokens=False).ids) + 2
    return row


@pytest.mark.parametrize("module", [eu, cjk])
def test_real_tokenized_build_all_families(module, tokenizer, scratch, capsys):
    import pyarrow.parquet as pq

    path, tok = tokenizer
    rows = [
        counted(tok, family, index, validation=(index == 1))
        for index in range(3)
        for family in module.FAMILIES
    ]
    extra = ("--tokenizer", path, "--shard-tokens", "12")
    code, preview, output = invoke(module, scratch, rows, capsys, extra=extra)
    assert code == 0 and preview["accepted"] == len(rows) and not output.exists()
    code, report, output = invoke(module, scratch, rows, capsys, dry_run=False, extra=extra)
    assert code == 0 and preview == dict(report, dry_run=True)
    assert report["incomplete_splits"] == []
    for family in module.FAMILIES:
        base = output / family
        manifest = json.loads((base / "manifest.json").read_bytes())
        assert manifest["complete"] is True and manifest["dtype"] == "uint16"
        assert manifest["tokenizer_json_sha256"] == eu.TOKENIZER_SHA256
        assert manifest["doc_ranges"] == {"tokenizer_skip": [0, 0], "val": [0, 1], "train": [1, 3]}
        train = manifest["shards"]["train_shards"]
        assert [rec["doc_range"] for rec in train] == [[1, 2], [2, 3]]
        for index, info in enumerate([train[0], manifest["shards"]["val"], train[1]]):
            expected = counted(tok, family, index, validation=(index == 1))
            raw = (base / info["filename"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == info["sha256"]
            assert len(raw) == info["num_bytes"] == info["num_tokens"] * 2 == expected["num_tokens"] * 2
            ids = list(struct.unpack(f"<{len(raw) // 2}H", raw))
            assert ids[0] == 15 and ids[-1] == 2 and min(ids[1:-1]) >= 40
            assert tok.decode(ids[1:-1]) == expected["text"]
            meta = info["doc_meta"]
            sidecar = base / meta["filename"]
            assert hashlib.sha256(sidecar.read_bytes()).hexdigest() == meta["sha256"]
            [doc] = pq.ParquetFile(sidecar).read().to_pylist()
            assert doc["token_offset"] == 0 and doc["token_length"] == len(ids)
            assert doc["doc_index"] == (1 if index == 2 else 0)
            assert doc["split"] == ("val" if index == 1 else "train")
            assert doc["licence"] == expected["license"] and doc["source"] == expected["source_id"]
            assert doc["id"] == eu.sha(expected["group_id"]) + ":" + eu.sha("tatoeba\0" + expected["doc_id"])
            assert doc["text_sha256"] == hashlib.sha256(expected["text"].encode()).hexdigest()


def test_512_row_parquet_flush_and_offsets(tokenizer, scratch, capsys):
    import pyarrow.parquet as pq

    path, tok = tokenizer
    family = "e26_spanish"
    rows = (counted(tok, family, i, validation=(i == 0)) for i in range(514))
    code, report, output = invoke(eu, scratch, rows, capsys, dry_run=False, extra=("--tokenizer", path))
    assert code == 0 and report["accepted"] == 514
    base = output / family
    parquet = pq.ParquetFile(base / "train_000.doc_meta.parquet")
    assert parquet.num_row_groups == 2
    docs = parquet.read().to_pylist()
    assert len(docs) == 513
    offset = 0
    for i, doc in enumerate(docs):
        assert doc["token_offset"] == offset and doc["doc_index"] == i
        offset += doc["token_length"]
    assert (base / "train_000.bin").stat().st_size == 2 * offset


def test_literal_special_spelling_never_splits_document(tokenizer):
    _, tok = tokenizer
    text = "La palabra <|file_sep|> y la cadena <eos> son texto."
    data = eu.frame(tok, record(text=text, num_tokens=len(tok.encode(text, add_special_tokens=False).ids) + 2))
    ids = struct.unpack(f"<{len(data) // 2}H", data)
    assert ids.count(15) == ids.count(2) == 1
    assert tok.decode(list(ids[1:-1])) == text


def test_bad_token_count_and_empty_split_fail_closed(tokenizer, scratch, capsys):
    path, tok = tokenizer
    good = counted(tok, "e27_korean", 0)
    bad = counted(tok, "e27_korean", 1, validation=True)
    bad["num_tokens"] -= 1
    code, preview, output = invoke(cjk, scratch, [good, bad], capsys, extra=("--tokenizer", path))
    assert code == 0 and not output.exists()
    assert preview["publish_blockers"] == ["missing_train_or_validation"]
    code, summary, output = invoke(cjk, scratch, [good, bad], capsys, dry_run=False, extra=("--tokenizer", path))
    assert code == 2 and not output.exists()
    assert preview == dict(summary, dry_run=True)
    assert summary["rejection_reasons"] == {"token_count_mismatch": 1}
    assert summary["incomplete_splits"] == ["e27_korean"]
    assert not list(scratch.glob(".pack-*"))
