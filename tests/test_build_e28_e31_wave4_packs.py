"""CPU-only E28-E31 contract tests. Fictional fixtures are not corpus or review evidence."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools.corpus import build_e28_e31_wave4_packs as p


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    return tmp_path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def group(split, start=0):
    for i in range(start, start + 5000):
        value = f"work-{i}"
        if (int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % 100 == 0) == (
            split == "val"
        ):
            return value
    raise AssertionError("test group search exhausted")


EXPECTED = {
    "e28_clinical_literature": ("pmc_oa", "clinical", 300000),
    "e28_pharmacology": ("plos", "drug", 200000),
    "e28_genomics": ("ebi_training", "genomics", 180000),
    "e28_bioinformatics": ("pmc_oa", "bioinformatics", 170000),
    "e28_medical_education": ("ebi_training", "training", 150000),
    "e29_world_history": ("open_book_history", "history", 350000),
    "e29_philosophy": ("open_book_philosophy", "ethics", 200000),
    "e29_tutoring": ("programming_historian", "explain", 250000),
    "e29_cultural_metadata": ("smithsonian", "catalog", 200000),
    "e30_statistical_models": ("statsmodels", "regression", 300000),
    "e30_causal_inference": ("sklearn", "causal", 200000),
    "e30_data_pipelines": ("sklearn", "pipeline", 250000),
    "e30_probability": ("sympy", "probability", 250000),
    "e31_regression_assertions": ("pytest", "assert", 300000),
    "e31_property_tests": ("proptest", "property", 250000),
    "e31_fix_pairs": ("pytest", "correction", 250000),
    "e31_review_guidance": ("sympy", "debug", 200000),
}
PINS = {
    k: {"revision": sha(k.encode()), "rights_evidence_sha256": sha(("notice-" + k).encode())}
    for k, s in p.SOURCES.items()
    if not s.repo
}
PAIR = "e31_fix_pairs"
CLINICAL = "e28_clinical_literature"
HISTORY = "e29_world_history"
STATS = "e30_statistical_models"
ASSERT = "e31_regression_assertions"
CHECKS = [
    "rights_at_revision",
    "file_or_work_license",
    "human_origin",
    "no_unlicensed_embeds",
    "pii_and_secrets",
    "topic_and_quality",
    "heldout_clean",
    "dedup_and_split",
]


def row(name=ASSERT, *, src=None, n=0, split="train"):
    default, topic, _ = EXPECTED[name]
    src = src or default
    source = p.SOURCES[src]
    key = f"{name}_{split}_{n}"
    revision = source.revision or PINS[src]["revision"]
    lic = source.licenses[0]
    checks = dict.fromkeys(CHECKS, True)
    if name.startswith("e28"):
        checks.update(no_phi=True, article_license_and_exceptions=True)
    if name.startswith("e29"):
        checks["object_cc0_designation" if src == "smithsonian" else "edition_and_asset_rights"] = True
    if name.startswith("e31"):
        checks["human_correction_provenance"] = True
    r = {
        "family": name,
        "source_id": src,
        "revision": revision,
        "doc_id": key,
        "group_id": group(split, 5000 * list(EXPECTED).index(name)),
        "raw_license": lic,
        "license": lic,
        "notice_sha256": sha(b"fixture notice"),
        "attribution": "Fixture author",
        "provenance": "human",
        "num_tokens": 32,
        "pii_redactions": 0,
        "checks": checks,
        "text": f"Test fixture about {topic} with a distinct quoted <eos> and enough words for a record {key}.",
    }
    if source.repo:
        path = {
            "statsmodels": "statsmodels/model.py",
            "sklearn": "sklearn/example.py",
            "sympy": "sympy/stats/model.py",
            "pytest": "testing/test_demo.py",
            "proptest": "proptest/src/tests.rs",
        }[src]
        if name == "e31_review_guidance":
            path = "doc/review.rst"
        path = path.replace(".", "_" + key + ".")
        checks["headers_and_repository_agree"] = True
        r.update(
            path=path, url=source.blob(revision, path), license_url=source.blob(revision, source.notice_file)
        )
    else:
        r.update(url=f"https://{source.hosts[0]}/work/{key}", license_url=p.CC_PAGES[lic] + "/")
    if name == PAIR:
        checks.update(before_after_same_rights=True, authored_pair_same_rights=True)
        r.update(
            context=f"Earlier fixture about a different failing test for {key}.",
            context_revision="1" * 40,
            target_revision=revision,
            context_url=source.blob("1" * 40, r["path"]),
        )
    return r


def write(folder, *items, filename="input.jsonl"):
    path = folder / filename
    opener = gzip.open if filename.endswith(".gz") else open
    with opener(path, "wb") as f:
        for item in items:
            f.write(item if isinstance(item, bytes) else p.canonical(item))
    return path


def pins_file(folder, data=PINS):
    return write(folder, data, filename="pins.json")


def cli(capsys, *args, rc=0):
    actual = p.main(list(map(str, args)))
    out, err = capsys.readouterr()
    assert actual == rc, (out[:300], err[:300])
    if rc == 2:
        assert not out and err.startswith("pack failed")
        return err
    assert not err
    return json.loads(out)


def manifest(folder):
    return json.loads((folder / "manifest.json").read_bytes())


def verify_file(folder, info):
    raw = (folder / info["filename"]).read_bytes()
    assert len(raw) == info["num_bytes"]
    assert sha(raw) == info["sha256"]
    return raw


def test_cli_plan_from_another_directory_is_cpu_only_and_writes_nothing(scratch):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        ORRERY_DISABLE_MMAP="1",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(Path(p.__file__).resolve()), "--dry-run"],
        env=env,
        cwd=scratch,
        capture_output=True,
        check=True,
        timeout=20,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    info = json.loads(result.stdout)
    assert info["mode"] == "plan" and info["dry_run"] is True
    assert not result.stderr and not list(scratch.iterdir())
    assert set(info["experts"]) == {"e28", "e29", "e30", "e31"}
    assert set(info["families"]) == set(EXPECTED)
    assert len(info["sources"]) == 12 and len(PINS) == 7
    assert sum(s["revision"] is None for s in info["sources"].values()) == 7
    for e in info["experts"]:
        assert (
            sum(f["weight_millionths"] for k, f in info["families"].items() if k.startswith(e)) == 1_000_000
        )
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"


@pytest.mark.parametrize("name", EXPECTED)
def test_every_recipe_family_is_admitted_only_with_all_evidence(name):
    r = row(name)
    spec = p.validate_record(r, PINS)
    assert spec.weight_millionths == EXPECTED[name][2]
    assert spec.loader()["loss_mask_sidecar"] == ("lossmask" if name == PAIR else "")
    for key in list(r["checks"]):
        r["checks"][key] = 1
        with pytest.raises(p.Rejected, match="review"):
            p.validate_record(r, PINS)
        r["checks"][key] = True
    for key in r:
        with pytest.raises(p.Rejected):
            p.validate_record({k: v for k, v in r.items() if k != key}, PINS)


def test_all_source_routes_with_reviewed_recipe_paths():
    for name, spec in p.FAMILIES.items():
        for src in spec.sources:
            p.validate_record(row(name, src=src), PINS)


def test_root_only_glob_patterns_do_not_cross_into_subdirectories():
    assert p.matches("model.py", "*.py")
    assert not p.matches("sub/model.py", "*.py")


@pytest.mark.parametrize("name", [n for n in EXPECTED if n[:3] in ("e28", "e29")])
def test_snapshots_do_not_self_pin(name):
    with pytest.raises(p.Rejected, match="revision"):
        p.validate_record(row(name), {})
    with pytest.raises(p.Rejected, match="revision"):
        p.validate_record(dict(row(name), revision="7" * 64), PINS)


@pytest.mark.parametrize(
    "data",
    [
        {},
        [],
        {"unknown": PINS["plos"]},
        {"pytest": PINS["plos"]},
        {"plos": {"revision": "1" * 64}},
        {"plos": dict(PINS["plos"], rights_evidence_sha256="abcd")},
        {"pmc_oa": dict(PINS["pmc_oa"], revision="A" * 64)},
        {"plos": dict(PINS["plos"], other=True)},
        b'{"plos":{},"plos":{}}',
    ],
)
def test_bad_snapshot_pins_abort(scratch, capsys, data):
    cli(capsys, "--dry-run", "--pins", pins_file(scratch, data), rc=2)


@pytest.mark.parametrize(
    "changes",
    [
        {"raw_license": "Apache-2.0"},
        {"license": "GPL-3.0"},
        {"license": "MIT OR Apache-2.0"},
        {"license": "CC-BY-NC-SA-4.0", "raw_license": "CC-BY-NC-SA-4.0"},
        {"license": "unknown", "raw_license": "unknown"},
        {"revision": "1" * 40},
        {"provenance": "synthetic"},
        {"attribution": " "},
        {"notice_sha256": "9" * 63},
        {"notice_sha256": "G" * 64},
        {"num_tokens": 15},
        {"num_tokens": True},
        {"num_tokens": 8193},
        {"pii_redactions": -1},
        {"pii_redactions": False},
        {"url": "http://github.com/other"},
        {"url": "https://github.com/unrelated"},
        {"license_url": "https://spdx.org/licenses/MIT.html"},
        {"text": "entirely off topic"},
        {"source_id": "proptest"},
        {"source_id": []},
        {"family": []},
        {"family": "e32_foo"},
        {"synthetic": False},
        {"group_id": None},
        {"checks": True},
        {"checks": {"rights_at_revision": True}},
    ],
)
def test_bad_evidence_rejected(changes):
    with pytest.raises(p.Rejected):
        p.validate_record(dict(row(), **changes), PINS)


@pytest.mark.parametrize(
    "text",
    [
        "SPDX-License-Identifier: Apache-2.0",
        "GNU General Public License",
        "CC BY-NC 4.0",
        "CC-BY-SA-4.0",
        "no-training",
        "All rights reserved",
        "noncommercial only",
        "not for AI training",
        "Model training is prohibited.",
        "Do not train",
        "LLM-generated",
        "No AI",
        "MACHINE GENERATED",
        "AUTOGENERATED",
        "As an AI language model",
        "fake@example.invalid",
        "a%2540example.invalid",
        "api_key = placeholder",
        '"api_key": "secret_value_123456"',
        '"password": "my_password_1234"',
        '"secret": "my_secret_value_1"',
        '"access_token": "tok_1234567890"',
        "AWS_SECRET_ACCESS_KEY=placeholder",
        "hf_" + "a" * 24,
        "sk-proj-" + "A" * 24,
        "-----BEGIN ENCRYPTED PRIVATE KEY-----",
        "Bearer test_fixture",
        "\\".join(("C" + ":", "Users", "fixture")),
        "/".join(("", "home", "alice", "notes.txt")),
        "/".join(("", "Users", "bob", "doc.txt")),
        "/".join(("", "root", "secret.txt")),
        "\\\\" + "\\".join(("fileserver", "share", "doc.txt")),
        "http://127.0.0.1/path",
        "a\u200bb",
        "bad\x00value",
        "bad\ud800value",
    ],
)
def test_conflicting_terms_privacy_and_header_checks_on_both_sides(text):
    for field in ("text", "attribution", "context"):
        candidate = row(PAIR)
        candidate[field] += "\n" + text
        with pytest.raises(p.Rejected):
            p.validate_record(candidate, PINS)


@pytest.mark.parametrize(
    "part",
    [
        "patient name: example",
        "MRN 12345",
        "date of birth",
        "Case report",
        "Patient ID",
        "43-year-old patient",
        "555-123-4567",
        "discharge summary",
    ],
)
def test_medical_rejects_patient_identifiers_and_narratives(part):
    with pytest.raises(p.Rejected, match="patient_data"):
        p.validate_record(dict(row(CLINICAL), text="Clinical " + part), PINS)


@pytest.mark.parametrize(
    "url",
    [
        "http://pmc.ncbi.nlm.nih.gov/doc",
        "https://pmc.ncbi.nlm.nih.gov.evil.invalid/doc",
        "https://doi.org/../doc",
        "https://doi.org/id?token=value",
        "https://user@doi.org/id",
        "https://doi.org/id#more",
        "https://doi.org/%2e%2e/",
        "https://[broken",
        "https://localhost/id",
    ],
)
def test_evidence_url_host_and_scope(url):
    for field in ("url", "license_url"):
        with pytest.raises(p.Rejected):
            p.validate_record(dict(row(CLINICAL), **{field: url}), PINS)


def test_source_specific_licenses():
    pmc = row(CLINICAL)
    pmc.update(license=p.CC0, raw_license=p.CC0, license_url=p.CC_PAGES[p.CC0])
    p.validate_record(pmc, PINS)
    for name, wrong in (("e29_cultural_metadata", p.BY), (HISTORY, p.CC0), (STATS, "MIT")):
        with pytest.raises(p.Rejected, match="license"):
            p.validate_record(dict(row(name), license=wrong, raw_license=wrong), PINS)
    for raw in ("MIT OR Apache-2.0", "Apache-2.0 OR MIT"):
        choice = dict(
            row("e31_property_tests"),
            raw_license=raw,
            text=f"// SPDX-License-Identifier: {raw}\nproperty check",
        )
        p.validate_record(choice, {})
        with pytest.raises(p.Rejected):
            p.validate_record(dict(row(), raw_license=raw), {})


@pytest.mark.parametrize(
    "name,path",
    [
        (ASSERT, "testing/../else.py"),
        (ASSERT, "testing/data/override.py"),
        (ASSERT, "testing/folder/vendor/mod.py"),
        (ASSERT, "testing/.//mod.py"),
        (ASSERT, "testing/a.py\n"),
        (ASSERT, "src\\secret.py"),
        (ASSERT, "testing/foo.pt"),
        (ASSERT, "docs/test.py"),
        (STATS, "statsmodels/foo/tests/results/test.py"),
        (STATS, "statsmodels/datasets/t.py"),
        ("e30_causal_inference", "sklearn/tests/data/ex.py"),
        ("e30_probability", "sympy/crypto/tests/test.py"),
        ("e31_property_tests", "proptest/tests/fixtures/ok.rs"),
        ("e31_review_guidance", "sympy/stats/test.py"),
    ],
)
def test_path_checks_even_when_blob_url_matches(name, path):
    r = row(name)
    r.update(path=path, url=p.SOURCES[r["source_id"]].blob(r["revision"], path))
    with pytest.raises(p.Rejected, match="source_path"):
        p.validate_record(r, PINS)


@pytest.mark.parametrize("field", ["context_revision", "target_revision", "url", "context_url", "context"])
def test_correction_provenance_and_copy_guard(field):
    r = row(PAIR)
    r[field] = {
        "context_revision": r["revision"],
        "target_revision": "2" * 40,
        "url": r["context_url"],
        "context_url": r["url"],
        "context": "duplicate   " + r["text"],
    }[field]
    with pytest.raises(p.Rejected):
        p.validate_record(r, PINS)


def test_mixed_gzip_dry_run_and_verified_publication(scratch, capsys, monkeypatch):
    rows = [row(n) for n in EXPECTED]
    rows[-1]["text"] += " — café"
    a = write(scratch, *rows[:10], filename="a.jsonl.gz")
    b = write(scratch, *rows[10:], b"garbage\n")
    pins = pins_file(scratch)
    dest = scratch / "demo"
    args = ["--input", a, "--input", b, "--pins", pins, "--output-dir", dest]
    before = set(scratch.iterdir())
    with monkeypatch.context() as patch:
        patch.setattr(Path, "mkdir", lambda *a, **kw: pytest.fail("dry run created staging"))
        dry = cli(capsys, "--dry-run", *args)
    assert set(scratch.iterdir()) == before
    assert (dry["seen"], dry["accepted"], dry["rejected"]) == (18, 17, 1)
    assert dry["rejected_by_reason"] == {"invalid_json": 1}
    result = cli(capsys, *args)
    assert result == manifest(dest)
    assert result["accepted"] == dry["accepted"] and result["absent_families"] == []
    assert result["token_counts_verified"] is False
    assert str(scratch) not in json.dumps(result)
    for r in rows:
        name = r["family"]
        folder = dest / name
        info = manifest(folder)
        assert info["complete"] is False and info["doc_counts"] == {"val": 0, "train": 1}
        assert result["families"][name]["manifest_sha256"] == sha((folder / "manifest.json").read_bytes())
        assert json.loads(verify_file(folder, info["reviewed_jsonl"]["train"])) == r
        assert info["license_counts"] == {r["license"]: 1}
    other = scratch / "repeat"
    assert cli(capsys, *args[:-1], other) == result
    assert (dest / "manifest.json").read_bytes() == (other / "manifest.json").read_bytes()


def test_stream_reader_never_slurps_or_loses_the_following_line(monkeypatch):
    class Bounded(io.BytesIO):
        def read(self, *_):
            pytest.fail("reader used bulk read")

        def readline(self, limit=-1):
            assert 0 < limit <= 17
            return super().readline(limit)

    monkeypatch.setattr(p, "MAX_LINE", 16)
    stream = Bounded(b"a\n" + b"x" * 1000 + b"\nb\n" + b"q" * 16)
    it = p.lines(stream)
    assert next(it) == b"a\n" and stream.tell() == 2
    assert list(it) == [None, b"b\n", b"q" * 16]


def test_malformed_rows_drained_and_reasons_are_private(scratch, capsys):
    path = write(
        scratch,
        b"X" * (p.MAX_LINE * 2 + 8) + b"\n",
        b"\xff\n",
        b"{}\n",
        b'{"checks":{"a":false,"a":true}}\n',
        b'{"n":NaN}\n',
        b'{"n":1e400}\n',
        b"[" * 5000 + b"]" * 5000 + b"\n",
        b"null\n",
        b"\n",
        dict(row(), attribution="fixture@example.invalid"),
        row(),
        filename="bad.jsonl.gz",
    )
    info = cli(capsys, "--dry-run", "--input", path)
    assert (info["accepted"], info["rejected"]) == (1, 10)
    assert info["rejected_by_reason"] == {
        "oversize": 1,
        "duplicate_json_key": 1,
        "invalid_json": 3,
        "invalid_number": 2,
        "invalid_record": 2,
        "privacy": 1,
    }
    assert "fixture@example" not in json.dumps(info)


@pytest.mark.parametrize("opener,closer", [(b"[", b"]"), (b'{"k":', b"}")])
def test_json_depth_limit_is_explicit_and_platform_independent(opener, closer, monkeypatch):
    # An array or object at the permitted boundary parses on both platforms.
    depth = 256  # The repository's explicit JSON admission limit.
    assert p.MAX_JSON_DEPTH == depth
    at_limit = opener * depth + b"null" + closer * depth
    assert p.parse(at_limit) is not None

    # Reject before recursive JSON decoding, regardless of the host parser's stack limit.
    with monkeypatch.context() as patch:
        patch.setattr(p.json, "loads", lambda *a, **kw: pytest.fail("depth guard ran after JSON decoding"))
        with pytest.raises(p.Rejected, match="^invalid_json$"):
            p.parse(opener + at_limit + closer)


def test_json_depth_guard_ignores_brackets_and_escaped_quotes_inside_strings():
    text = '"' + '[' * 5000 + '}' * 5000 + '\\' + '"' + '{' * 5000 + '\\' * 2
    row_with_literal = {"text": text, "checks": {"valid": True}, "tail": [1, 2]}
    assert p.parse(p.canonical(row_with_literal)) == row_with_literal


def test_cross_input_dedup_group_split_and_expert_filter(scratch, capsys):
    original = dict(row(HISTORY), text="Explain how history works in this fixture.")
    another = dict(row("e29_tutoring"), text="  " + original["text"].upper().replace(" ", "  "))
    same_id = dict(original, text="An unrelated history passage")
    a = write(scratch, original, row(), filename="a.jsonl")
    b = write(scratch, same_id, another, row(HISTORY, split="val"), filename="b.jsonl")
    info = cli(
        capsys, "--dry-run", "--expert", "E29", "--input", a, "--input", b, "--pins", pins_file(scratch)
    )
    assert info["rejected_by_reason"] == {"duplicate": 2, "family": 1}
    assert info["families"][HISTORY]["doc_counts"] == {"train": 1, "val": 1}


def test_document_split_matches_first_64_bits_and_cannot_change_across_code_passages(scratch, capsys):
    one = row()
    two = dict(one, doc_id="second", text="assert 6 == 3 + 3")
    three = dict(one, doc_id="third", group_id=group("val"), text="assert twice(3) == 6")
    out = scratch / "pack"
    info = cli(capsys, "--input", write(scratch, one, two, three), "--out", out)
    assert info["rejected_by_reason"] == {"work_conflict": 1}
    assert info["families"][ASSERT]["doc_counts"] == {"train": 2, "val": 0}
    assert [json.loads(line) for line in (out / ASSERT / "train.jsonl").read_bytes().splitlines()] == [
        one,
        two,
    ]


def test_doi_dual_publication_blocked(scratch, capsys):
    pmc = dict(row(CLINICAL), group_id="doi:10.12345/example")
    plos = dict(row("e28_pharmacology"), group_id="https://doi.org/10.12345/EXAMPLE")
    r = cli(capsys, "--dry-run", "--input", write(scratch, pmc, plos), "--pins", pins_file(scratch))
    assert r["accepted"] == 1 and r["rejected_by_reason"] == {"work_conflict": 1}


def test_cannot_regroup_an_article_or_disagree_with_its_doi(scratch, capsys):
    pmc = dict(row(CLINICAL), group_id="work1", url="https://doi.org/10.12345/example")
    other = dict(row("e28_pharmacology"), group_id="10.12345/example")
    different = dict(row(CLINICAL, n=1), group_id="10.12345/unrelated", url=pmc["url"])
    again = dict(row(CLINICAL, n=2), group_id="work2", url=pmc["url"])
    report = cli(
        capsys,
        "--dry-run",
        "--input",
        write(scratch, pmc, other, different, again),
        "--pins",
        pins_file(scratch),
    )
    assert report["accepted"] == 1 and report["rejected_by_reason"] == {"doi_conflict": 1, "work_conflict": 2}


def test_code_passage_cannot_be_reused_as_prose(scratch, capsys):
    code = dict(row(), text="We assert that History is the fixture subject.")
    prose = dict(row(HISTORY), text=code["text"])
    result = cli(capsys, "--input", write(scratch, code, prose), "--dry-run", "--pins", pins_file(scratch))
    assert result["rejected_by_reason"] == {"duplicate": 1}


def test_case_changes_preserved_and_pair_context_also_deduplicated(scratch, capsys):
    pair = dict(row(PAIR), context="assert Colour == 'Blue'", text="assert colour == 'Blue'")
    different = dict(row(n=1), text="assert colour == 'blue'")
    copy = dict(row(n=2), text=pair["context"] + "\r\n")
    info = cli(capsys, "--dry-run", "--input", write(scratch, pair, different, copy))
    assert info["accepted"] == 2 and info["rejected_by_reason"] == {"duplicate": 1}


@pytest.mark.parametrize("field", ["context", "text"])
@pytest.mark.parametrize(
    "phrase", ["one two three", "one two three four five six seven eight nine ten eleven twelve thirteen"]
)
def test_heldout_exact_short_and_13gram_on_both_pair_segments(scratch, capsys, field, phrase):
    ref = write(scratch, {"text": phrase.upper()}, filename="heldout.jsonl.gz")
    candidate = row(PAIR)
    candidate[field] = ("prefix " + phrase + " suffix") if len(phrase.split()) >= 13 else phrase + "."
    result = cli(capsys, "--dry-run", "--input", write(scratch, candidate, row(n=1)), "--eval-reference", ref)
    assert result["heldout_references"] == 1 and result["accepted"] == 1
    assert result["rejected_by_reason"] == {"heldout_overlap": 1}
    assert result["heldout_texts_sha256"] == sha(p.canonical(phrase.upper()))


@pytest.mark.parametrize(
    "reference",
    [b"", b'{"text":""}\n', b"[]\n", b"BAD\n", b"X" * (p.MAX_LINE + 3)],
    ids=["empty", "blank-text", "array", "broken", "oversize"],
)
def test_invalid_reference_aborts_entire_build(scratch, capsys, reference):
    ref = write(scratch, reference, filename="reference.jsonl")
    out = scratch / "pack"
    cli(capsys, "--input", write(scratch, row()), "--eval-reference", ref, "--out", out, rc=2)
    assert not out.exists()


def test_no_empty_output_and_strict_mode_aborts(scratch, capsys):
    out = scratch / "pack"
    bad = write(scratch, b"null\n")
    assert cli(capsys, "--input", bad, "--out", out, rc=1)["error"] == "no admitted records"
    assert not out.exists()
    mixed = write(scratch, row(), b"bad\n")
    for extras in ([], ["--dry-run"]):
        report = cli(capsys, "--input", mixed, "--out", out, "--fail-on-reject", *extras, rc=1)
        assert report["error"] == "rejected records" and report["accepted"] == 1
        assert set(scratch.iterdir()) == {mixed}


def test_truncated_gzip_after_success_does_not_publish(scratch, capsys):
    out = scratch / "pack"
    good = write(scratch, row())
    bad = write(scratch, row(n=1), filename="bad.jsonl.gz")
    bad.write_bytes(bad.read_bytes()[:-4])
    cli(capsys, "--input", good, "--input", bad, "--out", out, rc=2)
    assert set(scratch.iterdir()) == {good, bad}


def test_staging_io_error_and_hash_mismatch_leave_no_output(scratch, capsys, monkeypatch):
    inputs = write(scratch, row())
    args = ["--input", inputs, "--out", scratch / "pack"]
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError("sensitive.example.invalid")

        patch.setattr(p, "write_manifest", fail)
        assert "sensitive" not in cli(capsys, *args, rc=2)
    assert set(scratch.iterdir()) == {inputs}
    monkeypatch.setattr(p.hashlib, "file_digest", lambda *a: hashlib.sha256(b"changed"))
    assert "verification" in cli(capsys, *args, rc=2)
    assert set(scratch.iterdir()) == {inputs}


def test_no_overwrite_no_escape_or_weight_input(scratch, capsys):
    path = write(scratch, row())
    for dest in (
        scratch,
        p.LANE,
        scratch / "missing_parent" / "forbidden",
        scratch / ".." / "forbidden",
        "//fileserver/share/forbidden",
        "\\\\fileserver/share\\forbidden",
        scratch / "out.safetensors",
    ):
        cli(capsys, "--input", path, "--out", dest, rc=2)
    for ext in (".pt", ".GGUF", ".safetensors", ".pt.jsonl", ".gguf.jsonl.gz"):
        cli(capsys, "--input", scratch / ("unused" + ext), "--dry-run", rc=2)
    cli(capsys, "--input", path, rc=2)
    cli(capsys, "--out", scratch / "empty", rc=2)
    assert set(scratch.iterdir()) == {path}

    sub = scratch / "sub"
    sub.mkdir()
    sub_in = write(sub, row())
    if os.name == "nt":
        junc = scratch / "junc_dir"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(sub)],
            capture_output=True, text=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.returncode == 0, proc.stderr
        try:
            cli(capsys, "--input", junc / sub_in.name, "--dry-run", rc=2)
            cli(capsys, "--input", path, "--out", junc / "pack", rc=2)
        finally:
            os.rmdir(junc)


def test_committed_wave4_builder_recipes_verify(capsys):
    assert p.DEFAULT_BUILDERS_DIR.is_dir()
    info = cli(capsys, "--dry-run", "--recipes-dir", p.DEFAULT_BUILDERS_DIR)
    assert set(info["experts"]) == {"e28", "e29", "e30", "e31"}


class LiteralStub:
    """Unit tests can run without the optional local tokenizer."""

    @staticmethod
    def encode(text, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=[40 + byte for byte in text.encode()])


def counted(candidate, tok):
    r = dict(candidate)
    spec = p.FAMILIES[r["family"]]
    text = (r["path"] + "\n" if spec.kind == "code" else "") + r["text"]
    parts = [r["context"], text] if spec.kind == "paired" else [text]
    lengths = [len(tok.encode(t, add_special_tokens=False).ids) for t in parts]
    r["num_tokens"] = 2 + sum(lengths)
    return r


def test_binary_shard_rollover_and_segment_supervision(scratch, capsys, monkeypatch):
    tok = LiteralStub()
    monkeypatch.setattr(p, "load_tokenizer", lambda _: tok)
    rows = [
        counted(row(PAIR, n=n, split=split), tok)
        for n, split in enumerate(("train", "val", "train", "train"))
    ]
    limit = rows[0]["num_tokens"] * 2
    out = scratch / "pack"
    args = ["--input", write(scratch, *rows), "--tokenizer-dir", scratch, "--shard-tokens", limit]
    dry = cli(capsys, *args, "--dry-run")
    assert dry["missing_splits"] == [] and dry["accepted"] == 4 and not out.exists()
    report = cli(capsys, *args, "--out", out)
    assert report["token_counts_verified"]
    folder = out / PAIR
    meta = manifest(folder)
    assert meta["format_version"] == 2 and meta["complete"] and meta["kind"] == "midtrain-structured"
    assert meta["doc_ranges"] == {"tokenizer_skip": [0, 0], "val": [0, 1], "train": [1, 4]}
    train = meta["shards"]["train_shards"]
    assert [x["doc_range"] for x in train] == [[1, 3], [3, 4]]
    sides = meta["sidecars"]["lossmask"]
    assert sides["fill_inserted"] == 1 and sides["fill_pad"] == 0
    for info, side, batch in zip(
        [meta["shards"]["val"], *train],
        [sides["val"], *sides["train_shards"]],
        [[rows[1]], [rows[0], rows[2]], [rows[3]]],
        strict=True,
    ):
        buf, mask = verify_file(folder, info), verify_file(folder, side)
        actual = struct.unpack(f"<{info['num_tokens']}H", buf)
        expected, supervision = [], []
        for r in batch:
            ctx, target = r["context"].encode(), r["text"].encode()
            expected.extend([15, *(40 + b for b in ctx + target), 2])
            supervision.extend([0] * (1 + len(ctx)) + [1] * (len(target) + 1))
        assert list(actual) == expected and list(mask) == supervision


def test_no_binary_publication_for_missing_split_miscount_or_wrong_pin(scratch, capsys, monkeypatch):
    tok = LiteralStub()
    correct = counted(row(), tok)
    wrong = dict(counted(row(split="val"), tok), num_tokens=25)
    path = write(scratch, correct, wrong)
    out = scratch / "pack"
    args = ["--input", path, "--tokenizer", pins_file(scratch), "--out", out]
    assert "hash mismatch" in cli(capsys, *args, rc=2)
    monkeypatch.setattr(p, "load_tokenizer", lambda _: tok)
    info = cli(capsys, *args, rc=1)
    assert info["missing_splits"] == [ASSERT] and info["rejected_by_reason"] == {"token_count_mismatch": 1}
    assert "binary output" in info["error"] and not out.exists()
    info = cli(capsys, *args, "--dry-run", "--shard-tokens", 16)
    assert info["rejected_by_reason"] == {"over_shard_budget": 1, "token_count_mismatch": 1}
    assert not out.exists()


@pytest.mark.parametrize("bad", [0, 2, 15, 39, 32768, 65536])
def test_reject_control_or_out_of_range_tokens(bad):
    tok = SimpleNamespace(encode=lambda *a, **kw: SimpleNamespace(ids=[bad]))
    with pytest.raises(p.Rejected, match="content_ids"):
        p.encode(row(), p.FAMILIES[ASSERT], tok)


@pytest.mark.skipif(not os.environ.get("WAVE4_TOKENIZER_JSON"), reason="optional pinned local tokenizer")
def test_real_pinned_tokenizer_for_every_family(scratch, capsys):
    path = Path(os.environ["WAVE4_TOKENIZER_JSON"])
    tok = p.load_tokenizer(path)
    rows = [counted(row(name, split=split), tok) for name in EXPECTED for split in ("val", "train")]
    out = scratch / "pack"
    report = cli(
        capsys,
        "--tokenizer",
        path,
        "--input",
        write(scratch, *rows),
        "--out",
        out,
        "--fail-on-reject",
        "--pins",
        pins_file(scratch),
    )
    assert report["accepted"] == 34 and report["rejected"] == 0 and not report["absent_families"]
    for r in rows:
        name = r["family"]
        folder = out / name
        meta = manifest(folder)
        assert meta["complete"] and meta["tokenizer_json_sha256"] == p.TOKENIZER_SHA256
        split = "train" if "_train_" in r["doc_id"] else "val"
        info = meta["shards"]["train_shards"][0] if split == "train" else meta["shards"]["val"]
        buf = verify_file(folder, info)
        ids = struct.unpack(f"<{r['num_tokens']}H", buf)
        assert ids[0] == 15 and ids[-1] == 2 and min(ids[1:-1]) >= 40
        prefix = (
            r.get("context", "")
            if name == PAIR
            else (r["path"] + "\n" if p.FAMILIES[name].kind == "code" else "")
        )
        assert tok.decode(list(ids[1:-1]), skip_special_tokens=False) == prefix + r["text"]
        if name == PAIR:
            spec = meta["sidecars"]["lossmask"]
            side = spec["val"] if split == "val" else spec["train_shards"][0]
            mask = verify_file(folder, side)
            assert len(mask) == len(ids) and mask[0] == 0 and mask[-1] == 1
            assert tok.decode([i for i, flag in zip(ids, mask, strict=True) if flag]) == r["text"]
        else:
            assert "sidecars" not in meta
