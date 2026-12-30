"""Offline Wave-4 contracts and adversarial preflight tests.

The numeric format, framing and manifest layout follow the Wave-2 E12-E15
builder contract and exact six-decimal apportionment. Records here are synthetic
validator fixtures, not training data, source samples, rights evidence, or
corpus readiness claims.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shutil
from uuid import uuid4

import pytest

from tools.corpus import build_wave4_e24_e31_recipes as recipes


EXPECTED = {
    "e24": "dynamic_programming graph_algorithms data_structures complexity_optimization",
    "e25": "lean4_proofs type_theory tla_specs smt_proofs",
    "e26": "spanish french german italian portuguese polish",
    "e27": "japanese chinese korean arabic hindi",
    "e28": "clinical_literature pharmacology genomics bioinformatics medical_education",
    "e29": "world_history philosophy tutoring cultural_metadata",
    "e30": "statistical_models causal_inference data_pipelines probability",
    "e31": "regression_assertions property_tests fix_pairs review_guidance",
}
PERMISSIVE = {
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0",
    "CC-BY-4.0", "CC-BY-2.0-FR",
}


@pytest.fixture
def scratch():
    folder = recipes.LANE / (".test-wave4-" + uuid4().hex)
    folder.mkdir()
    try:
        yield folder
    finally:
        assert folder.resolve().parent == recipes.LANE
        assert folder.name.startswith(".test-wave4-")
        shutil.rmtree(folder)


def fixture_record(name="e24_dynamic_programming", source_id=None):
    family = recipes.BY_NAME[name]
    source_id = source_id or family.sources[0]
    source = recipes.SOURCES[source_id]
    path_by_source = {
        "algorithms_python": "dynamic_programming/example.py",
        "algorithms_cpp": "dynamic_programming/example.cpp",
        "ac_library": "atcoder/example.hpp",
        "mathlib4": "Mathlib/Logic/Example.lean",
        "lean4": "src/Lean/Example.lean",
        "tla_modules": "modules/Example.tla",
        "z3": "src/smt/example.cpp",
        "statsmodels": "statsmodels/regression/example.py",
        "sklearn": "sklearn/example.py",
        "sympy": "sympy/stats/example.py",
        "pytest": "src/_pytest/example.py",
        "proptest": "proptest/src/example/mod.rs",
    }
    if name == "e31_review_guidance":
        path_by_source.update(pytest="doc/en/example.rst", sympy="doc/src/example.rst")
    row = {
        "family": name, "source_id": source_id,
        "revision": source["revision"] or "0" * 40,
        "doc_id": "fixture-document-1", "group_id": "fixture-work-1",
        "url": source["source_url"], "raw_license": source["license_allowlist"][0],
        "license": source["license_allowlist"][0], "license_url": source["rights_url"],
        "notice_sha256": hashlib.sha256(b"fixture notice").hexdigest(),
        "attribution": "Fixture Author", "provenance": "human",
        "text": (family.terms[0] if family.terms else "Original educational passage")
                + " fixture passage for validator tests.",
        "num_tokens": family.min_tokens, "pii_redactions": 0,
        "checks": {key: True for key in recipes.family_config(family)["required_checks"]},
    }
    if family.extensions or family.kind == "paired":
        row["path"] = path_by_source[source_id]
        repo = source["dataset_id"].removeprefix("github/")
        row["url"] = f"https://github.com/{repo}/blob/{row['revision']}/{row['path']}"
    if family.language:
        row["language"] = family.language
    if family.kind == "paired":
        row["context"] = "Human-authored earlier state with a documented failing assertion."
        row["text"] = "Human-authored corrected state with the regression assertion."
        row["context_revision"] = "1" * 40
        row["target_revision"] = row["revision"]
        row["context_url"] = f"https://github.com/{repo}/blob/{row['context_revision']}/{row['path']}"
    return row


@pytest.mark.parametrize("expert", EXPECTED)
def test_delivered_configs_have_exact_decimal_mixes_and_loader_contract(expert):
    root = recipes.LANE / recipes.DEFAULT_OUT_DIR
    builder_raw = (root / "builders" / f"{expert}_builder.json").read_bytes()
    builder = json.loads(builder_raw)
    names = [f"{expert}_{suffix}" for suffix in EXPECTED[expert].split()]
    assert builder["expert"] == expert.upper()
    assert builder["wave"] == 4 and builder["tier"] == "32x1B"
    assert [f["name"] for f in builder["families"]] == names
    assert sum(f["weight_millionths"] for f in builder["families"]) == 1_000_000
    assert all(type(f["weight_millionths"]) is int for f in builder["families"])
    assert builder["packing"]["dtype"] == "uint16"
    assert builder["packing"]["file_sep_token_id"] == 15
    assert builder["packing"]["eos_token_id"] == 2
    assert len(set(builder["admission"]["heldout"]["suites"])) == 24
    assert builder["admission"]["default"] == "reject"
    recipes.scan_for_leaks(recipes.parse_json(builder_raw))
    comparable = []
    for target, prefix in (
        ("node1", f"{recipes.NODE1_ROOT}/{expert}_packs"),
        ("bucket", f"{recipes.BUCKET_ROOT}/data"),
    ):
        raw = (root / target / f"{expert}_families_{target}.json").read_bytes()
        rows = json.loads(raw, parse_float=Decimal)
        assert len(re.findall(rb'"weight": [01]\.[0-9]{6},', raw)) == len(names)
        assert sum((row["weight"] for row in rows), Decimal(0)) == Decimal("1.000000")
        assert [row["name"] for row in rows] == names
        for row, spec in zip(rows, builder["families"], strict=True):
            assert row["weight"].as_tuple().exponent == -6 and row["weight"] > 0
            assert row["weight"] * 1_000_000 == spec["weight_millionths"]
            assert row.pop("manifest") == f"{prefix}/{row['name']}/manifest.json"
            assert row["fim_rate"] == (Decimal("0.25") if spec["kind"] == "code" else 0)
            assert row["loss_mask_sidecar"] == ("lossmask" if spec["kind"] == "paired" else "")
        comparable.append(rows)
        recipes.validate_mix(raw, expert, target,
                             recipes.NODE1_ROOT if target == "node1" else recipes.BUCKET_ROOT)
    assert comparable[0] == comparable[1]


def test_source_allowlists_and_candidate_pin_status_are_explicit():
    assert set(recipes.RECIPES) == {f"e{i}" for i in range(24, 32)}
    for source in recipes.SOURCES.values():
        assert source["license_allowlist"] and set(source["license_allowlist"]) <= PERMISSIVE
        assert source["rights_url"].startswith("https://")
        if source["revision"] is None:
            assert source["revision_required_before_ingestion"] is True
        else:
            assert re.fullmatch(r"[0-9a-f]{40}", source["revision"])
            assert source["revision"] in source["rights_url"]


def test_language_families_cover_roadmap_languages_without_overlap():
    european = [f.language for f in recipes.RECIPES["e26"]]
    global_languages = [f.language for f in recipes.RECIPES["e27"]]
    assert european == ["es", "fr", "de", "it", "pt", "pl"]
    assert global_languages == ["ja", "zh", "ko", "ar", "hi"]
    assert not set(european) & set(global_languages)
    for expert in ("e26", "e27"):
        for family in recipes.RECIPES[expert]:
            spec = recipes.family_config(family)
            assert "language" in spec["required_fields"]
            assert {"language_verified", "translation_grouped"} <= set(spec["required_checks"])


def test_regeneration_is_deterministic_and_check_mode_is_read_only(scratch):
    out = scratch / "generated"
    assert recipes.write_configs(out) == 24
    original = {p.relative_to(out): p.read_bytes() for p in out.glob("*/*.json")}
    assert len(original) == 24
    assert recipes.write_configs(out) == 24
    assert all((out / name).read_bytes() == data for name, data in original.items())
    modified = {p: p.stat().st_mtime_ns for p in out.glob("*/*.json")}
    assert recipes.write_configs(out, check=True) == 24
    assert {p: p.stat().st_mtime_ns for p in out.glob("*/*.json")} == modified
    damaged = out / "builders/e31_builder.json"
    damaged.write_bytes(b"{}")
    assert recipes.main(["--out-dir", str(out), "--check"]) == 1
    assert damaged.read_bytes() == b"{}"


def test_custom_roots_and_unknown_upload_file_fail_before_overwrite(scratch):
    out = scratch / "generated"
    assert recipes.write_configs(out, "/data/reviewed", "/bucket/reviewed") == 24
    assert b"/data/reviewed/e24_packs/" in (out / "node1/e24_families_node1.json").read_bytes()
    assert b"/bucket/reviewed/data/" in (out / "bucket/e24_families_bucket.json").read_bytes()
    surprise = out / "bucket/debug.txt"
    surprise.write_bytes(b"keep this file unchanged")
    before = {p: p.read_bytes() for p in out.glob("*/*")}
    with pytest.raises(ValueError, match="unexpected"):
        recipes.write_configs(out, "/data/reviewed", "/bucket/reviewed")
    assert {p: p.read_bytes() for p in out.glob("*/*")} == before


@pytest.mark.parametrize("node1,bucket", [
    ("../data", "/bucket/reviewed"), ("/data/a/../b", "/bucket/reviewed"),
    ("/".join(("", "home", "example")), "/bucket/reviewed"), ("/bucket/reviewed", "/bucket/reviewed"),
    ("/data/reviewed", "hf://buckets/example"), ("/data/reviewed", "/bucket//example"),
    ("/data/reviewed", "/bucket/example?token=secret"), ("/data/reviewed", "/bucket/../example"),
])
def test_invalid_roots_write_nothing(scratch, node1, bucket):
    with pytest.raises(ValueError):
        recipes.write_configs(scratch / "generated", node1, bucket)
    assert list(scratch.iterdir()) == []


def test_paths_cannot_leave_lane_or_read_model_files(scratch):
    for destination in (Path("../outside"), recipes.LANE, recipes.LANE.parent / "outside"):
        with pytest.raises(ValueError):
            recipes.write_configs(destination)
    for suffix in (".pt", ".safetensors", ".gguf"):
        path = scratch / ("never-opened" + suffix)
        with pytest.raises(ValueError, match="expected JSON metadata"):
            recipes.read_json_bytes(path)
        with pytest.raises(ValueError, match="expected JSONL metadata"):
            recipes.check_records(path)


@pytest.mark.parametrize("replacement", [
    b"0.28", b'"0.280000"', b"0.280001", b"0.000000", b"-0.280000", b"NaN",
    b"Infinity", b"280000e-6", b"0.2800000", b"true",
])
def test_mix_rejects_noncanonical_weight_literals(replacement):
    raw = recipes.render_mix("e24", "bucket", recipes.BUCKET_ROOT)
    with pytest.raises(ValueError):
        recipes.validate_mix(raw.replace(b"0.280000", replacement, 1), "e24", "bucket", recipes.BUCKET_ROOT)


@pytest.mark.parametrize("original,replacement", [
    (b'"weight":', b'"weight": 0.010000, "weight":'),
    (b"e24_dynamic_programming", b"e24_graph_algorithms"),
    (b"/manifest.json", b"/../manifest.json"),
    (b'"fim_mode": "random"', b'"fim_mode": "arbitrary"'),
    (b'"fim_rate": 0.25', b'"fim_rate": false'),
    (b'"loss_mask_sidecar": ""', b'"loss_mask_sidecar": "lossmask"'),
])
def test_mix_rejects_duplicate_fields_or_loader_and_manifest_drift(original, replacement):
    raw = recipes.render_mix("e24", "bucket", recipes.BUCKET_ROOT)
    assert original in raw
    with pytest.raises(ValueError):
        recipes.validate_mix(raw.replace(original, replacement, 1), "e24", "bucket", recipes.BUCKET_ROOT)


def test_boolean_loader_zero_is_not_a_numeric_rate():
    raw = recipes.render_mix("e26", "bucket", recipes.BUCKET_ROOT)
    assert b'"fim_rate": 0.0' in raw
    with pytest.raises(ValueError):
        recipes.validate_mix(raw.replace(b'"fim_rate": 0.0', b'"fim_rate": false', 1),
                             "e26", "bucket", recipes.BUCKET_ROOT)


def test_mix_rejects_changed_proportions_even_when_total_stays_exact():
    raw = recipes.render_mix("e25", "bucket", recipes.BUCKET_ROOT)
    raw = raw.replace(b"0.350000", b"0.340000", 1).replace(b"0.250000", b"0.260000", 1)
    assert sum(row["weight"] for row in recipes.parse_json(raw)) == Decimal("1.000000")
    with pytest.raises(ValueError, match="drift"):
        recipes.validate_mix(raw, "e25", "bucket", recipes.BUCKET_ROOT)


@pytest.mark.parametrize("value", [
    "\\".join(("C" + ":", "Users", "fixture", "data")),
    "/".join(("D" + ":", "inputs", "live")),
    r"\\node\share\file", "//node/share/file",
    "/".join(("", "home", "fixture", "data")),
    "/".join(("", "Users", "fixture", "data")),
    "file:///workspace/data", "a/../b", ".".join(("10", "0", "0", "2")),
    "192.168.1.2", "localhost", "[::1]", "hf_" + "A" * 32, "ghp_" + "B" * 32,
    "sk-" + "Z" * 36, "Bearer dummy", "api_key=fixture", "-----BEGIN PRIVATE KEY-----",
    "someone@example.invalid", "https://name:pw@example.invalid/page", "%2Fhome%2Ffixture",
    "h\u200bf_" + "X" * 32,
])
def test_leaks_are_rejected_in_nested_values_and_keys(value):
    for payload in ({"note": [value]}, [{value: 0}]):
        with pytest.raises(ValueError):
            recipes.scan_for_leaks(payload)


@pytest.mark.parametrize("key", [
    "api_key", "api%5Fkey", "\uff41pi_key", "%EF%BD%81pi_key", "access-token", "host_name",
])
def test_sensitive_key_aliases_are_rejected_after_normalization(key):
    with pytest.raises(ValueError):
        recipes.scan_for_leaks({key: "fixture value"})


def test_scan_cli_decodes_escapes_rejects_bad_json_and_redacts_errors(scratch, capsys, monkeypatch):
    monkeypatch.setattr(recipes, "IDENTITIES", {"fixture-workstation"})
    sample = scratch / "sample.json"
    for raw in (
        rb'{"note":"\u002fhome\u002fprivate-marker"}',
        rb'{"token":"private-marker"}',
        rb'{"note":"fixture-WORKSTATION"}',
        rb'{"note":"h\u0066_private123456"}',
        b'{"a":0,"a":1}', b'{"a":NaN}', b"\xff\xfe\x00",
    ):
        sample.write_bytes(raw)
        assert recipes.main(["--scan", str(sample)]) == 1
        error = capsys.readouterr().err.casefold()
        assert "private-marker" not in error and "fixture-workstation" not in error
    sample.write_bytes(b'{"manifest":"/bucket/reviewed/data/family/manifest.json"}')
    assert recipes.main(["--scan", str(sample)]) == 0


@pytest.mark.parametrize("name", [
    "e24_dynamic_programming", "e25_lean4_proofs", "e25_tla_specs", "e25_smt_proofs",
    "e30_statistical_models", "e31_regression_assertions", "e31_property_tests",
    "e31_fix_pairs", "e31_review_guidance",
])
def test_pinned_reviewed_records_pass_admission(name):
    recipes.validate_record(fixture_record(name))


@pytest.mark.parametrize("name", [
    "e26_spanish", "e27_japanese", "e28_clinical_literature", "e29_world_history",
])
def test_unpinned_candidates_cannot_be_admitted_by_supplied_revision(name):
    row = fixture_record(name)
    assert recipes.SOURCES[row["source_id"]]["revision"] is None
    with pytest.raises(ValueError, match="not pinned"):
        recipes.validate_record(row)


def test_snapshot_pins_admit_only_selected_source_then_restore_registry(scratch):
    # Hashes are of local fixture bytes, never claims about a downloaded corpus.
    snapshot_hash = hashlib.sha256(b"fixture snapshot").hexdigest()
    rights_hash = hashlib.sha256(b"fixture rights evidence").hexdigest()
    original = recipes.SOURCES["tatoeba"]
    pins = scratch / "pins.json"
    pins.write_text(json.dumps({"tatoeba": {
        "revision": snapshot_hash, "rights_evidence_sha256": rights_hash,
    }}), encoding="utf-8")
    with recipes.pin_overrides(pins):
        row = fixture_record("e26_spanish", "tatoeba")
        assert row["revision"] == snapshot_hash
        recipes.validate_record(row)
        row["language"] = "fr"
        with pytest.raises(ValueError, match="language"):
            recipes.validate_record(row)
        with pytest.raises(ValueError, match="not pinned"):
            recipes.validate_record(fixture_record("e26_spanish", "common_voice"))
    assert recipes.SOURCES["tatoeba"] is original
    assert original["revision"] is None


@pytest.mark.parametrize("pin", [
    {},
    {"tatoeba": {"revision": "main", "rights_evidence_sha256": "a" * 64}},
    {"tatoeba": {"revision": "a" * 64}},
    {"unknown": {"revision": "a" * 64, "rights_evidence_sha256": "b" * 64}},
    {"algorithms_python": {"revision": "a" * 64, "rights_evidence_sha256": "b" * 64}},
])
def test_snapshot_pin_file_fails_closed_and_preserves_registry(scratch, pin):
    original = dict(recipes.SOURCES)
    pins = scratch / "pins.json"
    pins.write_text(json.dumps(pin), encoding="utf-8")
    with pytest.raises(ValueError):
        with recipes.pin_overrides(pins):
            pytest.fail("invalid pins entered context")
    assert recipes.SOURCES == original


def test_snapshot_pins_are_restored_after_body_failure(scratch):
    original = recipes.SOURCES["tatoeba"]
    pins = scratch / "pins.json"
    pins.write_text(json.dumps({"tatoeba": {
        "revision": hashlib.sha256(b"snapshot").hexdigest(),
        "rights_evidence_sha256": hashlib.sha256(b"rights").hexdigest(),
    }}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="fixture failure"):
        with recipes.pin_overrides(pins):
            raise RuntimeError("fixture failure")
    assert recipes.SOURCES["tatoeba"] is original


@pytest.mark.parametrize("license_id", [
    "", "GPL-3.0-only", "AGPL-3.0-only", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-ND-4.0",
    "MIT OR GPL-3.0-only", "unknown", "public domain", "NOASSERTION",
])
def test_unknown_restricted_and_ambiguous_licenses_fail(license_id):
    row = fixture_record()
    row.update(license=license_id, raw_license=license_id)
    with pytest.raises(ValueError):
        recipes.validate_record(row)


def test_proptest_permitted_dual_license_choice_is_explicit():
    row = fixture_record("e31_property_tests", "proptest")
    row["raw_license"] = "MIT OR Apache-2.0"
    assert row["license"] == "MIT"
    recipes.validate_record(row)
    row["license"] = "Apache-2.0"
    with pytest.raises(ValueError):
        recipes.validate_record(row)


def test_root_and_direct_child_source_globs_accept_zero_directories():
    tla = fixture_record("e25_tla_specs")
    tla["path"] = "Example.tla"
    repo = recipes.SOURCES[tla["source_id"]]["dataset_id"].removeprefix("github/")
    tla["url"] = f"https://github.com/{repo}/blob/{tla['revision']}/{tla['path']}"
    recipes.validate_record(tla)
    proptest = fixture_record("e31_property_tests", "proptest")
    proptest["path"] = "proptest/src/example.rs"
    repo = recipes.SOURCES[proptest["source_id"]]["dataset_id"].removeprefix("github/")
    proptest["url"] = f"https://github.com/{repo}/blob/{proptest['revision']}/{proptest['path']}"
    recipes.validate_record(proptest)


@pytest.mark.parametrize("source_id,path", [
    ("algorithms_python", "tests/example.py"),
    ("ac_library", "document_en/lib/example.hpp"),
    ("algorithms_python", "generated/example.py"),
])
def test_source_specific_or_generated_paths_are_rejected(source_id, path):
    row = fixture_record(source_id=source_id)
    row["path"] = path
    with pytest.raises(ValueError):
        recipes.validate_record(row)


@pytest.mark.parametrize("changes", [
    {"context_revision": "main"}, {"target_revision": "1" * 40},
    {"context_url": "https://github.com/other/project/blob/main/example.py"},
    {"url": "https://github.com/pytest-dev/pytest/blob/main/example.py"},
    {"context": "GNU General Public License covers this earlier state."},
])
def test_paired_corrections_require_same_repository_pinned_urls_and_rights(changes):
    row = fixture_record("e31_fix_pairs")
    row.update(changes)
    with pytest.raises(ValueError):
        recipes.validate_record(row)


def test_paired_context_spdx_cannot_override_the_admitted_mit_license():
    row = fixture_record("e31_fix_pairs")
    assert row["license"] == "MIT"
    row["context"] = "SPDX-License-Identifier: GPL-3.0-only\nEarlier human-authored state."
    with pytest.raises(ValueError, match="conflicting file license"):
        recipes.validate_record(row)


def test_paired_context_requires_git_sha40_even_with_matching_blob_url():
    row = fixture_record("e31_fix_pairs")
    row["context_revision"] = "a" * 64
    repo = recipes.SOURCES[row["source_id"]]["dataset_id"].removeprefix("github/")
    row["context_url"] = f"https://github.com/{repo}/blob/{row['context_revision']}/{row['path']}"
    with pytest.raises(ValueError, match="invalid correction revisions"):
        recipes.validate_record(row)


@pytest.mark.parametrize("changes", [
    {"revision": "main"}, {"provenance": "synthetic"}, {"raw_license": "GPL-3.0-only"},
    {"source_id": "pmc_oa"}, {"notice_sha256": ""}, {"num_tokens": True},
    {"pii_redactions": -1}, {"pii_redactions": False}, {"path": "vendor/example.py"},
    {"path": "../example.py"}, {"path": "example.exe"}, {"text": "unrelated prose"},
    {"url": "http://example.org/work"}, {"license_url": "https://example.org/?q=1"},
    {"checks": {}}, {"text": "SPDX-License-Identifier: GPL-3.0-only\ndynamic programming"},
    {"text": "GNU General Public License\ndynamic programming"},
])
def test_record_gate_rejects_invalid_metadata_and_work_terms(changes):
    row = fixture_record()
    row.update(changes)
    with pytest.raises(ValueError):
        recipes.validate_record(row)


def test_record_requires_exact_fields_and_literal_review_booleans():
    row = fixture_record()
    missing = dict(row)
    del missing["attribution"]
    with pytest.raises(ValueError):
        recipes.validate_record(missing)
    with pytest.raises(ValueError):
        recipes.validate_record({**row, "extra": "unreviewed"})
    row["checks"]["human_origin"] = 1
    with pytest.raises(ValueError, match="review"):
        recipes.validate_record(row)


def test_token_window_accepts_boundaries_and_rejects_neighbors():
    row = fixture_record()
    family = recipes.BY_NAME[row["family"]]
    for count in (family.min_tokens, family.max_tokens):
        recipes.validate_record({**row, "num_tokens": count})
    for count in (family.min_tokens - 1, family.max_tokens + 1):
        with pytest.raises(ValueError, match="token window"):
            recipes.validate_record({**row, "num_tokens": count})


def test_writer_adapter_preserves_group_split_and_supervision_masks():
    row = fixture_record()
    split, first = recipes.writer_input(row)
    other_split, second = recipes.writer_input({**row, "doc_id": "fixture-document-2"})
    assert split == other_split and first["doc_id"] != second["doc_id"]
    group = hashlib.sha256(row["group_id"].encode()).hexdigest()
    assert split == ("val" if int(group[:16], 16) % 100 == 0 else "train")
    assert first["doc_id"].startswith(group + ":")
    assert recipes.GroupSplitMixin._is_val(first["doc_id"]) == (split == "val")
    assert first["family"] == "code" and first["licence"] == "MIT"
    paired = fixture_record("e31_fix_pairs")
    paired_split, output = recipes.writer_input(paired)
    assert paired_split == split
    assert output == {"segments": [
        {"text": paired["context"], "supervised": False},
        {"text": paired["text"], "supervised": True},
    ]}
    paired["context"] += " " + paired["text"]
    with pytest.raises(ValueError, match="copied"):
        recipes.validate_record(paired)


@pytest.mark.parametrize("doc_id", ["", "not-a-digest", "a" * 64, "a" * 64 + ":bad"])
def test_group_split_rejects_malformed_grouped_ids(doc_id):
    with pytest.raises(ValueError):
        recipes.GroupSplitMixin._is_val(doc_id)


def test_streaming_jsonl_counts_and_redacted_record_errors(scratch, capsys):
    records = [fixture_record(), fixture_record("e31_fix_pairs")]
    path = scratch / "reviewed.jsonl"
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in records))
    assert recipes.check_records(path) == 2
    with path.open("ab") as stream:
        stream.write(b'{"password":"do-not-print-fixture"}\n')
    assert recipes.main(["--check-records", str(path)]) == 1
    error = capsys.readouterr().err
    assert "record 3" in error and "do-not-print-fixture" not in error
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        recipes.check_records(path)
