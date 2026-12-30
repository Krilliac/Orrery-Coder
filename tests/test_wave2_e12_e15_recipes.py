"""Offline contract, corruption and privacy tests. Fixtures never leave the lane."""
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

from tools.corpus import build_wave2_e12_e15_recipes as recipes


@pytest.fixture
def scratch():
    # Keep temporary files under the lane and inherit its Windows ACL.
    folder = recipes.LANE / (".test-" + uuid4().hex)
    folder.mkdir()
    try:
        yield folder
    finally:
        assert folder.resolve().parent == recipes.LANE and folder.name.startswith(".test-")
        shutil.rmtree(folder)


EXPECTED = {
    "e12": "flutter_dart swift_ui kotlin_android react_native css_a11y",
    "e13": "physics chemistry biology ee_dsp scientific_computing",
    "e14": "fiction dialogue worldbuilding style_tone conversational_prose",
    "e15": "json_schema xml_schema yaml_schema long_context citation_faithfulness",
}


@pytest.mark.parametrize("expert", EXPECTED)
def test_delivered_files_are_exact_and_loader_compatible(expert):
    out = recipes.LANE / recipes.DEFAULT_OUT_DIR
    builder = json.loads((out / "builders" / f"{expert}_builder.json").read_bytes())
    names = [f"{expert}_{suffix}" for suffix in EXPECTED[expert].split()]
    assert [f["name"] for f in builder["families"]] == names
    assert builder["expert"] == expert.upper() and builder["wave"] == 2
    assert builder["packing"]["file_sep_token_id"] == 15
    assert len(set(builder["admission"]["heldout"]["suites"])) == 24
    assert sum(f["weight_millionths"] for f in builder["families"]) == 1_000_000
    for source in builder["sources"].values():
        assert re.fullmatch("[0-9a-f]{40}", source["revision"])
        assert source["license_allowlist"]
        assert set(source["license_allowlist"]) <= {
            "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC-BY-4.0", "CC0-1.0"}
    paired = []
    for target in ("bucket", "node1"):
        raw = (out / target / f"{expert}_families_{target}.json").read_bytes()
        rows = json.loads(raw, parse_float=Decimal)
        assert len(re.findall(rb'"weight": 0\.\d{6},', raw)) == len(names)
        assert sum(r["weight"] for r in rows) == Decimal("1.000000")
        assert [r["name"] for r in rows] == names
        prefix = ("/bucket/moe-16x1-v1/data" if target == "bucket"
                  else f"{recipes.NODE1_DATA}/{expert}_packs")
        for row, spec in zip(rows, builder["families"], strict=True):
            assert row.pop("manifest") == f"{prefix}/{row['name']}/manifest.json"
            assert row["weight"] > 0 and row["weight"] * 1_000_000 == spec["weight_millionths"]
            assert set(row) == {"name", "weight", "fim_rate", "loss_mask_sidecar"} | (
                {"fim_mode", "fim_spm_rate"} if expert == "e12" else set())
            assert row["fim_rate"] == (Decimal("0.25") if expert == "e12" else 0)
            assert row["loss_mask_sidecar"] == ("lossmask" if expert == "e15" or
                                                row["name"] == "e14_style_tone" else "")
            assert set(spec["sources"]) <= builder["sources"].keys()
        paired.append(rows)
    assert paired[0] == paired[1]


def test_reproducible_and_read_only_check(scratch):
    out = scratch / "generated"
    assert recipes.write_configs(out) == 12
    first = {p.relative_to(out): p.read_bytes() for p in out.glob("*/*.json")}
    assert len(first) == 12
    assert recipes.write_configs(out) == 12
    assert all((out / path).read_bytes() == data for path, data in first.items())
    broken = out / "builders/e14_builder.json"
    broken.write_bytes(b"{}")
    assert recipes.main(["--out-dir", str(out), "--check"]) == 1
    assert broken.read_bytes() == b"{}"


def test_custom_roots_and_unexpected_upload_file(scratch):
    args = ["--out-dir", str(scratch), "--node1-root", "/data/v2", "--bucket-root", "/bucket/moe-8x1-v1"]
    assert recipes.main(args) == recipes.main(args + ["--check"]) == 0
    assert b"/bucket/moe-8x1-v1/data/" in (scratch / "bucket/e12_families_bucket.json").read_bytes()
    assert b"/data/v2/e13_packs/" in (scratch / "node1/e13_families_node1.json").read_bytes()
    surprise = scratch / "bucket/debug.txt"
    surprise.write_bytes(b"unrelated")
    assert recipes.main(args) == 1
    assert surprise.read_bytes() == b"unrelated"


@pytest.mark.parametrize("root", ["../data", "/bucket/a/../b", "/bucket//x", "hf://buckets/a",
                                  "/".join(("", "home", "example")), "/bucket/x?token=bad", "/bucket/x\\test"])
def test_untrusted_bucket_roots_fail_before_write(scratch, root):
    with pytest.raises(ValueError):
        recipes.write_configs(scratch, bucket=root)
    assert not list(scratch.iterdir())


def test_no_outside_writes_or_weight_inputs(scratch):
    with pytest.raises(ValueError):
        recipes.write_configs(Path("../elsewhere"))
    for suffix in (".pt", ".safetensors", ".gguf"):
        with pytest.raises(ValueError, match="expected JSON metadata"):
            recipes.read_json_bytes(scratch / ("unused" + suffix))


@pytest.mark.parametrize("original,replacement", [
    (b"0.240000", b"0.24"), (b"0.240000", b'"0.240000"'), (b"0.240000", b"0.240001"),
    (b"0.240000", b"0.000000"), (b"0.240000", b"NaN"), (b"0.240000", b"240000e-6"),
    (b'"weight":', b'"weight":0.010000,"weight":'), (b'e12_flutter_dart', b'e12_swift_ui'),
    (b'/manifest.json', b'/../manifest.json'), (b'"random"', b'"arbitrary"'),
    (b'"fim_rate": 0.25', b'"fim_rate": false'), (b'"loss_mask_sidecar": ""', b'"loss_mask_sidecar": "lossmask"'),
])
def test_reject_invalid_mix(original, replacement):
    raw = recipes.render_mix("e12", "bucket", recipes.BUCKET_ROOT)
    assert original in raw
    with pytest.raises(ValueError):
        recipes.validate_mix(raw.replace(original, replacement, 1), "e12", "bucket", recipes.BUCKET_ROOT)


def test_reject_wrong_proportions_even_when_total_is_exact():
    raw = recipes.render_mix("e12", "node1", recipes.NODE1_DATA)
    raw = raw.replace(b"0.240000", b"0.230000").replace(b"0.190000", b"0.200000")
    with pytest.raises(ValueError, match="drift"):
        recipes.validate_mix(raw, "e12", "node1", recipes.NODE1_DATA)


@pytest.mark.parametrize("value", [
    "\\".join(("C" + ":", "Users", "example", "folder")),
    "/".join(("D" + ":", "inputs", "live")),
    r"\\node\share\file", "//node/share/file",
    "/".join(("", "home", "example", "path")),
    "/".join(("", "Users", "example", "data")),
    "/mnt/local", "file:///workspace/temp", "foo/../bar", ".".join(("10", "0", "0", "2")),
    "hf_" + "A" * 32, "ghp_" + "B" * 32, "sk-" + "Z" * 36, "Bearer dummy",
    "api_key=example", "-----BEGIN PRIVATE KEY-----", "someone@example.invalid",
    "https://name:pw@example.invalid/page", "%2Fhome%2Fexample", "h\u200bf_" + "X" * 32,
])
def test_private_metadata_keys_and_values(value):
    for obj in ({"a": [value]}, [{value: 0}]):
        with pytest.raises(ValueError):
            recipes.scan_for_leaks(obj)


def test_escaped_json_identity_and_redacted_cli(scratch, capsys, monkeypatch):
    monkeypatch.setattr(recipes, "IDENTITIES", {"example-workstation"})
    bad = scratch / "sample.json"
    for raw in (rb'{"note":"\u002fhome\u002fprivate"}', rb'{"token":"private"}',
                rb'{"key":"example-WORKSTATION"}', rb'{"x": 0, "x": "private"}',
                rb'{"a":"h\u0066_private123456"}', b"\xff\xfe\x00"):
        bad.write_bytes(raw)
        assert recipes.main(["--scan", str(bad)]) == 1
        err = capsys.readouterr().err.casefold()
        assert "private" not in err and "example-workstation" not in err
    bad.write_bytes(b'{"path":"/bucket/public/data/example/manifest.json"}')
    assert recipes.main(["--scan", str(bad)]) == 0


def record(name):
    f = recipes.BY_NAME[name]
    spec = recipes.family_config(f)
    source_id = f.sources[0]
    source = recipes.SOURCES[source_id]
    license_id = source["license_allowlist"][0]
    topic = spec["match_any_casefold"][0]
    row = dict(family=name, source_id=source_id, doc_id="document-1", group_id="work-1",
               revision=source["revision"], license=license_id, raw_license=license_id,
               url="https://example.org/work", license_url="https://example.org/license",
               notice_sha256="a" * 64, attribution="Fixture Author", provenance="human",
               text=topic + " sample passage", num_tokens=f.min_tokens, pii_redactions=0,
               checks={key: True for key in spec["required_checks"]})
    if f.extensions:
        row["path"] = "src/main" + f.extensions[0]
    if f.masked:
        row.update(context=topic + " [1] first passage [2] second passage", text="Original conclusion.")
    if f.kind in ("xml", "json", "yaml"):
        row["schema_sha256"] = "b" * 64
        row["text"] = {"xml": "<root/>", "json": '{"ok":true}', "yaml": "ok: true"}[f.kind]
    if f.kind == "citation":
        row.update(text="Grounded text [1].", evidence={"1": "first passage"})
    return row


def test_all_normalized_row_contracts_and_streaming_failure(scratch, capsys):
    rows = [record(name) for name in recipes.BY_NAME]
    rows[5]["raw_license"] = recipes.CC_BY_LABEL
    path = scratch / "input.jsonl"
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    assert recipes.check_records(path) == 20
    with path.open("ab") as stream:
        stream.write(b'{"password":"do-not-print"}\n')
    assert recipes.main(["--check-records", str(path)]) == 1
    err = capsys.readouterr().err
    assert "record 21" in err and "do-not-print" not in err


def test_writer_adapter_groups_unique_documents_and_masks_context():
    row = record("e12_flutter_dart")
    row["pii_redactions"] = 2
    split, a = recipes.writer_input(row)
    other, b = recipes.writer_input({**row, "doc_id": "document-2"})
    assert split == other and a["doc_id"] != b["doc_id"]
    assert a["pii_redactions"] == 2 and a["family"] == "code" and a["licence"] == row["license"]
    assert recipes.GroupSplitMixin._is_val(a["doc_id"]) == (split == "val")
    row = record("e15_long_context")
    paired, obj = recipes.writer_input(row)
    assert paired == split
    assert obj == {"segments": [{"text": row["context"], "supervised": False},
                               {"text": row["text"], "supervised": True}]}


@pytest.mark.parametrize("license_id", ["", "GPL-3.0", "AGPL-3.0-only", "CC-BY-SA-4.0", "CC-BY-NC-4.0",
                                        "CC-BY-ND-4.0", "MIT OR GPL-3.0", "unknown", "public domain", "NOASSERTION"])
def test_restricted_or_ambiguous_license(license_id):
    row = record("e14_fiction")
    row.update(license=license_id, raw_license=license_id)
    with pytest.raises(ValueError):
        recipes.validate_record(row)


@pytest.mark.parametrize("changes", [
    {"revision": "main"}, {"provenance": "synthetic"}, {"raw_license": "GPL-2.0-only"},
    {"source_id": "pressbooks"}, {"notice_sha256": ""}, {"num_tokens": True}, {"path": "test.py"},
    {"path": "vendor/app.dart"}, {"checks": {}}, {"text": "SPDX-License-Identifier: GPL-3.0\npackage:flutter/"},
    {"text": "GNU General Public License\npackage:flutter/"},
    {"text": "unrelated text"}, {"url": "http://example.org/data"}, {"license_url": "https://example.org/?q=1"},
    {"pii_redactions": -1}, {"pii_redactions": False},
])
def test_record_gate_is_fail_closed(changes):
    row = record("e12_flutter_dart")
    row.update(changes)
    with pytest.raises(ValueError):
        recipes.validate_record(row)


@pytest.mark.parametrize("family,changes", [
    ("json_schema", {"text": '{"k":1,"k":2}'}), ("json_schema", {"text": '{"k":NaN}'}),
    ("xml_schema", {"text": "<x>"}), ("xml_schema", {"text": "<!DOCTYPE x><x/>"}),
    ("yaml_schema", {"schema_sha256": "not-a-digest"}), ("long_context", {"num_tokens": 8191}),
    ("yaml_schema", {"text": "k: 1\nk: 2"}), ("yaml_schema", {"text": "k: [bad"}),
    ("yaml_schema", {"text": "one: &original sample\ntwo: *original"}),
    ("yaml_schema", {"text": "---\nx: 1\n---\ny: 2"}), ("yaml_schema", {"text": "x: !custom value"}),
    ("json_schema", {"text": r'{"x":"\u002fhome\u002fexample"}'}),
    ("citation_faithfulness", {"evidence": {"1": "second passage"}}),
    ("citation_faithfulness", {"text": "Unsupported claim [3]."}),
    ("citation_faithfulness", {"evidence": {}}),
])
def test_grounding_and_format_failures(family, changes):
    row = record("e15_" + family)
    row.update(changes)
    with pytest.raises(ValueError):
        recipes.validate_record(row)


def portable_pack(folder):
    folder.mkdir()

    def shard(name, data):
        (folder / name).write_bytes(data)
        return dict(filename=name, sha256=hashlib.sha256(data).hexdigest(), num_bytes=len(data))

    tokens = b"\x0f\x00\x35\x00\x02\x00"
    shards = {split: dict(shard(split + ".bin", tokens), num_tokens=3) for split in ("train", "val")}
    shards["train"]["doc_range"] = [1, 2]
    m = dict(complete=True, format_version=2, dtype="uint16", file_sep_token_id=15, eos_token_id=2,
             tokenizer_dir="../../tok32k_ml_v2", tokenizer_json_sha256=recipes.TOKENIZER_SHA256,
             doc_ranges={"tokenizer_skip": [0, 0], "val": [0, 1], "train": [1, 2]},
             format="orrery-file-sep-v1", token_counts={"train": 3, "val": 3},
             shards={"train_shards": [shards["train"]], "val": shards["val"]})
    if recipes.BY_NAME[folder.name].masked:
        m["format"] = "orrery-midtrain-structured-v1"
        m["sidecars"] = {"lossmask": {"train_shards": [shard("train.lossmask.bin", b"\x00\x01\x01")],
                                      "val": shard("val.lossmask.bin", b"\x00\x01\x01")}}
    proof = dict(blocked_hits=0, eval_sources_checked_count=24,
                 eval_sources_checked=[f"evalsets/{s}/problems.jsonl" for s in recipes.EVAL_SUITES])
    return m, proof


def seal(folder, m, proof):
    raw = json.dumps(m).encode()
    (folder / "manifest.json").write_bytes(raw)
    proof["data_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    (folder / "DECONTAMINATION-PROOF.json").write_bytes(json.dumps(proof).encode())


@pytest.mark.parametrize("name", ["e13_physics", "e15_long_context"])
def test_clean_portable_pack_and_stale_proof(scratch, name):
    folder = scratch / name
    seal(folder, *portable_pack(folder))
    assert recipes.main(["--check-pack", str(folder)]) == 0
    with (folder / "manifest.json").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="proof digest mismatch"):
        recipes.check_pack(folder)


def test_v5_schema_sources_document_sidecars_and_license_counts(scratch):
    folder = scratch / "e13_physics"
    m, proof = portable_pack(folder)
    del m["format"]
    m.update(schema="orrery-v5-family-shards-v1", family="open_licensed",
             document_format="<|file_sep|>{text}<eos>", licence_counts={"CC-BY-4.0": {"docs": 2, "tokens": 6}},
             sources=recipes.family_config(recipes.BY_NAME[folder.name])["writer_sources"])
    for info in [m["shards"]["val"], *m["shards"]["train_shards"]]:
        # Test hash binding only. This fixture is not a Parquet file for use by a reader.
        path = folder / (Path(info["filename"]).stem + ".doc_meta.parquet")
        path.write_bytes(b"opaque metadata bytes")
        info.update(raw_docs=1, doc_meta=dict(filename=path.name, rows=1,
                                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    seal(folder, m, proof)
    recipes.check_pack(folder)
    m["licence_counts"]["CC-BY-SA-4.0"] = {"docs": 1, "tokens": 3}
    seal(folder, m, proof)
    with pytest.raises(ValueError, match="license"):
        recipes.check_pack(folder)
    del m["licence_counts"]["CC-BY-SA-4.0"]
    seal(folder, m, proof)
    (folder / "val.doc_meta.parquet").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="metadata hash"):
        recipes.check_pack(folder)


@pytest.mark.parametrize("damage", [
    "incomplete", "wrong-tokenizer", "lost-eval", "hits", "bad-shard", "unsafe-name", "no-masks",
    "bad-mask", "short-mask", "bad-count", "host-leak", "wrong-start",
    "overlap", "gap", "unlisted", "restricted",
])
def test_pack_corruption(scratch, damage):
    folder = scratch / "e15_json_schema"
    m, proof = portable_pack(folder)
    if damage == "incomplete":
        m["complete"] = False
    elif damage == "wrong-tokenizer":
        m["tokenizer_json_sha256"] = "a" * 64
    elif damage == "lost-eval":
        proof["eval_sources_checked"][0] = proof["eval_sources_checked"][1]
    elif damage == "hits":
        proof["blocked_hits"] = 1
    elif damage == "bad-shard":
        (folder / "train.bin").write_bytes(b"\x0f\x00\x41\x00\x02\x00")
    elif damage == "unsafe-name":
        m["shards"]["val"]["filename"] = "../val.bin"
    elif damage == "no-masks":
        del m["sidecars"]
    elif damage == "bad-mask":
        (folder / "val.lossmask.bin").write_bytes(b"\x00\x02\x01")
    elif damage == "short-mask":
        (folder / "train.lossmask.bin").write_bytes(b"\x00")
    elif damage == "bad-count":
        m["token_counts"]["train"] = 4
    elif damage == "host-leak":
        m["details"] = {"input": "/".join(("", "home", "local", "secrets"))}
    elif damage == "wrong-start":
        (folder / "train.bin").write_bytes(b"\x01\x00\x35\x00\x02\x00")
    elif damage == "overlap":
        m["doc_ranges"]["train"] = [0, 2]
    elif damage == "gap":
        m["shards"]["train_shards"][0]["doc_range"] = [2, 3]
    elif damage == "unlisted":
        (folder / "private.json").write_bytes(b"{}")
    elif damage == "restricted":
        m["licence_id"] = "CC-BY-SA-4.0"
    seal(folder, m, proof)
    with pytest.raises(ValueError):
        recipes.check_pack(folder)
