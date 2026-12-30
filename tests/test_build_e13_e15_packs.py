"""Small reviewed fixtures for streaming E13-E15 corpus admission."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.corpus import build_e13_science_packs as e13
from tools.corpus import build_e14_creative_packs as e14
from tools.corpus import build_e15_json_rag_packs as e15
from tools.corpus import corpus_pack_common as common
from tools.corpus.corpus_pack_common import MAX_RECORD_BYTES, parse_json_strict, split_for


BASE_CHECKS = {
    "rights_and_training_terms": True,
    "human_origin": True,
    "no_unlicensed_embeds": True,
    "pii_and_secrets": True,
    "topic_and_quality": True,
    "heldout_24_clean": True,
    "dedup_and_split": True,
}


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _schema_digest(schema: dict) -> str:
    return _digest(json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def _row(family: str = "e13_physics", text: str = "Momentum is conserved in this system.") -> dict:
    notice = "Copyright 2024 Example Author. Licensed CC-BY-4.0."
    return {
        "family": family,
        "source_id": "example-source",
        "revision": "a" * 40,
        "doc_id": "example-doc",
        "group_id": "example-work",
        "url": "https://example.org/work",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "notice": notice,
        "notice_sha256": _digest(notice),
        "attribution": "Example Author (2024), Example Work",
        "provenance": "human",
        "text": text,
        "num_tokens": 20,
        "pii_redactions": 0,
        "checks": dict(BASE_CHECKS),
    }


def _json_pair() -> dict:
    row = _row("e15_json_schema", '{"value":3}')
    row["context"] = "Return a JSON object with one integer value."
    row["schema"] = {
        "type": "object", "properties": {"value": {"type": "integer"}},
        "required": ["value"], "additionalProperties": False,
    }
    row["schema_sha256"] = _schema_digest(row["schema"])
    row["checks"].update(authored_pair_same_rights=True, offline_json_schema_exact=True)
    return row


def _yaml_pair() -> dict:
    row = _json_pair()
    row["family"] = "e15_yaml_schema"
    row["text"] = "value: 3\n"
    row["checks"].pop("offline_json_schema_exact")
    row["checks"]["offline_yaml_schema_exact"] = True
    return row


def _run(tmp_path: Path, module, rows: list[dict] | None = None, *, raw: bytes | None = None,
         dry_run: bool = True, out_name: str = "pack") -> tuple[int, Path]:
    input_path = tmp_path / "input.jsonl"
    if raw is None:
        raw = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows)
    input_path.write_bytes(raw)
    output = tmp_path / out_name
    argv = ["--input", str(input_path), "--output-dir", str(output)]
    if dry_run:
        argv.append("--dry-run")
    return module.main(argv), output


def _result(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip())


@pytest.mark.parametrize("module,family,text", [
    (e13, "e13_physics", "Momentum is conserved in this system."),
    (e13, "e13_chemistry", "The reaction enthalpy is negative."),
    (e13, "e13_biology", "An ecosystem has many interacting species."),
    (e13, "e13_ee_dsp", "A digital filter reduces noise."),
    (e13, "e13_scientific_computing", "The numerical solver converges."),
    (e14, "e14_fiction", "The captain opened the sealed door."),
    (e14, "e14_dialogue", '"Come in," she said.'),
    (e14, "e14_worldbuilding", "The moonlit city had seven districts."),
    (e14, "e14_conversational_prose", "The letter began with an old greeting."),
])
def test_plain_families_accept_without_writing(tmp_path, capsys, module, family, text):
    rc, output = _run(tmp_path, module, [_row(family, text)])
    assert rc == 0
    assert not output.exists()
    assert _result(capsys)["accepted"] == 1


def test_style_pair_requires_same_rights_and_no_target_copy(tmp_path, capsys):
    row = _row("e14_style_tone", "The lantern slowly dimmed.")
    row["context"] = "Write a reflective ending about the lantern."
    row["checks"]["authored_pair_same_rights"] = True
    rc, _ = _run(tmp_path, e14, [row])
    assert rc == 0 and _result(capsys)["accepted"] == 1
    row["context"] = "Write this: The lantern slowly dimmed."
    rc, _ = _run(tmp_path, e14, [row])
    assert rc == 0 and _result(capsys)["rejection_reasons"] == {"style_target_copied_in_context": 1}


def test_output_manifest_counts_hashes_and_split(tmp_path, capsys):
    first = _row()
    second = _row("e13_biology", "A forest ecosystem changes over time.")
    second["doc_id"] = "biology-doc"
    second["group_id"] = next(f"heldout-{i}" for i in range(1000)
                              if split_for(f"heldout-{i}") == "validation")
    rc, output = _run(tmp_path, e13, [first, second], dry_run=False)
    assert rc == 0 and _result(capsys)["accepted"] == 2
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seen"] == 2 and manifest["accepted"] == 2 and manifest["rejected"] == 0
    assert len(manifest["files"]) == 10
    for entry in manifest["files"]:
        data = (output / entry["path"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["records"] == len(data.splitlines())
    assert len((output / "e13_biology" / "validation.jsonl").read_bytes().splitlines()) == 1


def test_rejects_oversize_line_then_continues_stream(tmp_path, capsys):
    valid = (json.dumps(_row()) + "\n").encode("utf-8")
    raw = b" " * (MAX_RECORD_BYTES + 1) + b"\n" + valid
    rc, output = _run(tmp_path, e13, raw=raw)
    assert rc == 0 and not output.exists()
    summary = _result(capsys)
    assert summary["seen"] == 2 and summary["accepted"] == 1
    assert summary["rejection_reasons"] == {"record_too_large": 1}


@pytest.mark.parametrize("field,value,reason", [
    ("license", "GPL-3.0", "license_not_permitted"),
    ("provenance", "synthetic", "nonhuman_provenance"),
    ("revision", "unversioned", "unpinned_revision"),
    ("notice_sha256", "0" * 64, "notice_digest_mismatch"),
    ("url", "http://example.org/work", "invalid_evidence_url"),
    ("license_url", "https://spdx.org/licenses/MIT.html", "license_url_mismatch"),
    ("text", "A token: sk-abcdefghijklmnopqrstuvwxyz123456", "secret_pattern"),
    ("text", "AWS_SECRET_ACCESS_KEY=abcdefghijklmnopqrstuvwx1234567890", "secret_pattern"),
    ("text", "Copyright GPL-3.0 text embedded here.", "restricted_terms"),
    ("text", "This passage is CC BY-SA 4.0.", "restricted_terms"),
    ("text", "Contact alice@example.org for details.", "contact_identifier"),
])
def test_common_admission_rejects_unsafe_rows(tmp_path, capsys, field, value, reason):
    row = _row()
    row[field] = value
    rc, _ = _run(tmp_path, e13, [row])
    assert rc == 0
    assert _result(capsys)["rejection_reasons"] == {reason: 1}


def test_license_notice_conflict_is_rejected(tmp_path, capsys):
    row = _row()
    row["notice"] = "Copyright Example Author. Released under GPL-3.0."
    row["notice_sha256"] = _digest(row["notice"])
    rc, _ = _run(tmp_path, e13, [row])
    assert rc == 0 and _result(capsys)["rejection_reasons"] == {"restricted_terms": 1}


def test_e13_rejects_context_and_e14_requires_style_context(tmp_path, capsys):
    science = _row()
    science["context"] = "Unneeded paired context"
    assert _run(tmp_path, e13, [science])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"unexpected_science_pair_field": 1}
    style = _row("e14_style_tone", "An ending in a quiet voice.")
    assert _run(tmp_path, e14, [style])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"style_context_required": 1}


@pytest.mark.parametrize("factory", [_json_pair, _yaml_pair])
def test_e15_schema_pairs_accept(tmp_path, capsys, factory):
    rc, output = _run(tmp_path, e15, [factory()])
    assert rc == 0 and not output.exists()
    assert _result(capsys)["accepted"] == 1


@pytest.mark.parametrize("mutation,reason", [
    (lambda row: row.update(text='{"value":"wrong"}'), "schema_validation_failed"),
    (lambda row: row.update(text='{"value":1,"value":2}'), "duplicate_json_key"),
    (lambda row: row.update(schema_sha256="0" * 64), "schema_digest_mismatch"),
    (lambda row: row["schema"].update(properties={"value": {"type": "not-a-type"}}), "invalid_schema"),
    (lambda row: row["schema"].update(**{"$ref": "https://example.org/schema.json"}), "remote_or_recursive_schema_ref"),
    (lambda row: row["schema"].update(**{"$ref": "#/$defs/does-not-exist"}), "schema_validation_failed"),
])
def test_e15_json_schema_rejections(tmp_path, capsys, mutation, reason):
    row = _json_pair()
    mutation(row)
    if reason not in {"schema_digest_mismatch", "remote_or_recursive_schema_ref"}:
        row["schema_sha256"] = _schema_digest(row["schema"])
    rc, _ = _run(tmp_path, e15, [row])
    assert rc == 0
    assert _result(capsys)["rejection_reasons"] == {reason: 1}


@pytest.mark.parametrize("text,reason", [
    ("value: 1\nvalue: 2\n", "duplicate_or_nonstring_yaml_key"),
    ("value: !!python/object/apply:os.system [whoami]\n", "yaml_anchor_or_tag"),
    ("a: &anchor 1\nb: *anchor\n", "yaml_anchor_or_tag"),
    ("value: 3\n---\nvalue: 4\n", "multiple_yaml_documents"),
    ("value: wrong\n", "schema_validation_failed"),
])
def test_e15_yaml_schema_rejections(tmp_path, capsys, text, reason):
    row = _yaml_pair()
    row["text"] = text
    rc, _ = _run(tmp_path, e15, [row])
    assert rc == 0
    assert _result(capsys)["rejection_reasons"] == {reason: 1}


def test_e15_xml_syntax_and_rag_citations(tmp_path, capsys):
    xml = _row("e15_xml_schema", "<root><value>3</value></root>")
    xml["context"] = "Return a root element with a value child."
    xml["checks"].update(authored_pair_same_rights=True, offline_xml_schema_exact=True)
    citation = _row("e15_citation_faithfulness", "[1] Seven samples were measured.")
    citation["context"] = "[1] The instrument measured seven samples.\n[2] The sensor was calibrated."
    citation["evidence"] = {"1": "The instrument measured seven samples."}
    citation["checks"].update(authored_pair_same_rights=True, claim_entailment=True)
    rc, _ = _run(tmp_path, e15, [xml, citation])
    assert rc == 0 and _result(capsys)["accepted"] == 2
    citation["evidence"]["1"] = "A passage that was never present."
    rc, _ = _run(tmp_path, e15, [citation])
    assert rc == 0 and _result(capsys)["rejection_reasons"] == {"citation_quote_mismatch": 1}


def test_e15_synthesis_requires_review(tmp_path, capsys):
    row = _row("e15_long_context", "The two sections agree on the conclusion.")
    row["context"] = "Section A describes measurements. Section B describes methods."
    row["checks"]["authored_pair_same_rights"] = True
    assert _run(tmp_path, e15, [row])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"synthesis_review_required": 1}
    row["checks"]["multi_section_grounding"] = True
    assert _run(tmp_path, e15, [row])[0] == 0
    assert _result(capsys)["accepted"] == 1


def test_duplicate_json_row_and_nonfinite_are_rejected(tmp_path, capsys):
    valid = _row()
    raw = (json.dumps(valid)[:-1] + ',"family":"e13_physics"}\n').encode("utf-8")
    assert _run(tmp_path, e13, raw=raw)[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"duplicate_json_key": 1}
    valid["num_tokens"] = float("inf")
    assert _run(tmp_path, e13, [valid])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"nonfinite_json_number": 1}


def test_multiple_inputs_and_existing_output_preflight(tmp_path, capsys):
    one = tmp_path / "one.jsonl"
    two = tmp_path / "two.jsonl"
    one.write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    row = _row("e13_biology", "An ecosystem has many species.")
    row["doc_id"] = "doc-two"
    two.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output = tmp_path / "packs"
    args = ["--input", str(one), "--input", str(two), "--output-dir", str(output)]
    assert e13.main(args) == 0
    assert _result(capsys)["accepted"] == 2
    assert e13.main(args) == 2
    assert "output_dir_exists" in capsys.readouterr().err


def test_parser_rejects_utf16_and_nonfinite():
    with pytest.raises(ValueError):
        parse_json_strict('{"x":NaN}')
    with pytest.raises(ValueError):
        parse_json_strict('{"x":1}'.encode("utf-16"))


def test_dry_run_needs_no_output_dir(tmp_path, capsys):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    assert e13.main(["--input", str(source), "--dry-run"]) == 0
    assert _result(capsys)["accepted"] == 1


def test_non_dry_run_refuses_empty_pack_and_cleans_stage(tmp_path, capsys):
    row = _row()
    row["license"] = "GPL-3.0"
    rc, output = _run(tmp_path, e13, [row], dry_run=False)
    assert rc == 2 and not output.exists()
    assert "no_accepted_records" in capsys.readouterr().err
    assert not list(tmp_path.glob(".pack.stage-*"))


def test_fail_on_reject_aborts_pack(tmp_path, capsys):
    source = tmp_path / "source.jsonl"
    invalid = _row()
    invalid["license"] = "GPL-3.0"
    source.write_text(json.dumps(_row()) + "\n" + json.dumps(invalid) + "\n", encoding="utf-8")
    output = tmp_path / "packs"
    assert e13.main(["--input", str(source), "--output-dir", str(output), "--fail-on-reject"]) == 2
    assert not output.exists()
    assert "rows_rejected" in capsys.readouterr().err


def test_e15_stdlib_fallback_multiple_of_exact_arithmetic(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "jsonschema", None)

    small_ratio = _json_pair()
    small_ratio["text"] = '{"value":1}'
    small_ratio["schema"]["properties"]["value"] = {"type": "integer", "multipleOf": 10**13}
    small_ratio["schema_sha256"] = _schema_digest(small_ratio["schema"])
    assert _run(tmp_path, e15, [small_ratio])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"schema_validation_failed": 1}

    odd_large = _json_pair()
    odd_large["text"] = '{"value":18014398509481985}'
    odd_large["schema"]["properties"]["value"] = {"type": "integer", "multipleOf": 2}
    odd_large["schema_sha256"] = _schema_digest(odd_large["schema"])
    assert _run(tmp_path, e15, [odd_large])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"schema_validation_failed": 1}

    even_large = _json_pair()
    even_large["text"] = '{"value":18014398509481984}'
    even_large["schema"]["properties"]["value"] = {"type": "integer", "multipleOf": 2}
    even_large["schema_sha256"] = _schema_digest(even_large["schema"])
    assert _run(tmp_path, e15, [even_large])[0] == 0
    assert _result(capsys)["accepted"] == 1

    dec_ok = _json_pair()
    dec_ok["text"] = '{"value":0.3}'
    dec_ok["schema"]["properties"]["value"] = {"type": "number", "multipleOf": 0.1}
    dec_ok["schema_sha256"] = _schema_digest(dec_ok["schema"])
    assert _run(tmp_path, e15, [dec_ok])[0] == 0
    assert _result(capsys)["accepted"] == 1

    dec_bad = _json_pair()
    dec_bad["text"] = '{"value":0.35}'
    dec_bad["schema"]["properties"]["value"] = {"type": "number", "multipleOf": 0.1}
    dec_bad["schema_sha256"] = _schema_digest(dec_bad["schema"])
    assert _run(tmp_path, e15, [dec_bad])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"schema_validation_failed": 1}

    yaml_odd = _yaml_pair()
    yaml_odd["text"] = "value: 18014398509481985\n"
    yaml_odd["schema"]["properties"]["value"] = {"type": "integer", "multipleOf": 2}
    yaml_odd["schema_sha256"] = _schema_digest(yaml_odd["schema"])
    assert _run(tmp_path, e15, [yaml_odd])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"schema_validation_failed": 1}


def test_e15_stdlib_fallback_ref_into_unvalidated_slots_and_cycles(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "jsonschema", None)

    via_default = _json_pair()
    via_default["schema"] = {
        "default": {"type": "object", "unevaluatedProperties": False},
        "$ref": "#/default",
    }
    via_default["schema_sha256"] = _schema_digest(via_default["schema"])
    assert _run(tmp_path, e15, [via_default])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"jsonschema_dependency_required": 1}

    via_const = _json_pair()
    via_const["schema"] = {
        "type": "object",
        "const": {"unevaluatedItems": False},
        "properties": {"value": {"$ref": "#/const"}},
    }
    via_const["schema_sha256"] = _schema_digest(via_const["schema"])
    assert _run(tmp_path, e15, [via_const])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"jsonschema_dependency_required": 1}

    via_examples = _json_pair()
    via_examples["schema"] = {
        "examples": [{"type": "not-a-type"}],
        "$ref": "#/examples/0",
    }
    via_examples["schema_sha256"] = _schema_digest(via_examples["schema"])
    assert _run(tmp_path, e15, [via_examples])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"invalid_schema": 1}

    cyclic = _json_pair()
    cyclic["schema"] = {
        "$defs": {
            "a": {"allOf": [{"$ref": "#/$defs/b"}]},
            "b": {"$ref": "#/$defs/a"},
        },
        "$ref": "#/$defs/a",
    }
    cyclic["schema_sha256"] = _schema_digest(cyclic["schema"])
    assert _run(tmp_path, e15, [cyclic])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"schema_validation_failed": 1}


def test_e15_stdlib_fallback_rejects_nested_id(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "jsonschema", None)

    nested_id = _json_pair()
    nested_id["schema"] = {
        "$id": "https://example.org/root.json",
        "type": "object",
        "$defs": {"sub": {"$id": "https://example.org/sub.json", "type": "integer"}},
        "properties": {"value": {"$ref": "#/$defs/sub"}},
        "required": ["value"],
    }
    nested_id["schema_sha256"] = _schema_digest(nested_id["schema"])
    assert _run(tmp_path, e15, [nested_id])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"jsonschema_dependency_required": 1}

    root_id_only = _json_pair()
    root_id_only["schema"]["$id"] = "https://example.org/root.json"
    root_id_only["schema_sha256"] = _schema_digest(root_id_only["schema"])
    assert _run(tmp_path, e15, [root_id_only])[0] == 0
    assert _result(capsys)["accepted"] == 1


def test_preflight_rejects_traversal_and_forbidden_weight_suffixes(tmp_path, capsys):
    sub = tmp_path / "sub"
    sub.mkdir()
    good_input = tmp_path / "good.jsonl"
    good_input.write_text(json.dumps(_row()) + "\n", encoding="utf-8")

    traversal_in = str(sub) + os.sep + ".." + os.sep + "good.jsonl"
    assert e13.main(["--input", traversal_in, "--dry-run"]) == 2
    assert "input_must_be_regular_jsonl" in capsys.readouterr().err

    weight_in = tmp_path / "weights.safetensors.jsonl"
    weight_in.write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    assert e13.main(["--input", str(weight_in), "--dry-run"]) == 2
    assert "input_must_be_regular_jsonl" in capsys.readouterr().err

    traversal_out = str(sub) + os.sep + ".." + os.sep + "out_pack"
    assert e13.main(["--input", str(good_input), "--output-dir", traversal_out]) == 2
    assert "unsafe_output_path" in capsys.readouterr().err
    assert not (tmp_path / "out_pack").exists()

    for bad_name in ("out.safetensors", "out.gguf.pack"):
        bad_out = tmp_path / bad_name
        assert e13.main(["--input", str(good_input), "--output-dir", str(bad_out)]) == 2
        assert "unsafe_output_path" in capsys.readouterr().err
        assert not bad_out.exists()


def test_preflight_rejects_symlinks_and_windows_junctions(tmp_path, capsys, monkeypatch):
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_input = real_dir / "source.jsonl"
    real_input.write_text(json.dumps(_row()) + "\n", encoding="utf-8")

    if os.name == "nt":
        junction_dir = tmp_path / "junction_dir"
        created = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction_dir), str(real_dir)],
            capture_output=True,
            text=True,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert created.returncode == 0, created.stderr
        try:
            assert e13.main(["--input", str(junction_dir / "source.jsonl"), "--dry-run"]) == 2
            assert "input_must_be_regular_jsonl" in capsys.readouterr().err

            assert e13.main(["--input", str(real_input), "--output-dir", str(junction_dir)]) == 2
            assert "unsafe_output_path" in capsys.readouterr().err

            nested_out = junction_dir / "new_pack"
            assert e13.main(["--input", str(real_input), "--output-dir", str(nested_out)]) == 2
            assert "unsafe_output_path" in capsys.readouterr().err
            assert not (real_dir / "new_pack").exists()
        finally:
            os.rmdir(junction_dir)

    symlink_file = tmp_path / "sym_input.jsonl"
    symlink_dir = tmp_path / "sym_dir"
    symlink_supported = True
    try:
        os.symlink(real_input, symlink_file)
        os.symlink(real_dir, symlink_dir, target_is_directory=True)
    except OSError:
        symlink_supported = False

    if symlink_supported:
        assert e13.main(["--input", str(symlink_file), "--dry-run"]) == 2
        assert "input_must_be_regular_jsonl" in capsys.readouterr().err
        assert e13.main(["--input", str(symlink_dir / "source.jsonl"), "--dry-run"]) == 2
        assert "input_must_be_regular_jsonl" in capsys.readouterr().err
        assert e13.main(["--input", str(real_input), "--output-dir", str(symlink_dir / "pack")]) == 2
        assert "unsafe_output_path" in capsys.readouterr().err
        assert not (real_dir / "pack").exists()
    else:
        fake_link_parent = tmp_path / "simulated_symlink_parent"
        fake_link_parent.mkdir()
        fake_in = fake_link_parent / "source.jsonl"
        fake_in.write_text(json.dumps(_row()) + "\n", encoding="utf-8")
        orig_check = common._is_link_or_reparse
        monkeypatch.setattr(
            common,
            "_is_link_or_reparse",
            lambda p: p == fake_link_parent or orig_check(p),
        )
        assert e13.main(["--input", str(fake_in), "--dry-run"]) == 2
        assert "input_must_be_regular_jsonl" in capsys.readouterr().err
        assert e13.main(["--input", str(real_input), "--output-dir", str(fake_link_parent / "pack")]) == 2
        assert "unsafe_output_path" in capsys.readouterr().err
        assert not (fake_link_parent / "pack").exists()


@pytest.mark.parametrize("text_value,expected_reason", [
    ('"api_key": "secret_value_123456"', "secret_pattern"),
    ('"password": "my_password_1234"', "secret_pattern"),
    ('"secret": "my_secret_value_1"', "secret_pattern"),
    ('"access_token": "tok_1234567890"', "secret_pattern"),
    ("Token " + "hf_" + "a" * 24, "secret_pattern"),
    ("Key " + "sk-proj-" + "A" * 24, "secret_pattern"),
    ("Key " + "sk-svcacct_" + "b" * 20, "secret_pattern"),
    ("-----BEGIN ENCRYPTED PRIVATE KEY-----", "secret_pattern"),
    ("https://svc_user:supersecret9@example.org/dataset", "secret_pattern"),
    ("https://svc_user:supersecret9@10.0.0.5/dataset", "secret_pattern"),
    ("Path " + "/".join(("", "home", "alice", "notes.txt")), "private_path"),
    ("Path " + "/".join(("", "Users", "bob", "doc.txt")), "private_path"),
    ("Path " + "\\".join(("C" + ":", "Users", "carol", "file.txt")), "private_path"),
    ("Path " + "/".join(("", "root", "secret.txt")), "private_path"),
    ("Path " + "\\\\" + "\\".join(("fileserver", "share", "doc.txt")), "private_path"),
])
def test_common_admission_rejects_expanded_secrets_and_private_paths(
    tmp_path, capsys, text_value, expected_reason
):
    row = _row(text=text_value)
    assert _run(tmp_path, e13, [row])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {expected_reason: 1}


def test_common_admission_rejects_extra_credential_keys_and_allows_generic_posix_paths(
    tmp_path, capsys
):
    top_key = _row()
    top_key["api_key"] = "short"
    assert _run(tmp_path, e13, [top_key])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"secret_pattern": 1}

    nested_key = _row()
    nested_key["extra_meta"] = {"nested": {"client_secret": "short"}}
    assert _run(tmp_path, e13, [nested_key])[0] == 0
    assert _result(capsys)["rejection_reasons"] == {"secret_pattern": 1}

    generic_doc = _row(
        text="See endpoint /api/v1/users/42, /usr/share/doc/physics.txt, and https://example.org/users/guide."
    )
    assert _run(tmp_path, e13, [generic_doc])[0] == 0
    assert _result(capsys)["accepted"] == 1


@pytest.mark.parametrize("script_name,row_factory", [
    ("build_e13_science_packs.py", lambda: _row("e13_physics", "Energy is conserved.")),
    ("build_e14_creative_packs.py", lambda: _row("e14_fiction", "The lantern flickered once.")),
    ("build_e15_json_rag_packs.py", _json_pair),
])
def test_direct_script_cli_execution(tmp_path, script_name, row_factory):
    script = Path(e13.__file__).resolve().parent / script_name
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps(row_factory(), ensure_ascii=False) + "\n", encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-B", str(script), "--input", str(inp), "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout.strip())
    assert report["accepted"] == 1 and report["rejected"] == 0
