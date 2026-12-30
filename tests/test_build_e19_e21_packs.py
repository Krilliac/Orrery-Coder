"""CPU-only behavioral admission tests for E19-E21 streaming corpus packers."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from tools.corpus import build_e19_embedded_packs as e19
from tools.corpus import build_e20_databases_packs as e20
from tools.corpus import build_e21_testing_qa_packs as e21
from tools.corpus import corpus_pack_e19_e21 as common

CORPUS_DIR = Path(common.__file__).resolve().parent
REVISION = "a" * 40
LICENSE_HASH = "b" * 64
MODULES = {
    "E19": ("build_e19_embedded_packs", e19),
    "E20": ("build_e20_databases_packs", e20),
    "E21": ("build_e21_testing_qa_packs", e21),
}
FAMILY_PATHS = {
    "zephyrproject-rtos/zephyr": "kernel/scheduler.c",
    "FreeRTOS/FreeRTOS-Kernel": "tasks.c",
    "lowRISC/opentitan": "hw/ip/uart/rtl/uart.sv",
    "duckdb/duckdb": "src/storage/table.cpp",
    "apache/kafka": "storage/src/main/java/Log.java",
    "apache/datafusion": "datafusion/core/src/plan.rs",
    "apache/spark": "sql/core/src/main/scala/Query.scala",
    "pytest-dev/pytest": "src/_pytest/runner.py",
    "google/googletest": "googletest/src/gtest.cc",
    "google/oss-fuzz": "docs/getting-started.md",
    "leanovate/gopter": "gen/integer.go",
}


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    return tmp_path


def families(expert: str):
    return MODULES[expert][1].FAMILIES


def recipe(expert: str) -> dict:
    sources = []
    for family in families(expert):
        source = copy.deepcopy(family)
        source.update(
            revision=REVISION,
            license_sha256=LICENSE_HASH,
            file_license_required=True,
            attribution_required=True,
            preserve_license_and_notice=True,
            url="https://github.com/" + source["id"],
        )
        sources.append(source)
    return {"schema_version": 1, "expert": expert, "sources": sources}


def record(expert: str = "E19", family_index: int = 0, *, text: str | None = None) -> dict:
    family = families(expert)[family_index]
    license_id = family["license"]
    return {
        "text": text if text is not None else (
            f"// SPDX-License-Identifier: {license_id}\n"
            "// Copyright 2026 Example Contributors\n"
            "int queue_capacity(void) { return 17; }\n"
        ),
        "source_id": family["id"],
        "source_path": FAMILY_PATHS[family["id"]],
        "source_revision": REVISION,
        "license": license_id,
        "attribution": "Copyright 2026 Example Contributors",
        "file_license_evidence": {
            "license": license_id,
            "license_sha256": LICENSE_HASH,
            "reviewed": True,
        },
    }


def invoke(scratch: Path, expert: str = "E19", rows=(), *, manifest=None, extra=(), raw=None):
    candidate = scratch / "candidate.jsonl"
    candidate.write_bytes(
        raw if raw is not None else b"".join(
            (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows
        )
    )
    manifest_path = scratch / "recipe.json"
    manifest_path.write_text(json.dumps(manifest or recipe(expert)), encoding="utf-8")
    output = scratch / "packed.jsonl"
    command = [
        sys.executable, "-B", str(CORPUS_DIR / (MODULES[expert][0] + ".py")),
        "--input", str(candidate), "--recipe", str(manifest_path),
        "--output", str(output), *extra,
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        ORRERY_DISABLE_MMAP="1",
    )
    result = subprocess.run(
        command,
        cwd=CORPUS_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=25,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result, output


def output_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("expert,index", [
    ("E19", 0), ("E19", 1), ("E19", 2),
    ("E20", 0), ("E20", 1), ("E20", 2), ("E20", 3),
    ("E21", 0), ("E21", 1), ("E21", 2), ("E21", 3),
])
def test_each_family_admits_reviewed_permissive_record(scratch, expert, index):
    row = record(expert, index)
    result, output = invoke(scratch, expert, [row])
    assert result.returncode == 0, result.stderr
    packed = output_rows(output)
    assert len(packed) == 1
    assert packed[0]["expert"] == expert
    for key, value in row.items():
        assert packed[0][key] == value
    stats = json.loads(result.stdout)
    assert stats["expert"] == expert
    assert stats["seen"] == stats["accepted"] == 1
    assert stats["rejected"] == {}
    assert stats["accepted_by_source"] == {row["source_id"]: 1}


@pytest.mark.parametrize("expert", MODULES)
def test_dry_run_counts_without_creating_output(scratch, expert):
    result, output = invoke(scratch, expert, [record(expert)], extra=["--dry-run"])
    assert result.returncode == 0, result.stderr
    assert not output.exists()
    stats = json.loads(result.stdout)
    assert stats["seen"] == stats["accepted"] == 1
    assert sorted(p.name for p in scratch.iterdir()) == ["candidate.jsonl", "recipe.json"]


@pytest.mark.parametrize("mutation", [
    "copyleft_metadata", "copyleft_header", "unknown_license", "missing_evidence",
    "unreviewed_evidence", "evidence_hash_mismatch", "revision_mismatch",
    "unknown_source", "missing_attribution", "empty_text", "binary_text",
    "outside_allowlist", "traversal", "absolute_path", "windows_drive",
    "backslash_path", "vendor", "model_file",
])
def test_rejects_unadmitted_rows(scratch, mutation):
    row = record()
    if mutation == "copyleft_metadata":
        row["license"] = "GPL-3.0-only"
        row["file_license_evidence"]["license"] = row["license"]
    elif mutation == "copyleft_header":
        row["text"] += "// SPDX-License-Identifier: GPL-2.0-only\n"
    elif mutation == "unknown_license":
        row["license"] = "LicenseRef-Unknown"
    elif mutation == "missing_evidence":
        del row["file_license_evidence"]
    elif mutation == "unreviewed_evidence":
        row["file_license_evidence"]["reviewed"] = False
    elif mutation == "evidence_hash_mismatch":
        row["file_license_evidence"]["license_sha256"] = "c" * 64
    elif mutation == "revision_mismatch":
        row["source_revision"] = "c" * 40
    elif mutation == "unknown_source":
        row["source_id"] = "unreviewed/project"
    elif mutation == "missing_attribution":
        del row["attribution"]
    elif mutation == "empty_text":
        row["text"] = " \n"
    elif mutation == "binary_text":
        row["text"] += "\x00"
    else:
        row["source_path"] = {
            "outside_allowlist": "unlisted/file.c",
            "traversal": "kernel/../private/file.c",
            "absolute_path": "/kernel/file.c",
            "windows_drive": "C" + ":/kernel/file.c",
            "backslash_path": "kernel\\file.c",
            "vendor": "kernel/vendor/file.c",
            "model_file": "kernel/model.safetensors",
        }[mutation]
    result, output = invoke(scratch, rows=[row])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []
    stats = json.loads(result.stdout)
    assert stats["seen"] == 1
    assert stats["accepted"] == 0
    assert sum(stats["rejected"].values()) == 1


@pytest.mark.parametrize("secret", [
    "AKIA" + "A" * 16,
    "ASIA" + "B" * 16,
    "ghp_" + "a" * 36,
    "sk-proj-" + "A" * 24,
    "-----BEGIN RSA PRIVATE KEY-----\nnot-a-real-key\n-----END RSA PRIVATE KEY-----",
    'password = "hardcoded_sensitive_value_2457"',
    '"password": "SyntheticSecret987"',
    '"api_key": "secret_value_123456"',
    '"secret": "my_secret_value_1"',
    '"access_token": "tok_1234567890"',
    'token = "SyntheticSecret987"',
    "-----BEGIN ENCRYPTED PRIVATE KEY-----\nnot-a-real-key\n-----END ENCRYPTED PRIVATE KEY-----",
    "https://svc_user:supersecret9@example.org/dataset",
    "/".join(("", "home", "alice", "notes.txt")),
    "/".join(("", "Users", "bob", "doc.txt")),
    "\\".join(("C" + ":", "Users", "carol", "file.txt")),
    "/".join(("", "root", "secret.txt")),
    "\\\\" + "\\".join(("fileserver", "share", "doc.txt")),
])
def test_secret_values_are_filtered_and_never_logged(scratch, secret):
    result, output = invoke(scratch, rows=[record(text="// " + secret + "\n")])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []
    assert secret not in result.stdout
    assert secret not in result.stderr


def test_secrets_in_metadata_and_extra_keys_are_filtered(scratch):
    secret = "ghp_" + "b" * 36
    row = record()
    row["attribution"] = secret
    result, output = invoke(scratch, rows=[row])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []
    assert secret not in result.stdout + result.stderr

    extra_key_row = record()
    extra_key_row["api_key"] = "short"
    result2, output2 = invoke(scratch / "extra", rows=[extra_key_row]) if (scratch / "extra").mkdir() or True else (None, None)
    assert result2.returncode == 0, result2.stderr
    assert output_rows(output2) == []


@pytest.mark.parametrize("field,value", [
    ("revision", None), ("revision", "main"),
    ("license_sha256", None), ("license_sha256", "not-a-hash"),
    ("file_license_required", False),
])
def test_unpinned_or_weakened_manifest_is_fatal(scratch, field, value):
    manifest = recipe("E19")
    manifest["sources"][0][field] = value
    result, output = invoke(scratch, rows=[record()], manifest=manifest)
    assert result.returncode != 0
    assert not output.exists()


def test_duplicates_are_removed_while_distinct_documents_survive(scratch):
    first = record()
    second = record(text="int timer_resolution(void) { return 29; }\n")
    result, output = invoke(scratch, rows=[first, first, second, first])
    assert result.returncode == 0, result.stderr
    assert [row["text"] for row in output_rows(output)] == [first["text"], second["text"]]


def test_malformed_rows_do_not_hide_later_valid_records(scratch):
    good = record()
    raw = b"{invalid json}\n" + (json.dumps(good) + "\n").encode("utf-8")
    result, output = invoke(scratch, raw=raw)
    assert result.returncode == 0, result.stderr
    assert len(output_rows(output)) == 1


def test_rejects_oversized_record_without_echoing_text(scratch):
    text = "OVERSIZE_SENTINEL_" + "x" * (10 * 1024 * 1024)
    result, output = invoke(scratch, rows=[record(text=text)])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []
    assert "OVERSIZE_SENTINEL_" not in result.stdout + result.stderr


def test_e21_source_specific_test_exclusion_and_root_only_globs(scratch):
    row = record("E21", 3)
    row["source_path"] = "gen/integer_test.go"
    result, output = invoke(scratch, "E21", [row])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []

    root_ok = record("E21", 3)
    root_ok["source_path"] = "property.go"
    sub_ok_dir = scratch / "root_ok"
    sub_ok_dir.mkdir()
    res_ok, out_ok = invoke(sub_ok_dir, "E21", [root_ok])
    assert res_ok.returncode == 0 and len(output_rows(out_ok)) == 1

    nested_unapproved = record("E21", 3)
    nested_unapproved["source_path"] = "unapproved_subdir/property.go"
    sub_bad_dir = scratch / "nested_bad"
    sub_bad_dir.mkdir()
    res_bad, out_bad = invoke(sub_bad_dir, "E21", [nested_unapproved])
    assert res_bad.returncode == 0 and output_rows(out_bad) == []


def test_existing_output_requires_force_and_remains_intact(scratch):
    output = scratch / "packed.jsonl"
    output.write_text("preserved existing output\n", encoding="utf-8")
    result, _ = invoke(scratch, rows=[record()])
    assert result.returncode != 0
    assert output.read_text(encoding="utf-8") == "preserved existing output\n"


def test_force_replaces_existing_output(scratch):
    output = scratch / "packed.jsonl"
    output.write_text("old output\n", encoding="utf-8")
    result, _ = invoke(scratch, rows=[record()], extra=["--force"])
    assert result.returncode == 0, result.stderr
    assert len(output_rows(output)) == 1


def test_output_cannot_overwrite_input_even_with_force(scratch):
    row = record()
    result, _ = invoke(scratch, rows=[row], extra=[
        "--output", str(scratch / "candidate.jsonl"), "--force",
    ])
    assert result.returncode != 0
    assert json.loads((scratch / "candidate.jsonl").read_text(encoding="utf-8")) == row


def test_repeatable_input_deduplicates_across_files(scratch):
    row = record()
    second = scratch / "second.jsonl"
    other = record(text="int task_priority(void) { return 23; }\n")
    second.write_text(json.dumps(row) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    result, output = invoke(scratch, rows=[row], extra=["--input", str(second)])
    assert result.returncode == 0, result.stderr
    assert len(output_rows(output)) == 2
    stats = json.loads(result.stdout)
    assert stats["seen"] == 3
    assert stats["accepted"] == 2
    assert sum(stats["rejected"].values()) == 1


def test_dry_run_accepts_omitted_output_argument(scratch):
    candidate = scratch / "candidate.jsonl"
    candidate.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    manifest_path = scratch / "recipe.json"
    manifest_path.write_text(json.dumps(recipe("E19")), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable, "-B", str(CORPUS_DIR / (MODULES["E19"][0] + ".py")),
            "--input", str(candidate), "--recipe", str(manifest_path), "--dry-run",
        ],
        cwd=CORPUS_DIR,
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="-1",
            PYTHONDONTWRITEBYTECODE="1",
            ORRERY_DISABLE_MMAP="1",
        ),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=25,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["accepted"] == 1
    assert sorted(p.name for p in scratch.iterdir()) == ["candidate.jsonl", "recipe.json"]


def test_row_larger_than_text_limit_is_rejected_under_line_limit(scratch):
    result, output = invoke(scratch, rows=[record(text="x" * (1024 * 1024 + 1))])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []


def test_oversized_line_is_drained_before_next_valid_row(scratch):
    good = record()
    raw = b"x" * (2 * 1024 * 1024 + 1) + b"\n" + (json.dumps(good) + "\n").encode("utf-8")
    result, output = invoke(scratch, raw=raw)
    assert result.returncode == 0, result.stderr
    assert [row["text"] for row in output_rows(output)] == [good["text"]]
    stats = json.loads(result.stdout)
    assert stats["seen"] == 2
    assert stats["accepted"] == 1


@pytest.mark.parametrize("field", ["text", "source_path", "attribution"])
def test_escaped_lone_surrogate_is_rejected_without_crashing(scratch, field):
    row = record()
    row[field] = "lone_surrogate_\ud800"
    raw = (json.dumps(row, ensure_ascii=True) + "\n").encode("ascii")
    result, output = invoke(scratch, raw=raw)
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []


@pytest.mark.parametrize("secret", [
    'AWS_SECRET_ACCESS_KEY="' + "aB3cD4eF" * 5 + '"',
    "postgresql://example_user:ExampleSecretPassword@db.invalid/example_database",
    "github_pat_" + "a" * 82,
    "glpat-" + "a" * 20,
    "xoxb-" + "1" * 10 + "-" + "2" * 10 + "-" + "a" * 24,
    "hf_" + "a" * 37,
    "AIza" + "a" * 35,
    "Authorization: Bearer " + "a" * 40,
], ids=[
    "aws_secret_assignment", "database_uri", "github_pat", "gitlab_token",
    "slack_token", "huggingface_token", "google_api_key", "bearer_header",
])
def test_reviewed_credential_formats_are_filtered_and_not_logged(scratch, secret):
    result, output = invoke(scratch, rows=[record(text="// " + secret + "\n")])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []
    assert secret not in result.stdout + result.stderr
    assert json.loads(result.stdout)["accepted"] == 0


def test_gpl_prose_is_rejected_under_forged_mit_metadata(scratch):
    text = (
        "/* This program is free software: you can redistribute it and/or modify it "
        "under the terms of the GNU General Public License as published by the "
        "Free Software Foundation, either version 3 of the License, or "
        "(at your option) any later version. */\n"
        "int timer_resolution(void) { return 31; }\n"
    )
    row = record("E21", text=text)
    assert row["license"] == "MIT"
    assert row["file_license_evidence"]["license"] == "MIT"
    result, output = invoke(scratch, "E21", [row])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []
    assert json.loads(result.stdout)["accepted"] == 0


def test_nonforce_publication_preserves_output_created_during_publish(scratch, monkeypatch):
    candidate = scratch / "candidate.jsonl"
    candidate.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    manifest_path = scratch / "recipe.json"
    manifest_path.write_text(json.dumps(recipe("E19")), encoding="utf-8")
    output = scratch / "packed.jsonl"
    marker = "output created by another writer during publication\n"
    real_link = common.os.link
    publications = []

    def concurrent_writer(source, destination, *args, **kwargs):
        publications.append(Path(destination))
        Path(destination).write_text(marker, encoding="utf-8")
        return real_link(source, destination, *args, **kwargs)

    monkeypatch.setattr(common.os, "link", concurrent_writer)
    with pytest.raises(common.PackError):
        common.build_pack(
            expert="E19", families=families("E19"), inputs=[candidate],
            recipe=manifest_path, output=output, dry_run=False, force=False,
        )
    assert publications == [output]
    assert output.read_text(encoding="utf-8") == marker
    assert not list(scratch.glob("*.partial"))


def test_json_quoted_authorization_bearer_is_filtered(scratch):
    credential = "b" * 40
    text = json.dumps({"Authorization": "Bearer " + credential})
    result, output = invoke(scratch, rows=[record(text=text)])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []
    assert credential not in result.stdout + result.stderr


@pytest.mark.parametrize("text", [
    "Released under GPLv3.\nint queue_capacity(void) { return 17; }\n",
    "Licensed under the GNU General\nPublic License.\nint queue_capacity(void) { return 17; }\n",
], ids=["compact_gpl_version", "line_wrapped_gpl_name"])
def test_additional_gpl_markers_rejected_under_forged_mit_evidence(scratch, text):
    row = record("E21", text=text)
    assert row["license"] == row["file_license_evidence"]["license"] == "MIT"
    result, output = invoke(scratch, "E21", [row])
    assert result.returncode == 0, result.stderr
    assert output_rows(output) == []


def test_preflight_rejects_traversal_unc_weights_symlinks_and_junctions(scratch, capsys, monkeypatch):
    real_dir = scratch / "real"
    real_dir.mkdir()
    inp = real_dir / "candidate.jsonl"
    inp.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    rec = real_dir / "recipe.json"
    rec.write_text(json.dumps(recipe("E19")), encoding="utf-8")
    sub = scratch / "sub"
    sub.mkdir()

    for bad_in in (
        str(sub) + os.sep + ".." + os.sep + "real" + os.sep + "candidate.jsonl",
        "//fileserver/share/candidate.jsonl",
        "\\\\fileserver/share\\candidate.jsonl",
        str(scratch / "weights.safetensors.jsonl"),
    ):
        assert e19.main(["--input", bad_in, "--recipe", str(rec), "--dry-run"]) == 2
        capsys.readouterr()

    weight_dir = scratch / "dir.gguf"
    weight_dir.mkdir()
    weight_in = weight_dir / "candidate.jsonl"
    weight_in.write_bytes(inp.read_bytes())
    assert e19.main(["--input", str(weight_in), "--recipe", str(rec), "--dry-run"]) == 2
    capsys.readouterr()

    for bad_out in (
        str(sub) + os.sep + ".." + os.sep + "out.jsonl",
        "//fileserver/share/out.jsonl",
        str(scratch / "out.safetensors.jsonl"),
        str(weight_dir / "out.jsonl"),
    ):
        assert e19.main(["--input", str(inp), "--recipe", str(rec), "--output", bad_out]) == 2
        capsys.readouterr()

    if os.name == "nt":
        junc = scratch / "junction_dir"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(real_dir)],
            capture_output=True, text=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.returncode == 0, proc.stderr
        try:
            assert e19.main(["--input", str(junc / "candidate.jsonl"), "--recipe", str(rec), "--dry-run"]) == 2
            capsys.readouterr()
            assert e19.main(["--input", str(inp), "--recipe", str(rec), "--output", str(junc / "out.jsonl")]) == 2
            capsys.readouterr()
        finally:
            os.rmdir(junc)


def test_default_committed_wave3_recipes_wire_cleanly(scratch, capsys):
    for exp_name, (_, mod) in MODULES.items():
        default_rec = common.default_recipe_path(exp_name)
        assert default_rec.is_file()
        inp = scratch / f"{exp_name.lower()}_in.jsonl"
        inp.write_text(json.dumps(record(exp_name)) + "\n", encoding="utf-8")
        # Unpinned committed recipe fails closed when --recipe is omitted.
        assert mod.main(["--input", str(inp), "--dry-run"]) == 2
        assert "unpinned" in capsys.readouterr().err
        # Pinning the committed Wave-3 recipe succeeds cleanly.
        pinned_text = default_rec.read_text(encoding="utf-8")
        pinned_text = pinned_text.replace('"revision": null', f'"revision": "{REVISION}"')
        pinned_text = pinned_text.replace('"license_sha256": null', f'"license_sha256": "{LICENSE_HASH}"')
        pinned_path = scratch / f"{exp_name.lower()}_pinned.json"
        pinned_path.write_text(pinned_text, encoding="utf-8")
        assert mod.main(["--input", str(inp), "--recipe", str(pinned_path), "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out)["accepted"] == 1
