"""CPU-only, offline behavioral tests for E22-E23 streaming corpus packers."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from tools.corpus import build_e22_arch_design_packs as arch
from tools.corpus import build_e23_business_law_packs as business

KEYS = {
    "E22": [
        ("kubernetes/enhancements", "Apache-2.0", "keps/sig-api/README.md"),
        ("open-telemetry/opentelemetry-specification", "Apache-2.0", "specification/trace/api.md"),
        ("googleapis/googleapis", "Apache-2.0", "google/longrunning/operations.proto"),
    ],
    "E23": [
        ("apache/fineract", "Apache-2.0", "fineract-provider/src/main/java/Accounting.java"),
        ("ledger/ledger", "BSD-3-Clause", "src/ledger.cc"),
        ("oss-review-toolkit/ort", "Apache-2.0", "evaluator/src/main/Rules.kt"),
        ("QuantEcon/QuantEcon.py", "MIT", "quantecon/markets.py"),
    ],
}
REFERENCE = "one two three four five six seven eight nine ten eleven twelve thirteen"
LICENSE_TEXT = "Fixture license receipt\n"
REV = "a" * 40


def sha(data):
    return hashlib.sha256(data).hexdigest()


def row(expert="E22", i=0, **changes):
    key, license_id, path = KEYS[expert][i]
    candidate = dict(
        text=f"Reviewed example for {key}. Café.\n",
        source_id=key,
        source_path=path,
        source_revision=REV,
        license=license_id,
        attribution="Project contributors",
        file_license_evidence=dict(
            license=license_id,
            reviewed=True,
            license_sha256=sha(LICENSE_TEXT.encode()),
        ),
    )
    return {**candidate, **changes}


def pins(expert):
    return dict(
        expert=expert,
        sources=[
            dict(id=key, license=lic, revision=REV, license_sha256=sha(LICENSE_TEXT.encode()))
            for key, lic, _ in KEYS[expert]
        ],
    )


def line(obj):
    return json.dumps(obj, ensure_ascii=False).encode() + b"\n"


@pytest.fixture
def work(tmp_path: Path) -> Path:
    return tmp_path


def inputs(work, rows, expert="E22"):
    source = work / "rows.jsonl"
    source.write_bytes(b"".join(line(r) for r in rows))
    recipe = work / "pins.json"
    recipe.write_bytes(line(pins(expert)))
    reference = work / "held.txt"
    reference.write_text(REFERENCE, encoding="utf-8")
    return [
        "--recipe", str(recipe),
        "--eval-reference", str(reference),
        "--input", str(source),
        "--output-dir", str(work / "pack"),
    ]


def invoke(capsys, args, expected=0, expert="E22"):
    code = (arch if expert == "E22" else business).main(args)
    output = capsys.readouterr()
    assert code == expected, output
    assert not (output.out if code == 2 else output.err)
    return json.loads(output.err if code == 2 else output.out)


@pytest.mark.parametrize("expert,module", [("E22", arch), ("E23", business)])
def test_real_cli_dry_plan(work, expert, module):
    result = subprocess.run(
        [sys.executable, "-B", module.__file__, "--dry-run"],
        cwd=work,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "-1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "ORRERY_DISABLE_MMAP": "1",
        },
        capture_output=True,
        check=True,
        timeout=20,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    plan = json.loads(result.stdout)
    assert plan["mode"] == "plan" and not plan["published"]
    assert [s["source_id"] for s in plan["sources"]] == [r[0] for r in KEYS[expert]]
    assert not any(s["pinned"] for s in plan["sources"])
    assert not list(work.iterdir())


@pytest.mark.parametrize("expert", ["E22", "E23"])
def test_pack_all_families_and_dry_parity(work, capsys, expert):
    rows = [
        row(expert, i, notice="Retain this notice.", license_text=LICENSE_TEXT)
        for i in range(len(KEYS[expert]))
    ]
    args = inputs(work, rows, expert)
    before = set(work.iterdir())
    preview = invoke(capsys, args + ["--dry-run"], expert=expert)
    assert set(work.iterdir()) == before
    assert preview["dry_run"] and not preview["published"]
    result = invoke(capsys, args, expert=expert)
    assert result["published"] and not result["dry_run"]
    assert result["accepted"] == result["read"] == len(rows)
    assert result["rejected"] == 0
    assert not result["complete"] and not result["training_ready"]
    pack = work / "pack"
    manifest = json.loads((pack / "manifest.json").read_bytes())
    for report in (preview, result):
        assert manifest == {k: v for k, v in report.items() if k not in {"published", "dry_run"}}
    assert len(manifest["families"]) == len(rows)
    hashes = []
    for expected, shard in zip(rows, manifest["shards"], strict=True):
        data = (pack / shard["path"]).read_bytes()
        assert (len(data), sha(data)) == (shard["bytes"], shard["sha256"])
        assert data.endswith(b"\n") and shard["rows"] == 1
        actual = json.loads(data)
        assert all(actual[key] == value for key, value in expected.items())
        assert actual["expert"] == expert and actual["tags"]
        assert actual["family"] == shard["family"] == Path(shard["path"]).parent.name
        assert actual["split"] == shard["split"]
        assert actual["text_sha256"] == sha(expected["text"].encode())
        hashes.append(actual["normalized_sha256"])
    idx = (pack / "normalized.sha256").read_bytes()
    assert sha(idx) == manifest["normalized_index"]["sha256"]
    assert idx.decode().splitlines() == hashes


@pytest.mark.parametrize("change,reason", [
    ({"license": x}, "disallowed_license") for x in
    ("GPL-3.0-only", "AGPL-3.0", "NOASSERTION", "MIT", "CC-BY-NC", "Apache-2.0 OR MIT", "", None, [])
] + [
    ({"source_id": "unknown/repo"}, "unknown_source"),
    ({"source_id": {}}, "unknown_source"),
    ({"source_revision": "f" * 40}, "revision_mismatch"),
    ({"attribution": " \t"}, "invalid_attribution"),
    ({"text": "\x00binary"}, "invalid_text"),
    ({"text": "\n"}, "invalid_text"),
    ({"text": "..."}, "no_words"),
    ({"text": "/* SPDX-License-Identifier: GPL-2.0-only */"}, "conflicting_spdx"),
    ({"text": "# SPDX-License-Identifier: Apache-2.0 OR MIT"}, "conflicting_spdx"),
    ({"text": "No AI training."}, "restricted_or_generated"),
    ({"text": "Not for model training."}, "restricted_or_generated"),
    ({"text": "Licensed under the GPLv3."}, "restricted_or_generated"),
    ({"notice": "License: CC-BY-NC-4.0"}, "restricted_or_generated"),
    ({"notice": "Do not use for model training."}, "restricted_or_generated"),
    ({"text": "Code generated by a tool."}, "restricted_or_generated"),
    ({"text": "Machine-generated example."}, "restricted_or_generated"),
    ({"synthetic": True}, "nonhuman_origin"),
    ({"generated": 0}, "nonhuman_origin"),
    ({"provenance": "model"}, "nonhuman_origin"),
    ({"metadata": {"secret": "redact-this-value"}}, "unexpected_fields"),
    ({"license_text": "mismatched receipt"}, "license_text_mismatch"),
    ({"text": "api_key = 'redact-this-value'"}, "private_or_secret"),
    ({"text": '"api_key": "redact-this-value"'}, "private_or_secret"),
    ({"text": '"password": "redact-this-value"'}, "private_or_secret"),
    ({"text": '"secret": "redact-this-value"'}, "private_or_secret"),
    ({"text": '"access_token": "redact-this-value"'}, "private_or_secret"),
    ({"text": "AWS_SECRET_ACCESS_KEY=redact-this-value"}, "private_or_secret"),
    ({"notice": "Contact someone@example.org"}, "private_or_secret"),
    ({"source_path": "keps/private.local/spec.md"}, "private_or_secret"),
    ({"attribution": "https://user:redact-this-value@example.org"}, "private_or_secret"),
    ({"text": "-----BEGIN PRIVATE KEY-----"}, "private_or_secret"),
    ({"text": "-----BEGIN ENCRYPTED PRIVATE KEY-----"}, "private_or_secret"),
    ({"text": "token hf_" + "a" * 24}, "private_or_secret"),
    ({"text": "token sk-proj-" + "A" * 24}, "private_or_secret"),
    ({"text": "Host 10.0.0.1"}, "private_or_secret"),
    ({"text": "Volume " + "C" + ":\\private"}, "private_or_secret"),
    ({"text": "Path " + "/".join(("", "home", "alice", "notes.txt"))}, "private_or_secret"),
    ({"text": "Path " + "/".join(("", "Users", "bob", "doc.txt"))}, "private_or_secret"),
    ({"text": "Path " + "/".join(("", "root", "secret.txt"))}, "private_or_secret"),
    ({"text": "Path " + "\\\\" + "\\".join(("fileserver", "share", "doc.txt"))}, "private_or_secret"),
])
def test_fail_closed_and_redacted(work, capsys, change, reason):
    args = inputs(work, [row(**change)])
    report = invoke(capsys, args, 1)
    assert report["rejection_counts"] == {reason: 1}
    assert "redact-this-value" not in json.dumps(report)
    assert not (work / "pack").exists()


@pytest.mark.parametrize("evidence", [
    {"reviewed": 1}, {"reviewed": False}, {"reviewed": "true"}, {"license": "MIT"},
    {"license_sha256": "f" * 64}, {"license_sha256": None}, {"extra": "private"},
])
def test_review_requires_exact_binding(work, capsys, evidence):
    candidate = row()
    candidate["file_license_evidence"].update(evidence)
    report = invoke(capsys, inputs(work, [candidate]), 1)
    assert report["rejection_counts"] == {"invalid_license_evidence": 1}


@pytest.mark.parametrize("path", [
    "/keps/rfc.md", "keps/../file.md", "keps//file.md", "keps/%2e%2e/file.md",
    "keps/eval.exe", "keps/.git/config.md", "keps/Third_Party/text.md",
    "docs/README.md", "keps/weights/notes.md", "keps/MBPP/x.md", "keps/model.pt.md",
    "keps/\uff0e\uff0e/file.md",
    r"keps/path\fake.md", "keps/trick:drive.md", "keps/generated/a.go",
    "keps/fixtureS/example.py", "keps/Foo.gguf", "keps/foo.safetensors", "keps/x\nx.md",
])
def test_path_gates(work, capsys, path):
    result = invoke(capsys, inputs(work, [row(source_path=path)]) + ["--dry-run"], 1)
    assert result["rejection_counts"] == {"unsafe_source_path": 1}


def test_root_only_prefix_does_not_cross_into_subdirectories():
    root_only_source = arch.Source("MIT", ("README.md",), ("docs",))
    assert arch.allowed_path("README.md", root_only_source)
    assert not arch.allowed_path("README.md/nested.md", root_only_source)
    assert not arch.allowed_path("sub/README.md", root_only_source)


@pytest.mark.parametrize("text,reason", [
    ("account_number=12345678", "financial_identifier"),
    ("accountId: ABC12345", "financial_identifier"),
    ("IBAN GB82 WEST 1234 5698 7654 32", "financial_identifier"),
    ("BE68 5390 0754 7034 paid", "financial_identifier"),
    ("account # 883311", "financial_identifier"),
    ("Payment 4111 1111 1111 1111", "financial_identifier"),
    ("Payment 4111 1111 1111 1111 123", "financial_identifier"),
    ("transaction_id: TX12345", "private_financial_record"),
    ('"customer_name": "Example"', "private_financial_record"),
    ("Confidential financial records", "private_financial_record"),
    ("Proprietary license agreement", "proprietary_agreement"),
])
def test_business_filters_and_valid_prose(work, capsys, text, reason):
    rows = [row("E23", notice=text), row("E23", text="Ledger API. account_id = getAccountId()")]
    result = invoke(capsys, inputs(work, rows, "E23"), expert="E23")
    assert result["rejection_counts"] == {reason: 1}
    assert result["accepted"] == 1 and text not in json.dumps(result)
    assert text.encode() not in (work / "pack" / result["shards"][0]["path"]).read_bytes()


def test_source_specific_rules(work, capsys):
    rows = [
        row("E23", 3, source_path="quantecon/Tests/example.py"),
        row("E23", 2, source_path="docs/license.md", text="/* SPDX-License-Identifier: Apache-2.0 */"),
        row("E23", 0, source_path="src/file.java"),
        row("E23", 1, source_path="doc/guide.md"),
    ]
    result = invoke(capsys, inputs(work, rows, "E23"), expert="E23")
    assert result["rejection_counts"] == {"unsafe_source_path": 2}
    assert result["families"] == {
        "e23_ledger_ledger_clean": 1,
        "e23_oss_review_toolkit_ort_clean": 1,
    }


def test_oversize_drain_invalid_rows_and_recovery(work, capsys):
    args = inputs(work, [])
    data = (
        b"x" * (arch.MAX_LINE + 1) + line(row(text="must be drained"))
        + b'\xff\n{"a":1,"a":2}\n[]\n{}\n{"a":1e999}\n{"n":NaN}\n'
        + b'{"a":' + b"[" * 5000 + b"\n"
        + line(row(text="é" * (arch.MIB // 2 + 1)))
        + json.dumps(row(text="\ud800")).encode() + b"\n"
        + line(row()).rstrip()
    )
    (work / "rows.jsonl").write_bytes(data)
    result = invoke(capsys, args)
    assert result["accepted"] == 1 and result["read"] == 11
    assert result["rejection_counts"] == {
        "invalid_json": 2, "duplicate_json_key": 1, "invalid_json_object": 1,
        "nonfinite_json": 2, "missing_provenance": 1, "oversized_record": 1,
        "oversized_text": 1, "invalid_text": 1,
    }


def test_eval_dedup_gzip_shard_roll_and_index_reuse(work, capsys):
    args = inputs(work, [row(text="Normalized Café!"), row(text="new " + REFERENCE.upper())])
    other = work / "other.jsonl.gz"
    other.write_bytes(
        gzip.compress(line(row("E22", 2, text="NORMALIZED cafe\u0301")) + line(row(text="Another design")))
    )
    args += ["--input", str(other), "--shard-bytes", "1"]
    report = invoke(capsys, args)
    assert report["rejection_counts"] == {"duplicate_document": 1, "eval_overlap_13gram": 1}
    assert len(report["shards"]) == 2
    assert len({s["split"] for s in report["shards"]}) == 1
    assert report["shards"][1]["path"].endswith("00001.jsonl")
    index = work / "pack" / "normalized.sha256"
    assert index.read_text().splitlines()[0] == sha("normalized café".encode())
    second = inputs(work, [row("E23", text="Normalized Café")], "E23")
    second[-1] = str(work / "second")
    result = invoke(capsys, second + ["--dedup-against", str(index)], 1, "E23")
    assert result["prior_index_sha256"] == [sha(index.read_bytes())]
    assert result["rejection_counts"] == {"duplicate_document": 1}


def test_validation_group_and_reproducibility(work, capsys):
    key = KEYS["E22"][0][0]
    revision = next(
        f"{n:040x}" for n in range(1, 3000)
        if int(sha(f"3811\n{key}\n{n:040x}".encode())[:16], 16) % 100 == 0
    )
    args = inputs(work, [row(text=str(i), source_revision=revision) for i in range(5)])
    config = pins("E22")
    config["sources"][0]["revision"] = revision
    (work / "pins.json").write_bytes(line(config))
    first = invoke(capsys, args)
    second = invoke(capsys, args[:-1] + [str(work / "repeat")])
    assert first == second
    assert first["splits"] == {"validation": 5, "train": 0}


def test_partial_unpinned_and_strict_rollback(work, capsys):
    args = inputs(work, [row(), row("E22", 1)])
    config = pins("E22")
    config["sources"][1].update(revision=None, license_sha256=None)
    (work / "pins.json").write_bytes(line(config))
    before = set(work.iterdir())
    result = invoke(capsys, args + ["--fail-on-reject"], 1)
    assert result["rejection_counts"] == {"unpinned_source": 1}
    assert result["accepted"] == 1 and not result["published"]
    assert set(work.iterdir()) == before


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "wrong_expert", "license", "override", "digest"])
def test_bad_pins_are_fatal(work, capsys, invalid):
    args = inputs(work, [row()])
    config = pins("E22")
    if invalid == "missing":
        config["sources"] = []
    elif invalid == "duplicate":
        config["sources"].append(config["sources"][0])
    elif invalid == "wrong_expert":
        config["expert"] = "E23"
    elif invalid == "license":
        config["sources"][0]["license"] = "MIT"
    elif invalid == "override":
        config["sources"][0]["include_globs"] = ["**"]
    else:
        config["sources"][0]["license_sha256"] = "x" * 64
    (work / "pins.json").write_bytes(line(config))
    assert not invoke(capsys, args, 2)["published"]
    assert not (work / "pack").exists()


def test_reference_boundaries_and_required_gates(work, capsys):
    args = inputs(work, [row(text=REFERENCE)])
    assert invoke(capsys, args[2:], 2)["error"] == "pinned_recipe_required"
    assert invoke(capsys, args[:2] + args[4:], 2)["error"] == "eval_reference_required"
    ref = work / "eval.jsonl"
    args[3] = str(ref)
    ref.write_bytes(line({"text": "short"}))
    assert invoke(capsys, args, 2)["error"] == "eval_requires_13_words"
    ref.write_bytes(line({"text": REFERENCE}) + b"{}\n")
    assert invoke(capsys, args, 2)["error"] == "invalid_eval_reference"
    ref.write_bytes(line({"text": REFERENCE[:-8]}) + line({"text": "thirteen " + "other " * 13}))
    assert invoke(capsys, args)["accepted"] == 1


def test_input_is_streamed_with_bounded_reads(work, monkeypatch):
    path = work / "stream.jsonl"
    path.write_bytes(b"{}\n" * 10)
    calls = []

    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def readline(self, size):
            calls.append(size)
            assert len(calls) == 1
            return b"{}\n"

    monkeypatch.setattr(arch, "open", lambda *args: Probe(), raising=False)
    stream = arch.records(path)
    assert next(stream) == b"{}\n"
    assert calls == [arch.MAX_LINE + 1]
    stream.close()


def test_output_confinement_no_overwrite_and_model_guard(work, capsys):
    args = inputs(work, [row()])
    weight_dir = work / "dir.safetensors"
    weight_dir.mkdir()
    for target in (
        work / "missing_parent" / "outside",
        work / ".." / "outside",
        work,
        arch.LANE,
        Path("//fileserver/share/pack"),
        weight_dir / "pack",
    ):
        assert not invoke(capsys, args[:-1] + [str(target)], 2)["published"]
    for name in ("ignored.pt", "unused.safetensors", "unsafe.gguf.jsonl"):
        bad = args.copy()
        bad[5] = str(work / name)
        assert invoke(capsys, bad, 2)["error"] in {"expected_jsonl_or_jsonl_gz", "unsafe_path"}
    assert invoke(capsys, args)["published"]
    old = (work / "pack" / "manifest.json").read_bytes()
    assert not invoke(capsys, args, 2)["published"]
    assert old == (work / "pack" / "manifest.json").read_bytes()

    if os.name == "nt":
        real_dir = work / "real_junc_src"
        real_dir.mkdir()
        junc = work / "junc_dir"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(real_dir)],
            capture_output=True, text=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.returncode == 0, proc.stderr
        try:
            assert invoke(capsys, args[:-1] + [str(junc / "pack")], 2)["error"] == "redirected_path"
        finally:
            os.rmdir(junc)


def test_failures_after_good_rows_leave_no_pack(work, capsys, monkeypatch):
    args = inputs(work, [row(), row(text="Next record")])
    broken = work / "truncated.jsonl.gz"
    broken.write_bytes(gzip.compress(line(row()))[:-4])
    before = set(work.iterdir())
    assert not invoke(capsys, args + ["--input", str(broken)], 2)["published"]
    assert set(work.iterdir()) == before
    monkeypatch.setattr(arch, "MAX_DIGESTS", 1)
    assert invoke(capsys, args, 2)["error"] == "dedup_index_limit"
    assert set(work.iterdir()) == before


@pytest.mark.parametrize("bad_index", [b"", b"x" * 64, b"a" * 65, b"f" * 64 + b"\n \n"])
def test_invalid_index_blocks_publication(work, capsys, bad_index):
    args = inputs(work, [row()])
    index = work / "prior.sha256"
    index.write_bytes(bad_index)
    result = invoke(capsys, args + ["--dedup-against", str(index)], 2)
    assert result["error"] in {"empty_dedup_index", "invalid_dedup_index"}
    assert not (work / "pack").exists()


def test_reject_redirected_parent_before_reading(work, capsys, monkeypatch):
    args = inputs(work, [row()])
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == work or original(path))
    assert invoke(capsys, args, 2)["error"] == "redirected_path"


def test_shard_and_eval_index_limits_do_not_truncate(work, capsys, monkeypatch):
    args = inputs(work, [row(), row(text="Separate design")])
    before = set(work.iterdir())
    monkeypatch.setattr(arch, "MAX_SHARDS", 1)
    assert invoke(capsys, args + ["--shard-bytes", "10"], 2)["error"] == "shard_count_limit"
    monkeypatch.setattr(arch, "MAX_EVAL_GRAMS", 0)
    assert invoke(capsys, args, 2)["error"] == "eval_index_limit"
    assert set(work.iterdir()) == before


def test_incomplete_full_recipe_cannot_override_policy(work, capsys):
    args = inputs(work, [row()])
    broken = dict(
        pins("E22"),
        profile="node1",
        storage_root="/srv/example",
        families=[],
        builder={"reject_unknown_file_license": False},
    )
    (work / "pins.json").write_bytes(line(broken))
    assert invoke(capsys, args, 2)["error"] == "recipe_policy_mismatch"


@pytest.mark.parametrize("expert,mod", [("E22", arch), ("E23", business)])
@pytest.mark.parametrize("profile", ["node1", "bucket"])
def test_committed_wave3_recipes_match_contracts(work, capsys, expert, mod, profile):
    rec_path = arch.WAVE3_CONFIGS_DIR / f"{expert.lower()}_recipe_{profile}.json"
    assert rec_path.is_file()
    assert arch.load_pins(rec_path.read_bytes(), expert, mod.SOURCES) == {}
    plan = invoke(capsys, ["--recipe", str(rec_path), "--dry-run"], 0, expert)
    assert plan["expert"] == expert and plan["mode"] == "plan"


def test_empty_input_does_not_publish(work, capsys):
    result = invoke(capsys, inputs(work, []), 1)
    assert result["read"] == result["rejected"] == result["accepted"] == 0
    assert result["shards"] == [] and not (work / "pack").exists()
