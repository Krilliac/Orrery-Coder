"""Offline E24/E25 CLI and JSONL contract tests.

Pinned source revisions, paths, family names, checks and token windows come from
tools/corpus/configs/wave4_e24_e31/builders/e24_builder.json and e25_builder.json.
Fixture prose is synthetic test data and provides no evidence of source rights,
authorship or training readiness.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import pytest

from tools.corpus import build_e24_algorithms_packs as e24
from tools.corpus import build_e25_formal_verif_packs as e25


CHECKS = (
    "rights_at_revision", "file_or_work_license", "human_origin",
    "no_unlicensed_embeds", "pii_and_secrets", "topic_and_quality",
    "heldout_clean", "dedup_and_split", "headers_and_repository_agree",
)
SOURCES = {
    "algorithms_python": ("TheAlgorithms/Python", "9059f70e80e3be3c987b9e7c20d63f5053b0d440", "MIT", "LICENSE.md", "dynamic_programming/example.py"),
    "algorithms_cpp": ("TheAlgorithms/C-Plus-Plus", "d60c9974d30efb0cfad0175487227e03be8c403e", "MIT", "LICENSE", "dynamic_programming/example.cpp"),
    "ac_library": ("atcoder/ac-library", "864245a00b00dd008d1abfdc239618fdb7d139da", "CC0-1.0", "LICENSE", "atcoder/example.hpp"),
    "mathlib4": ("leanprover-community/mathlib4", "b7808c32e98265187e4a9da8ff7380cebbf94efc", "Apache-2.0", "LICENSE", "Mathlib/Logic/Example.lean"),
    "lean4": ("leanprover/lean4", "6dbc49f1acc18c461dc4500871ba6b9cd4a9b89f", "Apache-2.0", "LICENSE", "src/Lean/Example.lean"),
    "tla_modules": ("tlaplus/CommunityModules", "1208ecff78e617762ca5d85d2bcdd75a06cc7a13", "MIT", "LICENSE", "modules/Example.tla"),
    "z3": ("Z3Prover/z3", "0cf6503b3b6f5a6121393dad3916d9b93596eda1", "MIT", "LICENSE.txt", "src/smt/example.cpp"),
}
FAMILIES = {
    "e24_dynamic_programming": ("dynamic programming", "algorithms_python"),
    "e24_graph_algorithms": ("dijkstra graph", "algorithms_python"),
    "e24_data_structures": ("segment tree", "algorithms_python"),
    "e24_complexity_optimization": ("amortized complexity", "algorithms_python"),
    "e25_lean4_proofs": ("theorem", "mathlib4"),
    "e25_type_theory": ("inductive universe", "mathlib4"),
    "e25_tla_specs": ("VARIABLE invariant MODULE", "tla_modules"),
    "e25_smt_proofs": ("smt solver unsat", "z3"),
}


def row(family="e24_dynamic_programming", source_id=None):
    """Return one independent synthetic row using the published recipe fields."""
    topic, default_source = FAMILIES[family]
    source_id = source_id or default_source
    repo, revision, licence, licence_file, path = SOURCES[source_id]
    return {
        "family": family, "source_id": source_id, "revision": revision,
        "doc_id": "fixture-document-1", "group_id": "fixture-work-1",
        "url": f"https://github.com/{repo}/blob/{revision}/{path}",
        "raw_license": licence, "license": licence,
        "license_url": f"https://github.com/{repo}/blob/{revision}/{licence_file}",
        "notice_sha256": hashlib.sha256(b"fixture notice").hexdigest(),
        "attribution": "Fixture Author", "provenance": "human",
        "text": topic + " synthetic validator fixture passage with sufficient educational detail for a bounded record.",
        "num_tokens": 32, "pii_redactions": 0,
        "checks": {name: True for name in CHECKS}, "path": path,
    }


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    return tmp_path


def write_rows(path, records):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def run(module, capsys, *args):
    code = module.main([str(arg) for arg in args])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def module_for(family):
    return e24 if family.startswith("e24_") else e25


@pytest.mark.parametrize("module,expert", [(e24, "E24"), (e25, "E25")])
def test_plan_only_dry_run_has_recipe_families(module, expert, capsys):
    code, report, _ = run(module, capsys, "--dry-run")
    assert code == 0
    assert report["expert"] == expert
    assert {f for f in FAMILIES if f.startswith(expert.lower())} <= set(report["families"])


@pytest.mark.parametrize("family", FAMILIES)
def test_every_recipe_family_is_accepted(family, scratch, capsys):
    source = write_rows(scratch / "input.jsonl", [row(family)])
    code, report, _ = run(module_for(family), capsys, "--input", source, "--dry-run")
    assert code == 0
    assert report["accepted"] == 1
    assert report["rejected"] == 0
    assert report["dry_run"] is True
    assert family in report["families"]


@pytest.mark.parametrize("source_id", ["algorithms_python", "algorithms_cpp", "ac_library"])
def test_all_algorithm_sources_are_supported(source_id, scratch, capsys):
    source = write_rows(scratch / "input.jsonl", [row(source_id=source_id)])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 1 and report["rejected"] == 0


@pytest.mark.parametrize("family", ["e25_lean4_proofs", "e25_type_theory"])
def test_lean_core_source_is_supported(family, scratch, capsys):
    source = write_rows(scratch / "input.jsonl", [row(family, "lean4")])
    code, report, _ = run(e25, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 1 and report["rejected"] == 0


@pytest.mark.parametrize("field,value", [
    ("license", "GPL-3.0-only"), ("license", "MIT OR GPL-3.0-only"),
    ("raw_license", "GPL-3.0-only"), ("license", "unknown"),
    ("license", "CC-BY-NC-4.0"), ("provenance", "synthetic"),
    ("provenance", "unknown"), ("revision", "a" * 40),
    ("notice_sha256", "a" * 63), ("attribution", ""),
    ("num_tokens", 15), ("num_tokens", 8193), ("num_tokens", True),
    ("pii_redactions", -1), ("pii_redactions", True),
    ("source_id", "unreviewed_source"), ("path", "../example.py"),
    ("path", "vendor/example.py"), ("path", "data/example.py"),
    ("path", "dynamic_programming/example.safetensors"),
    ("path", "dynamic_programming/example.pt"),
    ("path", "dynamic_programming/example.gguf"),
    ("text", ""), ("family", "e25_smt_proofs"),
    ("url", "https://github.com/TheAlgorithms/Python/blob/" + "b" * 40 + "/dynamic_programming/example.py"),
    ("license_url", "https://example.invalid/LICENSE"),
])
def test_bad_record_fields_are_rejected(field, value, scratch, capsys):
    record = row()
    record[field] = value
    source = write_rows(scratch / "bad.jsonl", [record])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0
    assert report["accepted"] == 0 and report["rejected"] == 1
    assert sum(report["reasons"].values()) == 1


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("value", [False, "true", 1])
def test_review_checks_require_literal_true(check, value, scratch, capsys):
    record = row()
    record["checks"][check] = value
    source = write_rows(scratch / "bad.jsonl", [record])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 0 and report["rejected"] == 1


@pytest.mark.parametrize("field", ["checks", "text", "license", "group_id", "notice_sha256"])
def test_required_fields_cannot_be_omitted(field, scratch, capsys):
    record = row()
    del record[field]
    source = write_rows(scratch / "bad.jsonl", [record])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 0 and report["rejected"] == 1


@pytest.mark.parametrize("suffix", [
    "\n# SPDX-License-Identifier: GPL-3.0-only",
    "\n# SPDX-License-Identifier: Apache-2.0",
    "\n# Not for commercial use or model training.",
    "\n# Distributed under the Apache License, Version 2.0",
    "\n# Dual-licensed under MIT or BSD-2-Clause",
    "\n# Licensed under Creative Commons Attribution 4.0",
])
def test_conflicting_work_terms_are_rejected(suffix, scratch, capsys):
    record = row()
    record["text"] += suffix
    source = write_rows(scratch / "bad.jsonl", [record])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 0 and report["rejected"] == 1


@pytest.mark.parametrize("line", [
    "# SPDX-License-Identifier: MIT",
    "<!-- SPDX-License-Identifier: MIT -->",
    "<!-- SPDX-License-Identifier: MIT --!>",
])
def test_matching_spdx_header_is_accepted(line, scratch, capsys):
    record = row()
    record["text"] += "\n" + line
    source = write_rows(scratch / "input.jsonl", [record])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 1 and report["rejected"] == 0


def test_optional_notice_digest_is_checked(scratch, capsys):
    good = row()
    good["notice"] = "fixture notice"
    bad = copy.deepcopy(good)
    bad["doc_id"] = "different-document"
    bad["notice"] = "changed fixture notice"
    source = write_rows(scratch / "input.jsonl", [good, bad])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 1 and report["rejected"] == 1


def test_dry_run_does_not_create_output(scratch, capsys):
    source = write_rows(scratch / "input.jsonl", [row()])
    target = scratch / "absent-output"
    before = {p.name for p in scratch.iterdir()}
    code, report, _ = run(e24, capsys, "--input", source, "--output-dir", target, "--dry-run")
    assert code == 0 and report["accepted"] == 1
    assert not target.exists()
    assert {p.name for p in scratch.iterdir()} == before


@pytest.mark.parametrize("module,family", [(e24, "e24_graph_algorithms"), (e25, "e25_tla_specs")])
def test_build_preserves_metadata_and_group_split(module, family, scratch, capsys):
    record = row(family)
    source = write_rows(scratch / "input.jsonl", [record])
    target = scratch / "output"
    code, report, _ = run(module, capsys, "--input", source, "--output-dir", target)
    assert code == 0 and report["accepted"] == 1 and report["dry_run"] is False
    manifest = json.loads((target / "manifest.json").read_text("utf-8"))
    assert manifest["expert"] == ("E24" if module is e24 else "E25")
    group = hashlib.sha256(record["group_id"].encode()).hexdigest()
    item = hashlib.sha256((record["source_id"] + "\0" + record["doc_id"]).encode()).hexdigest()
    split = "val" if int(group[:16], 16) % 100 == 0 else "train"
    lines = (target / family / (split + ".jsonl")).read_text("utf-8").splitlines()
    assert len(lines) == 1
    packed = json.loads(lines[0])
    assert all(packed[key] == value for key, value in record.items())
    assert packed["split"] == split
    assert packed["writer_id"] == group + ":" + item
    assert packed["text_sha256"] == hashlib.sha256(record["text"].encode()).hexdigest()
    assert isinstance(packed["tags"], list) and packed["tags"]


def test_repeated_inputs_include_gzip_and_deduplicate(scratch, capsys):
    first = row()
    second = row("e24_graph_algorithms")
    second["doc_id"] = "graph-document"
    a = write_rows(scratch / "a.jsonl", [first])
    b = write_rows(scratch / "b.jsonl.gz", [first, second])
    code, report, _ = run(e24, capsys, "--input", a, "--input", b, "--dry-run")
    assert code == 0 and report["accepted"] == 2 and report["rejected"] == 1
    assert sum(report["reasons"].values()) == 1


def test_normalized_duplicate_text_is_rejected_across_ids(scratch, capsys):
    first = row()
    second = copy.deepcopy(first)
    second["doc_id"] = "different-document"
    second["group_id"] = "different-work"
    second["text"] = "  " + first["text"].replace(" ", "  ") + "\n"
    source = write_rows(scratch / "input.jsonl", [first, second])
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 1 and report["rejected"] == 1


@pytest.mark.parametrize("bad_bytes", [
    b"{broken json}\n", b"[]\n", b"null\n", b"{\"text\":NaN}\n",
    b"{\"family\":\"a\",\"family\":\"b\"}\n", b"\xff\xfe\n",
])
def test_malformed_lines_are_counted_and_stream_continues(bad_bytes, scratch, capsys):
    source = scratch / "input.jsonl"
    source.write_bytes(bad_bytes + json.dumps(row()).encode() + b"\n")
    code, report, _ = run(e24, capsys, "--input", source, "--dry-run")
    assert code == 0 and report["accepted"] == 1 and report["rejected"] == 1


def test_strict_rejection_does_not_publish_partial_output(scratch, capsys):
    bad = row("e24_graph_algorithms")
    bad["license"] = "unknown"
    source = write_rows(scratch / "input.jsonl", [row(), bad])
    target = scratch / "output"
    before = {p.name for p in scratch.iterdir()}
    code = e24.main(["--input", str(source), "--output-dir", str(target), "--fail-on-reject"])
    capsys.readouterr()
    assert code != 0
    assert not target.exists()
    assert {p.name for p in scratch.iterdir()} == before


def test_empty_build_is_refused(scratch, capsys):
    source = write_rows(scratch / "input.jsonl", [])
    target = scratch / "output"
    code = e24.main(["--input", str(source), "--output-dir", str(target)])
    capsys.readouterr()
    assert code != 0 and not target.exists()


def test_existing_output_is_preserved(scratch, capsys):
    source = write_rows(scratch / "input.jsonl", [row()])
    target = scratch / "output"
    target.mkdir()
    sentinel = target / "existing.txt"
    sentinel.write_text("keep existing contents", encoding="utf-8")
    code = e24.main(["--input", str(source), "--output-dir", str(target)])
    capsys.readouterr()
    assert code != 0
    assert sentinel.read_text("utf-8") == "keep existing contents"
    assert [p.name for p in target.iterdir()] == ["existing.txt"]


def test_missing_input_aborts_build_without_output(scratch, capsys):
    source = write_rows(scratch / "input.jsonl", [row()])
    target = scratch / "output"
    code = e24.main(["--input", str(source), "--input", str(scratch / "missing.jsonl"), "--output-dir", str(target)])
    capsys.readouterr()
    assert code != 0 and not target.exists()


@pytest.mark.parametrize("module", [e24, e25])
def test_real_cli_plan(module, scratch):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        ORRERY_DISABLE_MMAP="1",
    )
    result = subprocess.run(
        [sys.executable, "-B", module.__file__, "--dry-run"],
        cwd=scratch,
        env=env,
        capture_output=True,
        timeout=20,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    plan = json.loads(result.stdout)
    assert plan["plan_only"] and plan["admitted"] is False
    assert sum(item["weight_millionths"] for item in plan["families"].values()) == 1_000_000
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("family,sid,path", [
    ("e24_data_structures", "ac_library", "document_en/lib/code.md"),
    ("e24_data_structures", "ac_library", "document_ja/lib/code.hpp"),
    ("e24_graph_algorithms", "algorithms_python", "graphs/tests/graph.py"),
    ("e24_graph_algorithms", "algorithms_cpp", "graphs/foo.py"),
    ("e25_lean4_proofs", "mathlib4", "Mathlib/Logic/test/Main.lean"),
    ("e25_type_theory", "lean4", "src/lake/tests/Sample.lean"),
    ("e25_tla_specs", "tla_modules", "examples/third_party/Main.tla"),
    ("e25_tla_specs", "tla_modules", "../Main.tla"),
    ("e25_smt_proofs", "z3", "examples/demonstration.cpp"),
    ("e25_smt_proofs", "z3", "src/Example.GGUF.cpp"),
])
def test_path_policy_with_matching_url(family, sid, path):
    obj = row(family, sid)
    module = module_for(family)
    obj.update(path=path, url=module.SOURCES[sid].url(path))
    with pytest.raises(e24.Reject, match="^path$"):
        e24.validate(obj, module.SOURCES, module.FAMILIES)


@pytest.mark.parametrize("change", [
    {"text": "An unrelated passage about cooking."},
    {"attribution": "teacher%40example.org"},
    {"group_id": "/".join(("", "home", "fixture", "examples"))},
    {"group_id": "/".join(("", "Users", "fixture", "examples"))},
    {"group_id": "\\".join(("C" + ":", "Users", "fixture", "examples"))},
    {"group_id": "/".join(("", "root", "secret.txt"))},
    {"group_id": "\\\\" + "\\".join(("fileserver", "share", "doc.txt"))},
    {"doc_id": "counter\x00suffix"},
    {"extra": "unexpected"},
    {"text": "dynamic programming\n# generated by ChatGPT"},
    {"text": "dynamic programming\n# no training"},
    {"text": "dynamic programming\n# api_key = placeholder"},
    {"text": 'dynamic programming\n# "api_key": "secret_value_123456"'},
    {"text": 'dynamic programming\n# "password": "my_password_1234"'},
    {"text": 'dynamic programming\n# "secret": "my_secret_value_1"'},
    {"text": 'dynamic programming\n# "access_token": "tok_1234567890"'},
    {"text": "dynamic programming\n# hf_" + "a" * 24},
    {"text": "dynamic programming\n# sk-proj-" + "A" * 24},
    {"text": "dynamic programming\n# -----BEGIN ENCRYPTED PRIVATE KEY-----"},
    {"text": "dynamic programming\n# SPDX-License-Identifier: MIT OR GPL-2.0"},
])
def test_rejected_text_and_metadata_never_echo(change, scratch, capsys):
    path = write_rows(scratch / "input.jsonl", [dict(row(), **change)])
    code, report, err = run(e24, capsys, "--input", path, "--dry-run")
    assert code == 0 and report["rejected"] == 1
    assert next(iter(change.values())) not in json.dumps(report) + err


def test_stream_drains_one_oversize_line_and_recovers(monkeypatch, scratch, capsys):
    first = json.dumps(row()).encode()
    monkeypatch.setattr(e24, "MAX_LINE", len(first) + 1)
    path = scratch / "mixed.jsonl.gz"
    with gzip.open(path, "wb") as fh:
        fh.write(b"x" * (len(first) * 3) + b"\n" + first + b"\n")
        fh.write(b'{"x":1e9999}\n{"text":"\\ud800"}\n')
    code, report, _ = run(e24, capsys, "--input", path, "--dry-run")
    assert code == 0 and report["accepted"] == 1 and report["rejected"] == 3
    assert report["reasons"]["line_too_long"] == 1


def test_first_record_yielded_before_second_input_is_opened(scratch):
    source = write_rows(scratch / "input.jsonl", [row()])
    records = e24.records([source, scratch / "missing.jsonl"])
    assert next(records) == (row(), None)
    with pytest.raises(FileNotFoundError):
        next(records)


def test_broken_gzip_aborts_staged_pack(scratch):
    path = write_rows(scratch / "input.jsonl.gz", [row()])
    path.write_bytes(path.read_bytes()[:-4])
    assert e24.main(["--input", str(path), "--output-dir", str(scratch / "out")]) != 0
    assert list(scratch.iterdir()) == [path]


def test_duplicate_id_across_splits_and_families_and_determinism(scratch, capsys):
    a = dict(row(), group_id="work-32")
    b = dict(row("e24_graph_algorithms"), group_id="elsewhere")
    c = dict(row("e24_data_structures"), group_id=a["group_id"], doc_id="second")
    path = write_rows(scratch / "input.jsonl", [a, b, c])
    reports = []
    for folder in ("run-1", "run-2"):
        target = scratch / folder
        code, report, _ = run(e24, capsys, "--input", path, "--output-dir", target)
        assert code == 0 and report["reasons"] == {"duplicate": 1}
        assert set(report["files"]) == {f"{doc['family']}/val.jsonl" for doc in (a, c)}
        for name, info in report["files"].items():
            data = (target / name).read_bytes()
            assert len(data) == info["bytes"] and hashlib.sha256(data).hexdigest() == info["sha256"]
        reports.append(report)
    assert reports[0] == reports[1]


def test_unsafe_destinations_and_junctions_refused(scratch, capsys):
    inp = write_rows(scratch / "in.jsonl", [row()])
    sub = scratch / "sub"
    sub.mkdir()
    weight_dir = scratch / "dir.safetensors"
    weight_dir.mkdir()
    for bad_out in (
        e24.LANE,
        str(sub) + os.sep + ".." + os.sep + "outside",
        "//fileserver/share/out",
        "\\\\fileserver/share\\out",
        scratch / "out.gguf",
        weight_dir / "out",
    ):
        assert e24.main(["--input", str(inp), "--output-dir", str(bad_out)]) != 0
        capsys.readouterr()
    assert not (scratch / "outside").exists()

    if os.name == "nt":
        junc = scratch / "junc_dir"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(sub)],
            capture_output=True, text=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.returncode == 0, proc.stderr
        try:
            assert e24.main(["--input", str(inp), "--output-dir", str(junc / "pack")]) != 0
            capsys.readouterr()
            junc_in = sub / "in.jsonl"
            junc_in.write_bytes(inp.read_bytes())
            assert e24.main(["--input", str(junc / "in.jsonl"), "--dry-run"]) != 0
            capsys.readouterr()
        finally:
            os.rmdir(junc)


@pytest.mark.parametrize("suffix", [".pt", ".safetensors", ".gguf", ".pt.jsonl", ".GGUF.jsonl.gz"])
def test_weight_paths_are_rejected_before_file_lookup(suffix, monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("attempted to resolve a model path")

    monkeypatch.setattr(Path, "resolve", unexpected)
    with pytest.raises(ValueError):
        next(e24.records(["not-a-real-file" + suffix]))


def test_heldout_exact_and_word_13gram_filter(scratch, capsys):
    phrase = "one two three four five six seven eight nine ten eleven twelve thirteen"
    ref = write_rows(scratch / "heldout.jsonl", [{"text": "KNAPSACK   Short"}, {"text": phrase}])
    path = write_rows(scratch / "input.jsonl", [
        dict(row(), text="knapsack short"),
        dict(row(), text="dynamic programming " + phrase.upper() + "!"),
        dict(row(), text="knapsack " + phrase.rsplit(" ", 1)[0]),
    ])
    code, report, _ = run(e24, capsys, "--input", path, "--eval-reference", ref, "--dry-run")
    assert code == 0 and report["heldout_references"] == 2
    assert report["accepted"] == 1 and report["reasons"] == {"heldout_overlap": 2}


@pytest.mark.parametrize("size", [4, 7, 12, 13])
def test_embedded_heldout_examples_after_first_query_batch(scratch, capsys, size):
    phrase = " ".join("word" + str(i) for i in range(size))
    ref = write_rows(scratch / "heldout.jsonl", [{"text": phrase}])
    record = dict(row(), text="knapsack " * 160 + phrase.upper() + "\ntrailing explanation")
    path = write_rows(scratch / "input.jsonl", [record])
    code, report, _ = run(e24, capsys, "--input", path, "--eval-reference", ref, "--dry-run")
    assert code == 0 and report["reasons"] == {"heldout_overlap": 1}


@pytest.mark.parametrize("bad", [[], [{}], [{"text": ""}], [{"text": False}]])
def test_bad_heldout_file_aborts(scratch, bad):
    ref = write_rows(scratch / "heldout.jsonl", bad)
    path = write_rows(scratch / "input.jsonl", [row()])
    out = scratch / "bad"
    assert e24.main(["--input", str(path), "--eval-reference", str(ref), "--out", str(out)]) != 0
    assert not out.exists()


def pin_fixture(scratch, *, coq=True):
    pin = dict(
        repo="fixture-owner/fixture-proof", revision="a" * 40, license="BSD-3-Clause",
        license_file="LICENSE", notice_sha256=hashlib.sha256(b"fixture notice").hexdigest(),
    )
    root = f"https://github.com/{pin['repo']}/blob/{pin['revision']}/"
    path = "Examples/Reflexive.v" if coq else "proofs/basic.smt2"
    text = (
        "Lemma test : forall n : nat, n = n.\nProof. intros. reflexivity. Qed."
        if coq else "(set-logic QF_LIA)\n(assert (= 0 1))\n(check-sat)"
    )
    doc = dict(
        row("e25_type_theory" if coq else "e25_smt_proofs"),
        source_id="coq" if coq else "z3_examples",
        path=path,
        revision=pin["revision"],
        license=pin["license"],
        raw_license=pin["license"],
        url=root + path,
        license_url=root + pin["license_file"],
        text=text,
        notice="fixture notice",
    )
    file = scratch / "pin.json"
    file.write_text(json.dumps(pin), encoding="utf-8")
    return doc, file


@pytest.mark.parametrize("coq,flag", [(True, "--coq-pin"), (False, "--z3-pin")])
def test_explicit_pins_only_enable_the_requested_source(coq, flag, scratch, capsys):
    doc, pin = pin_fixture(scratch, coq=coq)
    path = write_rows(scratch / "input.jsonl", [doc])
    args = ["--input", path, "--dry-run"]
    assert run(e25, capsys, *args)[1]["rejected"] == 1
    target = scratch / "pack"
    code, report, _ = run(e25, capsys, "--input", path, flag, pin, "--out", target)
    assert code == 0 and report["accepted"] == 1
    entry = json.loads((target / next(iter(report["files"]))).read_bytes())
    assert doc["source_id"] in entry["tags"] and entry["text"] == doc["text"]
    assert run(e25, capsys, *args)[1]["rejected"] == 1
    doc["notice_sha256"] = "3" * 64
    del doc["notice"]
    write_rows(path, [doc])
    assert run(e25, capsys, *args, flag, pin)[1]["rejected"] == 1


@pytest.mark.parametrize("change", [
    {"license": "GPL-3.0-or-later"}, {"license": "MIT OR BSD-3-Clause"},
    {"repo": "test/../escape"}, {"repo": "leanprover/lean4"}, {"revision": "branch"},
    {"license_file": "../LICENSE"}, {"notice_sha256": "123"}, {"injected": "value"},
])
def test_fail_closed_pin_validation(change, scratch):
    _, pin = pin_fixture(scratch)
    pin.write_text(json.dumps(dict(json.loads(pin.read_bytes()), **change)), encoding="utf-8")
    assert e25.main(["--dry-run", "--coq-pin", str(pin)]) != 0


def test_wrong_tokenizer_hash_aborts_before_publishing(scratch):
    file = scratch / "tokenizer.json"
    file.write_bytes(b"{}")
    path = write_rows(scratch / "in.jsonl", [row()])
    assert e24.main(["--input", str(path), "--out", str(scratch / "out"), "--tokenizer", str(file)]) != 0
    assert not (scratch / "out").exists()


def test_committed_wave4_builder_recipes_verify(capsys):
    for exp_name, mod in (("E24", e24), ("E25", e25)):
        rec = e24.default_builder_recipe_path(exp_name)
        assert rec.is_file()
        code, report, _ = run(mod, capsys, "--recipe", rec, "--dry-run")
        assert code == 0 and report["expert"] == exp_name


@pytest.fixture(scope="module")
def tokenizer():
    """Opt into the genuine pinned JSON. No network or auto-generated fallback."""
    value = os.environ.get("ORRERY_TOKENIZER_JSON")
    if not value:
        pytest.skip("set ORRERY_TOKENIZER_JSON for the pinned-tokenizer integration tests")
    from tokenizers import Tokenizer

    path = e24.input_path(value, ".json")
    blob = path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == "4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba"
    tok = Tokenizer.from_str(blob.decode())
    tok.encode_special_tokens = True
    return path, tok


def native_rows(family, tok):
    docs = []
    for i, group in enumerate(("work-32", "work-0", "work-1")):
        doc = dict(row(family), notice="fixture notice", doc_id=str(i), group_id=group)
        doc["text"] += f"\nTest {i} ∀ n → n with literal <eos> and <|file_sep|>.\n"
        body = doc["path"] + "\n" + doc["text"]
        doc["num_tokens"] = len(tok.encode(body, add_special_tokens=False).ids) + 2
        docs.append(doc)
    return docs


@pytest.mark.parametrize("family", ["e24_graph_algorithms", "e25_lean4_proofs", "e25_tla_specs", "e25_smt_proofs"])
def test_native_real_tokenizer_roundtrip_and_parquet(family, scratch, capsys, tokenizer):
    import pyarrow.parquet as pq

    token_path, tok = tokenizer
    docs = native_rows(family, tok)
    path = write_rows(scratch / "in.jsonl", docs)
    out = scratch / "native"
    args = ["--input", path, "--out", out, "--tokenizer", token_path, "--shard-tokens", "16"]
    module = module_for(family)
    code, dry, _ = run(module, capsys, *args, "--dry-run")
    assert code == 0 and dry["accepted"] == 3 and not out.exists()
    code, report, _ = run(module, capsys, *args)
    assert code == 0 and report["families"] == dry["families"]
    assert report["missing_splits"] == [] and not report["admitted"]
    root = out / family
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest["format_version"] == 2 and manifest["complete"]
    assert manifest["doc_ranges"] == {"tokenizer_skip": [0, 0], "val": [0, 1], "train": [1, 3]}
    assert manifest["token_counts"]["total"] == sum(d["num_tokens"] for d in docs)
    assert (root / manifest["tokenizer_dir"] / "tokenizer.json").read_bytes() == token_path.read_bytes()
    shards = manifest["shards"]
    assert [r["doc_range"] for r in shards["train_shards"]] == [[1, 2], [2, 3]]
    for i, info in enumerate([shards["val"], *shards["train_shards"]]):
        raw = (root / info["filename"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        assert len(raw) == info["num_bytes"] == docs[i]["num_tokens"] * 2
        ids = struct.unpack(f"<{info['num_tokens']}H", raw)
        assert ids[0] == 15 and ids[-1] == 2 and min(ids[1:-1]) >= 40
        assert tok.decode(list(ids[1:-1]), skip_special_tokens=False) == docs[i]["path"] + "\n" + docs[i]["text"]
        meta = root / info["doc_meta"]["filename"]
        assert hashlib.sha256(meta.read_bytes()).hexdigest() == info["doc_meta"]["sha256"]
        with pq.ParquetFile(str(meta)) as reader:
            record, = reader.read().to_pylist()
        assert record["split"] == ("train" if i else "val")
        assert record["doc_index"] == max(i - 1, 0)
        assert record["token_offset"] == 0 and record["token_length"] == len(ids)
        assert record["source"] == docs[i]["source_id"] and record["licence"] == docs[i]["license"]
        assert record["text_sha256"] == hashlib.sha256(docs[i]["text"].encode()).hexdigest()


def test_native_token_mismatch_and_absent_split(scratch, capsys, tokenizer):
    token_path, tok = tokenizer
    docs = native_rows("e24_dynamic_programming", tok)[:2]
    docs[0]["num_tokens"] += 1
    path = write_rows(scratch / "in.jsonl", docs)
    args = ["--input", str(path), "--tokenizer", str(token_path)]
    code, dry, _ = run(e24, capsys, *args, "--dry-run")
    assert code == 0 and dry["reasons"] == {"token_count_mismatch": 1}
    assert dry["missing_splits"] == ["e24_dynamic_programming"]
    assert e24.main([*args, "--out", str(scratch / "out")]) != 0
    assert list(scratch.iterdir()) == [path]


def test_parquet_flush_preserves_offsets_across_row_groups(scratch, capsys, tokenizer):
    import pyarrow.parquet as pq

    token_path, tok = tokenizer
    family = "e24_data_structures"
    val, train, _ = native_rows(family, tok)

    def documents():
        yield val
        for i in range(1025):
            doc = dict(train, doc_id=f"train-{i}", text=train["text"] + str(i))
            body = doc["path"] + "\n" + doc["text"]
            doc["num_tokens"] = len(tok.encode(body, add_special_tokens=False).ids) + 2
            yield doc

    path = write_rows(scratch / "in.jsonl.gz", documents())
    target = scratch / "pack"
    code, report, _ = run(e24, capsys, "--input", path, "--out", target, "--tokenizer", token_path)
    assert code == 0 and report["accepted"] == 1026 and report["rejected"] == 0
    root = target / family
    with pq.ParquetFile(str(root / "train_000.doc_meta.parquet")) as reader:
        assert reader.num_row_groups == 2
        offset = 0
        for i, record in enumerate(reader.read().to_pylist()):
            assert record["doc_index"] == i and record["token_offset"] == offset
            offset += record["token_length"]
    assert (root / "train_000.bin").stat().st_size == offset * 2


def test_verification_failure_rolls_back_all_families(scratch, tokenizer, monkeypatch):
    token_path, tok = tokenizer
    docs = native_rows("e25_tla_specs", tok) + native_rows("e25_smt_proofs", tok)
    path = write_rows(scratch / "in.jsonl", docs)
    original_hash = e24.file_hash

    def changed_hash(file):
        if file.parent.name == "e25_smt_proofs" and file.suffix == ".bin":
            return "0" * 64
        return original_hash(file)

    monkeypatch.setattr(e24, "file_hash", changed_hash)
    assert e25.main(["--input", str(path), "--out", str(scratch / "out"),
                     "--tokenizer", str(token_path)]) != 0
    assert list(scratch.iterdir()) == [path]


@pytest.mark.parametrize("kind", ["coq", "smt2", "z3py"])
def test_pinned_formal_sources_in_token_shards(scratch, capsys, tokenizer, kind):
    token_path, tok = tokenizer
    doc, pin = pin_fixture(scratch, coq=kind == "coq")
    if kind == "z3py":
        doc["path"] = "proofs/basic.py"
        doc["url"] = doc["url"].replace(".smt2", ".py")
        doc["text"] = "import z3\nx = z3.Int('x')\ns = z3.Solver()\ns.add(x > 0, x < 0)\n"
    docs = []
    for i, group in enumerate(("work-32", "work-1")):
        text = doc["text"].replace("test", f"test{i}").replace("0", str(i + 2))
        record = dict(doc, doc_id=f"id-{i}", group_id=group, text=text)
        record["num_tokens"] = 2 + len(tok.encode(doc["path"] + "\n" + text, add_special_tokens=False).ids)
        docs.append(record)
    inp = write_rows(scratch / "in.jsonl", docs)
    out = scratch / "out"
    code, report, _ = run(
        e25, capsys, "--input", inp, "--out", out, "--tokenizer", token_path,
        "--coq-pin" if kind == "coq" else "--z3-pin", pin,
    )
    assert code == 0 and report["accepted"] == 2 and not report["rejected"]
    root = out / doc["family"]
    manifest = json.loads((root / "manifest.json").read_bytes())
    source, = manifest["sources"]
    assert source["name"] == doc["source_id"] and source["revision"] == doc["revision"]
    for filename, expected in zip(("val.bin", "train_000.bin"), docs):
        data = (root / filename).read_bytes()
        ids = struct.unpack(f"<{len(data)//2}H", data)
        assert tok.decode(list(ids[1:-1]), skip_special_tokens=False) == expected["path"] + "\n" + expected["text"]
