"""Regression cases for release compliance, using fictional local fixtures."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.release import audit_orrery_release_compliance as gate
from tools.release.audit_orrery_release_compliance import leak_kinds

# Assemble host-path test vectors from pieces so source bytes never embed a literal home or drive path.
_SEP = "/"
_BSEP = "\\"
_WIN_C = "C" + ":"
_WIN_D = "D" + ":"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(_BSEP.join((_WIN_C, "Users", "example-user", "private", "data.jsonl")), id="windows-backslashes"),
        pytest.param(_SEP.join((_WIN_D, "private-work", "training", "corpus.jsonl")), id="windows-forward-slashes"),
        pytest.param(r"\\private-host\share\training.jsonl", id="unc"),
        pytest.param(_SEP.join(("", "home", "example-user", "private", "corpus.jsonl")), id="linux-home"),
        pytest.param(_SEP.join(("", "Users", "example-user", "private", "corpus.jsonl")), id="mac-home"),
        pytest.param("/tmp/private-run/corpus.jsonl", id="unix-temp"),
        pytest.param("/mnt/data/private-run/corpus.jsonl", id="unix-mount"),
        pytest.param("/datasets/exports/current", id="custom-dataset-root"),
        pytest.param("root:/training/checkpoint", id="custom-training-root"),
        pytest.param("file:///" + _SEP.join((_WIN_C, "Users", "example-user", "private.json")), id="windows-file-uri"),
        pytest.param("file://" + _SEP.join(("", "home", "example-user", "private.json")), id="unix-file-uri"),
        pytest.param(json.dumps({"origin": _BSEP.join((_WIN_C, "Users", "example-user", "private.json"))}), id="json-escaped-windows"),
        pytest.param(json.dumps({"origin": r"\\private-host\share\private.json"}), id="json-escaped-unc"),
        pytest.param("%5C%5Cserver%5Cshare%5Cfile.jsonl", id="url-encoded-unc"),
        pytest.param(r"\u005c\u005cserver\u005cshare\u005cfile.jsonl", id="unicode-escaped-unc"),
        pytest.param(r"\x5c\x5cserver\x5cshare\x5cfile.jsonl", id="hex-escaped-unc"),
    ],
)
def test_leak_kinds_detects_host_paths(text):
    assert "host_path" in leak_kinds(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("hf_" + "A1" * 18 + "A", id="hugging-face-token"),
        pytest.param("ghp_" + "B2" * 18, id="github-classic-token"),
        pytest.param("github_pat_" + "C3" * 41, id="github-fine-grained-token"),
        pytest.param("sk-" + "D4" * 24, id="openai-legacy-token"),
        pytest.param("sk-proj-" + "E5" * 40, id="openai-project-token"),
        pytest.param("AKIA" + "F6" * 8, id="aws-access-key-id"),
        pytest.param("-----BEGIN " + "PRIVATE KEY-----\n" + "G7" * 32, id="pem-private-key"),
        pytest.param("-----BEGIN RSA " + "PRIVATE KEY-----\n" + "H8" * 32, id="pem-rsa-private-key"),
        pytest.param("api_key=" + "J9" * 16, id="api-key-assignment"),
        pytest.param('password="' + "K0" * 16 + '"', id="password-assignment"),
        pytest.param(json.dumps({"access_token": "L1" * 20}), id="json-access-token"),
        pytest.param("AWS_SECRET_ACCESS_KEY=" + "M2" * 20, id="aws-secret-assignment"),
        pytest.param("Authorization: Bearer " + "N3" * 20, id="bearer-authorization"),
    ],
)
def test_leak_kinds_detects_secret_shapes(text):
    assert "secret" in leak_kinds(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("bigcode/commitpackft", id="public-dataset-id"),
        pytest.param("https://huggingface.co/datasets/bigcode/commitpackft", id="public-dataset-url"),
        pytest.param("https://github.com/example/project/blob/main/LICENSE", id="public-source-url"),
        pytest.param("SPDX-License-Identifier: Apache-2.0", id="license-identifier"),
        pytest.param("Training tokens: 34550000000; ngram_size: 13", id="non-secret-statistics"),
        pytest.param(json.dumps({"train_tokens": 34550000000, "revision": "a" * 40}), id="json-statistics-and-revision"),
        pytest.param("notices/upstream/LICENSE.txt", id="relative-notice-path"),
        pytest.param("HumanEval MBPP GSM8K MMLU", id="benchmark-names"),
        pytest.param(
            json.dumps({
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
            }),
            id="hf-tokenizer-config-special-tokens",
        ),
        pytest.param(
            json.dumps({
                "vocab": {
                    "\u0120secret": 4779,
                    "\u0120Secret": 7144,
                    "\u0120password": 9862,
                    "\u0120signature": 14330,
                    "\u0120token": 20981,
                    "\u0120authorization": 26755,
                    "secret": 32224,
                    "<unk>": 0,
                }
            }, ensure_ascii=False),
            id="bpe-tokenizer-vocab-entries",
        ),
        pytest.param('"active_params_per_token": active,\n', id="modeling-code-identifier-metric"),
    ],
)
def test_leak_kinds_accepts_public_metadata(text):
    assert leak_kinds(text) == set()


def test_leak_kinds_reports_both_categories():
    text = _BSEP.join((_WIN_C, "Users", "example-user", "private.json")) + "\napi_key=" + "P4" * 16
    assert leak_kinds(text) == {"host_path", "secret"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(name, rows):
    path = Path(name + ".jsonl")
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    return {"file": path.name, "records": len(rows), "sha256": sha(path)}


def question(suite):
    return " ".join(f"{suite}word{i}" for i in range(15))


def corpus(*texts):
    return export("train", [{"source": "acme/guides", "text": text} for text in texts])


def benchmark(name, items):
    return {**export(name, items), "revision": "rev42", "split": "test"}


PROVENANCE = Path("ORRERY_FULL_DATA_PROVENANCE.md")
EVIDENCE = Path("evidence.json")
TREE = Path("staging")
NOTICE = TREE / "NOTICES.md"
DRAFT = Path("NOTICES.draft.md")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    folder = tmp_path / "case"
    folder.mkdir()
    with monkeypatch.context() as context:
        context.chdir(folder)
        yield folder


@pytest.fixture
def case(sandbox):
    win_home = _BSEP.join((_WIN_C, "Users", "example-user", "pipeline"))
    win_bundle = _SEP.join((_WIN_D, "private", "bundle"))
    win_guides = _BSEP.join((_WIN_D, "private", "guides"))
    posix_second = _SEP.join(("", "home", "private", "second"))
    PROVENANCE.write_text(
        f"# A private record with {win_home}\n"
        "| Stage / Expert | Target Tokens | Host | Mix Source |\n"
        "|---|---|---|---|\n"
        f"| Shared | 1B | host | {win_bundle} |\n\n"
        "## 2. Per-Expert Family Mixes\n"
        "| Weight | Pack | FIM Rate | Loss Mask |\n"
        "|---:|---|---:|---|\n"
        "| 20.00% | `subset` | 0 | none |\n"
        "| 80.00% | `guides` | 0 | none |\n\n"
        "## 3. Complete Pretokenized Pack Manifest Inventory (2 packs)\n\n"
        "| Pack Name | Train Tokens | Val Tokens | Complete | Source / Provenance | Path |\n"
        "|---|---:|---:|---|---|---|\n"
        f"| `guides` | 10M | 5K | True | acme/guides (MIT) | `{win_guides}` |\n"
        f"| `guides` | 20M | 5K | True | *(see manifest.json)* | `{posix_second}` |\n",
        encoding="utf-8",
    )
    TREE.mkdir()
    (TREE / "README.md").write_text("Orrery model card", encoding="utf-8")
    (TREE / "config.json").write_text('{"vocab_size": 50000}', encoding="utf-8")
    return {
        "provenance_sha256": sha(PROVENANCE),
        "aliases": {"subset": "guides#2"},
        "packs": {
            "guides": {
                "sources": [{"id": "acme/guides", "url": "https://example.org/guides",
                             "license": "MIT", "revision": "rev-32",
                             "attribution": "Copyright Acme\nRetain this attribution."}],
                "corpus": [corpus("This is an unrelated training document.")],
            },
            "guides#2": {
                "sources": [{"id": "books", "url": "https://example.org/books",
                             "license": "Apache-2.0", "revision": "v1",
                             "attribution": "Book team original notice"}],
                "corpus": [export("books", [{"source": "books", "text": "Original text."}])],
            },
        },
        "benchmarks": {
            suite: benchmark(suite, [{field: question(suite)}])
            for suite, field in zip(gate.SUITES, ("prompt", "text", "question", "question"))
        },
    }


def run(case):
    EVIDENCE.write_text(json.dumps(case), encoding="utf-8")
    return gate.audit(PROVENANCE, EVIDENCE, TREE, approved_digest=sha(EVIDENCE))


def blocked(report, code):
    assert report["decision"] == "BLOCK"
    assert code in [e["code"] for e in report["errors"]], report
    assert not report["notice_written"]
    assert not NOTICE.exists()


def change_provenance(case, before, after):
    text = PROVENANCE.read_text(encoding="utf-8")
    assert before in text
    PROVENANCE.write_text(text.replace(before, after), encoding="utf-8")
    case["provenance_sha256"] = sha(PROVENANCE)


def test_end_to_end_cli_and_notice_coverage(case, capsys):
    EVIDENCE.write_text(json.dumps(case), encoding="utf-8")
    args = ["--evidence", str(EVIDENCE), "--release-dir", str(TREE),
            "--approved-evidence-sha256", sha(EVIDENCE)]
    assert gate.main(args) == 0
    output = capsys.readouterr()
    assert not output.err and not leak_kinds(output.out)
    report = json.loads(output.out)
    assert report["decision"] == "PASS" and not report["errors"]
    assert report["inventory_rows"] == report["credited_rows"] == report["verified_corpus_rows"] == 2
    assert report["duplicate_rows"] == report["mix_aliases"] == 1
    assert report["release_files"] == 3 and report["training_documents"] == 2
    assert set(report["benchmarks"]) == {"HumanEval", "MBPP", "GSM8K", "MMLU"}
    notice = NOTICE.read_text(encoding="utf-8")
    assert not leak_kinds(notice) and "private" not in notice
    assert report["notice_sha256"] == sha(NOTICE)
    assert "## 1. `guides`" in notice and "## 2. `guides#2`" in notice
    assert "`subset` → `guides#2`" in notice
    for pack in case["packs"].values():
        for src in pack["sources"]:
            for value in src.values():
                assert all(line in notice for line in value.splitlines())
    assert not Path("NOTICES.md").exists() and report["notice_written"]
    assert gate.main(args) == 0 and NOTICE.read_text(encoding="utf-8") == notice
    assert not json.loads(capsys.readouterr().out)["notice_written"]


@pytest.mark.parametrize("suite", gate.SUITES)
def test_overlap_all_suites_casefold_punctuation_and_middle_window(case, suite):
    window = "...\n".join(question(suite).upper().split()[1:14])
    case["packs"]["guides"]["corpus"] = [corpus("Intro " + window + " end")]
    report = run(case)
    blocked(report, "benchmark_overlap")
    assert report["benchmarks"][suite]["overlap_documents"] == 1
    assert report["benchmarks"][suite]["first_overlap_row"] == 1
    assert "word1" not in json.dumps(report)


def test_short_question_unicode_and_nested_code_solution(case):
    case["benchmarks"]["MMLU"] = benchmark("MMLU", [{"question": "Straße über den Fluss?"}])
    case["benchmarks"]["HumanEval"] = benchmark("HumanEval", [
        {"prompt": "Generate the missing output", "solutions": [{"code": question("hidden")}]}
    ])
    case["packs"]["guides"]["corpus"] = [corpus("STRASSE über den Fluss", question("hidden"))]
    report = run(case)
    blocked(report, "benchmark_overlap")
    assert report["benchmarks"]["HumanEval"]["overlap_documents"] == 1
    assert report["benchmarks"]["MMLU"]["short_records"] == 1
    assert report["benchmarks"]["MMLU"]["overlap_documents"] == 1


def test_no_grams_across_training_records_or_eval_fields(case):
    left, right = question("MBPP").rsplit(" ", 7)[0], " ".join(question("MBPP").split()[8:])
    case["benchmarks"]["GSM8K"] = benchmark("GSM8K", [{
        "question": question("GSM8K"), "extra": ["a b c d e f g", "h i j k l m n"]
    }])
    case["packs"]["guides"]["corpus"] = [corpus(
        left, right, "a b c d e f g h i j k l m n", " ".join(question("MBPP").split()[:12])
    )]
    assert run(case)["decision"] == "PASS"


@pytest.mark.parametrize("value", [
    "GPL-3.0-only", "AGPL-3.0", "LGPL-2.1", "MPL-2.0", "CC-BY-SA-4.0",
    "CC-BY-NC-4.0", "CC-BY-ND-4.0", "unknown", "other", "", None, "Public Domain",
    "MIT OR GPL-2.0", "Apache-2.0 AND MIT", "LicenseRef-Proprietary", "MIT-ish",
])
def test_exact_license_allowlist(case, value):
    case["packs"]["guides#2"]["sources"][0]["license"] = value
    result = run(case)
    assert result["decision"] == "BLOCK" and not NOTICE.exists()
    assert result["errors"][0]["row"] == 2


@pytest.mark.parametrize("label", ["CC-BY-SA", "GPLv3", "license=other", "ODC-BY", "openmdw-1.1"])
def test_permissive_sidecar_does_not_override_provenance(case, label):
    change_provenance(case, "acme/guides (MIT)", f"acme/guides (MIT / {label})")
    blocked(run(case), "disallowed_provenance")


@pytest.mark.parametrize(("key", "value", "code"), [
    ("attribution", "\u200b", "missing_attribution"),
    ("attribution", "TBD", "missing_attribution"),
    ("id", "wrong", "missing_named_source"),
    ("license", "BSD-3-Clause", "license_conflict"),
    ("revision", "latest", "unpinned_revision"),
    ("url", "http://example.org", "invalid_source_url"),
    ("url", "https://example.org/data?private=1", "invalid_source_url"),
    ("url", "https://user:pass@example.org", "unsafe_attribution"),
])
def test_source_evidence_must_be_complete(case, key, value, code):
    case["packs"]["guides"]["sources"][0][key] = value
    blocked(run(case), code)


def test_multiple_upstreams_and_every_license_required(case):
    change_provenance(case, "acme/guides (MIT)", "acme/guides (MIT), acme/manuals (Apache-2.0)")
    blocked(run(case), "missing_named_source")
    pack = case["packs"]["guides"]
    pack["sources"].append({"id": "acme/manuals", "license": "Apache-2.0",
                            "revision": "2.4", "url": "https://example.org/manuals",
                            "attribution": "Manual authors notice"})
    blocked(run(case), "source_without_corpus")
    pack["corpus"].append(export("manuals", [{"source": "acme/manuals", "text": "Another text"}]))
    assert run(case)["decision"] == "PASS"
    assert "Manual authors notice" in NOTICE.read_text(encoding="utf-8")


@pytest.mark.parametrize(("section", "key", "code"), [
    ("benchmarks", "MMLU", "four_benchmarks_required"),
    ("packs", "guides#2", "inventory_coverage"),
    ("aliases", "subset", "mix_coverage"),
])
def test_missing_required_evidence(case, section, key, code):
    del case[section][key]
    blocked(run(case), code)


@pytest.mark.parametrize(("before", "after", "code"), [
    ("(2 packs)", "(3 packs)", "inventory_count_mismatch"),
    ("Source / Provenance", "removed", "inventory_header"),
    ("10M | 5K", "10M", "inventory_row"),
    ("| True |", "| False |", "incomplete_pack"),
    ("| acme/guides (MIT) |", "| |", "missing_provenance"),
])
def test_malformed_or_incomplete_inventory(case, before, after, code):
    change_provenance(case, before, after)
    blocked(run(case), code)


def test_no_silent_skips_on_missing_or_altered_inputs(case):
    case["aliases"]["subset"] = "nonexistent"
    blocked(run(case), "unknown_mix_target")
    case["aliases"]["subset"] = "guides"
    case["benchmarks"]["MBPP"] = case["benchmarks"]["HumanEval"]
    blocked(run(case), "duplicate_benchmark_export")
    case["provenance_sha256"] = "a" * 64
    blocked(run(case), "provenance_mismatch")
    blocked(gate.audit(PROVENANCE, None, TREE), "missing_evidence")
    blocked(gate.audit(PROVENANCE, EVIDENCE, None), "missing_release_tree")


def test_modified_exports_and_bad_records(case):
    spec = case["benchmarks"]["MMLU"]
    spec["records"] += 1
    blocked(run(case), "record_count_mismatch")
    spec["records"] = 1
    Path(spec["file"]).write_bytes(b'{"question": "other unrelated question"}\n')
    blocked(run(case), "export_digest_mismatch")
    spec["file"] = "../unused.jsonl"
    blocked(run(case), "export_filename")
    case["benchmarks"]["MMLU"] = benchmark("MMLU", [{"question": "too short"}])
    blocked(run(case), "unscorable_benchmark")
    case["benchmarks"]["MMLU"] = benchmark("MMLU", [{"id": 1}])
    blocked(run(case), "missing_benchmark_prompt")
    case["benchmarks"]["MMLU"] = benchmark("MMLU", [])
    blocked(run(case), "export_pin")


def test_training_exports_must_be_read_and_accounted_for(case):
    pack = case["packs"]["guides"]
    pack["corpus"] = []
    blocked(run(case), "missing_corpus")
    pack["corpus"] = [export("train", [{"source": "uncredited", "text": "uncertain"}])]
    blocked(run(case), "uncredited_training_source")
    pack["corpus"] = [corpus("    ")]
    blocked(run(case), "empty_training_text")
    pack["corpus"] = [corpus("Clean example"), export("part2", [
        {"source": "acme/guides", "text": question("GSM8K")}
    ])]
    blocked(run(case), "benchmark_overlap")
    pack["corpus"][1]["sha256"] = "b" * 64
    blocked(run(case), "export_digest_mismatch")
    Path("part2.jsonl").unlink()
    blocked(run(case), "unreadable_or_malformed_input")


def test_duplicate_json_key_cannot_hide_source(case):
    EVIDENCE.write_text('{"packs":{"a":null},"packs":{}}', encoding="utf-8")
    blocked(gate.audit(PROVENANCE, EVIDENCE, TREE, approved_digest=sha(EVIDENCE)),
            "duplicate_json_key")


@pytest.mark.parametrize("content,code", [
    (_BSEP.join((_WIN_C, "Users", "redacted", "conditions")), "host_path"),
    ("file%3A%2F%2F%2Fhome%2Fprivate", "host_path"),
    (r"\u0044\u003a\u005cprivate", "host_path"),
    ("api_key=unit_test_value", "secret"),
    ("https://example.org/?token=unpublishable", "secret"),
    ("-----BEGIN OPENSSH " + "PRIVATE KEY-----", "secret"),
    ("hf_" + "R" * 30, "secret"),
    ("authorization: Bearer " + "P" * 25, "secret"),
])
def test_hidden_nested_release_files_scanned_without_diagnostic_leak(case, content, code):
    nested = TREE / ".hidden"
    nested.mkdir()
    (nested / "LICENSE").write_text(content, encoding="utf-8")
    report = run(case)
    blocked(report, code)
    assert content not in json.dumps(report)
    assert not leak_kinds(json.dumps(report))


def test_secret_named_file_and_bad_attribution_block(case):
    token = "hf_" + "S" * 34
    path = TREE / (token + ".md")
    path.write_text("clean", encoding="utf-8")
    report = run(case)
    blocked(report, "secret")
    assert token not in json.dumps(report)
    path.unlink()
    case["packs"]["guides"]["sources"][0]["attribution"] = "Copyright\n" + token
    report = run(case)
    blocked(report, "unsafe_attribution")
    assert token not in json.dumps(report)


def test_draft_is_not_release_and_withholds_unsafe_source(case, capsys):
    token = "ghp_" + "Q" * 36
    change_provenance(case, "acme/guides (MIT)", "acme/guides (MIT) " + token)
    assert gate.main(["--draft"]) == 1
    output = capsys.readouterr()
    assert not output.err
    report = json.loads(output.out)
    assert report["decision"] == "BLOCK" and report["manifest_references"] == 1
    draft = DRAFT.read_text(encoding="utf-8")
    assert "DO NOT PUBLISH" in draft and "withheld" in draft
    assert token not in draft + output.out and not leak_kinds(draft + output.out)
    assert "guides#2" in draft and "subset" in draft
    assert not NOTICE.exists()


def test_bad_cli_never_echoes_arguments(sandbox, capsys):
    with pytest.raises(SystemExit) as exc:
        gate.main(["--bogus", "hf_" + "A" * 25])
    assert exc.value.code == 2
    assert not leak_kinds(capsys.readouterr().err)


def test_empty_tree_opaque_files_and_stale_notices_fail_closed(case):
    for file in TREE.iterdir():
        file.unlink()
    blocked(run(case), "empty_release")
    (TREE / "model.txt").write_bytes(b"text\0secret")
    blocked(run(case), "binary_input")
    (TREE / "model.txt").write_bytes(b"\xff")
    blocked(run(case), "unreadable_or_malformed_input")
    (TREE / "model.txt").write_bytes(b"clean")
    NOTICE.write_bytes(b"user text")
    result = run(case)
    assert result["decision"] == "BLOCK"
    assert {"stage": "notices", "code": "existing_notice_differs"} in result["errors"]
    assert NOTICE.read_bytes() == b"user text"


@pytest.mark.parametrize("suffix", [".pt", ".GGUF", ".safetensors"])
def test_model_names_blocked_before_open_no_real_weight_file(case, monkeypatch, suffix):
    # Fake only the stat result. Never create, open, or mmap a weight.
    info = PROVENANCE.stat()
    monkeypatch.setattr(Path, "lstat", lambda self: info)
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("unexpected open"))
    with pytest.raises(gate.Invalid, match="opaque_model"):
        gate.read_text(Path("fictional" + suffix))


def test_unapproved_or_changed_coverage_never_passes(case):
    EVIDENCE.write_text(json.dumps(case), encoding="utf-8")
    reviewed = sha(EVIDENCE)
    blocked(gate.audit(PROVENANCE, EVIDENCE, TREE), "missing_evidence_approval")
    case["benchmarks"]["MBPP"] = benchmark("MBPP", [{"text": "An unrelated question"}])
    EVIDENCE.write_text(json.dumps(case), encoding="utf-8")
    blocked(gate.audit(PROVENANCE, EVIDENCE, TREE, approved_digest=reviewed),
            "unapproved_evidence")
    case["benchmarks"]["MBPP"]["split"] = "train"
    blocked(run(case), "benchmark_scope")
    case["benchmarks"]["MBPP"].update(split="test", revision="main")
    blocked(run(case), "benchmark_scope")


def test_no_draft_inside_release(case):
    (TREE / "NOTICES.draft.md").write_bytes(b"draft")
    blocked(run(case), "draft_in_release")


def test_unexpected_root_in_attribution_blocks_notice(case):
    case["packs"]["guides"]["sources"][0]["attribution"] = "Author at /datasets/local/secret"
    blocked(run(case), "unsafe_attribution")


@pytest.mark.parametrize(("filename", "content"), [
    ("README.md", "---\nlicense: gpl-3.0\n---\nPrivate test"),
    ("metadata.json", '{"nested":[{"license":"MIT OR AGPL-3.0"}]}'),
    ("LICENSE", "SPDX-License-Identifier: LicenseRef-Unknown"),
])
def test_release_license_metadata_checked(case, filename, content):
    (TREE / filename).write_text(content, encoding="utf-8")
    blocked(run(case), "release_license_not_allowed")


def test_casefolded_hf_card_and_language_list(case):
    (TREE / "README.md").write_text(
        "---\nlicense: apache-2.0\n---\nC++/Rust/PyTorch", encoding="utf-8")
    assert run(case)["decision"] == "PASS"


def test_staged_notice_spdx_checked_before_first_write(case):
    case["packs"]["guides"]["sources"][0]["attribution"] = "SPDX-License-Identifier: GPL-2.0"
    blocked(run(case), "release_license_not_allowed")


def test_swapped_permissive_grants_are_conflicts(case):
    change_provenance(case, "acme/guides (MIT)", "acme/guides (MIT), acme/manuals (Apache-2.0)")
    pack = case["packs"]["guides"]
    pack["sources"][0]["license"] = "Apache-2.0"
    pack["sources"].append({"id": "acme/manuals", "license": "MIT", "revision": "1.0",
                            "url": "https://example.org/manuals", "attribution": "Manual authors"})
    blocked(run(case), "license_conflict")


@pytest.mark.parametrize(("text", "reason"), [
    ("Local instructions at /training/private/run", "training_host_path"),
    ("A private token was " + "hf_" + "X" * 30, "training_secret"),
])
def test_leak_inside_training_export_never_passes_or_echoes(case, text, reason):
    case["packs"]["guides"]["corpus"] = [corpus(text)]
    report = run(case)
    blocked(report, reason)
    assert text not in json.dumps(report)
    assert not leak_kinds(json.dumps(report))


def test_release_dir_outside_cwd_works_and_linked_parent_blocks(case, tmp_path):
    EVIDENCE.write_text(json.dumps(case), encoding="utf-8")
    external_release = tmp_path / "external_staging"
    external_release.mkdir()
    (external_release / "README.md").write_text("Orrery model card", encoding="utf-8")
    assert not external_release.resolve().is_relative_to(Path.cwd().resolve())
    report = gate.audit(PROVENANCE.resolve(), EVIDENCE.resolve(), external_release,
                        approved_digest=sha(EVIDENCE))
    assert report["decision"] == "PASS", report
    assert (external_release / "NOTICES.md").is_file()

    linked_parent = tmp_path / "linked_parent"
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(linked_parent), str(external_release)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            pytest.skip(f"directory junctions unavailable: {proc.stderr.strip()}")
    else:
        try:
            os.symlink(external_release, linked_parent, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory symlinks unavailable: {type(exc).__name__}")
    nested = external_release / "sub"
    nested.mkdir()
    (nested / "README.md").write_text("Orrery model card", encoding="utf-8")
    linked_report = gate.audit(PROVENANCE.resolve(), EVIDENCE.resolve(), linked_parent / "sub",
                               approved_digest=sha(EVIDENCE))
    assert linked_report["decision"] == "BLOCK"
    assert "linked_input" in [e["code"] for e in linked_report["errors"]]

    (external_release / "prov.md").write_bytes(PROVENANCE.read_bytes())
    (external_release / "ev.json").write_bytes(EVIDENCE.read_bytes())
    linked_prov = gate.audit(linked_parent / "prov.md", EVIDENCE.resolve(), external_release,
                             approved_digest=sha(EVIDENCE))
    assert linked_prov["decision"] == "BLOCK"
    assert {"stage": "provenance", "code": "linked_input"} in linked_prov["errors"]

    linked_ev = gate.audit(PROVENANCE.resolve(), linked_parent / "ev.json", external_release,
                           approved_digest=sha(EVIDENCE))
    assert linked_ev["decision"] == "BLOCK"
    assert {"stage": "evidence", "code": "linked_input"} in linked_ev["errors"]


@pytest.mark.parametrize(
    "raw_prefix",
    [
        "\\" * 2 + "example-host\\share\\",
        "//example-host/share/",
        "\\/example-host\\share\\",
        "/\\example-host/share/",
        "\\" * 2 + "?\\UNC\\example-host\\share\\",
        "\\" * 2 + ".\\PIPE\\",
        "\\??\\UNC\\example-host\\share\\",
    ],
)
def test_audit_lexically_refuses_unc_and_device_paths_without_fs_probes(case, monkeypatch, raw_prefix):
    EVIDENCE.write_text(json.dumps(case), encoding="utf-8")
    approved = sha(EVIDENCE)

    with monkeypatch.context() as mp:
        for attr in ("lstat", "stat", "is_symlink", "open", "iterdir", "resolve"):
            mp.setattr(Path, attr, lambda *a, **k: pytest.fail(f"unexpected Path.{attr} probe"))
        if hasattr(Path, "is_junction"):
            mp.setattr(Path, "is_junction", lambda *a, **k: pytest.fail("unexpected Path.is_junction probe"))
        rep_prov = gate.audit(Path(raw_prefix + "prov.md"), None, None)
        assert rep_prov["decision"] == "BLOCK"
        assert {"stage": "provenance", "code": "device_or_unc_path"} in rep_prov["errors"]

        rep_rel = gate.audit(Path(raw_prefix + "prov.md"), None, Path(raw_prefix + "staging"))
        assert {"stage": "release", "code": "device_or_unc_path"} in rep_rel["errors"]

    def guard_probe(orig, attr_name):
        def wrapped(self, *a, **k):
            s = os.fspath(self)
            if "example-host" in s or "PIPE" in s:
                pytest.fail(f"unexpected Path.{attr_name} probe on {s!r}")
            return orig(self, *a, **k)
        return wrapped

    with monkeypatch.context() as mp:
        for attr in ("lstat", "stat", "is_symlink", "open", "iterdir", "resolve"):
            mp.setattr(Path, attr, guard_probe(getattr(Path, attr), attr))
        if hasattr(Path, "is_junction"):
            mp.setattr(Path, "is_junction", guard_probe(Path.is_junction, "is_junction"))
        rep_ev = gate.audit(PROVENANCE, Path(raw_prefix + "evidence.json"), TREE, approved_digest=approved)
        assert rep_ev["decision"] == "BLOCK"
        assert {"stage": "evidence", "code": "device_or_unc_path"} in rep_ev["errors"]


def test_real_orrery_moe_staging_files_pass_leak_and_release_scan(case):
    EVIDENCE.write_text(json.dumps(case), encoding="utf-8")
    (TREE / "tokenizer_config.json").write_text(
        json.dumps({
            "bos_token": "<bos>",
            "eos_token": "<eos>",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "model_max_length": 16384,
        }),
        encoding="utf-8",
    )
    (TREE / "tokenizer.json").write_text(
        json.dumps({
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "\u0120secret": 4779,
                    "\u0120Secret": 7144,
                    "\u0120password": 9862,
                    "\u0120signature": 14330,
                    "\u0120token": 20981,
                    "\u0120authorization": 26755,
                    "secret": 32224,
                },
            }
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    (TREE / "modeling_orrery.py").write_text(
        'def stats(active):\n    return {"active_params_per_token": active}\n',
        encoding="utf-8",
    )
    report = gate.audit(PROVENANCE, EVIDENCE, TREE, approved_digest=sha(EVIDENCE))
    assert report["decision"] == "PASS", report

    ckpt_dir = _REPO_ROOT / "checkpoints" / "moe-1b"
    if ckpt_dir.is_dir():
        checked = 0
        for item in sorted(ckpt_dir.iterdir()):
            if item.is_file() and not item.name.lower().endswith(gate.WEIGHTS):
                text = item.read_text(encoding="utf-8")
                assert leak_kinds(text) == set(), item.name
                checked += 1
        assert checked > 0

