"""Offline tests. Every generated file is confined to a fresh lane subdirectory."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import hashlib
import io
import json
import shutil
import uuid
from pathlib import Path

import pytest

from tools.corpus import build_e8_security_packs as e8


HERE = e8.LANE
RECIPE = Path(os.environ.get("E8_TEST_RECIPE", e8.DEFAULT_RECIPE))
REFERENCE = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
REPOS = ["pyca/cryptography", "openssl/openssl", "ossf/scorecard", "google/oss-fuzz",
         "rustsec/advisory-db"]
PINS = {name: {"revision": str(i) * 40, "license_sha256": str(9 - i) * 64}
        for i, name in enumerate(REPOS, 1)}
PATHS = ["docs/api.rst", "doc/guide.md", "checks/update.go", "infra/check.py", "crates/pkg/id.md"]
TEXTS = ["Use established cryptographic APIs for key rotation.",
         "TLS certificate validation and secure configuration.",
         "Threat modeling for supply-chain audit controls.",
         "Defensive AppSec and secure coding during fuzzing.",
         "[advisory]\nid = 'RUSTSEC-2020-0001'\ntitle = 'CVE-2020-12345 remediation'"]


@pytest.fixture
def work():
    directory = HERE / (".test-e8-" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def write(path, value):
    path.write_bytes(json.dumps(value, ensure_ascii=False).encode())
    return path


def corpus(path, *rows):
    with path.open("wb") as f:
        for candidate in rows:
            raw = candidate if isinstance(candidate, bytes) else json.dumps(candidate).encode()
            f.write(raw + b"\n")
    return path


def row(i=0, *, license_id=None, **changes):
    source = REPOS[i]
    license_id = license_id or ("CC0-1.0" if i == 4 else "Apache-2.0")
    pins = PINS[source]
    return dict({
        "source_id": source, "source_path": PATHS[i], "source_revision": pins["revision"],
        "text": TEXTS[i], "license": license_id, "attribution": "Project contributors",
        "file_license_evidence": {
            "license": license_id, "license_sha256": pins["license_sha256"], "reviewed": True,
        },
    }, **changes)


@pytest.fixture
def recipe(work):
    return e8.load_recipe(RECIPE, write(work / "pins.json", PINS))


def validate(recipe, candidate):
    sources = {s["id"]: s for s in recipe["sources"]}
    e8.validate(candidate, sources, recipe["builder"])


def invoke(work, capsys, *extra, status=0, pins=True, inputs=None, reference=None):
    args = ["--recipe", str(RECIPE), "--input", *(str(p) for p in (inputs or [work / "rows.jsonl"])),
            "--output-dir", str(work / "output"), "--eval-reference", str(
                reference or corpus(work / "eval.jsonl", {"text": REFERENCE}))]
    if pins:
        args.extend(["--pins", str(write(work / "pins.json", PINS))])
    code = e8.main([*args, *extra])
    captured = capsys.readouterr()
    assert code == status, captured
    assert not (captured.out and captured.err)
    assert not list(work.glob(".e8-*"))
    return json.loads(captured.err if status == 2 else captured.out)


def shards(output):
    return [json.loads(line) for line in (output / "shards.jsonl").read_bytes().splitlines()]


@pytest.mark.parametrize("profile", ["bucket", "node1"])
def test_live_recipe_preflight(profile, capsys):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    config = RECIPE.with_name(f"e8_recipe_{profile}.json")
    assert e8.main(["--recipe", str(config), "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"profile": profile, "expert": "E8", "dry_run": True,
                      "recipe_only": True, "missing_pins": REPOS, "accepted": 0, "scanned": 0}


def test_unpinned_recipe_never_authorizes_output(work, capsys):
    corpus(work / "rows.jsonl", row())
    report = invoke(work, capsys, "--dry-run", pins=False)
    assert report["rejection_counts"] == {"unpinned_source": 1}
    error = invoke(work, capsys, status=2, pins=False)
    assert error == {"error": "pins_required_for_all_sources"}
    assert not (work / "output").exists()


@pytest.mark.parametrize("change", ["expert", "globs", "policy", "family", "split", "licensing", "schema"])
def test_recipe_drift_fails_closed(work, change):
    r = json.loads(RECIPE.read_bytes())
    if change == "expert":
        r["expert"] = "E9"
    elif change == "globs":
        r["sources"][0]["include_globs"] = ["**"]
    elif change == "policy":
        r["builder"]["decontamination"]["required_eval_reference"] = False
    elif change == "family":
        r["families"][0]["name"] = "../unreviewed"
    elif change == "split":
        r["builder"]["split"]["seed"] += 1
    elif change == "licensing":
        r["sources"][1]["license"] = "GPL-3.0"
    else:
        r["schema_version"] = True
    with pytest.raises(e8.PackError):
        e8.load_recipe(write(work / "altered.json", r))


@pytest.mark.parametrize("bad_pin", [{"revision": "short", "license_sha256": "b" * 64},
                                     {"revision": "a" * 40, "license_sha256": None},
                                     {"revision": "a" * 40, "license_sha256": "z" * 64},
                                     {"revision": "a" * 40}, {}, 1, None])
def test_bad_pin(work, bad_pin):
    with pytest.raises(e8.PackError):
        e8.load_recipe(RECIPE, write(work / "pins.json", {REPOS[0]: bad_pin}))


def test_embedded_pins_and_override_conflict(work, recipe):
    path = write(work / "reviewed.json", recipe)
    assert e8.load_recipe(path) == recipe
    with pytest.raises(e8.PackError, match="conflicting_pins"):
        e8.load_recipe(path, write(work / "pins.json", {REPOS[0]: PINS[REPOS[1]]}))
    with pytest.raises(e8.PackError, match="unknown_pin_source"):
        e8.load_recipe(path, write(work / "pins.json", {"unlisted": PINS[REPOS[0]]}))


def test_in_memory_recipe_mutation_blocked_before_writing(work, recipe):
    recipe["builder"]["permitted_licenses"].append("GPL-3.0")
    with pytest.raises(e8.PackError, match="unreviewed_e8_policy"):
        e8.pack(recipe, [work / "input.jsonl"], work / "ref.txt", work / "out", None, 100)
    assert not (work / "out").exists()


def test_all_families_round_trip_and_dry_run_parity(work, capsys):
    original = [row(i) for i in range(5)]
    original[0].update(notice="Copyright © contributors", license_text="Apache License, Version 2.0")
    data = corpus(work / "rows.jsonl", *original)
    before = data.read_bytes()
    preview = invoke(work, capsys, "--dry-run")
    output = work / "output"
    assert not output.exists()
    report = invoke(work, capsys)
    assert preview == dict(report, dry_run=True)
    assert data.read_bytes() == before
    assert report["scanned"] == report["accepted"] == 5 and report["rejected"] == 0
    assert not report["complete"] and not report["tokenized"]
    assert report["format"] == "offline_text_jsonl_v1"
    assert "minhash" in report["pending_gates"]
    assert report == json.loads((output / "pack_manifest.json").read_bytes())
    assert not (output / "manifest.json").exists()
    index = (output / "shards.jsonl").read_bytes()
    assert report["shard_index"]["sha256"] == hashlib.sha256(index).hexdigest()
    assert report["eval_sha256"] == hashlib.sha256((work / "eval.jsonl").read_bytes()).hexdigest()
    recovered = []
    for shard in shards(output):
        raw = (output / shard["filename"]).read_bytes()
        assert len(raw) == shard["num_bytes"]
        assert shard["sha256"] == hashlib.sha256(raw).hexdigest()
        assert shard["num_documents"] == 1
        recovered.append(json.loads(raw))
        family = report["families"][shard["family"]]
        assert family["source_id"] == recovered[-1]["source_id"]
        assert family["split"] == shard["split"]
        assert family["shards"] == family["documents"] == 1
    assert recovered == original
    assert sum(f["train_token_target"] for f in report["families"].values()) == 1_000_000_000


def test_rotation_and_repeatability(work, capsys):
    rows = [row(text=f"Secure coding policy {i}.") for i in range(5)]
    corpus(work / "rows.jsonl", *rows)
    target = 2 * len(e8.serialize(rows[0]))
    report = invoke(work, capsys, "--shard-bytes", str(target))
    index = shards(work / "output")
    assert [r["num_documents"] for r in index] == [2, 2, 1]
    assert len({r["split"] for r in index}) == 1
    assert len({r["filename"] for r in index}) == 3
    again = invoke(work, capsys, "--shard-bytes", str(target), "--output-dir", str(work / "again"))
    assert report == again and shards(work / "again") == index


def test_split_is_a_function_of_seed_repo_and_revision():
    for i in range(1000):
        source = {"id": REPOS[0], "revision": f"{i:040x}"}
        key = f"3811\0{REPOS[0]}\0{i:040x}".encode()
        if int(hashlib.sha256(key).hexdigest(), 16) % 100 == 0:
            assert e8.split_for(source, 3811) == "val"
            break
    else:
        pytest.fail("no validation case exercised")


def test_only_validation_repo_is_never_reassigned_to_train(work, recipe):
    candidate = row()
    source = recipe["sources"][0]
    for i in range(1000):
        source["revision"] = candidate["source_revision"] = f"{i:040x}"
        if e8.split_for(source, 3811) == "val":
            break
    path = corpus(work / "input.jsonl", candidate, dict(candidate, text="CVE analysis and response"))
    ref = corpus(work / "eval.jsonl", {"text": REFERENCE})
    report = e8.pack(recipe, [path], ref, work / "out", None, 65536)
    assert report["accepted"] == 2
    assert not report["complete"]
    [entry] = shards(work / "out")
    assert entry["split"] == "val" and "/val-" in entry["filename"]


@pytest.mark.parametrize("key,value", [("source_id", "other/project"), ("source_id", []),
                                       ("source_revision", "0" * 40), ("license", "MIT"),
                                       ("license", "GPL-3.0"), ("license", None),
                                       ("attribution", "  "), ("text", []), ("text", " \n"),
                                       ("notice", {}), ("file_license_evidence", None),
                                       ("extra_metadata", "anything")])
def test_invalid_provenance(recipe, key, value):
    with pytest.raises(e8.PackError):
        validate(recipe, row(**{key: value}))


@pytest.mark.parametrize("key,value", [("license", "BSD-3-Clause"), ("license_sha256", "0" * 64),
                                       ("reviewed", False), ("reviewed", 1), ("extra", True)])
def test_evidence_exact(recipe, key, value):
    candidate = row()
    candidate["file_license_evidence"][key] = value
    with pytest.raises(e8.PackError, match="invalid_evidence"):
        validate(recipe, candidate)


@pytest.mark.parametrize("path", ["../docs/a.md", "docs/../../a.md", "docs//b.md", "/docs/a.md",
                                  "docs/../a.md", "docs/./a.md", "docs\\api.md", "docs/%2e/a.md",
                                  "docs/file:stream.md", "docs/x\nname.md", "docs/.git/a.md",
                                  "docs/Third_Party/foo.go", "docs/Generated/code.rs", "docs/testdata/a.md",
                                  "docs/EXPLOITS/x.md", "docs/cryptanalysis/x.md", "docs/HumanEval/a.py",
                                  "docs/mbpp/a.py", "docs/file.gguf", "src/blob.pt.md",
                                  "docs/f.safetensors", "docs/notebook.ipynb", "README.md", "docs/payload.py"])
def test_paths_and_source_globs(recipe, path):
    with pytest.raises(e8.PackError):
        validate(recipe, row(source_path=path))


@pytest.mark.parametrize("header", ["SPDX-License-Identifier: GPL-2.0-only",
                                    "SPDX-License-Identifier: Apache-2.0 OR LicenseRef-Private",
                                    "SPDX-License-Identifier: BSD-3-Clause",
                                    "SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause",
                                    "SPDX-License-Identifier: (Apache-2.0",
                                    "SPDX-License-Identifier: Apache-2.0 OR",
                                    "ＳＰＤＸ-License-Identifier: MIT", "file_GPL_v3.md",
                                    "GNU Affero General Public License", "MPL-2.0", "LGPLv3",
                                    "Creative Commons Attribution-ShareAlike", "CC-BY-NC-4.0"])
def test_copyleft_or_conflicting_license(recipe, header):
    with pytest.raises(e8.PackError, match="license_conflict"):
        validate(recipe, row(text=header + "\n" + TEXTS[0]))


def test_alternative_licenses_and_attribution(recipe):
    text = "/* SPDX-License-Identifier: Apache-2.0 OR BSD-3-Clause */\n" + TEXTS[0]
    validate(recipe, row(text=text, license_id="BSD-3-Clause"))
    validate(recipe, row(2, source_path="README.md"))
    with pytest.raises(e8.PackError, match="license_conflict"):
        validate(recipe, row(notice="SPDX-License-Identifier: MIT"))


def test_rustsec_cc_by_requires_matching_advisory_link(recipe):
    url = "https://example.org/advisories/2020"
    tick = chr(96) * 3
    text = f"{tick}toml\n[advisory]\nlicense='CC-BY-4.0'\nurl='{url}'\n{tick}\nCVE-2020-12345 remediation"
    valid = row(4, text=text, license_id="CC-BY-4.0", attribution="Authors " + url)
    validate(recipe, valid)
    with pytest.raises(e8.PackError, match="missing_cc_by_link"):
        validate(recipe, dict(valid, attribution="See https://example.org/other"))
    with pytest.raises(e8.PackError, match="missing_cc_by_link"):
        validate(recipe, dict(valid, attribution=url + "suffix"))
    with pytest.raises(e8.PackError, match="license_conflict"):
        validate(recipe, row(4, text=text))
    with pytest.raises(e8.PackError, match="invalid_rustsec"):
        validate(recipe, row(4, text="CVE-2020-12345 with missing metadata"))


@pytest.mark.parametrize("marker", [
    "-----BEGIN EC PRIVATE KEY-----", "-----BEGIN PGP PRIVATE KEY BLOCK-----",
    "api_key = 'fake-placeholder'", "Bearer " + "T" * 25, 'password: "redacted"',
    "ghp_" + "Q" * 24, "hf_" + "q" * 30, "AKIA" + "Q" * 16, "sk-" + "Q" * 25,
    "AWS_SECRET_ACCESS_KEY = " + "Q" * 32, "https://user:dummy@example.org/",
    "SERVICE_TOKEN := 'placeholder'", "DB_PASSWORD='placeholder'", "APP_API_KEY=placeholder",
    "https://placeholder@example.org/", "CLIENT_SECRET: placeholder",
    "person@example.org", "/".join(("", "home", "author", "file")), "host.internal", "192.168.42.2",
    "credential dumps", "x\x00y", "safe\u202econtrol", "s\u200becret", "<|file_sep|>",
    "malware payload", "exploit code", "reverse shell", "shellcode", "cryptanalysis",
    "cryptographic protection bypass", "A" * 300, "af" * 80, "0x00," * 18,
])
def test_excluded_markers_never_saved(recipe, marker):
    with pytest.raises(e8.PackError):
        validate(recipe, row(text=TEXTS[0] + "\n" + marker))


def test_no_sensitive_content_in_reports_output_or_logs(work, capsys):
    marker = "CANARY_SHOULD_NEVER_APPEAR"
    flagged = "token=" + marker
    corpus(work / "rows.jsonl", row(notice=flagged), row(attribution=flagged), row(text=flagged),
           row(license_text=flagged), row(source_path="docs/" + flagged + ".md"),
           row(text="Security notes. " + marker + " malware payload"), row(),
           b'{"text":"' + marker.encode())
    report = invoke(work, capsys)
    assert report["rejection_counts"] == {"secret": 5, "excluded_content": 1, "malformed_record": 1}
    assert report["accepted"] == 1 and marker not in json.dumps(report)
    for f in (work / "output").rglob("*"):
        if f.is_file():
            assert marker.encode() not in f.read_bytes()


@pytest.mark.parametrize("text", [
    "Defensive AppSec review for API clients.", "Established cryptographic APIs for key rotation.",
    "CVE-2025-12345 remediation and patch guidance.", "Use parameterized queries for secure coding.",
    "Threat modelling and trust boundaries.", "Audit the software supply chain.",
])
def test_in_scope_examples(recipe, text):
    validate(recipe, row(text=text))


def test_topic_match_in_metadata_does_not_admit_unrelated_text(recipe):
    with pytest.raises(e8.PackError, match="off_topic"):
        validate(recipe, row(source_path="docs/security.md", attribution="AppSec working group",
                             text="Product launch on Tuesday."))


def test_reject_non_security_text_and_oversize_bytes(recipe):
    with pytest.raises(e8.PackError, match="off_topic"):
        validate(recipe, row(text="A recipe for preparing soup."))
    with pytest.raises(e8.PackError, match="oversized_field"):
        validate(recipe, row(text="Security " + "λ" * 524288))


def test_malformed_rows_are_counted_and_stream_recovers(work, capsys):
    raw = json.dumps(row()).encode()
    duplicate_key = b'{"license":"GPL-3.0",' + raw[1:]
    corpus(work / "rows.jsonl", b"?" * (e8.MAX_RECORD * 2), b"[]", b"", b"\xff",
           b'{"text":NaN}', duplicate_key, row(text="TLS \ud800"), row(text="TLS\x00"),
           b"[" * 5000 + b"]" * 5000, row())
    report = invoke(work, capsys)
    assert report["scanned"] == 10 and report["accepted"] == 1
    assert report["rejected"] == sum(report["rejection_counts"].values()) == 9
    assert report["rejection_counts"]["oversized_record"] == 1
    assert report["rejection_counts"]["duplicate_json_key"] == 1
    assert report["rejection_counts"]["unsafe_control"] == 1


def test_line_reader_never_requests_unbounded_data():
    class Bounded(io.BytesIO):
        def read(self, *args):
            pytest.fail("unbounded read")

        def readline(self, size=-1):
            assert 0 < size <= e8.MAX_RECORD + 1
            return super().readline(size)

    stream = Bounded(b"x" * (e8.MAX_RECORD - 1) + b"\n" + b"x" * e8.MAX_RECORD + b"\nlast")
    it = e8.lines(stream)
    assert len(next(it)) == e8.MAX_RECORD
    assert stream.tell() == e8.MAX_RECORD
    assert list(it) == [None, b"last"]


def test_cap_counts_rejects_without_pulling_next_record(work, capsys, monkeypatch):
    opened = []

    def stream(paths):
        try:
            opened.extend(paths)
            yield b"bad"
            yield e8.serialize(row())
            pytest.fail("read beyond --max-docs")
        finally:
            opened.append("closed")

    monkeypatch.setattr(e8, "candidates", stream)
    report = invoke(work, capsys, "--max-docs", "2")
    assert (report["scanned"], report["accepted"], report["rejected"]) == (2, 1, 1)
    assert report["limit_reached"] and opened[-1] == "closed"


def test_multi_input_limit_never_opens_later_file(work, capsys):
    first = corpus(work / "first.jsonl", row())
    second = corpus(work / "second.jsonl", row(1))
    report = invoke(work, capsys, "--max-docs", "2", "--shard-bytes", "1",
                    inputs=[first, second, work / "absent.jsonl"])
    assert report["accepted"] == 2 and len(shards(work / "output")) == 2


@pytest.mark.parametrize("flag,value", [("--max-docs", "-1"), ("--max-docs", "0"),
                                        ("--shard-bytes", "0"), ("--max-docs", "hidden-value")])
def test_invalid_limits_do_not_echo_arguments(capsys, flag, value):
    with pytest.raises(SystemExit) as error:
        e8.main([flag, value])
    assert error.value.code == 2
    assert "hidden-value" not in capsys.readouterr().err


def test_exact_dedup_across_families_and_normalized_heldout(work, capsys):
    first = corpus(work / "first.jsonl", row(text="Secure coding: ＡＢＣ!"),
                   row(text="Audit " + REFERENCE.upper().replace(" ", ", ")))
    second = corpus(work / "second.jsonl", row(2, text="SECURE\tcoding abc"),
                    row(1, text="TLS " + REFERENCE.rsplit(" ", 1)[0]))
    report = invoke(work, capsys, inputs=[first, second])
    assert report["rejection_counts"] == {"eval_overlap_13gram": 1, "duplicate_document": 1}
    assert report["accepted"] == 2


def test_text_eval_across_lines_and_late_match(work, capsys):
    path = work / "eval.txt"
    path.write_bytes(REFERENCE.replace(" ", "\n").encode())
    corpus(work / "rows.jsonl", row(text="Defensive security " + "word " * 250 + REFERENCE))
    report = invoke(work, capsys, reference=path, status=1)
    assert report["rejection_counts"] == {"eval_overlap_13gram": 1}
    assert not (work / "output").exists()


def test_no_eval_grams_cross_jsonl_documents(work, capsys):
    left, right = REFERENCE.split(" golf ")
    path = corpus(work / "eval.jsonl", {"text": left}, {"text": "golf " + right},
                  {"text": "unrelated " * 13})
    corpus(work / "rows.jsonl", row(text="Secure coding " + REFERENCE))
    assert invoke(work, capsys, reference=path)["accepted"] == 1


@pytest.mark.parametrize("bad", [b"", b"{}", b"bad", b'{"text": "too short"}', b'{"text":"\xff"}',
                                 b'{"text": "\\ud800"}', b'{"text":"t","text":"u"}'])
def test_invalid_references_fail_closed(work, capsys, bad):
    corpus(work / "rows.jsonl", row())
    path = work / "bad.jsonl"
    path.write_bytes(bad)
    assert "error" in invoke(work, capsys, status=2, reference=path)
    assert not (work / "output").exists()


def test_missing_reference_and_empty_corpus(work, capsys):
    source = corpus(work / "rows.jsonl")
    assert e8.main(["--dry-run", "--recipe", str(RECIPE), "--input", str(source)]) == 2
    assert "input_and_eval_reference_required" in capsys.readouterr().err
    assert invoke(work, capsys, status=1)["scanned"] == 0
    assert not (work / "output").exists()


@pytest.mark.parametrize("name", ["a.pt", "b.safetensors", "c.gguf", "d.pt.jsonl", "input.pkl"])
def test_model_names_refused_before_open(work, name, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("attempted to open a forbidden file")
    monkeypatch.setattr(Path, "open", forbid)
    with pytest.raises(e8.PackError, match="unsupported_input_type"):
        list(e8.candidates([work / name]))


def test_output_confinement_and_refusal_to_overwrite(work, capsys):
    corpus(work / "rows.jsonl", row())
    target = work / "output"
    target.mkdir()
    marker = target / "existing.txt"
    marker.write_bytes(b"keep")
    assert invoke(work, capsys, status=2) == {"error": "output_must_be_new"}
    assert marker.read_bytes() == b"keep"
    with pytest.raises(e8.PackError):
        e8.local_path(HERE.parent / "outside", output=True)
    with pytest.raises(e8.PackError):
        e8.local_path(work / ".." / "elsewhere", output=True)


def test_failed_input_never_publishes_partial_pack(work, capsys):
    source = corpus(work / "rows.jsonl", row())
    report = invoke(work, capsys, status=2, inputs=[source, work / "missing.jsonl"])
    assert report["error"] == "input_not_regular_file"
    assert not (work / "output").exists()


def test_write_error_rolls_back_without_logging_data(work, capsys, monkeypatch):
    corpus(work / "rows.jsonl", row(), row(1))
    def fail(self, entry):
        raise OSError("sensitive path")
    monkeypatch.setattr(e8.Writer, "index", fail)
    assert invoke(work, capsys, status=2) == {"error": "local_io_error"}
    assert not (work / "output").exists()
