"""Behavioral tests for the offline E11/E12 reviewed-text packers.

Fixtures are original minimal snippets and live only in this lane. No test
imports a framework, executes corpus snippets, or creates a model-weight file.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import builtins
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Iterator
from uuid import uuid4

import pytest

from tools.corpus import build_e11_ml_gpu_packs as e11
from tools.corpus import build_e12_mobile_ui_packs as e12


LANE = e11.LANE_ROOT


@pytest.fixture
def work() -> Iterator[Path]:
    """Use lane-confined scratch and clean up every run."""
    path = (LANE / f".test-e11-e12-{uuid4().hex}").resolve()
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == LANE
        shutil.rmtree(path)


def reviewed(**changes):
    row = {
        "text": "import torch\nx = torch.ones(2)\n",
        "source_id": "pytorch/pytorch",
        "source_path": "torch/example.py",
        "source_revision": "a" * 40,
        "license": "BSD-3-Clause",
        "attribution": "Example Authors",
        "file_license_evidence": {
            "license": "BSD-3-Clause",
            "license_sha256": "b" * 64,
            "reviewed": True,
        },
    }
    row.update(changes)
    return row


def write_rows(path: Path, rows) -> Path:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def build(work: Path, rows, *, mobile=False, dry_run=False):
    source = write_rows(work / "reviewed.jsonl", rows)
    destination = work / "packs"
    result = e11.build_packs(
        [source], destination, expert="E12" if mobile else "E11",
        classify=e12.classify_e12 if mobile else e11.classify_e11,
        dry_run=dry_run,
    )
    return result, destination


def packed_rows(destination: Path):
    return [json.loads(line) for path in sorted(destination.glob("*.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("path,text,tag", [
    ("torch/tensor.py", "import torch\nx = torch.ones(2)\n", "pytorch"),
    ("kernels/add.cu", "__global__ void add(float* x) { x[0] += 1; }\n", "cuda"),
    ("tutorials/add.py", "import triton\nimport triton.language as tl\n", "triton"),
    ("kernels/add.hip", "#include <hip/hip_runtime.h>\nvoid launch() {}\n", "rocm"),
])
def test_e11_language_tags_survive_packing(work, path, text, tag):
    result, destination = build(work, [reviewed(source_path=path, text=text)])
    assert result["accepted"] == 1
    assert result["rejected"] == 0
    row, = packed_rows(destination)
    assert tag in {item.casefold() for item in row["languages"]}
    assert row["text"] == text
    assert row["expert"] == "E11"
    assert row["content_sha256"] == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("path,text,family,tags", [
    ("lib/view.dart", "import 'package:flutter/widgets.dart';\nclass View extends StatelessWidget {}\n", "e12_flutter_dart", {"dart", "flutter"}),
    ("lib/value.dart", "int twice(int x) => x * 2;\n", "e12_flutter_dart", {"dart"}),
    ("Views/Screen.swift", "import SwiftUI\nstruct Screen: View {}\n", "e12_swift_ui", {"swift", "swiftui"}),
    ("ui/Screen.kt", "import androidx.compose.runtime.Composable\n@Composable fun Screen() {}\n", "e12_kotlin_android", {"kotlin", "android", "jetpack-compose"}),
    ("ui/theme.css", "@media (prefers-reduced-motion: reduce) { .view { animation: none; } }\n", "e12_css_a11y", {"css", "accessibility"}),
    ("ui/Screen.tsx", "import {View} from 'react-native';\nexport const Screen = () => <View />;\n", "e12_react_native", {"typescript", "react-native"}),
])
def test_e12_language_and_framework_tags(work, path, text, family, tags):
    result, destination = build(work, [reviewed(source_id="example/mobile", source_path=path, text=text)], mobile=True)
    assert result["accepted"] == 1
    row, = packed_rows(destination)
    assert row["family"] == family
    assert set(row["languages"]) == tags
    assert row["expert"] == "E12"


@pytest.mark.parametrize("license_id", ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0"])
def test_single_permissive_license_admitted_with_matching_evidence(work, license_id):
    evidence = {"license": license_id, "license_sha256": "c" * 64, "reviewed": True}
    result, _ = build(work, [reviewed(license=license_id, file_license_evidence=evidence)])
    assert result["accepted"] == 1


@pytest.mark.parametrize("license_id", [
    "GPL-3.0-only", "LGPL-2.1-only", "AGPL-3.0-or-later", "MPL-2.0",
    "CC-BY-SA-4.0", "CC-BY-NC-4.0", "unknown", "MIT OR GPL-3.0-only", "",
])
def test_unknown_copyleft_and_compound_licenses_rejected(work, license_id):
    result, destination = build(work, [reviewed(license=license_id)])
    assert result["accepted"] == 0
    assert result["rejected"] == 1
    assert packed_rows(destination) == []


@pytest.mark.parametrize("field", ["text", "source_id", "source_path", "source_revision", "license", "attribution", "file_license_evidence"])
def test_missing_provenance_or_text_rejected(work, field):
    row = reviewed()
    del row[field]
    result, _ = build(work, [row])
    assert result["accepted"] == 0
    assert result["rejected"] == 1


@pytest.mark.parametrize("field", ["text", "source_id", "source_path", "source_revision", "license", "attribution", "file_license_evidence"])
def test_null_provenance_or_text_rejected_without_aborting(work, field):
    result, _ = build(work, [reviewed(**{field: None})])
    assert result["accepted"] == 0
    assert result["rejected"] == 1


@pytest.mark.parametrize("evidence", [
    "reviewed", {},
    {"license": "MIT", "license_sha256": "b" * 64, "reviewed": True},
    {"license": "BSD-3-Clause", "license_sha256": "b" * 63, "reviewed": True},
    {"license": "BSD-3-Clause", "license_sha256": "z" * 64, "reviewed": True},
    {"license": "BSD-3-Clause", "license_sha256": "b" * 64, "reviewed": False},
    {"license": "BSD-3-Clause", "license_sha256": "b" * 64, "reviewed": "true"},
])
def test_file_license_evidence_requires_reviewed_matching_digest(work, evidence):
    result, _ = build(work, [reviewed(file_license_evidence=evidence)])
    assert result["accepted"] == 0
    assert result["rejected"] == 1


@pytest.mark.parametrize("suffix", [
    "# SPDX-License-Identifier: GPL-3.0-only\n",
    "# Licensed under the GNU General Public License\n",
    "# This source may not be used for training machine learning models.\n",
    "api_key = 'SAMPLE_CREDENTIAL_12345678901234567890'\n",
    "# -----BEGIN PRIVATE KEY-----\n",
    "# ghp_" + "A" * 36 + "\n",
    "# https://user:credential@example.org/source\n",
])
def test_secret_and_conflicting_terms_reject_entire_document(work, suffix):
    row = reviewed(text="import torch\n" + suffix)
    result, destination = build(work, [row])
    assert result["accepted"] == 0
    assert result["rejected"] == 1
    assert suffix.strip() not in json.dumps(result)
    assert packed_rows(destination) == []


@pytest.mark.parametrize("field,value", [
    ("attribution", "Example Authors ghp_" + "A" * 36),
    ("source_id", "https://user:credential@example.org/source"),
])
def test_secrets_in_preserved_metadata_are_rejected(work, field, value):
    result, destination = build(work, [reviewed(**{field: value})])
    assert result["accepted"] == 0
    assert result["rejected"] == 1
    assert value not in json.dumps(result)
    assert packed_rows(destination) == []


@pytest.mark.parametrize("changes", [
    {"notice": {"api_key": "SAMPLE_CREDENTIAL_1234567890"}},
    {"notice": {"GEMINI_API_KEY": "SAMPLE_CREDENTIAL_1234567890"}},
    {"text": "import torch\nAWS_SECRET_ACCESS_KEY = 'SAMPLE_CREDENTIAL_1234567890'\n"},
    {"text": "import torch\nSERVICE_API_KEY = 'SAMPLE_CREDENTIAL_1234567890'\n"},
    {"source_url": "https://example.org/source?token=SAMPLE_CREDENTIAL_1234567890"},
])
def test_structured_environment_and_query_credentials_never_reach_output(work, changes):
    result, destination = build(work, [reviewed(**changes)])
    assert result["accepted"] == 0
    assert result["rejected"] == 1
    assert "SAMPLE_CREDENTIAL_1234567890" not in json.dumps(result)
    assert packed_rows(destination) == []


def test_adversarial_dot_runs_have_bounded_scan_cost():
    """Bound the probe process and tolerate scheduling noise in its ratio."""
    probe = """
import json
from time import perf_counter
import build_e11_ml_gpu_packs as e11

base = json.loads(__import__('sys').argv[1])
times = []
for repetitions in (1024, 4096):
    row = dict(base, text='import torch\\n# ' + 'a.' * repetitions + '\\n')
    samples = []
    for attempt in range(3):
        start = perf_counter()
        reason = e11.rejection_reason(row)
        samples.append(perf_counter() - start)
        assert reason is None
    times.append(min(samples))
print(json.dumps(times))
"""
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(
        [sys.executable, "-B", "-c", probe, json.dumps(reviewed())],
        cwd=LANE, env=environment, capture_output=True, text=True, timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    small, large = json.loads(completed.stdout)
    # Four times the input permits eight times the best duration. A 100 ms
    # floor tolerates scheduling noise; the subprocess deadline bounds hangs.
    assert large <= max(0.1, 8 * small), (small, large)


def test_duplicate_json_keys_cannot_replace_license_or_text(work):
    source = work / "duplicate.jsonl"
    serialized = json.dumps(reviewed())
    source.write_text(serialized[:-1] + ', "license": "MIT"}\n', encoding="utf-8")
    result = e11.build_packs([source], work / "packs", expert="E11", classify=e11.classify_e11)
    assert result["accepted"] == 0
    assert result["rejected"] == 1


@pytest.mark.parametrize("path", [
    "../escape.py", "/absolute/kernel.cu", "/".join(("C" + ":", "private", "kernel.cu")),
    "vendor/example.py", "third_party/example.py", "generated/example.py",
    "weights/model.pt", "models/model.safetensors", "models/model.gguf",
])
def test_unsafe_vendor_generated_and_weight_source_paths_rejected(work, path):
    result, _ = build(work, [reviewed(source_path=path)])
    assert result["accepted"] == 0
    assert result["rejected"] == 1


def test_synthetic_and_unrelated_text_rejected(work):
    result, _ = build(work, [reviewed(synthetic=True), reviewed(source_id="example/other", source_path="notes.txt", text="Ordinary unrelated prose.\n")])
    assert result["accepted"] == 0
    assert result["rejected"] == 2


def test_invalid_utf8_json_nonobject_and_oversized_rows_are_isolated(work):
    source = work / "broken-rows.jsonl"
    valid = json.dumps(reviewed()).encode() + b"\n"
    source.write_bytes(b"{not json}\n" + b"\xff\xfe\n" + b"[]\n" + b"x" * (3 * 1024 * 1024) + b"\n" + valid)
    result = e11.build_packs([source], work / "packs", expert="E11", classify=e11.classify_e11)
    assert result["rows_seen"] == 5
    assert result["accepted"] == 1
    assert result["rejected"] == 4
    assert sum(result["rejection_reasons"].values()) == 4


def test_json_numeric_overflow_rejects_one_row_and_preserves_next(work):
    source = work / "overflow.jsonl"
    good = json.dumps(reviewed())
    overflow = good[:-1] + ', "notice": 1e309}'
    source.write_text(overflow + "\n" + good + "\n", encoding="utf-8")
    destination = work / "packs"
    result = e11.build_packs([source], destination, expert="E11", classify=e11.classify_e11)
    assert result["rows_seen"] == 2
    assert result["accepted"] == 1
    assert result["rejected"] == 1
    row, = packed_rows(destination)
    assert row["text"] == reviewed()["text"]


def test_gzip_and_multiple_inputs_have_verified_manifest_hashes(work):
    sources = [write_rows(work / "a.jsonl", [reviewed()]),
               write_rows(work / "b.jsonl.gz", [reviewed(source_path="torch/other.py", text="import torch\ny = torch.zeros(3)\n")])]
    destination = work / "packs"
    result = e11.build_packs(sources, destination, expert="E11", classify=e11.classify_e11)
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == result
    assert result["accepted"] == 2
    assert result["rows_seen"] == 2
    for name, metadata in result["families"].items():
        payload = (destination / (name + ".jsonl")).read_bytes()
        assert metadata["sha256"] == hashlib.sha256(payload).hexdigest()
        assert metadata["bytes"] == len(payload)
        assert metadata["records"] == len(payload.splitlines())


def test_dry_run_has_same_admission_and_hashes_without_any_writes(work):
    source = write_rows(work / "reviewed.jsonl", [reviewed(), reviewed(license="GPL-3.0-only")])
    before = {p.relative_to(work) for p in work.rglob("*")}
    dry = e11.build_packs([source], work / "dry", expert="E11", classify=e11.classify_e11, dry_run=True)
    assert before == {p.relative_to(work) for p in work.rglob("*")}
    real = e11.build_packs([source], work / "real", expert="E11", classify=e11.classify_e11)
    for key in ("rows_seen", "accepted", "rejected", "rejection_reasons", "families", "languages"):
        assert dry[key] == real[key]
    assert dry["dry_run"] is True
    assert real["dry_run"] is False


@pytest.mark.parametrize("suffix", [".pt", ".safetensors", ".gguf", ".txt", ".json"])
def test_non_jsonl_inputs_rejected_before_open(work, suffix, monkeypatch):
    forbidden = work / ("absent" + suffix)
    original = Path.open
    original_builtin = builtins.open

    def guarded(path, *args, **kwargs):
        if path == forbidden:
            pytest.fail("An unsupported or model-weight input was opened")
        return original(path, *args, **kwargs)

    def guarded_builtin(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path) == forbidden:
            pytest.fail("An unsupported or model-weight input was opened")
        return original_builtin(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    monkeypatch.setattr(builtins, "open", guarded_builtin)
    with pytest.raises((ValueError, OSError)):
        e11.build_packs([forbidden], work / "packs", expert="E11", classify=e11.classify_e11)
    assert not (work / "packs").exists()


def test_io_failure_does_not_publish_partial_output(work):
    first = write_rows(work / "first.jsonl", [reviewed()])
    corrupt = work / "corrupt.jsonl.gz"
    corrupt.write_bytes(b"not a gzip stream")
    destination = work / "packs"
    with pytest.raises((ValueError, OSError, EOFError)):
        e11.build_packs([first, corrupt], destination, expert="E11", classify=e11.classify_e11)
    assert not destination.exists()


def test_existing_output_is_preserved(work):
    source = write_rows(work / "reviewed.jsonl", [reviewed()])
    destination = work / "packs"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("existing data", encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        e11.build_packs([source], destination, expert="E11", classify=e11.classify_e11)
    assert marker.read_text(encoding="utf-8") == "existing data"


def test_input_reader_streams_bounded_lines(work, monkeypatch):
    source = write_rows(work / "many.jsonl", (reviewed(source_path=f"torch/item{i}.py", text=f"import torch\nx = torch.ones({i + 1})\n") for i in range(1000)))
    original = Path.open
    original_builtin = builtins.open
    sizes = []

    class GuardedReader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def read(self, *args):
            pytest.fail("The JSONL reader requested an unbounded whole-file read")

        def readlines(self, *args):
            pytest.fail("The JSONL reader requested all lines")

        def readline(self, size=-1):
            assert 0 < size <= 4 * 1024 * 1024
            sizes.append(size)
            return self.stream.readline(size)

    def guarded(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        return GuardedReader(stream) if path.resolve() == source.resolve() else stream

    def guarded_builtin(path, *args, **kwargs):
        stream = original_builtin(path, *args, **kwargs)
        return GuardedReader(stream) if isinstance(path, (str, Path)) and Path(path).resolve() == source.resolve() else stream

    monkeypatch.setattr(Path, "open", guarded)
    monkeypatch.setattr(builtins, "open", guarded_builtin)
    result = e11.build_packs([source], work / "packs", expert="E11", classify=e11.classify_e11)
    assert result["accepted"] == 1000
    assert len(sizes) >= 1000


def test_empty_input_produces_explicit_zero_count_manifest(work):
    result, destination = build(work, [])
    assert result["rows_seen"] == 0
    assert result["accepted"] == 0
    assert result["rejected"] == 0
    assert result["families"] == {}
    assert json.loads((destination / "manifest.json").read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("script,mobile", [("build_e11_ml_gpu_packs.py", False), ("build_e12_mobile_ui_packs.py", True)])
def test_cli_dry_run_is_cpu_only_and_writes_no_pack(work, script, mobile):
    row = reviewed(source_path="lib/value.dart", text="int value() => 1;\n") if mobile else reviewed()
    source = write_rows(work / "reviewed.jsonl", [row])
    destination = work / "packs"
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    completed = subprocess.run([sys.executable, "-B", str(LANE / script), "--input", str(source), "--output-dir", str(destination), "--dry-run"], cwd=LANE, env=environment, capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["accepted"] == 1
    assert result["dry_run"] is True
    assert not destination.exists()


@pytest.mark.parametrize("damage", ["truncated", "invalid_deflate"])
def test_e12_cli_gzip_failures_are_clean_and_do_not_publish(work, damage):
    row = reviewed(source_path="lib/value.dart", text="int value() => 1;\n")
    payload = gzip.compress((json.dumps(row) + "\n").encode())
    # Remove the mandatory trailer, or insert a DEFLATE reserved block type.
    # RFC 1952 defines the gzip framing; RFC 1951 section 3.2.3 reserves BTYPE=3.
    damaged = payload[:-8] if damage == "truncated" else payload[:10] + b"\x07" + payload[11:]
    source = work / "damaged.jsonl.gz"
    source.write_bytes(damaged)
    destination = work / "packs"
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(
        [sys.executable, "-B", str(LANE / "build_e12_mobile_ui_packs.py"), "--input", str(source), "--output-dir", str(destination)],
        cwd=LANE, env=environment, capture_output=True, text=True, timeout=20,
    )
    assert completed.returncode == 2
    assert "Traceback" not in completed.stderr
    assert "pack build failed" in completed.stderr
    assert completed.stdout == ""
    assert not destination.exists()

