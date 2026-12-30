"""Offline CLI acceptance tests against the reviewed Wave 31 recipe contract.

Run with ``python -B -m pytest -q -p no:cacheprovider -p no:tmpdir``.
All test data is synthetic. Scratch directories are created within this lane.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest


LANE = Path(__file__).resolve().parents[1] / "tools" / "corpus"
DEFAULT_CONFIGS = LANE / "configs" / "wave2_e8_e11"
CONFIGS = Path(os.environ.get("ORRERY_WAVE31_CONFIGS", str(DEFAULT_CONFIGS)))
SCRIPTS = {
    "E9": LANE / "build_e9_devops_packs.py",
    "E10": LANE / "build_e10_gamedev_shaders_packs.py",
}
PIN = "a" * 40
RECEIPT = "b" * 64
REFERENCE = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november"
SOURCE_PATHS = {
    "docker/docs": "content/manuals/operations.md",
    "containers/podman": "docs/operations.md",
    "kubernetes/kubernetes": "pkg/operations.go",
    "kubernetes/website": "content/en/docs/operations.md",
    "terraform-google-modules/terraform-google-kubernetes-engine": "modules/operations/main.tf",
    "godotengine/godot": "core/rendering.cpp",
    "microsoft/DirectX-Graphics-Samples": "MiniEngine/Core/rendering.cpp",
    "KhronosGroup/Vulkan-Samples": "shaders/rendering.glsl",
    "isl-org/Open3D": "cpp/open3d/geometry/rendering.cpp",
    "bkaradzic/bgfx": "src/rendering.cpp",
    "google/dawn": "src/tint/rendering.wgsl",
    "CesiumGS/cesium-unreal": "Source/Rendering.cpp",
    "CesiumGS/cesium-unity": "Source/Rendering.cs",
}
FAMILIES = [("E9", key) for key in list(SOURCE_PATHS)[:5]] + [
    ("E10", key) for key in list(SOURCE_PATHS)[5:]
]


@pytest.fixture
def scratch():
    root = LANE / f".e9_e10_test_{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        # root was generated here and remains under the test file's directory.
        assert root.parent == LANE
        shutil.rmtree(root)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def recipe_for(scratch, expert, *, pinned=True, profile="node1"):
    # Preserve six-place weights for Wave 31's Decimal-based admission check.
    template = CONFIGS / f"{expert.lower()}_recipe_{profile}.json"
    raw = template.read_text(encoding="utf-8")
    if pinned:
        raw = raw.replace('"revision": null', f'"revision": "{PIN}"')
        raw = raw.replace('"license_sha256": null', f'"license_sha256": "{RECEIPT}"')
    path = scratch / template.name
    path.write_text(raw, encoding="utf-8", newline="\n")
    return path, json.loads(raw)


def row_for(recipe, source_id=None, *, path=None, text=None):
    source = next(source for source in recipe["sources"] if source_id is None or source["id"] == source_id)
    return {
        "text": text or f"Reviewed sample covering operation ordering rendering state boundaries {source['id']}",
        "source_id": source["id"],
        "source_path": path or SOURCE_PATHS[source["id"]],
        "source_revision": PIN,
        "license": source["license"],
        "attribution": f"Example project {source['url']}",
        "file_license_evidence": {
            "license": source["license"],
            "license_sha256": RECEIPT,
            "reviewed": True,
        },
    }


def cli(expert, *arguments, env_changes=None):
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    env.update(env_changes or {})
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS[expert]), *map(str, arguments)],
        cwd=LANE,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result


def run_rows(scratch, expert, recipe_path, rows, *, dry=False, out_name="packs", input_name="candidate.jsonl"):
    candidate = write_rows(scratch / input_name, rows)
    reference = write_rows(scratch / "heldout.jsonl", [{"text": REFERENCE}])
    output = scratch / out_name
    args = ["--recipe", recipe_path, "--input", candidate, "--eval-reference", reference, "--output-dir", output]
    if dry:
        args.append("--dry-run")
    return cli(expert, *args), output


def summary(result):
    assert result.returncode == 0, (result.stdout, result.stderr)
    value = json.loads(result.stdout)
    assert isinstance(value["reasons"], dict)
    assert value["seen"] == value["accepted"] + value["rejected"]
    return value


def packed_rows(output):
    result = []
    for path in sorted(output.glob("*/*.jsonl")):
        assert path.name.startswith(("train-", "validation-"))
        with path.open(encoding="utf-8") as stream:
            result.extend(json.loads(line) for line in stream if line.strip())
    return result


@pytest.mark.parametrize("expert,source_id", FAMILIES)
def test_all_recipe_families_preserve_reviewed_provenance(scratch, expert, source_id):
    recipe_path, recipe = recipe_for(scratch, expert)
    row = row_for(recipe, source_id)
    original = copy.deepcopy(row)
    row["unreviewed_annotation"] = "additional metadata must be discarded"
    result, output = run_rows(scratch, expert, recipe_path, [row])
    report = summary(result)
    assert report["expert"] == expert
    assert report["dry_run"] is False
    assert (report["seen"], report["accepted"], report["rejected"]) == (1, 1, 0)
    rows = packed_rows(output)
    assert len(rows) == 1
    expected_family = next(f["name"] for f in recipe["families"] if source_id in f["source_ids"])
    for name, value in original.items():
        assert rows[0][name] == value
    assert "unreviewed_annotation" not in rows[0]
    assert rows[0]["family"] == expected_family
    assert rows[0]["split"] in {"train", "validation"}
    assert (output / "report.json").is_file()


@pytest.mark.parametrize("suffix,language", [
    ("hlsl", "HLSL"), ("usf", "HLSL"), ("ush", "HLSL"),
    ("glsl", "GLSL"), ("vert", "GLSL"), ("frag", "GLSL"),
    ("comp", "GLSL"), ("wgsl", "WGSL"), ("HLSL", "HLSL"), ("WGSL", "WGSL"),
])
def test_shader_language_comes_from_case_insensitive_extension(scratch, suffix, language):
    recipe_path, recipe = recipe_for(scratch, "E10")
    row = row_for(recipe, "microsoft/DirectX-Graphics-Samples", path=f"MiniEngine/Shader/sample.{suffix}")
    result, output = run_rows(scratch, "E10", recipe_path, [row])
    report = summary(result)
    assert report["accepted"] == 1
    assert packed_rows(output)[0]["shader_language"] == language
    assert report["shader_languages"][language] == 1


@pytest.mark.parametrize("expert", ["E9", "E10"])
@pytest.mark.parametrize("profile", ["node1", "bucket"])
def test_unpinned_recipe_supports_read_only_dry_run_plan(scratch, expert, profile):
    recipe_path, _ = recipe_for(scratch, expert, pinned=False, profile=profile)
    output = scratch / "must_not_exist"
    before = {p.relative_to(scratch) for p in scratch.rglob("*")}
    report = summary(cli(expert, "--recipe", recipe_path, "--output-dir", output, "--dry-run"))
    assert report["expert"] == expert
    assert report["dry_run"] is True
    assert report["seen"] == report["accepted"] == report["rejected"] == 0
    assert not output.exists()
    assert {p.relative_to(scratch) for p in scratch.rglob("*")} == before


@pytest.mark.parametrize("expert", ["E9", "E10"])
def test_dry_run_filters_rows_without_writing_output(scratch, expert):
    recipe_path, recipe = recipe_for(scratch, expert)
    good = row_for(recipe)
    bad = dict(good, text="password=synthetic_secret_value_for_filter_testing")
    result, output = run_rows(scratch, expert, recipe_path, [good, bad], dry=True)
    report = summary(result)
    assert report["dry_run"] is True
    assert (report["seen"], report["accepted"], report["rejected"]) == (2, 1, 1)
    assert report["reasons"]
    assert not output.exists()
    assert "synthetic_secret_value" not in result.stdout + result.stderr


@pytest.mark.parametrize("mutation", [
    "unknown_source", "revision", "license", "evidence_missing", "evidence_hash", "evidence_unreviewed",
    "evidence_license", "attribution", "traversal", "absolute", "backslash", "vendor", "excluded",
    "binary", "empty_text", "nonstring_text", "spdx_copyleft", "copyleft_notice", "secret", "private_key",
])
def test_invalid_rows_are_dropped_with_aggregate_reasons(scratch, mutation):
    recipe_path, recipe = recipe_for(scratch, "E9")
    good = row_for(recipe)
    bad = copy.deepcopy(good)
    bad["text"] += " rejected candidate"
    changes = {
        "unknown_source": ("source_id", "unreviewed/project"),
        "revision": ("source_revision", "c" * 40),
        "license": ("license", "GPL-3.0-only"),
        "attribution": ("attribution", ""),
        "traversal": ("source_path", "content/../private.md"),
        "absolute": ("source_path", "/content/private.md"),
        "backslash": ("source_path", "content\\private.md"),
        "vendor": ("source_path", "content/vendor/private.md"),
        "excluded": ("source_path", "content/benchmarks/private.md"),
        "binary": ("text", "binary\x00record"),
        "empty_text": ("text", " \n\t"),
        "nonstring_text": ("text", ["invalid"]),
        "spdx_copyleft": ("text", "SPDX-License-Identifier: GPL-3.0-only\nexample content"),
        "copyleft_notice": ("text", "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007"),
        "secret": ("text", "api_key=synthetic_secret_value_for_filter_testing"),
        "private_key": ("text", "-----BEGIN PRIVATE KEY-----\nsynthetic-test-fixture"),
    }
    if mutation in changes:
        key, value = changes[mutation]
        bad[key] = value
    elif mutation == "evidence_missing":
        del bad["file_license_evidence"]
    elif mutation == "evidence_hash":
        bad["file_license_evidence"]["license_sha256"] = "c" * 64
    elif mutation == "evidence_unreviewed":
        bad["file_license_evidence"]["reviewed"] = 1
    elif mutation == "evidence_license":
        bad["file_license_evidence"]["license"] = "MIT"
    result, output = run_rows(scratch, "E9", recipe_path, [good, bad])
    report = summary(result)
    assert (report["seen"], report["accepted"], report["rejected"]) == (2, 1, 1)
    assert report["reasons"]
    assert [row["text"] for row in packed_rows(output)] == [good["text"]]
    assert "synthetic_secret_value" not in result.stdout + result.stderr


@pytest.mark.parametrize("expert", ["E9", "E10"])
def test_dedup_and_eval_13grams_drop_entire_documents(scratch, expert):
    recipe_path, recipe = recipe_for(scratch, expert)
    good = row_for(recipe)
    duplicate = dict(good, text="  " + good["text"].upper() + "\n")
    overlap = dict(good, text="prefix " + REFERENCE + " suffix")
    result, output = run_rows(scratch, expert, recipe_path, [good, duplicate, overlap])
    report = summary(result)
    assert (report["seen"], report["accepted"], report["rejected"]) == (3, 1, 2)
    assert len(packed_rows(output)) == 1


@pytest.mark.parametrize("expert", ["E9", "E10"])
def test_12_word_overlap_is_below_recipe_threshold(scratch, expert):
    recipe_path, recipe = recipe_for(scratch, expert)
    row = row_for(recipe, text=" ".join(REFERENCE.split()[:12]) + " unique boundary")
    result, output = run_rows(scratch, expert, recipe_path, [row])
    assert summary(result)["accepted"] == 1
    assert len(packed_rows(output)) == 1


@pytest.mark.parametrize("expert", ["E9", "E10"])
def test_output_is_deterministic_and_repository_split_is_shared(scratch, expert):
    recipe_path, recipe = recipe_for(scratch, expert)
    first = row_for(recipe)
    second = dict(first, text="Distinct reviewed material exercises another state transition sequence")
    result_a, output_a = run_rows(scratch, expert, recipe_path, [first, second], out_name="a")
    result_b, output_b = run_rows(scratch, expert, recipe_path, [first, second], out_name="b")
    assert summary(result_a)["accepted"] == summary(result_b)["accepted"] == 2
    rows_a, rows_b = packed_rows(output_a), packed_rows(output_b)
    assert rows_a == rows_b
    assert len({row["split"] for row in rows_a}) == 1
    shards_a = {p.relative_to(output_a): p.read_bytes() for p in output_a.glob("*/*.jsonl")}
    shards_b = {p.relative_to(output_b): p.read_bytes() for p in output_b.glob("*/*.jsonl")}
    assert shards_a == shards_b


@pytest.mark.parametrize("case", ["unpinned", "empty", "missing_eval", "empty_eval", "malformed_recipe"])
def test_fatal_inputs_leave_no_partial_output(scratch, case):
    recipe_path, recipe = recipe_for(scratch, "E9", pinned=case != "unpinned")
    candidate = write_rows(scratch / "candidate.jsonl", [] if case == "empty" else [row_for(recipe)])
    reference = write_rows(scratch / "heldout.jsonl", [] if case == "empty_eval" else [{"text": REFERENCE}])
    if case == "malformed_recipe":
        recipe_path.write_text("{", encoding="utf-8")
    output = scratch / "must_not_exist"
    args = ["--recipe", recipe_path, "--input", candidate, "--output-dir", output]
    if case != "missing_eval":
        args.extend(["--eval-reference", reference])
    result = cli("E9", *args)
    assert result.returncode != 0
    assert not output.exists()


def test_malformed_jsonl_is_rejected_while_valid_records_stream(scratch):
    recipe_path, recipe = recipe_for(scratch, "E9")
    candidate = scratch / "candidate.jsonl"
    candidate.write_text("{broken\n" + json.dumps(row_for(recipe)) + "\n", encoding="utf-8")
    reference = write_rows(scratch / "heldout.jsonl", [{"text": REFERENCE}])
    output = scratch / "packs"
    report = summary(cli("E9", "--recipe", recipe_path, "--input", candidate, "--eval-reference", reference, "--output-dir", output))
    assert (report["seen"], report["accepted"], report["rejected"]) == (2, 1, 1)
    assert len(packed_rows(output)) == 1


def test_repeated_input_flags_share_dedup_state(scratch):
    recipe_path, recipe = recipe_for(scratch, "E9")
    row = row_for(recipe)
    input_a = write_rows(scratch / "one.jsonl", [row])
    input_b = write_rows(scratch / "two.jsonl", [row])
    reference = write_rows(scratch / "heldout.jsonl", [{"text": REFERENCE}])
    output = scratch / "packs"
    report = summary(cli("E9", "--recipe", recipe_path, "--input", input_a, "--input", input_b, "--eval-reference", reference, "--output-dir", output))
    assert (report["seen"], report["accepted"], report["rejected"]) == (2, 1, 1)


@pytest.mark.parametrize("expert", ["E9", "E10"])
def test_existing_output_is_preserved(scratch, expert):
    recipe_path, recipe = recipe_for(scratch, expert)
    output = scratch / "packs"
    output.mkdir()
    marker = output / "existing.txt"
    marker.write_text("preserve", encoding="utf-8")
    result, _ = run_rows(scratch, expert, recipe_path, [row_for(recipe)])
    assert result.returncode != 0
    assert marker.read_text(encoding="utf-8") == "preserve"
    assert list(output.iterdir()) == [marker]


@pytest.mark.parametrize("expert", ["E9", "E10"])
def test_module_import_is_cpu_only_without_loading_gpu_libraries(expert):
    code = (
        "import os,runpy,sys; "
        "assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'; "
        f"runpy.run_path({str(SCRIPTS[expert])!r},run_name='corpus_import_probe'); "
        "print(os.environ['CUDA_VISIBLE_DEVICES']); "
        "assert not any(n.split('.')[0] in {'torch','tensorflow','cupy'} for n in sys.modules)"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=LANE, env=env,
        capture_output=True, text=True, timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "-1"


@pytest.mark.parametrize("old,new", [
    ('"E9"', '"E10"'), ('"content/**"', '"**"'), ("0.250000", "0.25"),
    ('"file_license_required": true', '"file_license_required": false'),
    (RECEIPT, "z" * 64), ("e9_docker_docs_clean", "../other"),
])
def test_recipe_edits_cannot_widen_admission(scratch, old, new):
    path, _ = recipe_for(scratch, "E9")
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    assert cli("E9", "--recipe", path, "--dry-run").returncode != 0


def test_shard_rollover_count_hashes_and_dry_run_parity(scratch):
    path, recipe = recipe_for(scratch, "E10", profile="bucket")
    docs = [row_for(recipe, "google/dawn", path=f"src/tint/example{i}.wgsl",
                    text=f"// SPDX-License-Identifier: BSD-3-Clause\nfn example{i}() {{}}")
            for i in range(5)]
    candidate = write_rows(scratch / "in.jsonl", docs)
    held = write_rows(scratch / "eval.jsonl", [{"text": REFERENCE}])
    output = scratch / "packs"
    args = ["--recipe", path, "--input", candidate, "--eval-reference", held, "--shard-bytes", 1]
    dry = summary(cli("E10", *args, "--dry-run"))
    actual = summary(cli("E10", *args, "--output-dir", output))
    assert dry == dict(actual, dry_run=True)
    assert actual["eval_reference_sha256"] == hashlib.sha256(held.read_bytes()).hexdigest()
    assert actual == json.loads((output / "report.json").read_bytes())
    files = (output / "shards.jsonl").read_bytes().splitlines()
    assert len(files) == actual["families"]["google/dawn"]["shards"] == 5
    assert actual["shader_languages"] == {"WGSL": 5}
    for line, doc in zip(files, docs):
        shard = json.loads(line)
        data = (output / shard["path"]).read_bytes()
        assert len(data.splitlines()) == shard["rows"] == 1
        assert len(data) == shard["bytes"]
        assert hashlib.sha256(data).hexdigest() == shard["sha256"]
        assert json.loads(data)["text"] == doc["text"]


def test_bounded_records_resume_after_oversized_invalid_and_duplicate_keys(scratch):
    path, recipe = recipe_for(scratch, "E9")
    candidate = scratch / "in.jsonl"
    good = row_for(recipe)
    with candidate.open("wb") as out:
        out.write(b"." * 5_000_000 + b"\n")
        out.write(b'{"text":"\xff"}\n')
        out.write(b'{"license":"GPL-3.0",' + json.dumps(good).encode()[1:] + b"\n")
        out.write(json.dumps(dict(good, text="\u00e9" * 524_289), ensure_ascii=False).encode() + b"\n")
        out.write(json.dumps(good).encode())
    held = write_rows(scratch / "ref.jsonl", [{"text": REFERENCE}])
    report = summary(cli("E9", "--recipe", path, "--input", candidate, "--eval-reference", held,
                         "--output-dir", scratch / "packs"))
    assert (report["seen"], report["accepted"], report["rejected"]) == (5, 1, 4)
    assert report["reasons"] == {"oversized_record": 1, "invalid_jsonl": 2, "invalid_text": 1}


def test_only_clean_rows_and_reviewed_notice_fields_survive(scratch):
    path, recipe = recipe_for(scratch, "E9")
    clean = dict(row_for(recipe), notice="Example NOTICE", license_text="Apache License, Version 2.0")
    marker = "SyntheticFilterExample1234"
    rejected = [
        dict(clean, text="sk_live_" + marker),
        dict(clean, text="kind: Secret\nstringData:\n  test: " + marker),
        dict(clean, text="AWS_SECRET_ACCESS_KEY=" + marker),
        dict(clean, attribution="Bearer " + marker),
        dict(clean, other={"nested": [{"client_secret": marker}]}),
        dict(clean, text="/* SPDX-License-Identifier: MIT */"),
        dict(clean, text="SPDX-License-Identifier: Apache-2.0 OR LGPL-2.1-only"),
        dict(clean, notice="Available under the Mozilla Public License 2.0"),
        dict(clean, text="/* GNU General Public\n * License, Version 3 */"),
        dict(clean, text="// License: Unknown-Internal"),
        dict(clean, file_license="GPL-2.0-only"),
        dict(clean, source_path="content/VENDOR/code.py"),
        dict(clean, source_path="content/a.safetensors"),
        dict(row_for(recipe, "kubernetes/website"), attribution="Contributor without source link"),
    ]
    result, output = run_rows(scratch, "E9", path, [*rejected, clean])
    report = summary(result)
    assert report["rejected"] == len(rejected)
    assert report["reasons"] == {"secret_or_private_data": 5, "license_conflict": 6,
                                  "disallowed_path": 2, "missing_attribution_link": 1}
    assert marker not in result.stdout + result.stderr
    [emitted] = packed_rows(output)
    assert emitted["notice"] == clean["notice"] and emitted["license_text"] == clean["license_text"]
    assert marker not in json.dumps(emitted)


def test_shader_tags_ignore_spoofed_metadata_and_prose(scratch):
    path, recipe = recipe_for(scratch, "E10")
    docs = [
        dict(row_for(recipe, path="core/intro.md", text="WGSL inside a shader guide"), shader_language="WGSL"),
        dict(row_for(recipe, path="core/sky.hlsl.vert", text="float4 main() : SV_Position {}"),
             shader_language="GLSL"),
    ]
    result, output = run_rows(scratch, "E10", path, docs)
    assert summary(result)["shader_languages"] == {"HLSL": 1}
    assert [row["shader_language"] for row in packed_rows(output)] == [None, "HLSL"]


def test_normalized_overlap_crosses_txt_lines_and_exact_dedup_crosses_families(scratch):
    path, recipe = recipe_for(scratch, "E9")
    held = scratch / "eval.txt"
    held.write_text(REFERENCE.replace("golf hotel", "golf\nhotel"), encoding="utf-8")
    docs = [row_for(recipe, text=REFERENCE.upper().replace("ALPHA", "ＡＬＰＨＡ")),
            row_for(recipe, text="Unique normalized word sequence"),
            row_for(recipe, "containers/podman", text="UNIQUE: Normalized, word sequence!")]
    candidate = write_rows(scratch / "in.jsonl", docs)
    report = summary(cli("E9", "--recipe", path, "--input", candidate, "--eval-reference", held,
                         "--output-dir", scratch / "packs"))
    assert report["reasons"] == {"eval_overlap_13gram": 1, "duplicate_document": 1}


def test_large_reference_fallback_and_late_overlap(scratch):
    path, recipe = recipe_for(scratch, "E10")
    many = " ".join(str(n) for n in range(100_020))
    held = write_rows(scratch / "eval.jsonl", [{"text": many}, {"text": REFERENCE}])
    candidate = write_rows(scratch / "in.jsonl", [
        row_for(recipe, text=" ".join(str(n) for n in range(13))),
        row_for(recipe, text=REFERENCE), row_for(recipe),
    ])
    report = summary(cli("E10", "--recipe", path, "--input", candidate, "--eval-reference", held,
                         "--dry-run"))
    assert report["accepted"] == 1
    assert report["reasons"] == {"eval_overlap_13gram": 2}


def test_pinned_repositories_produce_distinct_splits(scratch):
    path, recipe = recipe_for(scratch, "E9")
    # Seed 3811 puts this synthetic Docker revision in bucket zero.
    pin = "0" * 39 + "2"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace(PIN, pin, 1), encoding="utf-8")
    docs = [dict(row_for(recipe, "docker/docs"), source_revision=pin),
            row_for(recipe, "containers/podman")]
    result, output = run_rows(scratch, "E9", path, docs)
    assert summary(result)["splits"] == {"train": 1, "validation": 1}
    splits = {row["source_id"]: row["split"] for row in packed_rows(output)}
    assert splits == {"docker/docs": "validation", "containers/podman": "train"}


def test_all_rejected_build_discards_staged_files(scratch):
    path, recipe = recipe_for(scratch, "E10")
    bad = dict(row_for(recipe), file_license_evidence=None)
    result, output = run_rows(scratch, "E10", path, [bad])
    assert result.returncode != 0
    assert not output.exists()
    assert not list(scratch.glob(".pack-*"))


def test_package_import_and_direct_callable_entrypoints(scratch, capsys):
    from tools.corpus import build_e9_devops_packs as e9_pkg
    from tools.corpus import build_e10_gamedev_shaders_packs as e10_pkg

    assert e10_pkg.shader_language("core/sky.hlsl.vert") == "HLSL"
    assert e10_pkg.shader_language("src/tint/sample.wgsl") == "WGSL"
    assert e10_pkg.shader_language("docs/guide.md") is None

    e9_recipe, _ = recipe_for(scratch, "E9")
    assert e9_pkg.main(["--recipe", str(e9_recipe), "--dry-run"]) == 0
    e9_plan = json.loads(capsys.readouterr().out.strip())
    assert e9_plan["expert"] == "E9" and e9_plan["dry_run"] is True

    e10_recipe, _ = recipe_for(scratch, "E10")
    assert e10_pkg.main(["--recipe", str(e10_recipe), "--dry-run"]) == 0
    e10_plan = json.loads(capsys.readouterr().out.strip())
    assert e10_plan["expert"] == "E10" and e10_plan["dry_run"] is True
