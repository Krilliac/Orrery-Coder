"""Behavioral checks for the lane-local Wave-3 corpus contracts."""

from __future__ import annotations

import fnmatch
import json
import re
import shutil
import time
import uuid
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from tools.corpus import build_wave3_e16_e23_recipes as recipes


EXPERTS = tuple(f"e{number}" for number in range(16, 24))
PROFILES = ("node1", "bucket")
ROOTS = {"node1": "/srv/orrery/moe-32x1-v1", "bucket": "/bucket/moe-32x1-v1"}


@pytest.fixture
def tmp_path() -> Path:
    """Use lane-confined scratch and clean up every run."""
    path = recipes.LANE_ROOT / f".test-w3-e16-e23-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == recipes.LANE_ROOT
        shutil.rmtree(path)


def _generate(tmp_path: Path) -> Path:
    output = tmp_path / "configs"
    written = recipes.generate(output)
    assert len(written) == 32
    assert set(written) == set(output.glob("*.json"))
    return output


def _candidate_path(source: dict[str, object], suffix: str = ".java") -> str:
    for pattern in source["include_globs"]:
        assert isinstance(pattern, str)
        if pattern.endswith("/**"):
            candidate = pattern[:-2] + "Sample" + suffix
        elif pattern.endswith("/*"):
            candidate = pattern[:-1] + "Sample" + suffix
        else:
            continue
        if fnmatch.fnmatchcase(candidate, pattern) and recipes._safe_source_path(candidate):
            return candidate
    raise AssertionError("source needs a testable text allowlist")


def _pin_first_source(recipe_path: Path) -> dict[str, object]:
    text = recipe_path.read_text(encoding="utf-8")
    text = text.replace('"revision": null', '"revision": "' + "a" * 40 + '"', 1)
    text = text.replace('"license_sha256": null', '"license_sha256": "' + "b" * 64 + '"', 1)
    recipe_path.write_text(text, encoding="utf-8")
    return json.loads(text)


def _row(source: dict[str, object], *, text: str = "public class Sample {}") -> dict[str, object]:
    license_id = source["license"]
    if isinstance(license_id, list):
        license_id = license_id[0]
    return {
        "text": text,
        "source_id": source["id"],
        "source_path": _candidate_path(source),
        "source_revision": source["revision"],
        "license": license_id,
        "attribution": source["url"],
        "file_license_evidence": {
            "license": license_id,
            "license_sha256": source["license_sha256"],
            "reviewed": True,
        },
    }


def _write_jsonl(path: Path, *rows: dict[str, object]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _eval(path: Path) -> None:
    path.write_text(
        "these thirteen distinct evaluation words must never match ordinary "
        "public java class examples in the training set today\n",
        encoding="utf-8",
    )


def test_generate_all_experts_and_exact_loader_mixes(tmp_path: Path) -> None:
    assert len(recipes.validate_config_set(recipes.DEFAULT_CONFIGS_DIR)) == 32
    output = _generate(tmp_path)
    assert len(recipes.validate_config_set(output)) == 32
    for expert in EXPERTS:
        for profile in PROFILES:
            recipe_path = output / f"{expert}_recipe_{profile}.json"
            mix_path = output / f"{expert}_families_{profile}.json"
            recipe = json.loads(recipe_path.read_text(encoding="utf-8"), parse_float=Decimal)
            mix_text = mix_path.read_text(encoding="utf-8")
            weights = re.findall(r'"weight": (\d+\.\d+)', mix_text)
            mixes = json.loads(mix_text, parse_float=Decimal)
            assert len(weights) == len(mixes) == len(recipe["sources"])
            assert len(mixes) >= 2
            assert all(re.fullmatch(r"\d+\.\d{6}", weight) for weight in weights)
            assert sum(map(Decimal, weights)) == Decimal("1.000000")
            assert sum(family["weight"] for family in recipe["families"]) == Decimal("1.000000")
            assert recipe["expert"] == expert.upper()
            assert recipe["profile"] == profile
            assert recipe["storage_root"] == ROOTS[profile]
            assert recipe["builder"]["environment"] == {"CUDA_VISIBLE_DEVICES": "-1"}
            assert recipe["builder"]["fetch_sources"] is False
            for source, mix in zip(recipe["sources"], mixes):
                assert source["revision"] is None and source["license_sha256"] is None
                assert source["file_license_required"] is True
                assert source["license_url"].startswith("https://github.com/")
                licenses = source["license"] if isinstance(source["license"], list) else [source["license"]]
                assert set(licenses) <= recipes.PERMISSIVE_LICENSES
                assert mix["manifest"] == f"{ROOTS[profile]}/data/{mix['name']}/manifest.json"
                assert {"name", "manifest", "weight", "fim_rate", "loss_mask_sidecar"} <= mix.keys()
            recipes.validate_mix_file(mix_path)


def test_apportionment_is_exact_and_rejects_unrepresentable_shares() -> None:
    weights = recipes.apportion_weights([1, 1, 1])
    assert [f"{weight:.6f}" for weight in weights] == ["0.333334", "0.333333", "0.333333"]
    assert sum(weights) == Decimal("1.000000")
    with pytest.raises(ValueError):
        recipes.apportion_weights([1, 0])
    with pytest.raises(ValueError):
        recipes.apportion_weights([1, "NaN"])


def test_custom_roots_and_unsafe_root_rejection(tmp_path: Path) -> None:
    output = tmp_path / "custom"
    recipes.generate(output, "/srv/private-corpus", "/bucket/private-corpus")
    for profile, root in (("node1", "/srv/private-corpus"), ("bucket", "/bucket/private-corpus")):
        rows = json.loads((output / f"e16_families_{profile}.json").read_text(encoding="utf-8"))
        assert all(row["manifest"].startswith(root + "/data/") for row in rows)
    assert recipes.scan_for_leaks(output.glob("*.json"), output) == []
    with pytest.raises(ValueError):
        recipes.generate(tmp_path / "bad-root", "/srv/../escape", "/bucket/private-corpus")
    with pytest.raises(ValueError):
        recipes.generate(tmp_path / "bad-bucket", "/srv/private-corpus", "/tmp/public")


def test_specialist_text_extensions_and_binary_paths() -> None:
    for path in (
        "spring-core/src/main/java/Sample.java",
        "ktor-server/src/main/kotlin/Sample.kt",
        "pekko-actor/src/main/scala/Sample.scala",
        "src/network/proxy.go",
        "src/Interop/NativeMethods.cs",
        "src/Commands/Build.ps1",
        "hw/ip/core/rtl/driver.sv",
        "hw/ip/core/rtl/driver.vhd",
        "datafusion/sql/src/parser.rs",
        "proto/service.proto",
        "db/migrations/001_schema.sql",
    ):
        assert recipes._safe_source_path(path), path
    for path in ("../escape.java", "vendor/copied.go", "models/weights.safetensors", "a/secret.pt", "/".join(("C" + ":", "private", "file.cs")), "src/bad\x00name.java"):
        assert not recipes._safe_source_path(path), path


def test_mix_and_recipe_validation_ignore_caller_decimal_precision(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    original = (output / "e16_families_node1.json").read_text(encoding="utf-8")
    bad = tmp_path / "low_precision_bad_mix.json"
    match = re.search(r'"weight": (\d+\.\d{6})', original)
    assert match is not None
    incremented = f"{Decimal(match.group(1)) + Decimal('0.000002'):.6f}"
    bad.write_text(original.replace(match.group(0), '"weight": ' + incremented, 1), encoding="utf-8")
    with localcontext() as context:
        context.prec = 2
        recipes.validate_mix_file(output / "e20_families_node1.json")
        recipes.validate_recipe_file(output / "e20_recipe_node1.json")
        assert len(recipes.validate_config_set(output)) == 32
        with pytest.raises(ValueError):
            recipes.validate_mix_file(bad)


def test_leak_email_scanning_is_bounded_on_long_punctuation_token() -> None:
    # Every possible start position used to trigger another scan of the suffix.
    sample = "a." * 20_000
    start = time.perf_counter()
    assert recipes._text_leaks(sample) == []
    assert time.perf_counter() - start < 2.5


def test_mix_validator_rejects_drift_duplicates_and_noncanonical_numbers(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    original = (output / "e17_families_bucket.json").read_text(encoding="utf-8")
    bad = tmp_path / "bad_mix.json"
    match = re.search(r'"weight": (\d+\.\d{6})', original)
    assert match is not None
    incremented = f"{Decimal(match.group(1)) + Decimal('0.000001'):.6f}"
    bad.write_text(original.replace(match.group(0), '"weight": ' + incremented, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_mix_file(bad)
    units = int(Decimal(match.group(1)) * 1_000_000)
    bad.write_text(original.replace(match.group(0), f'"weight": {units}e-6', 1), encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_mix_file(bad)
    rows = json.loads(original)
    bad.write_text(original.replace(rows[1]["name"], rows[0]["name"], 1), encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_mix_file(bad)


def test_config_set_and_recipe_reject_policy_tampering(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    path = output / "e18_recipe_node1.json"
    with pytest.raises(ValueError):
        recipes.validate_recipe_file(path, admission=True)
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace('"fetch_sources": false', '"fetch_sources": true', 1), encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_recipe_file(path)
    path.write_text(original, encoding="utf-8")
    extra = output / "unexpected.json"
    extra.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_config_set(output)


def test_leak_scan_reports_types_without_secret_or_filename(tmp_path: Path) -> None:
    path = tmp_path / "synthetic-private@example.test.json"
    token = "ghp_" + "A" * 36
    private_path = "/".join(("C" + ":", "Users", "Somebody", "private"))
    path.write_text(json.dumps({"nested": {"api_key": token}, "path": private_path}), encoding="utf-8")
    findings = recipes.scan_for_leaks([path], tmp_path)
    kinds = {item["type"] for item in findings}
    assert "credential" in kinds or "access_token" in kinds
    assert "private_path" in kinds
    rendered = json.dumps(findings)
    assert token not in rendered
    assert path.name not in rendered
    assert "Somebody" not in rendered
    assert all(item["path"].startswith("input-") for item in findings)


def test_unpinned_source_and_eval_overlap_block_corpus(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e16_recipe_node1.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    source = recipe["sources"][0]
    row = _row(source, text="one two three four five six seven eight nine ten eleven twelve thirteen")
    corpus = tmp_path / "candidate.jsonl"
    reference = tmp_path / "eval.txt"
    reference.write_text(row["text"], encoding="utf-8")
    _write_jsonl(corpus, row)
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert {"unpinned_source", "unpinned_license_evidence", "eval_overlap_13gram"} <= kinds


def test_pinned_reviewed_row_passes_and_disallowed_license_fails(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e16_recipe_node1.json"
    recipe = _pin_first_source(recipe_path)
    source = recipe["sources"][0]
    reference = tmp_path / "eval.txt"
    _eval(reference)
    corpus = tmp_path / "candidate.jsonl"
    clean = _row(source)
    _write_jsonl(corpus, clean)
    assert recipes.validate_corpus_jsonl(corpus, recipe_path, reference) == []
    unlicensed = {**clean, "license": "GPL-3.0-only"}
    _write_jsonl(corpus, unlicensed)
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert "disallowed_license" in kinds
    invalid_path = {**clean, "source_path": "vendor/copied.java"}
    _write_jsonl(corpus, invalid_path)
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert "unsafe_source_path" in kinds or "source_path_not_allowed" in kinds


def test_file_license_conflict_and_missing_evidence_block_corpus(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e16_recipe_node1.json"
    source = _pin_first_source(recipe_path)["sources"][0]
    reference = tmp_path / "eval.txt"
    _eval(reference)
    corpus = tmp_path / "candidate.jsonl"
    row = _row(source, text="// SPDX-License-Identifier: GPL-3.0-only\npublic class Sample {}")
    _write_jsonl(corpus, row)
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert "file_license_override" in kinds
    row["file_license_evidence"] = None
    _write_jsonl(corpus, row)
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert "missing_or_invalid_file_license_evidence" in kinds


def test_duplicate_and_malformed_records_are_rejected(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e16_recipe_node1.json"
    source = _pin_first_source(recipe_path)["sources"][0]
    reference = tmp_path / "eval.txt"
    _eval(reference)
    corpus = tmp_path / "candidate.jsonl"
    row = _row(source)
    _write_jsonl(corpus, row, row)
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert "duplicate_document" in kinds
    corpus.write_text("{bad json}\n", encoding="utf-8")
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert "invalid_jsonl" in kinds


def test_root_only_include_globs_reject_unapproved_subdirectories(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e21_recipe_node1.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"), parse_float=Decimal)
    source = next(s for s in recipe["sources"] if s["id"] == "leanovate/gopter")
    source["revision"] = "a" * 40
    source["license_sha256"] = "b" * 64
    recipe_path.write_text(recipes._dumps(recipe) + "\n", encoding="utf-8")
    reference = tmp_path / "eval.txt"
    _eval(reference)
    corpus = tmp_path / "candidate.jsonl"

    for idx, allowed_path in enumerate(("property.go", "gen/slice.go", "prop/forall.go")):
        row = {
            "text": f"package gopter // clean sample {idx}",
            "source_id": source["id"],
            "source_path": allowed_path,
            "source_revision": source["revision"],
            "license": "MIT",
            "attribution": "Gopter contributors",
            "file_license_evidence": {
                "license": "MIT",
                "license_sha256": source["license_sha256"],
                "reviewed": True,
            },
        }
        _write_jsonl(corpus, row)
        assert recipes.validate_corpus_jsonl(corpus, recipe_path, reference) == []

    disallowed = {
        "text": "package internal // unapproved nested file",
        "source_id": source["id"],
        "source_path": "unapproved_subdir/internal.go",
        "source_revision": source["revision"],
        "license": "MIT",
        "attribution": "Gopter contributors",
        "file_license_evidence": {
            "license": "MIT",
            "license_sha256": source["license_sha256"],
            "reviewed": True,
        },
    }
    _write_jsonl(corpus, disallowed)
    kinds = {item["type"] for item in recipes.validate_corpus_jsonl(corpus, recipe_path, reference)}
    assert "source_path_not_allowed" in kinds


def test_cli_main_generate_validate_and_scan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "cli_configs"
    assert recipes.main(["generate", "--output-dir", str(out_dir)]) == 0
    gen_payload = json.loads(capsys.readouterr().out.strip())
    assert gen_payload == {"generated_files": 32, "cpu_only": True}

    assert recipes.main(["validate", "--configs-dir", str(out_dir)]) == 0
    val_payload = json.loads(capsys.readouterr().out.strip())
    assert val_payload["validated_files"] == 32 and val_payload["findings"] == []

    recipe_path = out_dir / "e16_recipe_node1.json"
    source = _pin_first_source(recipe_path)["sources"][0]
    reference = tmp_path / "eval.txt"
    _eval(reference)
    corpus = tmp_path / "candidate.jsonl"
    _write_jsonl(corpus, _row(source))
    assert (
        recipes.main(
            [
                "scan",
                "--corpus",
                str(corpus),
                "--recipe",
                str(recipe_path),
                "--eval-reference",
                str(reference),
            ]
        )
        == 0
    )
    scan_payload = json.loads(capsys.readouterr().out.strip())
    assert scan_payload == {"findings": [], "pass": True}
