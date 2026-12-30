"""Behavioral checks for the lane-local Wave-2 corpus recipes."""

from __future__ import annotations

import copy
import json
import re
import shutil
import uuid
from decimal import Decimal
from pathlib import Path

import pytest

from tools.corpus import build_wave2_e8_e11_recipes as recipes


EXPERTS = ("e8", "e9", "e10", "e11")
PROFILES = ("node1", "bucket")
ROOTS = {"node1": "/srv/orrery/moe-16x1-v1", "bucket": "/bucket/moe-16x1-v1"}


@pytest.fixture
def tmp_path() -> Path:
    """Use lane-confined scratch and clean up every run."""
    path = recipes.LANE_ROOT / f".test-w2-e8-e11-{uuid.uuid4().hex}"
    path.mkdir(mode=0o777)
    try:
        yield path
    finally:
        assert path.resolve().parent == recipes.LANE_ROOT
        shutil.rmtree(path)


def _generate(tmp_path: Path) -> Path:
    output = tmp_path / "configs"
    written = recipes.generate(output)
    assert len(written) == 16
    assert set(written) == set(output.glob("*.json"))
    return output


def test_generation_has_all_experts_and_exact_six_decimal_loader_mixes(tmp_path: Path) -> None:
    assert len(recipes.validate_config_set(recipes.DEFAULT_CONFIGS_DIR)) == 16
    output = _generate(tmp_path)
    for expert in EXPERTS:
        for profile in PROFILES:
            mix_path = output / f"{expert}_families_{profile}.json"
            recipe_path = output / f"{expert}_recipe_{profile}.json"
            mix_text = mix_path.read_text(encoding="utf-8")
            weights = re.findall(r'"weight": (\d+\.\d+)', mix_text)
            assert weights
            assert all(re.fullmatch(r"\d+\.\d{6}", w) for w in weights)
            assert sum(map(Decimal, weights)) == Decimal("1.000000")
            mix = json.loads(mix_text, parse_float=Decimal)
            assert len(mix) == len(weights)
            assert len({row["name"] for row in mix}) == len(mix)
            for row in mix:
                assert {"name", "manifest", "weight", "fim_rate", "loss_mask_sidecar"} <= row.keys()
                assert row["manifest"] == (
                    f"{ROOTS[profile]}/data/{row['name']}/manifest.json"
                )
            recipes.validate_mix_file(mix_path)
            cfg = json.loads(recipe_path.read_text(encoding="utf-8"))
            assert len(cfg["sources"]) >= 4
            assert all(source["revision"] is None for source in cfg["sources"])
            assert all(source["include_globs"] for source in cfg["sources"])
            assert all(source["exclude_globs"] for source in cfg["sources"])
            assert all(source["license"] for source in cfg["sources"])
            if expert == "e10":
                assert {"google/dawn", "CesiumGS/cesium-unreal", "CesiumGS/cesium-unity"} <= {
                    source["id"] for source in cfg["sources"]
                }
                assert {".cs", ".ush", ".usf", ".wgsl"} <= set(
                    cfg["builder"]["allowed_text_extensions"]
                )


def test_custom_roots_are_used_without_host_paths(tmp_path: Path) -> None:
    output = tmp_path / "custom"
    recipes.generate(output, node1_root="/mnt/corpus", bucket_root="/bucket/team-corpus")
    for row in json.loads((output / "e8_families_node1.json").read_text(encoding="utf-8")):
        assert row["manifest"].startswith("/mnt/corpus/data/")
    for row in json.loads((output / "e8_families_bucket.json").read_text(encoding="utf-8")):
        assert row["manifest"].startswith("/bucket/team-corpus/data/")
    assert recipes.scan_for_leaks(output.glob("*.json"), output) == []


def test_fractional_shares_apportion_to_exact_one() -> None:
    weights = recipes.apportion_weights([1, 1, 1])
    assert [format(weight, ".6f") for weight in weights] == [
        "0.333334", "0.333333", "0.333333"
    ]
    assert sum(weights) == Decimal("1.000000")


def test_e10_text_path_extensions_cover_shader_and_unity_sources() -> None:
    for path in (
        "src/tint/lang/wgsl/example.wgsl",
        "Source/Runtime/CesiumSample.cs",
        "Shaders/Private/CesiumSample.usf",
        "Shaders/Private/CesiumSample.ush",
    ):
        assert recipes._safe_source_path(path)


def test_mix_validator_rejects_drift_duplicates_and_bad_manifest(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    original_text = (output / "e9_families_bucket.json").read_text(encoding="utf-8")
    original = json.loads(original_text)
    bad_path = output / "bad_mix.json"

    def add_micro(match: re.Match[str]) -> str:
        return match.group(1) + f"{Decimal(match.group(2)) + Decimal('0.000001'):.6f}"

    drift = re.sub(r'("weight": )(\d+\.\d{6})', add_micro, original_text, count=1)
    bad_path.write_text(drift, encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_mix_file(bad_path)

    duplicate = original_text.replace(
        f'"name": "{original[1]["name"]}"', f'"name": "{original[0]["name"]}"', 1
    )
    bad_path.write_text(duplicate, encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_mix_file(bad_path)

    traversal = original_text.replace(
        f'"manifest": "{original[0]["manifest"]}"',
        '"manifest": "/bucket/team/../secrets/manifest.json"',
        1,
    )
    bad_path.write_text(traversal, encoding="utf-8")
    with pytest.raises(ValueError):
        recipes.validate_mix_file(bad_path)

    first_weight = re.search(r'"weight": (\d+\.\d{6})', original_text)
    assert first_weight is not None
    scientific = f"{int(Decimal(first_weight.group(1)) * 1_000_000)}e-6"
    bad_path.write_text(
        original_text.replace(first_weight.group(0), f'"weight": {scientific}', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        recipes.validate_mix_file(bad_path)


def test_cli_validation_rejects_recipe_schema_tampering(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e10_recipe_bucket.json"
    original = json.loads(recipe_path.read_text(encoding="utf-8"), parse_float=Decimal)
    for tamper in (
        lambda cfg: cfg.update(sources=[{}]),
        lambda cfg: cfg.update(families=[]),
        lambda cfg: cfg.update(profile="node1"),
    ):
        config = copy.deepcopy(original)
        tamper(config)
        recipe_path.write_text(recipes._dumps(config) + "\n", encoding="utf-8")
        assert recipes.main(["validate", "--configs-dir", str(output)]) != 0
        assert "validation_failed" in capsys.readouterr().out
    recipe_path.write_text(recipes._dumps(original) + "\n", encoding="utf-8")


def test_leak_scan_reports_types_without_repeating_sensitive_text(tmp_path: Path) -> None:
    root = tmp_path / "scan"
    root.mkdir()
    candidate = root / "candidate.json"
    candidate.write_text(
        "-----BEGIN PRIVATE KEY-----\n"
        "sample-only\n"
        "-----END PRIVATE KEY-----\n"
        + "\\".join(("C" + ":", "Users", "Alice", "project", "private.txt"))
        + "\nalice@example.com\n",
        encoding="utf-8",
    )
    findings = recipes.scan_for_leaks([candidate], root)
    assert findings
    rendered = json.dumps(findings)
    assert "PRIVATE KEY" not in rendered
    assert "alice@example.com" not in rendered
    assert "Alice" not in rendered


def test_leak_scan_catches_json_credential_keys_at_any_depth(tmp_path: Path) -> None:
    candidate = tmp_path / "config.json"
    candidate.write_text(
        json.dumps({"password": "sample-secret-value", "nested": {"api_key": "sample-key-value"}}),
        encoding="utf-8",
    )
    findings = recipes.scan_for_leaks([candidate], tmp_path)
    assert len([f for f in findings if f["type"] == "credential"]) >= 2
    assert "sample-secret-value" not in json.dumps(findings)
    assert "sample-key-value" not in json.dumps(findings)


def test_leak_findings_do_not_echo_sensitive_filenames(tmp_path: Path) -> None:
    candidate = tmp_path / "alice@example.com.json"
    candidate.write_text("{broken-json", encoding="utf-8")
    findings = recipes.scan_for_leaks([candidate], tmp_path)
    assert findings
    assert "alice@example.com" not in json.dumps(findings)


def test_leak_findings_are_bounded_for_unsafe_inputs(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.json"
    findings = recipes.scan_for_leaks([outside] * (recipes.MAX_FINDINGS + 2), tmp_path)
    assert len(findings) == recipes.MAX_FINDINGS


def test_eval_overlap_and_unpinned_sources_block_admission(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e8_recipe_node1.json"
    source = json.loads(recipe_path.read_text(encoding="utf-8"))["sources"][0]
    corpus = tmp_path / "candidate.jsonl"
    eval_reference = tmp_path / "heldout.jsonl"
    sentence = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
    eval_reference.write_text(json.dumps({"text": sentence}) + "\n", encoding="utf-8")
    corpus.write_text(
        json.dumps(
            {
                "text": sentence,
                "source_id": source["id"],
                "source_path": "docs/example.md",
                "source_revision": "a" * 40,
                "license": source["license"],
                "attribution": "Example contributors",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    findings = recipes.validate_corpus_jsonl(corpus, recipe_path, eval_reference)
    assert findings
    kinds = {finding["type"] for finding in findings}
    assert any("revision" in kind or "pin" in kind for kind in kinds)
    assert any("eval" in kind or "overlap" in kind for kind in kinds)


def test_pinned_permissive_row_passes_and_disallowed_file_is_rejected(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e8_recipe_node1.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"), parse_float=Decimal)
    source = next(s for s in recipe["sources"] if s["id"] == "pyca/cryptography")
    source["revision"] = "a" * 40
    source["license_sha256"] = "b" * 64
    recipe_path.write_text(recipes._dumps(recipe) + "\n", encoding="utf-8")

    corpus = tmp_path / "candidate.jsonl"
    eval_reference = tmp_path / "heldout.jsonl"
    eval_reference.write_text(
        json.dumps({"text": "unrelated sample words one two three four five six seven eight nine ten"})
        + "\n",
        encoding="utf-8",
    )
    row = {
        "text": "A small API can authenticate encrypted payloads and rotate keys safely.",
        "source_id": source["id"],
        "source_path": "src/cryptography/hazmat/primitives/ciphers/base.py",
        "source_revision": source["revision"],
        "license": "Apache-2.0",
        "attribution": "Cryptography developers; https://github.com/pyca/cryptography",
        "file_license_evidence": {
            "license": "Apache-2.0",
            "license_sha256": source["license_sha256"],
            "reviewed": True,
        },
    }
    corpus.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert recipes.validate_corpus_jsonl(corpus, recipe_path, eval_reference) == []

    row["license"] = "GPL-3.0-only"
    row["source_path"] = "third_party/credential.txt"
    corpus.write_text(json.dumps(row) + "\n", encoding="utf-8")
    kinds = {f["type"] for f in recipes.validate_corpus_jsonl(corpus, recipe_path, eval_reference)}
    assert "disallowed_license" in kinds
    assert "unsafe_source_path" in kinds or "source_path_not_allowed" in kinds


def test_rustsec_embedded_cc_by_cannot_be_mislabeled_cc0(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e8_recipe_node1.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"), parse_float=Decimal)
    source = next(s for s in recipe["sources"] if s["id"] == "rustsec/advisory-db")
    source["revision"] = "a" * 40
    source["license_sha256"] = "b" * 64
    recipe_path.write_text(recipes._dumps(recipe) + "\n", encoding="utf-8")
    corpus = tmp_path / "candidate.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "text": '[advisory]\nlicense = "CC-BY-4.0"\nurl = "https://github.com/advisories/example"',
                "source_id": source["id"],
                "source_path": "crates/example/RUSTSEC-2026-0001.md",
                "source_revision": source["revision"],
                "license": "CC0-1.0",
                "attribution": "Example contributors",
                "file_license_evidence": {
                    "license": "CC0-1.0",
                    "license_sha256": source["license_sha256"],
                    "reviewed": True,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    eval_reference = tmp_path / "heldout.jsonl"
    eval_reference.write_text(
        json.dumps({"text": "unrelated sample words one two three four five six seven eight nine ten"})
        + "\n",
        encoding="utf-8",
    )
    kinds = {f["type"] for f in recipes.validate_corpus_jsonl(corpus, recipe_path, eval_reference)}
    assert any("license" in kind for kind in kinds)


def test_root_only_include_globs_reject_unapproved_subdirectories(tmp_path: Path) -> None:
    output = _generate(tmp_path)
    recipe_path = output / "e9_recipe_node1.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"), parse_float=Decimal)
    source = next(
        s
        for s in recipe["sources"]
        if s["id"] == "terraform-google-modules/terraform-google-kubernetes-engine"
    )
    source["revision"] = "a" * 40
    source["license_sha256"] = "b" * 64
    recipe_path.write_text(recipes._dumps(recipe) + "\n", encoding="utf-8")
    eval_reference = tmp_path / "heldout.jsonl"
    eval_reference.write_text(
        json.dumps({"text": "unrelated sample words one two three four five six seven eight nine ten"})
        + "\n",
        encoding="utf-8",
    )
    corpus = tmp_path / "candidate.jsonl"

    def make_row(source_path: str, idx: int) -> dict[str, object]:
        return {
            "text": f"variable \"cluster_name_{idx}\" {{ type = string }}",
            "source_id": source["id"],
            "source_path": source_path,
            "source_revision": source["revision"],
            "license": "Apache-2.0",
            "attribution": "Terraform Google GKE module contributors",
            "file_license_evidence": {
                "license": "Apache-2.0",
                "license_sha256": source["license_sha256"],
                "reviewed": True,
            },
        }

    for idx, allowed_path in enumerate(("main.tf", "README.md", "modules/private-cluster/main.tf")):
        corpus.write_text(json.dumps(make_row(allowed_path, idx)) + "\n", encoding="utf-8")
        assert recipes.validate_corpus_jsonl(corpus, recipe_path, eval_reference) == []

    for idx, disallowed_path in enumerate(("unapproved_subdir/secret.tf", "unapproved_subdir/README.md")):
        corpus.write_text(json.dumps(make_row(disallowed_path, idx + 10)) + "\n", encoding="utf-8")
        kinds = {f["type"] for f in recipes.validate_corpus_jsonl(corpus, recipe_path, eval_reference)}
        assert "source_path_not_allowed" in kinds
