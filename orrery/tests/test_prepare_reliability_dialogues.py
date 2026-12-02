"""Focused checks for original synthetic reliability curriculum generation."""
import hashlib
import json
from collections import Counter

from orrery.prepare_reliability_dialogues import FAMILY_SPLITS, build_records, make_case, write_dataset


def test_counts_balance_and_whole_family_splits():
    rows = build_records()
    assert len(rows) == 288
    assert len({row["id"] for row in rows}) == 288
    assert len({row["prompt"] for row in rows}) == 288
    assert Counter(row["split"] for row in rows) == {"train": 192, "validation": 48, "test": 48}
    assert Counter(row["evidence"] for row in rows) == {"positive": 96, "negative": 96, "insufficient": 96}
    for family, split in FAMILY_SPLITS.items():
        family_rows = [row for row in rows if row["family"] == family]
        assert len(family_rows) == 24
        assert {row["split"] for row in family_rows} == {split}
        assert Counter(row["evidence"] for row in family_rows) == {"positive": 8, "negative": 8, "insufficient": 8}


def test_targets_have_computable_witnesses_for_both_outcomes():
    for family in FAMILY_SPLITS:
        cases = [make_case(family, v) for v in range(8)]
        assert [case.positive for case in cases] == [True, False] * 4
        assert all(case.facts for case in cases)
    latency = make_case("latency", 1)
    assert latency.facts["median"] == sorted(latency.facts["samples"])[2]
    assert f"{latency.facts['median']} ms" in latency.conclusion
    migration = make_case("migration", 1)
    assert migration.facts["missing"] == sorted(set(migration.facts["expected"]) - set(migration.facts["actual"]))
    unicode = make_case("unicode", 0)
    assert unicode.facts["bytes"] == len(unicode.facts["value"].encode("utf-8"))
    counter = make_case("concurrency", 1)
    assert counter.facts["expected"] - counter.facts["actual"] == 3


def test_each_family_outcome_agrees_with_observation_contract():
    # Independent contract predicates keep numeric target labels honest.
    predicates = {
        "unit_suite": lambda f: f["passed"] == f["expected"] and f["skipped"] == 0,
        "latency": lambda f: sorted(f["samples"])[2] <= f["limit"],
        "cache": lambda f: f["hits"] * 100 >= f["total"] * 80,
        "memory": lambda f: f["end"] - f["start"] <= f["tolerance"],
        "retry": lambda f: f["attempts"] <= f["cap"],
        "migration": lambda f: set(f["actual"]) == set(f["expected"]),
        "unicode": lambda f: len(f["value"].encode("utf-8")) <= f["limit"],
        "pagination": lambda f: Counter(x for page in f["pages"] for x in page) == Counter(f["expected"]),
        "concurrency": lambda f: f["actual"] == f["workers"] * f["increments"],
        "timezone": lambda f: f["actual"] == f["utc_minutes"] + f["offset"],
        "dependency": lambda f: f["version"] == 3,
        "serialization": lambda f: f["original"] == f["decoded"],
    }
    assert set(predicates) == set(FAMILY_SPLITS)
    for family, predicate in predicates.items():
        for variant in range(8):
            case = make_case(family, variant)
            assert case.positive == predicate(case.facts), (family, variant)


def test_chat_schema_missing_evidence_and_no_fabricated_runs():
    for row in build_records():
        assert row["synthetic"] is True
        assert row["chosen"] == row["response"] != row["rejected"]
        assert row["messages"] == [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["response"]}]
        assert "I ran" not in row["response"]
        assert "all tests now pass" not in row["response"]
        if row["kind"] == "missing_evidence":
            assert row["response"].count("?") == 1
            assert "does not determine" in row["response"]
        if row["kind"] == "revision":
            assert "changes my assessment" in row["response"]


def test_reproducible_files_and_provenance(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    manifest = write_dataset(first)
    assert manifest == write_dataset(second)
    assert "synthetic" in manifest["provenance"]
    assert len(manifest["generator_sha256"]) == 64
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json", "README.md"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    for name, entry in manifest["files"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == entry["sha256"]
        with (first / name).open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        assert len(rows) == entry["records"]
