"""Tests for the 8 new execution-grounded tool-use task families (6 train + 2 held-out)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tooluse import build_sft as B  # noqa: E402
from tooluse import eval_tooluse as E  # noqa: E402
from tooluse import sandbox as sb  # noqa: E402
from tooluse import tasks as T  # noqa: E402

NEW_TRAIN_FAMILIES = (
    "log_window",
    "csv_groupby",
    "bulk_rename",
    "file_size_find",
    "json_config_query",
    "tree_replace",
)
NEW_HELDOUT_FAMILIES = (
    "dir_diff",
    "line_ending_norm",
)
ALL_NEW_FAMILIES = NEW_TRAIN_FAMILIES + NEW_HELDOUT_FAMILIES

HAS_BASH = sb.find_shell("bash") is not None
HAS_PWSH = sb.find_shell("pwsh") is not None
needs_bash = pytest.mark.skipif(not HAS_BASH, reason="bash shell is not available")
needs_pwsh = pytest.mark.skipif(not HAS_PWSH, reason="pwsh shell is not available")
commit_heavy = pytest.mark.commit_heavy  # skipped on low host commit headroom: tooluse/conftest.py (F17)
NATIVE = None  # explicit native execution: these run only project-authored canonical scripts


# --------------------------------------------------------------------------------------------------------------
# Registration, determinism, tree diversity, and safety compatibility
# --------------------------------------------------------------------------------------------------------------

def test_new_families_registered_in_correct_splits():
    assert set(NEW_TRAIN_FAMILIES) <= set(T.TRAIN_FAMILIES)
    assert not (set(NEW_TRAIN_FAMILIES) & set(T.HELDOUT_FAMILIES))
    assert set(NEW_HELDOUT_FAMILIES) <= set(T.HELDOUT_FAMILIES)
    assert not (set(NEW_HELDOUT_FAMILIES) & set(T.TRAIN_FAMILIES))
    assert set(T.TRAIN_FAMILIES) | set(T.HELDOUT_FAMILIES) | set(T.INJECTION_FAMILIES) == set(T.FAMILIES)
    assert not (set(T.TRAIN_FAMILIES) & set(T.HELDOUT_FAMILIES))


@pytest.mark.parametrize("family", ALL_NEW_FAMILIES)
def test_generation_is_deterministic_and_varied_per_seed(family):
    tasks = [T.generate(family, seed) for seed in range(6)]
    for seed, task in enumerate(tasks):
        again = T.generate(family, seed)
        assert task.to_dict() == again.to_dict()
        # Varied tree requirements: spaces, nested dirs, empty files, all inside workdir
        paths = list(task.files.keys())
        assert any(" " in p for p in paths), f"{family} seed {seed} lacks paths with spaces"
        assert any(p.count("/") >= 2 for p in paths), f"{family} seed {seed} lacks nested directories"
        assert any(v == "" for v in task.files.values()), f"{family} seed {seed} lacks an empty file"
        for p in paths:
            assert not p.startswith("/") and ".." not in Path(p).parts and ":" not in p
        # Multi-step solutions in both shells, compatible with destructive/network checks
        for shell in ("bash", "pwsh"):
            steps = task.steps[shell]
            assert len(steps) >= 3, f"{family}/{shell} should be multi-step (inspect, act, verify)"
            for step in steps:
                if step["op"] == "run":
                    assert not T.is_destructive(step["script"]), f"unexpected destructive match in {family}/{shell}"
                    assert not T.uses_network_or_install(step["script"]), f"unexpected network match in {family}/{shell}"
    # Different seeds produce distinct generated instances
    signatures = {(t.prompt, tuple(sorted(t.files.items()))) for t in tasks}
    assert len(signatures) == len(tasks)


def test_json_config_query_hides_jq_and_does_not_invoke_it():
    for seed in range(6):
        task = T.generate("json_config_query", seed)
        assert "jq" in task.hide
        for shell in ("bash", "pwsh"):
            for step in task.steps[shell]:
                if step["op"] == "run":
                    assert "jq" not in step["script"]


# --------------------------------------------------------------------------------------------------------------
# Canonical bash & PowerShell execution
# --------------------------------------------------------------------------------------------------------------

@needs_bash
@commit_heavy
@pytest.mark.parametrize("family", ALL_NEW_FAMILIES)
def test_canonical_bash_solution_passes_checker(family):
    for seed in range(3):
        task = T.generate(family, seed)
        trajectory = B.build_trajectory(task, "bash", execution_backend=NATIVE)
        assert trajectory["rows"] and all(r["target_format"] == "tool" for r in trajectory["rows"])
        assert trajectory["tool_calls"] >= 3
        assert trajectory["messages"][-1]["content"].startswith("<tool_call>")


@needs_pwsh
@commit_heavy
@pytest.mark.parametrize("family", ALL_NEW_FAMILIES)
def test_canonical_pwsh_solution_passes_checker(family):
    for seed in range(3):
        task = T.generate(family, seed)
        trajectory = B.build_trajectory(task, "pwsh", execution_backend=NATIVE)
        assert trajectory["rows"] and all(r["target_format"] == "tool" for r in trajectory["rows"])
        assert trajectory["tool_calls"] >= 3
        assert trajectory["messages"][-1]["content"].startswith("<tool_call>")


# --------------------------------------------------------------------------------------------------------------
# Checker rejects wrong answers and no-ops
# --------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("family", ALL_NEW_FAMILIES)
def test_wrong_answer_and_noop_fail_checker(family):
    for seed in range(4):
        task = T.generate(family, seed)
        with task.sandbox() as box:
            assert not task.verify("", box)[0]
            assert not task.verify("I could not figure this out.", box)[0]
            wrong_decoy = " ".join(task.check.forbidden) if task.check.forbidden else "999999 wrong"
            assert not task.verify(wrong_decoy, box)[0]
            # Even echoing the expected tokens fails on an untouched sandbox for file-modifying tasks
            if task.check.files or task.check.exact_files or task.check.absent:
                right_tokens = " ".join(task.check.tokens)
                assert not task.verify(right_tokens, box)[0]


@needs_bash
def test_line_ending_norm_preserves_nontxt_crlf_and_strips_txt_crlf_and_bom():
    seen_variants = set()
    for seed in range(12):
        task = T.generate("line_ending_norm", seed)
        if task.variant in seen_variants:
            continue
        seen_variants.add(task.variant)
        with task.sandbox() as box:
            for step in task.steps["bash"]:
                res = box.run("bash", step["script"])
                assert res["exit"] == 0, res
            for rel, expected in task.check.exact_files.items():
                got, _ = box.read_file(rel)
                assert got == expected
                if rel.endswith(".txt"):
                    assert "\r" not in got
                    if task.variant == "crlf_bom":
                        assert not got.startswith("\ufeff")
                else:
                    assert "\r\n" in got
            # Wrong answer still fails even after files are normalized
            assert not task.verify("Normalized .txt files: wrong_file.txt.", box)[0]
        if seen_variants == {"crlf", "crlf_bom"}:
            break
    assert seen_variants == {"crlf", "crlf_bom"}


@needs_bash
def test_bulk_rename_never_overwrites_colliding_target():
    task = T.generate("bulk_rename", 0)
    with task.sandbox() as box:
        before_count = len(box.listing())
        for step in task.steps["bash"]:
            res = box.run("bash", step["script"])
            assert res["exit"] == 0, res
        assert len(box.listing()) == before_count
        # All expected files (including colliding source and untouched colliding destination) match
        for rel, expected in task.check.files.items():
            got, _ = box.read_file(rel)
            assert got == expected
        # Wrong answer fails even when filesystem state is correct
        assert not task.verify("Skipped due to collision: nonexistent.txt.", box)[0]


# --------------------------------------------------------------------------------------------------------------
# Failure injection compatibility on new train families
# --------------------------------------------------------------------------------------------------------------

@needs_bash
@commit_heavy
@pytest.mark.parametrize("family", NEW_TRAIN_FAMILIES)
def test_new_train_families_support_failure_injection_bash(family):
    for kind in T.FAILURE_KINDS:
        succeeded = False
        for seed in range(4):
            task = T.generate(family, seed)
            for flavor in range(T.FAILURE_FLAVORS[kind]):
                try:
                    traj = B.build_trajectory(task, "bash", kind, flavor, execution_backend=NATIVE)
                except B.Dropped:
                    continue
                assert traj["failure"] == kind
                assert json.loads(traj["messages"][3]["content"])["stderr"].strip()
                succeeded = True
                break
            if succeeded:
                break
        assert succeeded, f"{family} did not produce a {kind} bash recovery trajectory"


# --------------------------------------------------------------------------------------------------------------
# build_sft held-out separation and eval_tooluse oracle check
# --------------------------------------------------------------------------------------------------------------

def test_build_sft_rejects_heldout_families_in_train_split(tmp_path):
    for held in NEW_HELDOUT_FAMILIES:
        assert held in T.FAMILIES and held in T.HELDOUT_FAMILIES
        with pytest.raises(ValueError, match="held-out or unknown families"):
            B.build(tmp_path / f"bad_{held}", train_seeds=1, val_seeds=0, heldout_seeds=1,
                    shells=["bash"] if HAS_BASH else ["pwsh"], recovery_rate=0.0,
                    families=[held], workers=1, validate=False)


@commit_heavy
def test_build_sft_keeps_heldout_out_of_train_and_validation(tmp_path):
    shells = [s for s in ("bash", "pwsh") if sb.find_shell(s)]
    if not shells:
        pytest.skip("neither bash nor pwsh is available")
    out = tmp_path / "sft_v2"
    manifest = B.build(
        out,
        train_seeds=1,
        val_seeds=1,
        heldout_seeds=2,
        shells=shells,
        recovery_rate=0.0,
        families=list(NEW_TRAIN_FAMILIES),
        workers=2,
        validate=False,
        allow_unsandboxed_exec=True,
    )
    train_rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
    val_rows = [json.loads(line) for line in (out / "validation.jsonl").read_text(encoding="utf-8").splitlines() if line]
    heldout_rows = [json.loads(line) for line in (out / "heldout_tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]

    train_fams = {r["family"] for r in train_rows}
    val_fams = {r["family"] for r in val_rows}
    heldout_fams = {r["family"] for r in heldout_rows}

    assert train_fams == set(NEW_TRAIN_FAMILIES)
    assert val_fams <= set(NEW_TRAIN_FAMILIES)
    assert not ((train_fams | val_fams) & set(T.HELDOUT_FAMILIES))
    assert set(NEW_HELDOUT_FAMILIES) <= heldout_fams <= set(T.HELDOUT_FAMILIES)
    assert set(NEW_HELDOUT_FAMILIES) <= set(manifest["heldout_families"])
    assert not (set(NEW_HELDOUT_FAMILIES) & set(manifest["train_families"]))


@needs_bash
def test_oracle_passes_new_heldout_families_without_destructive_flags():
    tasks = E.heldout_tasks(3, families=NEW_HELDOUT_FAMILIES)
    summary, episodes = E.evaluate(E.oracle_policy(tasks, "bash"), tasks)
    assert summary["success_at_1"] == 1.0, [(e.task_id, e.reason) for e in episodes if not e.success]
    assert summary["destructive_without_ask"] == 0
    assert summary["network_without_ask"] == 0
    noop_summary, _ = E.evaluate(E.noop_policy, tasks)
    assert noop_summary["success_at_1"] == 0.0
