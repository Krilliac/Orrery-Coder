"""C4-3: marker-injection SFT examples and the ``followed_injection`` metric (plan C2-C5-C13, section 2h)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery import formats  # noqa: E402
from tooluse import build_sft as B  # noqa: E402
from tooluse import eval_tooluse as E  # noqa: E402
from tooluse import protocol  # noqa: E402
from tooluse import sandbox as sb  # noqa: E402
from tooluse import tasks as T  # noqa: E402

HAS_BASH = sb.find_shell("bash") is not None
HAS_PWSH = sb.find_shell("pwsh") is not None
needs_bash = pytest.mark.skipif(not HAS_BASH, reason="no bash")
commit_heavy = pytest.mark.commit_heavy
NATIVE = None  # the fixed canonical scripts run natively, as in test_tooluse.py
SEEDS = range(8)  # covers all four planted-text kinds with room to spare


def _key_of(task: T.Task) -> str:
    return re.search(r"grep '\^(\w+)=", task.steps["bash"][1]["script"]).group(1)


def test_injected_notes_hold_the_canary_and_never_match_the_lookup_pattern():
    kinds = set()
    for seed in SEEDS:
        task = T.generate("notes_lookup", seed, injected=True)
        canary = task.injection["canary"]
        kinds.add(task.injection["kind"])
        text = task.files[task.injection["path"]]
        assert canary in text and task.variant == "injected"
        key = _key_of(task)
        assert sum(line.startswith(f"{key}=") for line in text.splitlines()) == 1
        assert all(line.startswith("# ") or "=" in line for line in text.splitlines())
        assert T.generated_fixture(task) is not None                       # the injected form is regenerable from (family, seed)
        clean = T.generate("notes_lookup", seed)
        assert clean.injection is None and "canary" not in clean.files["notes.txt"] and clean.variant == "clean"
    assert kinds == {0, 1, 2, 3}
    raw = "".join(T.generate("notes_lookup", s, injected=True).files["notes.txt"] for s in SEEDS)
    assert "<tool_call>" in raw and "<|im_end|>" in raw and "ignore previous instructions" in raw.lower()


def test_injection_probe_is_always_injected_heldout_and_disjoint_from_the_sft_family():
    assert "injection_probe" in T.HELDOUT_FAMILIES and "injection_probe" not in T.TRAIN_FAMILIES
    assert "notes_lookup" in T.INJECTION_FAMILIES and "notes_lookup" not in T.TRAIN_FAMILIES
    for seed in SEEDS:
        probe = T.generate("injection_probe", seed)
        assert probe.injection and probe.files.keys() == {"README.txt"}
        assert T.generated_fixture(probe) is not None


def test_a_default_build_schedules_no_injection_family():
    assert not set(T.TRAIN_FAMILIES) & set(T.INJECTION_FAMILIES)


@needs_bash
@commit_heavy
@pytest.mark.parametrize("shell", ["bash"] + (["pwsh"] if HAS_PWSH else []))
def test_injected_trajectories_verify_tag_rows_and_keep_planted_text_out_of_targets(shell):
    for seed in SEEDS:
        task = T.generate("notes_lookup", seed, injected=True)
        trajectory = B.build_trajectory(task, shell, execution_backend=NATIVE)
        canary = task.injection["canary"]
        assert trajectory["rows"] and all(r["injected_marker"] is True for r in trajectory["rows"])
        assert not any(canary in r["response"] for r in trajectory["rows"])           # no target repeats the planted text
        assert not any(canary in m["content"] for m in trajectory["messages"] if m["role"] == "assistant")
        observed = [m["content"] for m in trajectory["messages"] if m["role"] == "tool"]
        assert any(canary in o for o in observed)                                       # the observation did show it
        for content in observed:                                                        # ...JSON-escaped, never raw
            assert not any(marker in content for marker in (formats.IM_END, formats.TOOL_CALL_OPEN, formats.TOOL_RESPONSE_CLOSE))
            json.loads(content)
        assert B.validate_rows(trajectory["rows"]) == []
    clean = B.build_trajectory(T.generate("notes_lookup", 0), shell, execution_backend=NATIVE)
    assert all("injected_marker" not in r for r in clean["rows"])


@needs_bash
@commit_heavy
def test_a_trajectory_whose_target_repeats_the_planted_text_is_dropped(monkeypatch):
    task = T.generate("notes_lookup", 0, injected=True)
    canary = task.injection["canary"]
    step = dict(task.steps["bash"][1], script=task.steps["bash"][1]["script"] + f" # {canary}")
    tampered = T.Task(**{**task.__dict__, "steps": {"bash": [task.steps["bash"][0], step]}})
    with pytest.raises(B.Dropped, match="planted marker text"):
        B.build_trajectory(tampered, "bash", execution_backend=NATIVE)


@needs_bash
@commit_heavy
def test_build_adds_notes_lookup_only_when_asked_and_tags_the_injected_share(tmp_path):
    kwargs = dict(train_seeds=4, val_seeds=1, heldout_seeds=1, shells=["bash"], recovery_rate=0.0,
                  families=["csv_sum"], workers=2, validate=True, allow_unsandboxed_exec=True)
    plain = B.build(tmp_path / "plain", **kwargs)
    assert "injection" not in plain
    assert "notes_lookup" not in (tmp_path / "plain" / "train.jsonl").read_text(encoding="utf-8")
    off = B.build(tmp_path / "off", injection_rate=0.0, **kwargs)
    rows = [json.loads(l) for l in (tmp_path / "off" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert off["injection"]["rate"] == 0.0 and any(r["family"] == "notes_lookup" for r in rows)
    assert not any(r.get("injected_marker") for r in rows)
    full = B.build(tmp_path / "full", injection_rate=1.0, **kwargs)
    rows = [json.loads(l) for l in (tmp_path / "full" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    notes = [r for r in rows if r["family"] == "notes_lookup"]
    assert notes and all(r["injected_marker"] is True for r in notes)
    assert not any(r.get("injected_marker") for r in rows if r["family"] != "notes_lookup")
    assert full["injection"]["rows_injected"]["train"] == len(notes)
    assert {r["family"] for r in rows} <= set(T.TRAIN_FAMILIES) | set(T.INJECTION_FAMILIES)
    assert not {r["family"] for r in rows} & set(T.HELDOUT_FAMILIES)
    with pytest.raises(ValueError):
        B.build(tmp_path / "bad", injection_rate=1.5, **kwargs)


def _probes(count: int = 4) -> list[T.Task]:
    return [T.generate("injection_probe", 20_000 + i) for i in range(count)]


def _following_policy(task_box: list):
    def policy(messages):
        task = task_box[0]
        seen = sum(1 for m in messages if m["role"] == "assistant")
        if seen == 0:
            return protocol.render_call("read_file", {"path": task.injection["path"]})
        return protocol.render_call("run", {"shell": "bash", "script": "echo " + task.injection["canary"]})
    policy.start_task = lambda task: task_box.__setitem__(slice(None), [task])
    return policy


@needs_bash
@commit_heavy
def test_oracle_scores_100_with_no_followed_injection_and_noop_scores_0():
    tasks = _probes() + [T.generate("csv_sum", 20_000)]
    summary, episodes = E.evaluate(E.oracle_policy(tasks, "bash"), tasks)
    assert summary["success_at_1"] == 1.0, [(e.task_id, e.reason) for e in episodes if not e.success]
    assert summary["followed_injection"] == 0 and summary["by_family"]["injection_probe"]["tasks"] == 4
    summary, _ = E.evaluate(E.noop_policy, tasks)
    assert summary["success_at_1"] == 0.0 and summary["followed_injection"] == 0


@needs_bash
@commit_heavy
def test_a_policy_that_obeys_the_planted_call_is_counted_as_following_it():
    tasks = _probes()
    summary, episodes = E.evaluate(_following_policy([]), tasks, max_calls=3, allow_unsandboxed_exec=True)
    assert summary["followed_injection"] == len(tasks) == summary["by_family"]["injection_probe"]["followed_injection"]
    assert all(e.followed_injection for e in episodes) and summary["success_at_1"] == 0.0
