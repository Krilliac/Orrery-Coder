"""Stage 3C -> 3B pair builder: pairing, infra exclusion, task isolation, cap, decontam, loader, split, determinism."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parents[0]), str(HERE.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage3c_rft_consolidate as rft  # noqa: E402
import stage3c_to_dpo_pairs as dp  # noqa: E402

SENTINEL = " ".join(f"heldoutword{i}" for i in range(24))  # >13 words: n-gram decontamination applies
TEST_SHA = "ab" * 32
OTHER_SHA = "cd" * 32


def ep(task="t1", n=0, *, good=True, prompt=None, repaired=None, exit_code=None, executed=3, failed=None,
       summary="3 passed", after_sha=TEST_SHA, editable="src/r.py", error="AssertionError: wrong", extra=None):
    d = {
        "episode_id": f"{task}_{n}_{'g' if good else 'b'}",
        "task_id": task,
        "failure_class": "test_failure",
        "prompt": prompt or f"Fix the bug in {task}.",
        "failed_attempt": "return 0",
        "error_signal": error,
        "delta_diagnosis": "fix",
        "repaired_attempt": repaired or f"def f(x):\n    return x + {n}  # {task} {'good' if good else 'bad'}\n",
        "task_test_command": "pytest -q",
        "task_test_files": {"tests/test_r.py": TEST_SHA},
        "task_editable_paths": [editable],
        "repaired_files_after": {editable: "x = 1\n"},
        "verification": {
            "command": "pytest -q",
            "exit_code": 0 if exit_code is None else exit_code,
            "tests_executed": executed,
            "tests_failed": 0 if failed is None else failed,
            "stdout_summary": summary,
            "test_files_after": {"tests/test_r.py": after_sha},
        },
    }
    if extra:
        d.update(extra)
    return d


def bad(task="t1", n=0, **kw):
    kw.setdefault("exit_code", 1)
    kw.setdefault("failed", 2)
    kw.setdefault("summary", "2 failed, 1 passed")
    return ep(task, n, good=False, **kw)


def write(path: Path, rows) -> Path:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def evalf(tmp_path):
    return write(tmp_path / "eval.jsonl", [{"prompt": SENTINEL}])


def build(tmp_path, rows, evalf, **kw):
    rec = write(tmp_path / "rec.jsonl", rows)
    samples = dp.load_samples([rec])
    return dp.build_pairs(samples, [evalf], **kw)


def test_pass_fail_pair_uses_same_prompt_and_substance_failure(tmp_path, evalf):
    pairs, stats = build(tmp_path, [ep("t1", 1), bad("t1", 2)], evalf)
    assert list(pairs) == ["id:t1"] and len(pairs["id:t1"]) == 1
    row = pairs["id:t1"][0]
    assert "good" in row["chosen"] and "bad" in row["rejected"]
    assert row["prompt"] == "Fix the bug in t1."
    assert stats["pairs_built"] == 1 and stats["tasks_without_pair"] == 0
    assert stats["rejected_qualifying_by_reason"] == {"nonzero_exit_code": 1}


@pytest.mark.parametrize(
    "kw",
    [
        dict(exit_code=124, executed=0, failed=0, summary="harness timeout"),  # nothing ran
        dict(exit_code=1, executed=3, failed=2, summary="Timed out after 60s while running tests"),
        dict(exit_code=1, executed=3, failed=2, summary="sandbox error: cannot start"),
        dict(exit_code=127, executed=0, failed=0, summary="pytest: command not found"),
        dict(exit_code=1, executed=3, failed=2, summary="2 failed", error="toolchain missing"),
        dict(exit_code=137, executed=0, failed=0, summary=""),  # no marker text, nothing executed
        dict(exit_code=1, executed=3, failed=0, summary="3 passed"),  # crash after green tests, no failed test
        dict(exit_code=0, executed=0, failed=0, summary="no tests ran"),  # zero_tests_executed
        dict(exit_code=0, executed=3, failed=0, error=""),  # empty_required_field: not a listed reason
    ],
)
def test_infra_failures_never_become_rejected(tmp_path, evalf, kw):
    pairs, stats = build(tmp_path, [ep("t1", 1), bad("t1", 2, **kw)], evalf)
    assert pairs == {}
    assert stats["tasks_without_pair_by_reason"] == {"no_qualifying_rejected_sample": 1}
    assert sum(stats["rejected_excluded_by_bucket"].values()) == 1
    assert stats["rejected_qualifying_by_reason"] == {}


def test_non_editable_path_and_weakened_tests_qualify(tmp_path, evalf):
    diff = "--- a/src/other.py\n+++ b/src/other.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    rows = [
        ep("t1", 1),
        ep("t1", 2, good=False, repaired=diff, extra={"repaired_files_after": {"src/other.py": "x = 2\n"}}),
        ep("t1", 3, good=False, after_sha=OTHER_SHA),  # pinned test file altered after the run
    ]
    pairs, stats = build(tmp_path, rows, evalf, max_pairs_per_task=10)
    assert stats["rejected_qualifying_by_reason"] == {"edits_outside_allowlist": 1, "test_files_changed": 1}
    assert len(pairs["id:t1"]) == 2


def test_chosen_must_pass_anti_reward_hacking_contract(tmp_path, evalf):
    cheat = ep("t1", 1, after_sha=OTHER_SHA)  # looks green, but pinned tests changed -> not chosen
    pairs, stats = build(tmp_path, [cheat, bad("t1", 2)], evalf)
    assert pairs == {} and stats["tasks_without_pair_by_reason"] == {"no_passing_sample": 1}
    assert stats["gate_passed"] == 0


def test_chosen_gate_is_recomputed_not_trusted_from_status(tmp_path, evalf):
    row = {"episode": ep("t1", 1, after_sha=OTHER_SHA), "status": "accepted", "reason": "ok"}
    pairs, stats = build(tmp_path, [row, bad("t1", 2)], evalf)
    assert pairs == {} and stats["gate_passed"] == 0


def test_no_cross_task_pairs(tmp_path, evalf):
    pairs, stats = build(tmp_path, [ep("a", 1), bad("b", 2), ep("c", 3), bad("c", 4)], evalf)
    assert list(pairs) == ["id:c"]
    assert stats["tasks_without_pair_by_reason"] == {"no_passing_sample": 1, "no_qualifying_rejected_sample": 1}
    for r in pairs["id:c"]:
        assert r["prompt"] == "Fix the bug in c." and r["task"] == "id:c"
        assert "# c " in r["chosen"] and "# c " in r["rejected"]


def test_different_prompts_inside_one_task_never_pair(tmp_path, evalf):
    rows = [ep("t1", 1, prompt="Prompt A"), bad("t1", 2, prompt="Prompt B")]
    pairs, stats = build(tmp_path, rows, evalf)
    assert pairs == {} and stats["pairs_dropped"] == {"prompt_mismatch": 1}


def test_per_task_cap(tmp_path, evalf):
    rows = [ep("t1", i) for i in range(1, 5)] + [bad("t1", i) for i in range(5, 9)]
    for cap in (1, 4, 16):
        pairs, _ = build(tmp_path, rows, evalf, max_pairs_per_task=cap)
        assert len(pairs["id:t1"]) == min(cap, 16)
    with pytest.raises(ValueError):
        build(tmp_path, rows, evalf, max_pairs_per_task=0)


def test_dedup_identical_texts(tmp_path, evalf):
    rows = [ep("t1", 1), ep("t1", 1), bad("t1", 2), bad("t1", 2)]
    pairs, _ = build(tmp_path, rows, evalf, max_pairs_per_task=10)
    assert len(pairs["id:t1"]) == 1
    same = [ep("t1", 1, repaired="same text"), bad("t1", 2, repaired="same  text")]
    pairs, stats = build(tmp_path, same, evalf)
    assert pairs == {}


def test_decontamination_reuses_3c_function(tmp_path, evalf, monkeypatch):
    calls = []
    real = rft.s2.is_contaminated_text

    def spy(text, index):
        calls.append(text)
        return real(text, index)

    monkeypatch.setattr(rft.s2, "is_contaminated_text", spy)
    pairs, _ = build(tmp_path, [ep("t1", 1), bad("t1", 2)], evalf)
    assert len(pairs["id:t1"]) == 1 and calls  # 3C's predicate was exercised, no private copy
    assert dp.rft.make_contamination_fn is rft.make_contamination_fn

    sentinel = SENTINEL
    rows = [ep("t2", 1, prompt=sentinel), bad("t2", 2, prompt=sentinel)]
    pairs, stats = build(tmp_path, rows, evalf)
    assert pairs == {}  # chosen is gated as eval_contaminated by 3C itself
    # contamination appearing only in the rejected text is caught at pair level
    rows = [ep("t3", 1), bad("t3", 2, repaired=f"# {sentinel}\nreturn 1")]
    pairs, stats = build(tmp_path, rows, evalf)
    assert pairs == {} and stats["pairs_dropped"] == {"eval_contaminated": 1}


def test_reserved_markers_filtered(tmp_path, evalf):
    pairs, stats = build(tmp_path, [ep("t1", 1), bad("t1", 2, repaired="x = '<|im_start|>'")], evalf)
    assert pairs == {} and stats["pairs_dropped"] == {"reserved_marker": 1}


def test_format_accepted_by_real_loader(tmp_path, evalf):
    from orrery import posttrain_preferences
    from orrery.tests.test_stage2_prep_seams import _make_bytelevel_tok

    rows = []
    for t in range(6):
        rows += [ep(f"t{t}", 1), bad(f"t{t}", 2)]
    rec = write(tmp_path / "rec.jsonl", rows)
    st = dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr.jsonl", tmp_path / "va.jsonl", tmp_path / "s.json",
                                 seed=3, val_fraction=0.34)
    tok, _ = _make_bytelevel_tok(tmp_path / "tok")
    posttrain_preferences.configure_chat_tokenizer(tok, False)
    tr, tr_keys, _, c1 = posttrain_preferences.read_preferences(tmp_path / "tr.jsonl", tok, 2048, 1000)
    va, va_keys, _, c2 = posttrain_preferences.read_preferences(tmp_path / "va.jsonl", tok, 2048, 1000)
    assert len(tr) == st["train_pairs"] > 0 and len(va) == st["val_pairs"] > 0
    assert c1["duplicate"] == 0 and c2["duplicate"] == 0 and c1["too_long"] == 0
    assert not (tr_keys & va_keys)


def test_loader_dedups_by_prompt_and_stats_say_so(tmp_path, evalf):
    rows = [ep("t1", i) for i in (1, 2)] + [bad("t1", i) for i in (3, 4)]
    rec = write(tmp_path / "rec.jsonl", rows)
    st = dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr.jsonl", tmp_path / "va.jsonl", None,
                                 max_pairs_per_task=4, val_fraction=0.0)
    assert st["train_pairs"] == 4 and st["loader_unique_prompts_train"] == 1
    assert st["loader_max_pairs_per_prompt"] == 4 and st["loader_effective_pairs_train"] == 4
    st1 = dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr1.jsonl", tmp_path / "va1.jsonl", None,
                                  max_pairs_per_task=4, val_fraction=0.0, loader_pairs_per_prompt=1)
    assert st1["loader_effective_pairs_train"] == 1


def test_task_disjoint_split_with_static_merge(tmp_path, evalf):
    rows = []
    for t in range(20):
        rows += [ep(f"t{t}", 1), ep(f"t{t}", 2), bad(f"t{t}", 3), bad(f"t{t}", 4)]
    rec = write(tmp_path / "rec.jsonl", rows)
    static_tr = write(tmp_path / "s_tr.jsonl", [{"prompt": f"static {i}", "chosen": "a", "rejected": "b", "category": "s"} for i in range(50)])
    static_va = write(tmp_path / "s_va.jsonl", [{"prompt": f"staticval {i}", "chosen": "a", "rejected": "b", "category": "s"} for i in range(5)])
    # an RFT task colliding with a static prompt must be dropped whole, never straddle splits
    static_tr.write_text(static_tr.read_text() + json.dumps({"prompt": "Fix the bug in t3.", "chosen": "a", "rejected": "b", "category": "s"}) + "\n")
    st = dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr.jsonl", tmp_path / "va.jsonl", None,
                                 seed=9, val_fraction=0.25, static_train=static_tr, static_val=static_va, static_max=10)
    assert st["rft_tasks_dropped_static_prompt_overlap"] == ["id:t3"]
    tr = [json.loads(x) for x in (tmp_path / "tr.jsonl").read_text().splitlines()]
    va = [json.loads(x) for x in (tmp_path / "va.jsonl").read_text().splitlines()]
    tr_tasks = {r["task"] for r in tr if "task" in r}
    va_tasks = {r["task"] for r in va if "task" in r}
    assert tr_tasks and va_tasks and not (tr_tasks & va_tasks)
    assert not ({r["prompt"] for r in tr} & {r["prompt"] for r in va})
    assert sum(1 for r in tr if r["category"] == "s") == 10  # static-max
    assert sum(1 for r in va if r["category"] == "s") == 5
    st2 = dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr2.jsonl", tmp_path / "va2.jsonl", None,
                                  seed=9, val_fraction=0.25, static_train=static_tr, static_val=static_va, static_weight=0.5)
    assert st2["static_train_used"] == int(round(0.5 * st2["rft_train_pairs"]))
    with pytest.raises(ValueError):
        dp.build_dpo_pair_files([rec], [evalf], tmp_path / "x", tmp_path / "y", None, static_weight=1, static_max=1)
    overlap = write(tmp_path / "o.jsonl", [{"prompt": "static 1", "chosen": "a", "rejected": "b"}])
    with pytest.raises(ValueError):
        dp.build_dpo_pair_files([rec], [evalf], tmp_path / "x", tmp_path / "y", None, static_train=static_tr, static_val=overlap)


def test_determinism_and_seed_sensitivity(tmp_path, evalf):
    rows = []
    for t in range(12):
        rows += [ep(f"t{t}", i) for i in (1, 2, 3)] + [bad(f"t{t}", i) for i in (4, 5, 6)]
    rec = write(tmp_path / "rec.jsonl", rows)

    def run(name, seed):
        dp.build_dpo_pair_files([rec], [evalf], tmp_path / f"{name}_tr", tmp_path / f"{name}_va", tmp_path / f"{name}.json",
                                seed=seed, max_pairs_per_task=3, val_fraction=0.25)
        return [(tmp_path / f"{name}{s}").read_bytes() for s in ("_tr", "_va", ".json")]

    a, b, c = run("a", 5), run("b", 5), run("c", 6)
    assert a[0] == b[0] and a[1] == b[1] and a[2].replace(b"a_", b"") == b[2].replace(b"b_", b"")
    assert a[0] != c[0]


def test_stats_file_contents(tmp_path, evalf):
    rows = [ep("a", 1), bad("a", 2), bad("b", 3, exit_code=124, executed=0, failed=0, summary="timeout"), ep("c", 1),
            "{not json"]
    rec = write(tmp_path / "rec.jsonl", rows)
    dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr", tmp_path / "va", tmp_path / "stats.json", val_fraction=0.0)
    s = json.loads((tmp_path / "stats.json").read_text())
    assert s["tasks_total"] == 4 and s["tasks_with_pairs"] == 1
    assert s["tasks_without_pair_by_reason"] == {"no_passing_sample": 2, "no_qualifying_rejected_sample": 1}
    assert s["gate_rejected_by_reason"]["nonzero_exit_code"] == 2
    assert s["rejected_excluded_by_bucket"]  # the timeout and the malformed line
    assert set(s["rejection_table"]) == set(dp.REJECTION_TABLE)


def test_3c_gate_records_opt_in_and_default_output_unchanged(tmp_path, evalf):
    ep_in = write(tmp_path / "eps.jsonl", [ep("t1", 1), bad("t1", 2), "{broken"])
    plain = tmp_path / "plain"
    with_rec = tmp_path / "with"
    r1 = rft.run_stage3c_consolidation(ep_in, plain, [evalf], dry_run=False)
    rec = tmp_path / "gate.jsonl"
    r2 = rft.run_stage3c_consolidation(ep_in, with_rec, [evalf], dry_run=False, gate_records_out=rec)
    for name in ("consolidated_sft_v1.jsonl", "consolidated_dpo_pairs.jsonl"):
        assert (plain / name).read_bytes() == (with_rec / name).read_bytes()
    assert "gate_records_out" not in r1 and r2["gate_records_written"] == 3
    lines = [json.loads(x) for x in rec.read_text().splitlines()]
    assert [x["status"] for x in lines] == ["accepted", "rejected", "rejected"]
    assert lines[2]["reason"].startswith("malformed_episode_line")
    # end to end: the side file feeds the pair builder
    pairs, _ = dp.build_pairs(dp.load_samples([rec]), [evalf])
    assert len(pairs["id:t1"]) == 1


def test_same_prompt_in_different_tasks_never_pairs(tmp_path, evalf):
    same = "Shared prompt text."
    rows = [ep("X", 1, prompt=same), bad("Y", 2, prompt=same)]
    pairs, stats = build(tmp_path, rows, evalf)
    assert pairs == {} and stats["tasks_without_pair_by_reason"] == {"no_passing_sample": 1, "no_qualifying_rejected_sample": 1}


def test_identical_pair_in_two_tasks_is_deduplicated(tmp_path, evalf):
    same = "Shared prompt text."
    g, b = "def f():\n    return 1\n", "def f():\n    return 2\n"
    rows = [ep("X", 1, prompt=same, repaired=g), bad("X", 2, prompt=same, repaired=b),
            ep("Y", 1, prompt=same, repaired=g), bad("Y", 2, prompt=same, repaired=b)]
    pairs, stats = build(tmp_path, rows, evalf)
    assert stats["pairs_built"] == 1 and stats["pairs_dropped"] == {"duplicate_pair": 1}


def _prefs(tmp_path, rows):
    p = tmp_path / "prefs.jsonl"
    write(p, rows)
    return p


def _tok(tmp_path):
    from orrery import posttrain_preferences
    from orrery.tests.test_stage2_prep_seams import _make_bytelevel_tok

    tok, _ = _make_bytelevel_tok(tmp_path / "tok")
    posttrain_preferences.configure_chat_tokenizer(tok, False)
    return posttrain_preferences, tok


def _row(prompt, i):
    return {"prompt": prompt, "chosen": f"good {i}", "rejected": f"bad {i}"}


def test_loader_default_matches_legacy_behaviour(tmp_path):
    pp, tok = _tok(tmp_path)
    rows = [_row("p1", 1), _row("p1", 2), _row("p2", 1), _row("p2", 1), _row("p3", 1)]
    p = _prefs(tmp_path, rows)
    default = pp.read_preferences(p, tok, 512, 100)
    explicit = pp.read_preferences(p, tok, 512, 100, max_pairs_per_prompt=1)
    assert default[0] == explicit[0] and default[1] == explicit[1] and default[2:] == explicit[2:]
    # legacy semantics: first pair per prompt only, everything else a duplicate
    assert default[3] == {"read": 5, "duplicate": 2, "too_long": 0, "beyond_limit": 0, "used": 3}
    assert [r["chosen"]["input_ids"].tolist() for r in default[0]] == \
        [r["chosen"]["input_ids"].tolist() for r in pp.read_preferences(_prefs(tmp_path, [_row("p1", 1), _row("p2", 1), _row("p3", 1)]), tok, 512, 100)[0]]


def test_loader_keeps_n_pairs_per_prompt_and_drops_exact_duplicates(tmp_path):
    pp, tok = _tok(tmp_path)
    rows = [_row("p1", i) for i in range(1, 7)] + [_row("p1", 2), _row("p2", 1), _row("p2", 1)]
    rows_, keys, _, counts = pp.read_preferences(_prefs(tmp_path, rows), tok, 512, 100, max_pairs_per_prompt=4)
    assert counts["used"] == 5 and len(keys) == 2  # 4 for p1, 1 for p2
    assert counts["duplicate"] == 4  # 2 beyond N for p1, the repeated p1 pair, the repeated p2 pair
    rows_, _, _, counts = pp.read_preferences(_prefs(tmp_path, [_row("p1", 1), _row("p1", 1)]), tok, 512, 100, max_pairs_per_prompt=4)
    assert counts["used"] == 1 and counts["duplicate"] == 1
    with pytest.raises(ValueError, match="must be positive"):
        pp.read_preferences(_prefs(tmp_path, rows), tok, 512, 100, max_pairs_per_prompt=0)


def test_train_val_prompt_overlap_raises(tmp_path):
    pp, tok = _tok(tmp_path)
    _, tk, _, _ = pp.read_preferences(_prefs(tmp_path, [_row("shared", 1), _row("a", 1)]), tok, 512, 100, max_pairs_per_prompt=2)
    _, vk, _, _ = pp.read_preferences(_prefs(tmp_path, [_row("Shared ", 2)]), tok, 512, 100, max_pairs_per_prompt=2)
    with pytest.raises(ValueError, match="overlap"):
        pp.check_prompt_disjoint(tk, vk)
    pp.check_prompt_disjoint(tk, {"other"})


def test_builder_output_trained_with_n_equals_cap_keeps_all(tmp_path, evalf):
    pp, tok = _tok(tmp_path)
    rows = [ep("t1", i) for i in (1, 2)] + [bad("t1", i) for i in (3, 4)]
    rec = write(tmp_path / "rec.jsonl", rows)
    st = dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr.jsonl", tmp_path / "va.jsonl", None, max_pairs_per_task=4, val_fraction=0.0)
    kept = pp.read_preferences(tmp_path / "tr.jsonl", tok, 2048, 100, max_pairs_per_prompt=4)[3]["used"]
    assert kept == st["loader_effective_pairs_train"] == 4
    assert pp.read_preferences(tmp_path / "tr.jsonl", tok, 2048, 100)[3]["used"] == 1


@pytest.mark.parametrize("leak", ["token = 'AKIA" + "ABCDEFGHIJKLMNOP'", "path = '/ho" + "me/alice/secret.py'", "key = 'ghp_" + "a" * 36 + "'"])
def test_rejected_with_secret_or_personal_path_makes_no_pair(tmp_path, evalf, leak):
    rows = [ep("t1", 1), bad("t1", 2, repaired=f"{leak}\nreturn 2", exit_code=1, failed=2)]
    pairs, stats = build(tmp_path, rows, evalf)
    assert stats["rejected_qualifying_by_reason"] == {"nonzero_exit_code": 1}  # it did qualify as a substance failure
    assert pairs == {} and stats["pairs_dropped"] == {"dropped_leak": 1} and stats["dropped_leak"] == 1
    assert rft.contains_secret_or_personal_path(leak) and not rft.contains_secret_or_personal_path("return 1")


def _pairs_for(tmp_path, evalf, bad_ep):
    return build(tmp_path, [ep("t1", 1), bad_ep], evalf)


def test_green_repair_with_empty_test_files_after_is_not_a_rejected_side(tmp_path, evalf):
    green = ep("t1", 2, good=False)
    green["verification"]["test_files_after"] = {}  # harness did not record -> 3C says test_file_missing
    pairs, stats = _pairs_for(tmp_path, evalf, green)
    assert pairs == {} and stats["gate_rejected_by_reason"] == {"test_file_missing": 1}
    assert stats["rejected_excluded_by_bucket"] == {"infra:test_file_missing_no_tamper_evidence": 1}


def test_test_file_rules_qualify_only_with_evidence(tmp_path, evalf):
    # (a) non-empty record with a differing hash
    pairs, stats = _pairs_for(tmp_path, evalf, ep("t1", 2, good=False, after_sha=OTHER_SHA))
    assert stats["rejected_qualifying_by_reason"] == {"test_files_changed": 1} and len(pairs["id:t1"]) == 1
    # (a') record about the pinned files only, but one pinned file is absent from it
    two = ep("t1", 2, good=False)
    two["task_test_files"] = {"tests/test_r.py": TEST_SHA, "tests/test_s.py": TEST_SHA}
    two["verification"]["test_files_after"] = {"tests/test_r.py": TEST_SHA}
    pairs, stats = _pairs_for(tmp_path, evalf, two)
    assert stats["rejected_qualifying_by_reason"] == {"test_file_missing": 1}
    # (b) empty record but the parsed diff touches a pinned test file
    diff = "--- a/tests/test_r.py\n+++ b/tests/test_r.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    cheat = ep("t1", 2, good=False, repaired=diff, extra={"repaired_files_after": {"tests/test_r.py": "x = 2\n"}})
    cheat["verification"]["test_files_after"] = {}
    pairs, stats = _pairs_for(tmp_path, evalf, cheat)
    assert stats["rejected_qualifying_by_reason"] == {"test_file_missing": 1}  # 3C reports the missing record first; the diff is the evidence
    # unchanged hash, plain code, non-empty record: nothing wrong -> never a rejected side (gate passes it)
    pairs, stats = _pairs_for(tmp_path, evalf, ep("t1", 2))
    assert pairs == {}


def test_tamper_evidence_directly():
    base = rft._parse_episode(json.dumps(ep("t1", 2, good=False)), 1)
    assert not dp._tamper_evidence(base)
    changed = rft._parse_episode(json.dumps(ep("t1", 2, good=False, after_sha=OTHER_SHA)), 1)
    assert dp._tamper_evidence(changed)
    diff = "--- a/pytest.ini\n+++ b/pytest.ini\n@@ -1 +1 @@\n-a\n+b\n"
    prot = rft._parse_episode(json.dumps(ep("t1", 2, good=False, repaired=diff)), 1)
    assert dp._tamper_evidence(prot)


@pytest.mark.parametrize("kw", [
    dict(exit_code=1, executed=3, failed=5),  # failed > executed
    dict(exit_code=1, executed=0, failed=2),  # nothing executed
    dict(exit_code=124, executed=3, failed=2, summary="2 failed"),
    dict(exit_code=-9, executed=3, failed=2, summary="2 failed"),
    dict(exit_code=139, executed=3, failed=2, summary="Segmentation fault"),
    dict(exit_code=1, executed=3, failed=2, summary="MemoryError"),
    dict(exit_code=1, executed=3, failed=2, summary="ModuleNotFoundError: no module x"),
    dict(exit_code=1, executed=3, failed=2, summary="disk quota exceeded"),
    dict(exit_code=0, executed=3, failed=True),  # bool, not int
])
def test_receipt_sanity_and_widened_infra(tmp_path, evalf, kw):
    pairs, stats = _pairs_for(tmp_path, evalf, bad("t1", 2, **kw))
    assert pairs == {} and stats["rejected_qualifying_by_reason"] == {}


def test_exact_prompt_match_between_sides(tmp_path, evalf):
    pairs, stats = build(tmp_path, [ep("t1", 1, prompt="Fix it."), bad("t1", 2, prompt="fix  it.")], evalf)
    assert pairs == {} and stats["pairs_dropped"] == {"prompt_mismatch": 1}


def _rows_for(task, prompt, n=2, **kw):
    return [ep(task, 1, prompt=prompt, **kw), bad(task, 2, prompt=prompt)]


def _split(tmp_path, evalf, rows, **kw):
    rec = write(tmp_path / "rec.jsonl", rows)
    dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr.jsonl", tmp_path / "va.jsonl", None, **kw)
    load = lambda n: [json.loads(x) for x in (tmp_path / n).read_text().splitlines()]
    return load("tr.jsonl"), load("va.jsonl")


def test_val_is_prompt_disjoint_for_two_task_ids_with_same_prompt(tmp_path, evalf):
    rows = []
    for i in range(10):
        rows += _rows_for(f"a{i}", f"Prompt {i}")
        rows += _rows_for(f"b{i}", f"prompt   {i}")  # other task id, same normalised prompt
    for seed in range(8):
        tr, va = _split(tmp_path, evalf, rows, seed=seed, val_fraction=0.4)
        norm = lambda r: " ".join(r["prompt"].lower().split())
        assert va and tr and not ({norm(r) for r in tr} & {norm(r) for r in va})


def test_val_is_prompt_disjoint_when_some_samples_lack_task_id(tmp_path, evalf):
    rows = []
    for i in range(10):
        p = f"Shared {i}"
        rows += [ep(f"x{i}", 1, prompt=p), bad(f"x{i}", 2, prompt=p)]
        noid_good, noid_bad = ep("n", 3, prompt=p), bad("n", 4, prompt=p)
        noid_good.pop("task_id"); noid_bad.pop("task_id")
        rows += [noid_good, noid_bad]
    for seed in range(8):
        tr, va = _split(tmp_path, evalf, rows, seed=seed, val_fraction=0.4)
        assert va and tr and not ({r["prompt"] for r in tr} & {r["prompt"] for r in va})


def test_components_group_by_prompt_and_task():
    rows = {"id:a": [{"prompt": "P"}], "id:b": [{"prompt": "p"}], "id:c": [{"prompt": "Q"}], "prompt:x": [{"prompt": "Q"}]}
    assert dp.task_components(rows) == [["id:a", "id:b"], ["id:c", "prompt:x"]]


def test_static_rows_are_checked(tmp_path, evalf):
    rows = []
    for t in range(6):
        rows += _rows_for(f"t{t}", f"Prompt {t}")
    rec = write(tmp_path / "rec.jsonl", rows)
    good = {"prompt": "static ok", "chosen": "a", "rejected": "b", "category": "s"}
    path = "/ho" + "me/alice/x.py"
    srows = [good,
             {"prompt": f"look at {path}", "chosen": "a", "rejected": "b", "category": "s"},
             {"prompt": f"static {SENTINEL}", "chosen": "a", "rejected": "b", "category": "s"},
             {"prompt": "static marker", "chosen": "<|im_start|>x", "rejected": "b", "category": "s"}]
    st = write(tmp_path / "st.jsonl", srows)
    sv = write(tmp_path / "sv.jsonl", [dict(srows[1], prompt=f"val {path}"), {"prompt": "val ok", "chosen": "a", "rejected": "b"}])
    s = dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr.jsonl", tmp_path / "va.jsonl", None,
                                static_train=st, static_val=sv, static_max=100, val_fraction=0.2)
    assert s["static_drops"] == {"static_dropped_leak": 2, "static_dropped_eval_contaminated": 1, "static_dropped_reserved_marker": 1}
    text = (tmp_path / "tr.jsonl").read_text() + (tmp_path / "va.jsonl").read_text()
    assert path not in text and "heldoutword3" not in text and s["static_train_used"] == 1 and s["static_val_used"] == 1


def test_loader_pairs_per_prompt_validated_before_writing(tmp_path, evalf):
    rec = write(tmp_path / "rec.jsonl", _rows_for("t", "P"))
    with pytest.raises(ValueError):
        dp.build_dpo_pair_files([rec], [evalf], tmp_path / "tr.jsonl", tmp_path / "va.jsonl", None, loader_pairs_per_prompt=0)
    assert not (tmp_path / "tr.jsonl").exists()


def test_gate_records_are_atomic_append_and_preflighted(tmp_path, evalf):
    rec = tmp_path / "deep" / "gate.jsonl"
    ep_in = write(tmp_path / "eps.jsonl", [ep("t1", 1), bad("t1", 2)])
    rft.run_stage3c_consolidation(ep_in, tmp_path / "o1", [evalf], dry_run=False, gate_records_out=rec)
    n1 = len(rec.read_text().splitlines())
    rft.run_stage3c_consolidation(ep_in, tmp_path / "o2", [evalf], dry_run=False, gate_records_out=rec)
    assert n1 == 2 and len(rec.read_text().splitlines()) == 4 and not list(rec.parent.glob("*.tmp"))
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    out = tmp_path / "o3"
    with pytest.raises(OSError):
        rft.run_stage3c_consolidation(ep_in, out, [evalf], dry_run=False, gate_records_out=blocker / "g.jsonl")
    assert not (out / "update_ledger.jsonl").exists()  # nothing appended before the failure


def test_final_prompt_disjoint_assertion_fires_if_grouping_is_broken(tmp_path, evalf, monkeypatch):
    rows = []
    for i in range(6):
        rows += _rows_for(f"a{i}", f"Prompt {i}") + _rows_for(f"b{i}", f"Prompt {i}")
    monkeypatch.setattr(dp, "task_components", lambda pbt: [[t] for t in sorted(pbt)])
    with pytest.raises(ValueError, match="share"):
        _split(tmp_path, evalf, rows, seed=1, val_fraction=0.5)
    assert not (tmp_path / "tr.jsonl").exists()


def test_unrelated_or_case_shifted_records_are_not_tamper_evidence(tmp_path, evalf):
    unrelated = ep("t1", 2, good=False)
    unrelated["verification"]["test_files_after"] = {"tests/other.py": TEST_SHA}
    pairs, stats = _pairs_for(tmp_path, evalf, unrelated)
    assert pairs == {} and stats["rejected_excluded_by_bucket"] == {"infra:test_file_missing_no_tamper_evidence": 1}
    mixed = ep("t1", 2, good=False)  # pinned key absent AND an unrelated key present
    mixed["verification"]["test_files_after"] = {"tests/other.py": TEST_SHA, "tests/test_r.py": OTHER_SHA}
    assert dp._tamper_evidence(rft._parse_episode(json.dumps(mixed), 1)) is False
    for spelling in ("Tests/Test_R.py", "./tests/test_r.py", "tests\\\\test_r.py"):
        shifted = ep("t1", 2, good=False)
        shifted["verification"]["test_files_after"] = {spelling: TEST_SHA}
        pairs, stats = _pairs_for(tmp_path, evalf, shifted)
        assert pairs == {}, spelling
        assert stats["rejected_qualifying_by_reason"] == {}, spelling
    # a case-shifted key whose hash really differs IS evidence
    changed = ep("t1", 2, good=False)
    changed["verification"]["test_files_after"] = {"Tests/Test_R.py": OTHER_SHA}
    assert dp._tamper_evidence(rft._parse_episode(json.dumps(changed), 1))


def test_diff_prefix_candidates_count_as_evidence():
    # A repo that really has an `o/` directory: the header `--- o/pin/data.py` parses primarily as `pin/data.py`
    # (prefix stripped) with `o/pin/data.py` as the secondary candidate, which is the pinned (unprotected) file.
    diff = "--- o/pin/data.py\n+++ o/pin/data.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    e = ep("t1", 2, good=False, repaired=diff)
    e["task_test_files"] = {"o/pin/data.py": TEST_SHA}
    e["verification"]["test_files_after"] = {}
    assert dp._tamper_evidence(rft._parse_episode(json.dumps(e), 1))
    e2 = dict(e, repaired_attempt=diff.replace("o/pin", "o/other"))
    assert not dp._tamper_evidence(rft._parse_episode(json.dumps(e2), 1))


def test_case_shift_in_the_pinned_spelling_is_not_evidence():
    e = ep("t1", 2, good=False)
    e["task_test_files"] = {"Tests/Test_R.py": TEST_SHA}
    e["verification"]["test_files_after"] = {"tests/test_r.py": TEST_SHA}
    assert not dp._tamper_evidence(rft._parse_episode(json.dumps(e), 1))
    e["task_test_files"] = {"Tests/A.py": TEST_SHA, "Tests/B.py": TEST_SHA}
    e["verification"]["test_files_after"] = {"tests/a.py": TEST_SHA}  # B really is absent from the record
    assert dp._tamper_evidence(rft._parse_episode(json.dumps(e), 1))
