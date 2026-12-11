"""End-to-end CPU tests for all 3 layers of Orrery Update-Aware Reasoning:
  - Layer 1 & 2: Delta state propagation, mid-chat requirement updates, version drift, post-update invalidation SFT
  - Layer 3A: Fail-closed sleep-wake verified failure->repair consolidation & provenance ledger
  - Layer 3B: Step-0-lossless UpdateAwareDeltaCell (exact overwrite-without-forgetting, streaming parity,
              strict causality, surprise detection, and finite autograd)
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

from orrery.update_aware_consolidation import (
    PathRejected,
    UnparseablePatch,
    extract_diff_paths,
    FailureRepairEpisode,
    VerificationReceipt,
    consolidate_episodes,
    episode_to_training_row,
    validate_episode,
)
from orrery.update_aware_state import UpdateAwareDeltaCell, delta_rule_update_step


def _load_factory(name: str):
    path = FACTORY_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"ua_{name}", str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"ua_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_layers1_and_2_update_aware_sft_categories(tmp_path: Path) -> None:
    gen = _load_factory("generate_stage3_polish_sft")
    prep = _load_factory("prepare_stage2_annealing")
    out = tmp_path / "stage3_ua.jsonl"
    summary = gen.generate_dataset(out, scale=0.08, seed=777)

    ua_cats = {
        "delta_state_propagation",
        "midchat_requirement_update",
        "version_drift_verification",
        "post_update_invalidation",
    }
    for cat in ua_cats:
        assert summary["category_counts"].get(cat, 0) >= 30, f"Missing/low category {cat}: {summary['category_counts']}"

    ua_checked = 0
    for line in out.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["meta"]["category"] not in ua_cats:
            continue
        ua_checked += 1
        segs = prep.row_to_segments(row)
        sids = [s.special_id for s in segs if s.special_id is not None]
        assert sids.count(4) == sids.count(5)
        assert sids.count(16) == sids.count(17)
        assert sids.count(18) == sids.count(19)
        assert any(s.supervised for s in segs)
        assert any(not s.supervised for s in segs)
    assert ua_checked >= 150


_PINNED = {"tests/test_score.py": hashlib.sha256(b"def test_x():\n    assert normalize_score(1, 0) == 0.0\n").hexdigest()}


def test_layer3a_consolidation_fail_closed_gates_and_ledger(tmp_path: Path) -> None:
    prep = _load_factory("prepare_stage2_annealing")
    good_ep = FailureRepairEpisode(
        episode_id="ep_001",
        failure_class="compile_error",
        prompt="Fix division by zero in normalize_score.",
        failed_attempt="def normalize_score(x, n): return x / n",
        error_signal="ZeroDivisionError: division by zero when n == 0",
        delta_diagnosis="Guard n <= 0 before dividing and return 0.0.",
        repaired_attempt="def normalize_score(x, n): return 0.0 if n <= 0 else x / n",
        verification=VerificationReceipt(
            command="pytest tests/test_score.py -q",
            exit_code=0,
            tests_executed=4,
            tests_failed=0,
            stdout_summary="4 passed in 0.12s",
            test_files_after=dict(_PINNED),
        ),
        parent_checkpoint="stage-2-final",
        task_test_command="pytest tests/test_score.py -q",
        task_test_files=dict(_PINNED),
        task_editable_paths=["src/score.py"],
        repaired_files_after={"src/score.py": "x = 1\n"},
    )
    bad_zero_tests = FailureRepairEpisode(
        episode_id="ep_zero",
        failure_class="test_failure",
        prompt="Fix foo.",
        failed_attempt="return 1",
        error_signal="AssertionError",
        delta_diagnosis="Return 2",
        repaired_attempt="return 2",
        verification=VerificationReceipt(command="pytest -k nonexistent", exit_code=0, tests_executed=0, tests_failed=0),
    )
    bad_nonzero_exit = FailureRepairEpisode(
        episode_id="ep_rc1",
        failure_class="test_failure",
        prompt="Fix bar.",
        failed_attempt="return 1",
        error_signal="AssertionError",
        delta_diagnosis="Return 2",
        repaired_attempt="return 2",
        verification=VerificationReceipt(command="pytest tests/test_bar.py", exit_code=1, tests_executed=3, tests_failed=1),
    )
    bad_leak = FailureRepairEpisode(
        episode_id="ep_leak",
        failure_class="config",
        prompt="Load token from " + "C:" + "\\Users\\" + "alice\\secrets.env",
        failed_attempt="tok = ''",
        error_signal="AuthError",
        delta_diagnosis="Use env var",
        repaired_attempt="tok = os.environ['API_KEY']",
        verification=VerificationReceipt(command="pytest tests/test_cfg.py", exit_code=0, tests_executed=2, tests_failed=0, test_files_after=dict(_PINNED)),
        task_test_command="pytest tests/test_cfg.py",
        task_test_files=dict(_PINNED),
        task_editable_paths=["src/score.py"],
        repaired_files_after={"src/score.py": "x = 1\n"},
    )
    bad_contam = FailureRepairEpisode(
        episode_id="ep_contam",
        failure_class="test_failure",
        prompt="HELD_OUT_EVAL_SENTINEL_XYZ",
        failed_attempt="return 0",
        error_signal="AssertionError",
        delta_diagnosis="Fix",
        repaired_attempt="return 1",
        verification=VerificationReceipt(command="pytest", exit_code=0, tests_executed=1, tests_failed=0, test_files_after=dict(_PINNED)),
        task_test_command="pytest",
        task_test_files=dict(_PINNED),
        task_editable_paths=["src/score.py"],
        repaired_files_after={"src/score.py": "x = 1\n"},
    )

    assert validate_episode(good_ep) == (True, "ok")
    assert validate_episode(bad_zero_tests) == (False, "zero_tests_executed")
    assert validate_episode(bad_nonzero_exit)[0] is False
    assert validate_episode(bad_leak)[0] is False
    assert validate_episode(bad_contam, is_contaminated_fn=lambda t: "HELD_OUT_EVAL_SENTINEL" in t) == (False, "eval_contaminated")

    out_jsonl = tmp_path / "consolidated.jsonl"
    ledger = tmp_path / "update_ledger.jsonl"
    res1 = consolidate_episodes(
        [good_ep, bad_zero_tests, bad_nonzero_exit, bad_leak, bad_contam],
        out_jsonl=out_jsonl,
        ledger_path=ledger,
        is_contaminated_fn=lambda t: "HELD_OUT_EVAL_SENTINEL" in t,
    )
    assert res1["accepted"] == 1
    assert res1["rejected"] == 4
    assert res1["duplicates"] == 0

    # Verify emitted training row parses cleanly with real shard builder and masks <tool_response>
    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    parsed = prep.row_to_segments(rows[0])
    in_resp = False
    for s in parsed:
        if s.special_id == 18:
            in_resp = True
        if in_resp:
            assert not s.supervised
        if s.special_id == 19:
            in_resp = False

    # Re-running with same episode must deduplicate cleanly via ledger SHA-256
    res2 = consolidate_episodes([good_ep], out_jsonl=out_jsonl, ledger_path=ledger)
    assert res2["accepted"] == 0 and res2["duplicates"] == 1


def test_layer3b_delta_rule_exact_overwrite_without_forgetting() -> None:
    """Analytical proof: writing k_A->v1, k_B->v2, then updating k_A->v3 overwrites k_A cleanly
    while leaving orthogonal k_B intact, and surprise drops to ~0 on unchanged re-observation.
    """
    state = torch.zeros(1, 1, 4, 4, dtype=torch.float32)
    k_a = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    k_b = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    v1 = torch.tensor([[[1.0, 2.0, -1.0, 0.5]]])
    v2 = torch.tensor([[[-3.0, 0.5, 4.0, 2.0]]])
    v3 = torch.tensor([[[9.0, -4.0, 2.0, 7.0]]])
    one = torch.ones(1, 1, 1, 1)

    # 1. Write (k_A -> v1)
    state, rd_a1, s1 = delta_rule_update_step(state, k_a, v1, k_a, one, one)
    assert torch.allclose(rd_a1, v1, atol=1e-6)
    assert float(s1.item()) > 2.0

    # 2. Write orthogonal (k_B -> v2)
    state, rd_b1, s2 = delta_rule_update_step(state, k_b, v2, k_b, one, one)
    assert torch.allclose(rd_b1, v2, atol=1e-6)
    assert float(s2.item()) > 4.0

    # 3. Update (k_A -> v3): must overwrite v1 -> v3 cleanly (NOT sum v1 + v3!)
    state, rd_a_updated, s_update = delta_rule_update_step(state, k_a, v3, k_a, one, one)
    assert torch.allclose(rd_a_updated, v3, atol=1e-6)
    assert float(s_update.item()) > 8.0  # high surprise on belief update

    # 4. Orthogonal k_B must remain exact v2 (zero forgetting!)
    rd_b_after = torch.einsum("bhdk,bhk->bhd", state, k_b)
    assert torch.allclose(rd_b_after, v2, atol=1e-6)

    # 5. Re-observing unchanged (k_A -> v3) yields ~0 surprise!
    _, rd_a_repeat, s_repeat = delta_rule_update_step(state, k_a, v3, k_a, one, one)
    assert torch.allclose(rd_a_repeat, v3, atol=1e-6)
    assert float(s_repeat.item()) < 1e-6


def test_layer3b_update_aware_cell_step0_lossless_parity_causality_and_grad() -> None:
    torch.manual_seed(42)
    cell = UpdateAwareDeltaCell(hidden_size=32, num_heads=4, head_dim=8)
    x = torch.randn(2, 10, 32)

    # 1. Step-0-lossless exact identity output via ZeroInitLinear
    out0 = cell(x)
    assert torch.equal(out0, x), f"Expected exact 0.0 diff at step 0, got max={(out0 - x).abs().max().item()}"

    # Enable non-zero out_proj weights to test streaming parity, causality, and gradients
    with torch.no_grad():
        cell.out_proj.weight.normal_(std=0.05)

    # 2. Exact streaming forward_step parity with full-sequence forward
    full = cell(x, return_state=True, return_telemetry=True)
    st = None
    step_outs = []
    step_surp = []
    for t in range(x.shape[1]):
        yt, st, tel = cell.forward_step(x[:, t], st)
        step_outs.append(yt)
        step_surp.append(tel["surprise_norm"])
    stream_out = torch.stack(step_outs, dim=1)
    stream_surp = torch.stack(step_surp, dim=1)
    assert torch.allclose(full["output"], stream_out, atol=1e-5)
    assert torch.allclose(full["surprise_norm"], stream_surp, atol=1e-5)
    assert torch.allclose(full["state"].matrix, st.matrix, atol=1e-5)

    # 3. Strict causality: mutating future tokens t >= 5 causes 0.0 change on t < 5
    x_mod = x.clone()
    x_mod[:, 5:, :] += 10.0
    out_orig = cell(x)
    out_mod = cell(x_mod)
    assert torch.equal(out_orig[:, :5, :], out_mod[:, :5, :])
    assert (out_orig[:, 5:, :] - out_mod[:, 5:, :]).abs().max().item() > 1e-4

    # 4. Finite autograd across all parameters
    x_req = x.clone().requires_grad_(True)
    loss = cell(x_req).pow(2).mean()
    loss.backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()
    for name, param in cell.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"


# --- Stage 3 RFT gate hardening (task-pinned verification, allowlist, strict patches, weak tests) ---

_TEST_SRC = "def test_x():\n    assert normalize_score(1, 0) == 0.0\n"
_TEST_PATH = "tests/test_score.py"
_TEST_SHA = hashlib.sha256(_TEST_SRC.encode("utf-8")).hexdigest()
_CMD = "pytest tests/test_score.py -q"
_SRC_PATH = "src/f.py"


def _sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def _udiff(path: str, new: str = "y") -> str:
    return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-x\n+{new}\n"


def _ep(**over):  # type: ignore[no-untyped-def]
    ver = dict(command=_CMD, exit_code=0, tests_executed=2, tests_failed=0, test_files_after={_TEST_PATH: _TEST_SHA})
    ver.update(over.pop("ver", {}))
    kw = dict(
        episode_id="e", failure_class="test_failure", prompt="Fix it.",
        failed_attempt="def f(): return 1", error_signal="AssertionError", delta_diagnosis="d",
        repaired_attempt="def f(): return 2", verification=VerificationReceipt(**ver),
        task_test_command=_CMD, task_test_files={_TEST_PATH: _TEST_SHA},
        task_editable_paths=[_SRC_PATH], metadata={"language": "python"},
    )
    kw.update(over)
    if "repaired_files_after" not in kw:
        ed = kw["task_editable_paths"]
        kw["repaired_files_after"] = {ed[0]: "x = 1\n"} if isinstance(ed, list) and ed and isinstance(ed[0], str) else {}
    return FailureRepairEpisode(**kw)


def _diff_ep(diff: str, after=None, **over):  # type: ignore[no-untyped-def]
    try:
        paths = extract_diff_paths(diff)
    except ValueError:
        paths = None
    after = {p: "x = 1\n" for p in (paths or ())} if after is None else after
    return _ep(repaired_attempt=diff, repaired_files_after=after, **over)


def test_rft_gate_happy_path_and_whitespace_normalisation() -> None:
    assert validate_episode(_ep()) == (True, "ok")
    assert validate_episode(_ep(ver={"command": "  pytest   tests/test_score.py\t-q "})) == (True, "ok")
    assert validate_episode(_ep(task_test_sources={_TEST_PATH: _TEST_SRC})) == (True, "ok")
    assert validate_episode(_diff_ep(_udiff(_SRC_PATH))) == (True, "ok")


def test_rft_gate_missing_spec_rejected() -> None:
    assert validate_episode(_ep(task_test_command="")) == (False, "missing_task_test_spec")
    assert validate_episode(_ep(task_test_files={})) == (False, "missing_task_test_spec")
    assert validate_episode(_ep(task_editable_paths=[])) == (False, "missing_task_test_spec")


def test_rft_gate_bad_spec_types_and_hash_format() -> None:
    assert validate_episode(_ep(task_test_files={_TEST_PATH: None}))[1] == "bad_spec_types"
    assert validate_episode(_ep(task_test_files={_TEST_PATH: True}))[1] == "bad_spec_types"
    assert validate_episode(_ep(task_test_files=[_TEST_PATH]))[1] == "bad_spec_types"
    assert validate_episode(_ep(ver={"test_files_after": {_TEST_PATH: 0}}))[1] == "bad_spec_types"
    assert validate_episode(_ep(task_editable_paths=[1]))[1] == "bad_spec_types"
    assert validate_episode(_ep(task_editable_paths="src/f.py"))[1] == "bad_spec_types"
    for bad in ("x", _TEST_SHA.upper(), _TEST_SHA[:-1], _TEST_SHA + "0", " " + _TEST_SHA):
        assert validate_episode(_ep(task_test_files={_TEST_PATH: bad}, ver={"test_files_after": {_TEST_PATH: bad}}))[1] == f"bad_hash_format:{_TEST_PATH}"
    assert validate_episode(_ep(ver={"test_files_after": {_TEST_PATH: "zz"}}))[1] == f"bad_hash_format:{_TEST_PATH}"


def test_rft_gate_receipt_numbers_must_be_exact_ints() -> None:
    for field_name, bad in (("exit_code", "0"), ("exit_code", 0.9), ("exit_code", 0.5), ("exit_code", False), ("exit_code", None),
                            ("tests_executed", "2"), ("tests_executed", 2.0), ("tests_executed", True),
                            ("tests_failed", 0.9), ("tests_failed", "0"), ("tests_failed", False), ("tests_failed", None)):
        assert validate_episode(_ep(ver={field_name: bad})) == (False, "bad_spec_types"), (field_name, bad)
    assert validate_episode(_ep(ver={"exit_code": 1})) == (False, "nonzero_exit_code:1")
    assert validate_episode(_ep(ver={"tests_executed": 0})) == (False, "zero_tests_executed")


def test_rft_gate_path_normalisation_rejects_unsafe_and_duplicates() -> None:
    for bad in ("/etc/x.py", "C:/x/test.py", "C:\\x\\t.py", "../x.py", "a/../../x.py", "."):
        assert validate_episode(_ep(task_test_files={bad: _TEST_SHA}))[1].startswith("unsafe_path:"), bad
    dup = {_TEST_PATH: _TEST_SHA, "tests//TEST_score.py": _TEST_SHA, "Tests/test_score.py": _TEST_SHA}
    assert validate_episode(_ep(task_test_files=dup))[1].startswith("duplicate_path:")
    assert validate_episode(_ep(task_editable_paths=["../../x.py"]))[1].startswith("unsafe_path:")
    # ./ and backslash variants of a pinned path still match; a case variant is a DIFFERENT path (case-sensitive).
    assert validate_episode(_ep(task_test_files={".\\tests\\test_score.py": _TEST_SHA})) == (True, "ok")
    assert validate_episode(_ep(task_test_files={"Tests/Test_Score.py": _TEST_SHA}))[1] == "test_file_missing:Tests/Test_Score.py"


def test_rft_gate_command_not_pinned() -> None:
    assert validate_episode(_ep(ver={"command": "pytest -k nothing"})) == (False, "command_not_pinned")
    assert validate_episode(_ep(ver={"command": "true"})) == (False, "command_not_pinned")


def test_rft_gate_test_files_changed_or_missing() -> None:
    assert validate_episode(_ep(ver={"test_files_after": {_TEST_PATH: "0" * 64}})) == (False, f"test_files_changed:{_TEST_PATH}")
    assert validate_episode(_ep(ver={"test_files_after": {}})) == (False, f"test_file_missing:{_TEST_PATH}")
    assert validate_episode(_ep(ver={"test_files_after": {"other.py": _TEST_SHA}})) == (False, f"test_file_missing:{_TEST_PATH}")


def test_rft_gate_allowlist_for_diffs() -> None:
    assert validate_episode(_diff_ep(_udiff("src/other.py"))) == (False, "edits_outside_allowlist:src/other.py")
    assert validate_episode(_diff_ep(_udiff("README.md"))) == (False, "edits_outside_allowlist:README.md")
    # dot-segment variants are the same path; case variants are NOT (allowlist is case-sensitive)
    assert validate_episode(_diff_ep(_udiff("src/./f.py"))) == (True, "ok")
    assert validate_episode(_diff_ep(_udiff("SRC/f.py"))) == (False, "edits_outside_allowlist:SRC/f.py")
    assert validate_episode(_diff_ep(_udiff("src/F.py"))) == (False, "edits_outside_allowlist:src/F.py")
    # post-apply keys must equal the stripped header paths exactly (prefix ambiguity such as o/src/f.py)
    amb = "--- o/src/f.py\n+++ o/src/f.py\n@@ -1 +1 @@\n-x\n+y = 1\n"
    assert validate_episode(_ep(repaired_attempt=amb, repaired_files_after={"o/src/f.py": "y = 1\n"})) == (False, "post_apply_sources_mismatch")
    assert validate_episode(_ep(repaired_attempt=amb, repaired_files_after={_SRC_PATH: "y = 1\n"})) == (True, "ok")
    assert validate_episode(_ep(repaired_attempt=_udiff(_SRC_PATH), repaired_files_after={"SRC/f.py": "x=1"})) == (False, "post_apply_sources_mismatch")
    # a diff touching an allowlisted file plus an outside file is rejected
    two = _udiff(_SRC_PATH) + _udiff("src/g.py")
    assert validate_episode(_diff_ep(two)) == (False, "edits_outside_allowlist:src/g.py")
    assert validate_episode(_diff_ep(_udiff("../escape.py")))[1].startswith("unsafe_path:")
    assert validate_episode(_diff_ep(_udiff("/abs/x.py")))[1].startswith("unsafe_path:")


def test_rft_gate_edits_test_and_config_files_even_when_allowlisted() -> None:
    assert validate_episode(_diff_ep(_udiff(_TEST_PATH))) == (False, "edits_test_files")
    paths = ["pkg/test_a.py", "pkg/a_test.py", "tests/helper.py", "x/a_test.go", "web/a.test.ts", "spec/b.rb", "conftest.py",
             "sub/conftest_extra.py", "package.json", "Makefile", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini",
             "noxfile.py", "src/sitecustomize.py", "usercustomize.py", "x.pth", ".coveragerc", "jest.config.js",
             "vitest.config.ts", "karma.conf.js", ".mocharc.json", "Cargo.toml", "go.mod", "a/b.csproj", "CMakeLists.txt", "TESTS/x.py",
             "build.gradle", "build.gradle.kts", "settings.gradle", "pom.xml", "babel.config.js", ".github/workflows/ci.yml",
             "src/my_pytest_plugin.py", "go.sum", "MANIFEST.in", "Directory.Build.props", "Directory.Build.targets",
             "phpunit.xml.dist", ".rspec", "Rakefile", "build.rs", "tsconfig.base.json", "setup.py", ".mocharc.yml"]
    for path in paths:
        ep = _diff_ep(_udiff(path), task_editable_paths=[_SRC_PATH, path])
        assert validate_episode(ep) == (False, "edits_test_files"), path
    new_file = "--- /dev/null\n+++ b/tests/test_new.py\n@@ -0,0 +1 @@\n+assert True\n"
    assert validate_episode(_diff_ep(new_file)) == (False, "edits_test_files")
    assert validate_episode(_diff_ep(_udiff("Tests/Test_Score.py"))) == (False, "edits_test_files")
    # a pinned file that has no test-like name is still protected, case-insensitively
    pin = {"checks/verify.py": _sha("x"), _TEST_PATH: _TEST_SHA}
    kw = dict(task_test_files=pin, ver={"test_files_after": dict(pin)}, task_editable_paths=[_SRC_PATH, "checks/verify.py", "Checks/Verify.py"])
    for p in ("checks/verify.py", "Checks/Verify.py"):
        assert validate_episode(_diff_ep(_udiff(p), **kw)) == (False, "edits_test_files"), p


def test_rft_gate_strict_patch_parsing() -> None:
    # Marker lines that do not form a complete patch can never fall back to plain code.
    bad_texts = [
        "def f(:\n*** Add File: notes.txt\n",
        "x = 1\n--- a/tests/test_score.py\n+++ b/tests/test_score.py\n@@ -1 +1 @@\n-x\n+y\n",  # prose/code before diff
        "+++ b/tests/test_score.py\n",  # lone +++
        "--- a/src/f.py\n",  # lone ---
        "--- a/src/f.py\n+++ b/src/f.py\n",  # headers without hunk
        "--- a/src/f.py\n+++ b/src/f.py\n@@ -1 +1 @@\n-x\n",  # truncated hunk
        "--- a/src/f.py\n+++ b/src/f.py\n@@ -1 +1 @@\n-x\n+y\ngarbage\n",  # stray line
        "--- a/src/f.py\n+++ b/src/f.py\n@@\n-x\n+y\n",  # bare @@
        "diff --git a/src/f.py b/src/f.py\n",  # no hunk
        "*** Begin Patch\n*** Update File: src/f.py\n+x\n",  # missing End Patch
        "*** Begin Patch\n*** Update File: src/f.py\n*** End Patch\n",  # update with no hunk
        "*** Begin Patch\n*** Frobnicate File: src/f.py\n*** End Patch\n",
        "*** a/src/f.py\n--- b/src/f.py\n",  # context diff without hunk
        "@@ -1 +1 @@\n-x\n+y\n",  # hunk with no file headers
        "*" * 15 + "\n",
    ]
    for t in bad_texts:
        with pytest.raises(UnparseablePatch):
            extract_diff_paths(t)
        assert validate_episode(_ep(repaired_attempt=t, repaired_files_after={_SRC_PATH: "x=1"})) == (False, "unparseable_patch"), t
    # Plain code that merely contains a line like "rename to ..." is NOT a patch.
    assert extract_diff_paths('def f():\n    """x\nrename to tests/x\n"""\n    return 2\n') is None
    assert validate_episode(_ep(repaired_attempt='def f():\n    """x\nrename to tests/x\n"""\n    return 2\n')) == (True, "ok")
    assert extract_diff_paths("def f(): return 2") is None


def test_rft_gate_patch_formats_parse_all_touched_paths() -> None:
    ctx = ("*** a/tests/test_x.py\t2020\n--- b/tests/test_x.py\t2020\n***************\n*** 1 ****\n! x\n--- 1 ----\n! y\n")
    assert extract_diff_paths(ctx) == {"tests/test_x.py"}
    assert validate_episode(_diff_ep(ctx)) == (False, "edits_test_files")
    ap = ("*** Begin Patch\n*** Update File: src/f.py\n*** Move to: tests/test_moved.py\n@@ def f():\n-a\n+b\n*** End Patch\n")
    assert extract_diff_paths(ap) == {"src/f.py", "tests/test_moved.py"}
    assert validate_episode(_diff_ep(ap)) == (False, "edits_test_files")
    ap2 = "*** Begin Patch\n*** Update File: src/f.py\n@@\n-a\n+b\n*** Delete File: src/old.py\n*** Add File: src/new.py\n+z\n*** End Patch\n"
    assert extract_diff_paths(ap2) == {"src/f.py", "src/old.py", "src/new.py"}
    git = ("diff --git a/src/f.py b/src/g.py\nsimilarity index 90%\nrename from src/f.py\nrename to src/g.py\n--- a/src/f.py\n+++ b/src/g.py\n"
           "@@ -1,2 +1,2 @@\n ctx\n-x\n+y\n\\ No newline at end of file\n")
    assert extract_diff_paths(git) == {"src/f.py", "src/g.py"}
    assert validate_episode(_diff_ep(git)) == (False, "edits_outside_allowlist:src/g.py")
    # rename-only git entry is parsed (and its target checked) once a real hunk exists elsewhere
    assert extract_diff_paths("diff --git a/x.py b/y.py\nrename from x.py\nrename to y.py\n" + _udiff(_SRC_PATH)) == {"x.py", "y.py", _SRC_PATH}
    # removed lines that look like headers are consumed by hunk counts, not mistaken for headers
    tricky = "--- a/src/f.py\n+++ b/src/f.py\n@@ -1,2 +1,1 @@\n--- a/tests/test_score.py\n-x\n+y\n"
    assert extract_diff_paths(tricky) == {_SRC_PATH}
    with pytest.raises(PathRejected):
        extract_diff_paths("--- a/../../x\n+++ b/../../x\n@@ -1 +1 @@\n-x\n+y\n")


def test_rft_gate_python_syntax_precheck_plain_and_diff() -> None:
    assert validate_episode(_ep(repaired_attempt="def f(:\n  return")) == (False, "repaired_attempt_syntax_error")
    # language spoofing: any py-ish language string, or a .py target, triggers the check
    assert validate_episode(_ep(repaired_attempt="def f(:", metadata={"language": "Python 3"}))[1] == "repaired_attempt_syntax_error"
    assert validate_episode(_ep(repaired_attempt="def f(:", metadata={}))[1] == "repaired_attempt_syntax_error"
    # plain repairs also need post-apply sources keyed by exactly the one editable path, and they must parse
    assert validate_episode(_ep(repaired_files_after={})) == (False, "missing_post_apply_sources")
    assert validate_episode(_ep(repaired_files_after={"src/other.py": "x=1"})) == (False, "post_apply_sources_mismatch")
    assert validate_episode(_ep(repaired_files_after={_SRC_PATH: "x=1", "src/o.py": "y"})) == (False, "post_apply_sources_mismatch")
    assert validate_episode(_ep(repaired_files_after={_SRC_PATH: "def f(:\n"})) == (False, "repaired_attempt_syntax_error")
    # non-Python target and language skip the parse
    assert validate_episode(_ep(repaired_attempt="fn f( {", metadata={"language": "rust"}, task_editable_paths=["src/lib.rs"])) == (True, "ok")
    # diffs: need post-apply sources, keyed exactly by the touched set, each .py file must parse
    assert validate_episode(_ep(repaired_attempt=_udiff(_SRC_PATH), repaired_files_after={})) == (False, "missing_post_apply_sources")
    assert validate_episode(_diff_ep(_udiff(_SRC_PATH), after={"src/other.py": "x=1"})) == (False, "post_apply_sources_mismatch")
    assert validate_episode(_diff_ep(_udiff(_SRC_PATH), after={_SRC_PATH: "def f(:\n"})) == (False, "repaired_attempt_syntax_error")
    assert validate_episode(_diff_ep(_udiff(_SRC_PATH), after={_SRC_PATH: "-" * 300000 + "1"}))[1] == "repaired_attempt_unparseable"
    assert validate_episode(_diff_ep(_udiff(_SRC_PATH), after={_SRC_PATH: "x\x00y"}))[1] in ("repaired_attempt_unparseable", "repaired_attempt_syntax_error")


def test_rft_gate_parser_blowups_and_size_caps_reject() -> None:
    deep = "x = " + "-" * 300000 + "1\n"
    assert validate_episode(_ep(repaired_attempt=deep)) == (False, "repaired_attempt_unparseable")
    assert validate_episode(_ep(repaired_attempt="x = 1\n" + "#" * (512 * 1024 + 1))) == (False, "repaired_attempt_too_large")
    big = "#" * (512 * 1024 + 1)
    assert validate_episode(_ep(task_test_sources={_TEST_PATH: big})) == (False, "source_too_large")
    assert validate_episode(_diff_ep(_udiff(_SRC_PATH), after={_SRC_PATH: big})) == (False, "source_too_large")
    assert validate_episode(_ep(repaired_files_after={_SRC_PATH: big})) == (False, "source_too_large")
    assert validate_episode(_ep(repaired_attempt="x = 1\n" + "#" * (512 * 1024 - 100))) == (True, "ok")


def _weak_ep(src: str, **over):  # type: ignore[no-untyped-def]
    sha = _sha(src)
    return _ep(task_test_files={_TEST_PATH: sha}, task_test_sources={_TEST_PATH: src}, ver={"test_files_after": {_TEST_PATH: sha}}, **over)


def test_rft_gate_weak_tests_when_sources_supplied() -> None:
    weak = ["assert True", "assert 1", "pass", "x = 1\n    assert x == x", "assert 1 == 1", "assert not False", "assert [1]",
            "assert (1, 2)", "assert f() or True", "assert 2 > 1", "assert 'a'", "assert not 0", "self.assertTrue(True)",
            "self.assertEqual(1, 1)", "self.assertIn('a', 'abc')", "assert 1 if f() else 1", "assert isinstance(1, int)",
            "assert len([]) == 0", "assert {} == {}", "assert 'a' in 'abc'", "assert None is None", "assert_ok()", "x.raises()",
            "pytest.raises(ValueError)", "assert True and True"]
    for body in weak:
        assert validate_episode(_weak_ep(f"def test_a():\n    {body}\n")) == (False, "weak_test_assertions"), body
    assert validate_episode(_weak_ep("def test_a(:\n"))[1] == "weak_test_assertions"
    for body in ("assert f() == 2", "mock.assert_called_once_with(1)", "np.testing.assert_allclose(a, b)", "self.assertEqual(f(), 2)",
                 "assert f() or g()", "assert f() and True", "self.assertEqual(f(), 1)", "mock.assert_called_once_with(1)"):
        assert validate_episode(_weak_ep(f"def test_a():\n    {body}\n")) == (True, "ok"), body
    good = "import pytest\ndef test_a():\n    with pytest.raises(ValueError):\n        int('x')\n"
    assert validate_episode(_weak_ep(good)) == (True, "ok")
    # supplied text that does not match the pinned hash is rejected
    assert validate_episode(_ep(task_test_sources={_TEST_PATH: "assert True\n"}))[1] == f"test_source_hash_mismatch:{_TEST_PATH}"


def test_rft_gate_weak_tests_are_checked_per_file_and_sources_must_be_pinned() -> None:
    weak = "def test_a():\n    assert True\n"
    strong = "def test_b():\n    assert g() == 3\n"
    files = {"tests/test_w.py": _sha(weak), "tests/test_s.py": _sha(strong)}
    kw = dict(task_test_files=files, ver={"test_files_after": dict(files)})
    # weak file hidden next to a strong one
    assert validate_episode(_ep(task_test_sources={"tests/test_w.py": weak, "tests/test_s.py": strong}, **kw)) == (False, "weak_test_assertions")
    # a pinned .py file with no supplied source while sources are given
    assert validate_episode(_ep(task_test_sources={"tests/test_s.py": strong}, **kw)) == (False, "missing_test_source:tests/test_w.py")
    # strong source for an unpinned path cannot satisfy the check
    wk = {"tests/test_w.py": _sha(weak)}
    ep = _ep(task_test_files=wk, ver={"test_files_after": dict(wk)}, task_test_sources={"tests/test_w.py": weak, "other/test_y.py": strong})
    assert validate_episode(ep) == (False, "unpinned_test_source:other/test_y.py")
    ep = _ep(task_test_files=wk, ver={"test_files_after": dict(wk)}, task_test_sources={"x/test_q.py": strong})
    assert validate_episode(ep) == (False, "unpinned_test_source:x/test_q.py")
    both = {"tests/test_s.py": _sha(strong), "tests/test_s2.py": _sha(strong)}
    ep = _ep(task_test_files=both, ver={"test_files_after": dict(both)}, task_test_sources={"tests/test_s.py": strong, "tests/test_s2.py": strong})
    assert validate_episode(ep) == (True, "ok")


def test_rft_gate_weak_tests_per_function_and_name_scoping() -> None:
    # one strong test does not cover a weak sibling (functions and methods)
    assert validate_episode(_weak_ep(_TEST_SRC + "def test_b():\n    assert True\n")) == (False, "weak_test_assertions")
    cls = "class T:\n    def test_a(self):\n        self.assertEqual(f(), 1)\n    def test_b(self):\n        self.assertTrue(True)\n"
    assert validate_episode(_weak_ep(cls)) == (False, "weak_test_assertions")
    assert validate_episode(_weak_ep(_TEST_SRC + "def test_b():\n    assert g() == 3\n")) == (True, "ok")
    assert validate_episode(_weak_ep("def helper():\n    assert f() == 1\n")) == (False, "weak_test_assertions")  # no test functions
    # fixture-only conftest / __init__.py pinned files are not subject to the heuristic (and need no source)
    extra = {"tests/__init__.py": "", "tests/conftest.py": "import pytest\n@pytest.fixture\ndef x():\n    return 1\n"}
    files = {_TEST_PATH: _TEST_SHA, **{k: _sha(v) for k, v in extra.items()}}
    ep = _ep(task_test_files=files, ver={"test_files_after": dict(files)}, task_test_sources={_TEST_PATH: _TEST_SRC, **extra})
    assert validate_episode(ep) == (True, "ok")
    ep = _ep(task_test_files=files, ver={"test_files_after": dict(files)}, task_test_sources={_TEST_PATH: _TEST_SRC})
    assert validate_episode(ep) == (True, "ok")
    # pytest.raises only counts as a context manager or callable form
    ctx = "import pytest\ndef test_a():\n    with pytest.raises(ValueError):\n        f()\n"
    assert validate_episode(_weak_ep(ctx)) == (True, "ok")
    assert validate_episode(_weak_ep("import pytest\ndef test_a():\n    pytest.raises(ValueError, f)\n")) == (True, "ok")


def test_rft_gate_plain_repair_target_must_clear_denylist() -> None:
    plain = "import os\n"
    for editable, lang in ((["conftest.py"], "python"), (["tests/helpers.py"], "python"), ([_TEST_PATH], "python"),
                           (["pyproject.toml"], "toml"), (["src/sitecustomize.py"], "python"), (["package.json"], "json")):
        ep = _ep(repaired_attempt=plain, task_editable_paths=editable, metadata={"language": lang})
        assert validate_episode(ep) == (False, "edits_test_files"), editable
    ep = _ep(repaired_attempt=plain, task_editable_paths=[_SRC_PATH, "tests/helper.py"])
    assert validate_episode(ep) == (False, "plain_repair_needs_single_target")
    assert validate_episode(_ep(repaired_attempt=plain, task_editable_paths=[_SRC_PATH, _SRC_PATH]))[1] == "plain_repair_needs_single_target"
    assert validate_episode(_ep(repaired_attempt=plain)) == (True, "ok")


def test_rft_gate_indented_markers_are_never_plain_code() -> None:
    go_space = " --- a/tests/new_test.go\n +++ b/tests/new_test.go\n @@ -0,0 +1 @@\n +package tests\n"
    go_tab = "\t--- a/conftest.py\n\t+++ b/conftest.py\n\t@@ -0,0 +1 @@\n\t+import os\n"
    hidden = 'def f():\n    return 2\nX = """\n --- /dev/null\n +++ b/conftest.py\n @@ -0,0 +1 @@\n +import os\n"""\n'
    bare = " --- a/tests/x.py\n +++ b/tests/x.py\n @@ -1 +1 @@\n -x\n +y\n"
    star = "x = 1\n  *** Begin Patch\n"
    for t, kw in ((go_space, dict(metadata={"language": "go"}, task_editable_paths=["src/f.go"])),
                  (go_tab, dict(metadata={"language": "go"}, task_editable_paths=["src/f.go"])),
                  (hidden, {}), (bare, {}), (star, {})):
        with pytest.raises(UnparseablePatch):
            extract_diff_paths(t)
        assert validate_episode(_ep(repaired_attempt=t, **kw)) == (False, "unparseable_patch"), t
    # lone CR / exotic separators cannot hide a header inside a hunk line
    cr = "--- a/src/f.py\n+++ b/src/f.py\n@@ -1 +1 @@\n-x\n+y = 1\r--- a/tests/test_score.py\n"
    with pytest.raises(UnparseablePatch):
        extract_diff_paths(cr)
    assert validate_episode(_ep(repaired_attempt=cr, repaired_files_after={_SRC_PATH: "y = 1\n"})) == (False, "unparseable_patch")
    assert validate_episode(_ep(repaired_attempt="x = 1\u2028--- a/tests/t.py\n")) == (False, "unparseable_patch")
    assert validate_episode(_ep(repaired_attempt="x = 1\r\ny = 2\r\n")) == (True, "ok")
    # un-marked indentation is still fine
    assert validate_episode(_ep(repaired_attempt="def f():\n    return -1\n")) == (True, "ok")


def test_rft_training_row_does_not_leak_hashes() -> None:
    ep = _diff_ep(_udiff(_SRC_PATH), task_test_sources={_TEST_PATH: _TEST_SRC})
    blob = json.dumps(episode_to_training_row(ep), ensure_ascii=False)
    assert _TEST_SHA not in blob
    for needle in ("task_test", "test_files_after", "task_editable", "repaired_files_after"):
        assert needle not in blob, needle


def test_rft_consolidate_survives_pathological_episode(tmp_path: Path) -> None:
    ok1 = _ep(episode_id="ok1", prompt="Fix one.", repaired_attempt="def f(): return 2")
    bad = _ep(episode_id="bad", prompt="Fix two.", repaired_attempt="x = " + "-" * 300000 + "1\n")
    nul = _ep(episode_id="nul", prompt="Fix three.", repaired_attempt="x = 1\x00")
    ok2 = _ep(episode_id="ok2", prompt="Fix four.", repaired_attempt="def f(): return 3")
    res = consolidate_episodes([ok1, bad, nul, ok2], out_jsonl=tmp_path / "o.jsonl", ledger_path=tmp_path / "l.jsonl")
    assert res["accepted"] == 2 and res["rejected"] == 2
    assert res["rejection_reasons"].get("repaired_attempt_unparseable", 0) >= 1

    # even an unexpected validator exception rejects the episode instead of aborting the batch
    def flaky(text: str) -> bool:
        if "Fix five." in text:
            raise RuntimeError("boom")
        return False

    eps = [_ep(episode_id="e5", prompt="Fix five."), _ep(episode_id="e6", prompt="Fix six.", repaired_attempt="def f(): return 4")]
    res2 = consolidate_episodes(eps, out_jsonl=tmp_path / "o2.jsonl", ledger_path=tmp_path / "l2.jsonl", is_contaminated_fn=flaky)
    assert res2["accepted"] == 1 and res2["rejection_reasons"] == {"validator_exception:RuntimeError": 1}
