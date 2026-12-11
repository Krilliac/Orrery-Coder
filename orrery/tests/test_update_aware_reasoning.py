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

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTORY_DIR = REPO_ROOT / "orrery-zero" / "factory"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

from orrery.update_aware_consolidation import (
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


# --- Stage 3 RFT gate hardening (task-pinned verification, test-file edits, parse, weak tests) ---

_TEST_SRC = "def test_x():\n    assert normalize_score(1, 0) == 0.0\n"
_TEST_PATH = "tests/test_score.py"
_TEST_SHA = hashlib.sha256(_TEST_SRC.encode("utf-8")).hexdigest()
_CMD = "pytest tests/test_score.py -q"


def _ep(**over):  # type: ignore[no-untyped-def]
    ver = dict(command=_CMD, exit_code=0, tests_executed=2, tests_failed=0, test_files_after={_TEST_PATH: _TEST_SHA})
    ver.update(over.pop("ver", {}))
    kw = dict(
        episode_id="e", failure_class="test_failure", prompt="Fix it.",
        failed_attempt="def f(): return 1", error_signal="AssertionError", delta_diagnosis="d",
        repaired_attempt="def f(): return 2", verification=VerificationReceipt(**ver),
        task_test_command=_CMD, task_test_files={_TEST_PATH: _TEST_SHA},
        metadata={"language": "python"},
    )
    kw.update(over)
    return FailureRepairEpisode(**kw)


def test_rft_gate_happy_path_and_whitespace_normalisation() -> None:
    assert validate_episode(_ep()) == (True, "ok")
    assert validate_episode(_ep(ver={"command": "  pytest   tests/test_score.py\t-q "})) == (True, "ok")
    assert validate_episode(_ep(task_test_sources={_TEST_PATH: _TEST_SRC})) == (True, "ok")


def test_rft_gate_missing_spec_rejected() -> None:
    assert validate_episode(_ep(task_test_command="")) == (False, "missing_task_test_spec")
    assert validate_episode(_ep(task_test_files={})) == (False, "missing_task_test_spec")
    assert validate_episode(_ep(task_test_files={_TEST_PATH: ""})) == (False, "missing_task_test_spec")


def test_rft_gate_command_not_pinned() -> None:
    assert validate_episode(_ep(ver={"command": "pytest -k nothing"})) == (False, "command_not_pinned")
    assert validate_episode(_ep(ver={"command": "true"})) == (False, "command_not_pinned")


def test_rft_gate_test_files_changed_or_missing() -> None:
    assert validate_episode(_ep(ver={"test_files_after": {_TEST_PATH: "0" * 64}})) == (False, f"test_files_changed:{_TEST_PATH}")
    assert validate_episode(_ep(ver={"test_files_after": {}})) == (False, f"test_file_missing:{_TEST_PATH}")
    assert validate_episode(_ep(ver={"test_files_after": {"other.py": _TEST_SHA}})) == (False, f"test_file_missing:{_TEST_PATH}")


def test_rft_gate_edits_test_files_in_diffs_only() -> None:
    diff_src = "diff --git a/src/f.py b/src/f.py\n--- a/src/f.py\n+++ b/src/f.py\n@@ -1 +1 @@\n-x\n+y\n"
    assert validate_episode(_ep(repaired_attempt=diff_src)) == (True, "ok")
    diff_pinned = "--- a/tests/test_score.py\n+++ b/tests/test_score.py\n@@ -1 +1 @@\n-x\n+pass\n"
    assert validate_episode(_ep(repaired_attempt=diff_pinned)) == (False, "edits_test_files")
    for path in ("pkg/test_a.py", "pkg/a_test.py", "tests/helper.py", "x/a_test.go", "web/a.test.ts", "spec/b.rb", "conftest.py"):
        d = f"diff --git a/src/f.py b/src/f.py\n--- a/src/f.py\n+++ b/src/f.py\n@@\n+1\ndiff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@\n+1\n"
        assert validate_episode(_ep(repaired_attempt=d)) == (False, "edits_test_files"), path
    new_file = "--- /dev/null\n+++ b/tests/test_new.py\n@@\n+assert True\n"
    assert validate_episode(_ep(repaired_attempt=new_file)) == (False, "edits_test_files")
    patch = "*** Begin Patch\n*** Update File: tests/test_score.py\n@@\n-a\n+b\n*** End Patch\n"
    assert validate_episode(_ep(repaired_attempt=patch)) == (False, "edits_test_files")
    assert extract_diff_paths("def f(): return 2") is None


def test_rft_gate_python_syntax_precheck() -> None:
    assert validate_episode(_ep(repaired_attempt="def f(:\n  return")) == (False, "repaired_attempt_syntax_error")
    # Non-Python languages skip the parse check.
    assert validate_episode(_ep(repaired_attempt="fn f( {", metadata={"language": "rust"})) == (True, "ok")


def test_rft_gate_weak_tests_when_sources_supplied() -> None:
    for weak in ("def test_a():\n    assert True\n", "def test_a():\n    assert 1\n", "def test_a():\n    pass\n",
                 "def test_a():\n    x = 1\n    assert x == x\n"):
        sha = hashlib.sha256(weak.encode("utf-8")).hexdigest()
        ep = _ep(task_test_files={_TEST_PATH: sha}, task_test_sources={_TEST_PATH: weak}, ver={"test_files_after": {_TEST_PATH: sha}})
        assert validate_episode(ep) == (False, "weak_test_assertions"), weak
    good = "import pytest\ndef test_a():\n    with pytest.raises(ValueError):\n        int('x')\n"
    sha = hashlib.sha256(good.encode("utf-8")).hexdigest()
    ep = _ep(task_test_files={_TEST_PATH: sha}, task_test_sources={_TEST_PATH: good}, ver={"test_files_after": {_TEST_PATH: sha}})
    assert validate_episode(ep) == (True, "ok")
    # Supplied text that does not match the pinned hash is rejected.
    assert validate_episode(_ep(task_test_sources={_TEST_PATH: "assert True\n"}))[1] == f"test_source_hash_mismatch:{_TEST_PATH}"


def test_rft_training_row_does_not_leak_hashes() -> None:
    ep = _ep(task_test_sources={_TEST_PATH: _TEST_SRC})
    blob = json.dumps(episode_to_training_row(ep), ensure_ascii=False)
    assert _TEST_SHA not in blob
    assert "task_test" not in blob and "test_files_after" not in blob
