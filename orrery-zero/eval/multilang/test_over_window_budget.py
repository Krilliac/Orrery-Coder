"""F07: strict output/context budgeting (no >=8-token floor) and explicit over-window reporting; CPU, no model."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import executors as ex  # noqa: E402
import run_e1_harness as H  # noqa: E402
import run_multilang_eval as rme  # noqa: E402

CTX = 2048


@pytest.mark.parametrize("remaining,requested,expected", [
    (0, 96, 0), (-5, 96, 0), (1, 96, 1), (7, 96, 7), (8, 96, 8), (9, 96, 9), (100, 96, 96), (100_000, 96, 96),
    (50, 1, 1), (1, 1, 1), (7, 3, 3), (1000, 1, 1)])
def test_plan_new_tokens_never_exceeds_remaining_or_requested(remaining, requested, expected):
    got = H.plan_new_tokens(CTX, CTX - remaining, requested)
    assert got == expected
    assert got <= max(remaining, 0) and got <= requested


def test_plan_new_tokens_rejects_nonpositive_request():
    with pytest.raises(ValueError):
        H.plan_new_tokens(CTX, 10, 0)


class _Tok:
    pad_token_id = 0
    eos_token_id = None

    def decode(self, ids, skip_special_tokens=True):
        return "x" * len(ids)


class _Model:
    """Records the max_new_tokens it is asked for; emits exactly that many tokens."""

    def __init__(self, ctx):
        self.config = SimpleNamespace(max_position_embeddings=ctx)
        self.calls = []

    def generate(self, *, input_ids, max_new_tokens, **kw):
        import torch
        self.calls.append(int(max_new_tokens))
        return torch.cat([input_ids, torch.ones((1, int(max_new_tokens)), dtype=torch.long)], dim=1)


def _gen(monkeypatch, ctx, plen, **args):
    import torch

    model = _Model(ctx)
    tok = _Tok()
    monkeypatch.setattr(H, "generation_inputs",
                        lambda *a, **k: (torch.zeros((1, plen), dtype=torch.long), torch.ones((1, plen), dtype=torch.long)))
    monkeypatch.setattr(H, "load_eval_model_and_tokenizer", lambda *a, **k: (model, tok, {"source_kind": "stub"}))
    monkeypatch.setattr(H, "resolve_device", lambda s: torch.device("cpu"))
    monkeypatch.setattr(H, "resolve_dtype", lambda s, d: torch.float32)
    base = dict(checkpoint="stub", tokenizer_dir=None, data_manifest=None, temperature=0.0, top_p=0.95, n_samples=1,
                seed=1, max_new_tokens=96, sample_batch=1, device="cpu", dtype="float32", trust_remote_code=False,
                local_files_only=True, context_window=None)
    base.update(args)
    gen, _ = rme.build_generator(SimpleNamespace(**base))
    return model, gen


@pytest.mark.parametrize("plen,requested,expect_calls", [
    (2047, 96, [1]), (2041, 96, [7]), (2040, 96, [8]), (100, 1, [1]), (100, 96, [96])])
def test_hf_generator_uses_strict_budget(monkeypatch, plen, requested, expect_calls):
    model, gen = _gen(monkeypatch, CTX, plen, max_new_tokens=requested)
    out = gen("p", [], 0)
    assert model.calls == expect_calls
    assert out == ["x" * expect_calls[0]]


def test_hf_generator_does_not_generate_when_prompt_fills_the_window(monkeypatch):
    for plen in (2048, 2049):
        model, gen = _gen(monkeypatch, CTX, plen, n_samples=2, temperature=0.7)
        out = gen("p", [], 0)
        assert model.calls == []
        assert out == [rme.OVER_WINDOW, rme.OVER_WINDOW]


def test_explicit_context_window_caps_the_model_context(monkeypatch):
    model, gen = _gen(monkeypatch, CTX, 90, context_window=100)
    gen("p", [], 0)
    assert model.calls == [10]


def test_over_window_is_reported_and_is_a_pass_at_1_failure(monkeypatch):
    class Run:
        def __init__(self, ok):
            self.ok = ok

    problems = [{"name": "a", "prompt": "pa", "tests": "t"}, {"name": "b", "prompt": "pb", "tests": "t"},
                {"name": "c", "prompt": "pc", "tests": "t"}]
    tool = SimpleNamespace(available=True, version="stub")
    monkeypatch.setattr(ex, "execution_toolchains", lambda **k: {"sh": tool})
    monkeypatch.setattr(rme, "resolve_target", lambda t: ("sh", "sh", None, None))
    ran = []

    def fake_run(lang, program, **kw):
        ran.append(program)
        return ex.ExecResult(True, ex.STATUS_PASS, "", "", 0.0)

    monkeypatch.setattr(ex, "run_program", fake_run)
    monkeypatch.setattr(rme, "load_problems", lambda p: list(problems))
    monkeypatch.setattr(rme, "dataset_provenance", lambda *a, **k: ({"path": "x", "sha256": "0"}, None))
    monkeypatch.setattr(rme, "assemble_program", lambda p, c: p["name"] + c)
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "sh.jsonl").write_text("{}\n", encoding="utf-8")

    def comps(p, i):
        return [rme.OVER_WINDOW] if p["name"] == "b" else ["ok"]

    e = rme.evaluate_language("sh", data_dir=d, limit=None, n=1, tool_timeout=1, compile_timeout=1, workers=1,
                              completions_for=comps, only_names=None, ks=(1,), dump=None)
    assert ran == ["aok", "cok"]  # the over-window sample is never executed
    assert e["counts"]["over_window"] == 1 and e["counts"]["pass"] == 2
    assert e["over_window"]["names"] == ["b"] and e["over_window"]["problems"] == 1
    assert "failure" in e["over_window"]["denominator"]
    assert e["pass_at_1"] == pytest.approx(2 / 3)  # b stays in the denominator as a failure
    assert e["status"] == "ok"


def test_e1_harness_reports_over_window_and_does_not_generate(monkeypatch):
    import torch

    model = _Model(64)
    monkeypatch.setattr(H, "generation_inputs",
                        lambda *a, **k: (torch.zeros((1, 64), dtype=torch.long), torch.ones((1, 64), dtype=torch.long)))
    out = H._generate_completions(model, _Tok(), "p", device=torch.device("cpu"), max_new_tokens=16, do_sample=False,
                                  n_samples=1, temperature=0.0, top_p=1.0, gen_batch_size=1, seed=0)
    assert model.calls == [] and out.over_window is True and list(out) == [None]
    monkeypatch.setattr(H, "generation_inputs",
                        lambda *a, **k: (torch.zeros((1, 60), dtype=torch.long), torch.ones((1, 60), dtype=torch.long)))
    out = H._generate_completions(model, _Tok(), "p", device=torch.device("cpu"), max_new_tokens=16, do_sample=False,
                                  n_samples=1, temperature=0.0, top_p=1.0, gen_batch_size=1, seed=0)
    assert model.calls == [4] and out.over_window is False


def test_completion_cache_round_trips_the_over_window_placeholder(tmp_path):
    path = tmp_path / "c.jsonl"
    ctx = {"budget": rme.BUDGET_POLICY}
    c = rme.CompletionCache(path, ctx)
    prob = {"name": "a", "prompt": "p"}
    c.put("sh", prob, [rme.OVER_WINDOW, "text"])
    assert rme.CompletionCache(path, ctx).get("sh", prob) == [None, "text"]


def test_cache_key_carries_the_budget_policy_so_floor_era_caches_are_not_reused(tmp_path):
    prob = {"name": "a", "prompt": "p"}
    old = rme.CompletionCache(None, {"seed": 1})
    new = rme.CompletionCache(None, {"seed": 1, "budget": rme.BUDGET_POLICY})
    assert old.key("sh", prob) != new.key("sh", prob) and rme.BUDGET_POLICY == "strict-v1"


def test_max_new_tokens_below_one_is_rejected():
    with pytest.raises(SystemExit):
        rme.parse_args(["--max-new-tokens", "0"])
    assert rme.parse_args(["--max-new-tokens", "1"]).max_new_tokens == 1


def _tasks():
    return [{"id": "T/over", "benchmark": "humaneval", "prompt": "over", "tests": "t", "imports": []},
            {"id": "T/ok", "benchmark": "humaneval", "prompt": "ok", "tests": "t", "imports": []}]


def test_e1_benchmark_accounts_for_over_window_in_greedy_and_sampling(monkeypatch):
    import torch

    def fake_generate(model, tok, prompt, **kw):
        n = kw["n_samples"]
        if prompt == "over":
            out = H.Completions([None] * n)
            out.over_window = True
            return out
        return H.Completions(["pass"] * n)

    executed = []

    class Pool:
        def check_batch(self, items):
            executed.extend(src for src, _t, _i in items)
            return [{"passed": True} for _ in items]

    monkeypatch.setattr(H, "_generate_completions", fake_generate)
    monkeypatch.setattr(H, "assemble_candidate_source", lambda task, c, **k: f"{task['id']}:{c}")
    sink = []
    res = H.evaluate_code_benchmark(object(), object(), _tasks(), Pool(), device=torch.device("cpu"), n_samples=2,
                                    temperature=0.5, sample_sink=sink)
    assert all("T/over" not in src for src in executed)  # the prompt-only candidate is never executed
    assert res["over_window"]["greedy_task_ids"] == ["T/over"] and "failure" in res["over_window"]["denominator"]
    assert res["sampling"]["over_window_task_ids"] == ["T/over"]
    assert res["sampling"]["pass_at_1_unbiased"] == pytest.approx(0.5)  # over-window task stays in the denominator
    assert res["sampling"]["raw_candidates_total"] == 2
    over = [r for r in sink if r["task_id"] == "T/over"]
    assert over and all(r["over_window"] is True and r["pass"] is False and r["completion"] is None for r in over)
    assert all(r["over_window"] is False for r in sink if r["task_id"] == "T/ok")


def test_quant_gate_consumers_treat_over_window_as_a_failure():
    import quant_release_gate as Q

    gen = lambda prompt, stops, i, *, path="": [rme.OVER_WINDOW]  # noqa: E731
    items = [{"prompt": "1+1=", "answer": "2", "id": "x", "kind": "k"}]
    assert Q.arithmetic_results(gen, items) == {"x": False}
