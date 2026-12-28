"""Wave-16C Orrery-Coder tests: 4 wired Wave-25 zero-caller AST orphans (OR-1..OR-4) under zero-mmap guard."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import math
import os
from pathlib import Path
import secrets
import struct
import sys
import threading
import time
from typing import Any

import pytest
import torch

from orrery import export_checkpoint_cpu_gguf as cpu_export
from orrery import formats, pp_transport, sparseloco, tool_protocol, v3_core
from orrery.configuration_orrery import OrreryConfig
from orrery.export_checkpoint_cpu_gguf import ScopedNoMmapGuard
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.residual_health_gate import ResidualHealthConfig, ResidualHealthGate

REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = [pytest.mark.fast, pytest.mark.cpu_model]

_MMAP_EVENTS: list[tuple[Any, ...]] = []
_LIVE_PT_OPENS: list[str] = []
_AUDIT_HOOK_INSTALLED = False


def _ensure_audit_hook() -> None:
    global _AUDIT_HOOK_INSTALLED
    if _AUDIT_HOOK_INSTALLED:
        return

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "mmap.__new__":
            _MMAP_EVENTS.append(args)
        elif event == "open" and args:
            target = str(args[0])
            norm = os.path.normcase(target)
            if "\\orreryruns\\moe\\runs\\" in norm or "/orreryruns/moe/runs/" in norm:
                _LIVE_PT_OPENS.append(target)

    sys.addaudithook(_hook)
    _AUDIT_HOOK_INSTALLED = True


@pytest.fixture(autouse=True)
def _restore_no_mmap_process_wide_flag() -> Any:
    prev = cpu_export._NO_MMAP_PROCESS_WIDE
    try:
        yield
    finally:
        cpu_export._NO_MMAP_PROCESS_WIDE = prev


@contextmanager
def _zero_mmap_zero_live_guard() -> Any:
    _ensure_audit_hook()
    m0 = len(_MMAP_EVENTS)
    p0 = len(_LIVE_PT_OPENS)
    with ScopedNoMmapGuard():
        yield
    assert len(_MMAP_EVENTS) == m0, f"Unexpected mmap events: {_MMAP_EVENTS[m0:]}"
    assert len(_LIVE_PT_OPENS) == p0, f"Unexpected live checkpoint opens: {_LIVE_PT_OPENS[p0:]}"


def _tiny_line_critic_model(*, enable_fault_noop_heads: bool = True) -> OrreryForCausalLM:
    cfg = OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["full_attention", "full_attention"],
        tie_word_embeddings=True,
        use_line_critic=True,
        use_line_critic_fault_heads=enable_fault_noop_heads,
        mental_compiler_hidden_dim=16,
    )
    torch.manual_seed(1603)
    with torch.device("cpu"):
        return OrreryForCausalLM(cfg)


@pytest.mark.fast
@pytest.mark.cpu_model
def test_or1_residual_health_gate_forward_delegates_t1_to_forward_step_with_bit_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OR-1: ResidualHealthGate.forward uses forward_step on seq_len == 1 with bit-exact parity vs multi-step."""
    with _zero_mmap_zero_live_guard():
        torch.manual_seed(20261227)
        cfg = ResidualHealthConfig(
            hidden_size=16,
            gate_rank=8,
            loop_window=4,
            loop_min_consecutive=2,
            runtime_repair=False,
        )
        gate = ResidualHealthGate(cfg)
        # Non-zero repair weights so learned repair path produces non-trivial outputs and gradients.
        with torch.no_grad():
            gate.repair_up.weight.normal_(mean=0.0, std=0.05)

        h_out = torch.randn(2, 5, 16)
        h_in = torch.randn(2, 5, 16)
        # Inject an outlier spike on step 2 and a loop repeat on steps 3..4 to exercise repair branches too.
        h_out[0, 2, 0] = 25.0
        h_out[1, 3, :] = h_out[1, 2, :]
        h_out[1, 4, :] = h_out[1, 2, :]
        surp_3d = torch.rand(2, 5, 3)

        step_calls: list[int] = []
        orig_forward_step = ResidualHealthGate.forward_step

        def spy_forward_step(self: ResidualHealthGate, *args: Any, **kwargs: Any) -> Any:
            step_calls.append(1)
            return orig_forward_step(self, *args, **kwargs)

        monkeypatch.setattr(ResidualHealthGate, "forward_step", spy_forward_step)

        for do_repair in (False, True):
            step_calls.clear()
            full_res = gate(
                h_out,
                h_in,
                surprise_norm=surp_3d,
                runtime_repair=do_repair,
                return_state=True,
                return_telemetry=True,
            )
            assert len(step_calls) == 0, "seq_len == 5 must run multi-step loop without forward_step"

            st = None
            stream_outs: list[torch.Tensor] = []
            stream_rms: list[torch.Tensor] = []
            stream_repair: list[torch.Tensor] = []
            for t in range(h_out.shape[1]):
                step_res = gate(
                    h_out[:, t : t + 1, :],
                    h_in[:, t : t + 1, :],
                    state=st,
                    surprise_norm=surp_3d[:, t : t + 1, :],
                    runtime_repair=do_repair,
                    return_state=True,
                    return_telemetry=True,
                )
                st = step_res["state"]
                stream_outs.append(step_res["output"])
                stream_rms.append(step_res["telemetry"].rms)
                stream_repair.append(step_res["telemetry"].repair_applied)

            assert len(step_calls) == 5, "Each seq_len == 1 forward() call must delegate to forward_step()"
            cat_out = torch.cat(stream_outs, dim=1)
            assert torch.equal(cat_out, full_res["output"])
            assert torch.equal(torch.cat(stream_rms, dim=1), full_res["telemetry"].rms)
            assert torch.equal(torch.cat(stream_repair, dim=1), full_res["telemetry"].repair_applied)
            assert st is not None
            assert torch.equal(st.baseline_rms, full_res["state"].baseline_rms)
            assert torch.equal(st.consec_loop, full_res["state"].consec_loop)


@pytest.mark.fast
@pytest.mark.cpu_model
def test_or2_tool_protocol_parse_action_delegates_to_formats_parse_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OR-2: tool_protocol.parse_action delegates v1 <tool_call> framing to formats.parse_tool_calls while keeping strict JSON checks."""
    with _zero_mmap_zero_live_guard():
        seen_inputs: list[str] = []
        orig_parse = formats.parse_tool_calls

        def spy_parse_tool_calls(text: str) -> list[dict[str, Any]]:
            seen_inputs.append(text)
            return orig_parse(text)

        monkeypatch.setattr(formats, "parse_tool_calls", spy_parse_tool_calls)

        rendered = formats.render_tool_call(
            "edit",
            {"path": "pkg/mod.py", "old": "a < b", "new": "literal </tool_call> <tool_call> <|im_end|>"},
        )
        parsed = tool_protocol.parse_action(rendered)
        assert len(seen_inputs) == 1
        assert parsed == {
            "tool": "edit",
            "args": {"path": "pkg/mod.py", "old": "a < b", "new": "literal </tool_call> <tool_call> <|im_end|>"},
        }

        # Pre-v1 plain JSON and fenced JSON actions continue to parse identically.
        assert tool_protocol.parse_action('{"tool": "tests", "args": {}}') == {"tool": "tests", "args": {}}
        assert tool_protocol.parse_action('```json\n{"tool": "tests", "args": {}}\n```') == {
            "tool": "tests",
            "args": {},
        }

        # Strictness invariants preserved: duplicate JSON keys, NaN/Infinity, trailing prose, multi-call, missing arguments.
        with pytest.raises(ValueError, match="Duplicate JSON key"):
            tool_protocol.parse_action(
                '<tool_call>{"name": "tests", "name": "read", "arguments": {}}</tool_call>'
            )
        with pytest.raises(ValueError, match="Nonfinite JSON number"):
            tool_protocol.parse_action(
                '<tool_call>{"name": "read", "arguments": {"x": NaN}}</tool_call>'
            )
        with pytest.raises(ValueError, match="Expected exactly one tool call"):
            tool_protocol.parse_action(
                '<tool_call>{"name": "tests", "arguments": {}}</tool_call> trailing prose'
            )
        with pytest.raises(ValueError, match="Expected exactly one tool call"):
            tool_protocol.parse_action(
                '<tool_call>{"name": "tests", "arguments": {}}</tool_call>'
                '<tool_call>{"name": "tests", "arguments": {}}</tool_call>'
            )

        # Unterminated <tool_call> with 50 KB of whitespace runs in linear O(N) time (< 50 ms, zero ReDoS).
        t0 = time.perf_counter()
        unterm = orig_parse("<tool_call>" + (" " * 50_000))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert unterm == [{"error": "unterminated <tool_call> block", "raw": ""}]
        assert elapsed_ms < 50.0, f"parse_tool_calls took {elapsed_ms:.2f} ms (>= 50 ms)"
        with pytest.raises(ValueError, match="Expected exactly one tool call"):
            tool_protocol.parse_action('<tool_call>{"name": "tests", "arguments": {}}')
        with pytest.raises(ValueError, match="Expected a tool call with a name and an arguments object"):
            tool_protocol.parse_action('<tool_call>{"name": "tests"}</tool_call>')
        with pytest.raises(ValueError, match="Expected a tool call with a name and an arguments object"):
            tool_protocol.parse_action('<tool_call>{"name": "tests", "arguments": "{}"}</tool_call>')
        with pytest.raises(ValueError, match="Expected a tool call with a name and an arguments object"):
            tool_protocol.parse_action('<tool_call>{"name": "", "arguments": {}}</tool_call>')


@pytest.mark.fast
@pytest.mark.cpu_model
def test_or3_line_execution_critic_supervision_in_orrery_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OR-3: OrreryForCausalLM.forward computes compute_line_critic_loss and delivers live gradients to pass/fault/noop heads."""
    with _zero_mmap_zero_live_guard():
        model = _tiny_line_critic_model(enable_fault_noop_heads=True)
        critic = model.mental_compiler_head
        assert isinstance(critic, v3_core.LineExecutionCritic)
        assert critic.fault_head is not None and critic.noop_head is not None

        critic_calls: list[dict[str, Any]] = []
        orig_loss_fn = v3_core.compute_line_critic_loss

        def spy_critic_loss(
            c_mod: v3_core.LineExecutionCritic,
            hidden_states: torch.Tensor,
            prompt_len: int,
            *,
            passed: float,
            fault_token_pos: int | None = None,
            is_noop: bool = False,
        ) -> torch.Tensor:
            critic_calls.append(
                {
                    "prompt_len": prompt_len,
                    "passed": passed,
                    "fault_token_pos": fault_token_pos,
                    "is_noop": is_noop,
                }
            )
            return orig_loss_fn(
                c_mod,
                hidden_states,
                prompt_len,
                passed=passed,
                fault_token_pos=fault_token_pos,
                is_noop=is_noop,
            )

        monkeypatch.setattr(v3_core, "compute_line_critic_loss", spy_critic_loss)

        input_ids = torch.tensor([[1, 12, 19, 25, 31, 42, 2], [1, 14, 22, 33, 44, 51, 2]], dtype=torch.long)
        labels = input_ids.clone()
        targets = [
            {"prompt_len": 2, "passed": 0.0, "fault_token_pos": 1, "is_noop": True},
            {"prompt_len": 3, "passed": 1.0, "is_noop": False},
        ]

        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels, line_critic_targets=targets)
        assert len(critic_calls) == 2
        assert out.loss is not None and torch.isfinite(out.loss)
        assert out.mental_compiler_loss is not None and torch.isfinite(out.mental_compiler_loss)
        assert float(out.mental_compiler_loss.item()) > 0.0

        out.loss.backward()
        for head_name, head_mod in (
            ("pass_head", critic.fc2),
            ("fault_head", critic.fault_head),
            ("noop_head", critic.noop_head),
        ):
            assert head_mod.weight.grad is not None, f"{head_name} received no gradient"
            assert torch.isfinite(head_mod.weight.grad).all(), f"{head_name} gradient non-finite"
            assert float(head_mod.weight.grad.abs().sum().item()) > 0.0, f"{head_name} gradient is zero"

        # Single-mapping broadcast + mixed None row + invalid inputs fail closed.
        model.zero_grad(set_to_none=True)
        out_single = model(
            input_ids=input_ids[:1],
            labels=labels[:1],
            line_critic_targets={"prompt_len": 2, "passed": 0.0, "is_noop": False},
        )
        assert out_single.mental_compiler_loss is not None and torch.isfinite(out_single.mental_compiler_loss)

        out_mixed = model(
            input_ids=input_ids,
            labels=labels,
            line_critic_targets=[None, {"prompt_len": 2, "passed": 1.0}],
        )
        assert out_mixed.mental_compiler_loss is not None

        with pytest.raises(ValueError, match="must match batch size"):
            model(input_ids=input_ids, labels=labels, line_critic_targets=[{"prompt_len": 2, "passed": 1.0}])

        with pytest.raises(ValueError, match="prompt_len"):
            model(input_ids=input_ids[:1], labels=labels[:1], line_critic_targets={"prompt_len": 0, "passed": 1.0})


@pytest.mark.fast
@pytest.mark.cpu_model
def test_or4_channel_allreduce_scalar_sync_global_grad_norm_and_sparseloco_hook() -> None:
    """OR-4: sync_global_grad_norm reduces norms via Channel.allreduce_scalar with IEEE-754 bit-exactness across peers."""
    with _zero_mmap_zero_live_guard():
        key = pp_transport.PreSharedKey(secrets.token_bytes(32))
        cfg = pp_transport.ChannelConfig(run_id="wave16c-grad-norm", n_streams=1, recv_timeout=10.0, send_timeout=10.0)
        holder: dict[str, Any] = {}

        def _dial(port: int) -> None:
            try:
                holder["client"] = pp_transport.connect("127.0.0.1", port, key, config=cfg, timeout=10.0)
            except BaseException as exc:  # pragma: no cover
                holder["err"] = exc

        with pp_transport.Listener("127.0.0.1", 0, socket_buffer_bytes=cfg.socket_buffer_bytes) as lst:
            t_dial = threading.Thread(target=_dial, args=(lst.port,))
            t_dial.start()
            server_ch = lst.accept(key, config=cfg, allowed_peer="127.0.0.1", timeout=10.0)
            t_dial.join()

        assert "err" not in holder
        client_ch: pp_transport.Channel = holder["client"]
        try:
            results: dict[str, float] = {}

            def _run_peer(name: str, ch: pp_transport.Channel, norm_val: float, step: int) -> None:
                results[name] = pp_transport.sync_global_grad_norm(ch, norm_val, step=step, timeout=10.0)

            # 3-4-5 right triangle check.
            ts = threading.Thread(target=_run_peer, args=("srv", server_ch, 3.0, 1))
            tc = threading.Thread(target=_run_peer, args=("cli", client_ch, 4.0, 1))
            ts.start()
            tc.start()
            ts.join()
            tc.join()
            assert results["srv"] == 5.0 and results["cli"] == 5.0
            assert struct.pack("<d", results["srv"]) == struct.pack("<d", results["cli"])

            # Irrational norms: IEEE-754 bits must be 100% identical on server and client.
            ts2 = threading.Thread(target=_run_peer, args=("srv", server_ch, 1.23456789012345, 2))
            tc2 = threading.Thread(target=_run_peer, args=("cli", client_ch, 9.87654321098765, 2))
            ts2.start()
            tc2.start()
            ts2.join()
            tc2.join()
            assert struct.pack("<d", results["srv"]) == struct.pack("<d", results["cli"])
            assert math.isclose(results["srv"], math.hypot(1.23456789012345, 9.87654321098765), rel_tol=1e-15)

            # NaN propagates identically to both peers so neither steps on a diverged microbatch.
            ts3 = threading.Thread(target=_run_peer, args=("srv", server_ch, 2.0, 3))
            tc3 = threading.Thread(target=_run_peer, args=("cli", client_ch, float("nan"), 3))
            ts3.start()
            tc3.start()
            ts3.join()
            tc3.join()
            assert math.isnan(results["srv"]) and math.isnan(results["cli"])

            with pytest.raises(ValueError, match="non-negative"):
                pp_transport.sync_global_grad_norm(server_ch, -0.5, step=4)
            with pytest.raises(ValueError, match="step"):
                pp_transport.sync_global_grad_norm(server_ch, 1.0, step=-1)
        finally:
            client_ch.close(timeout=2.0)
            server_ch.close(timeout=2.0)

        # Verify AsymmetricDiLoCoCoordinator + AsymmetricDiLoCoWorker opt-in sync_global_grad_norm hook.
        tiny_main = torch.nn.Linear(4, 2, bias=False)
        tiny_remote = torch.nn.Linear(4, 2, bias=False)
        coord = sparseloco.AsymmetricDiLoCoCoordinator(tiny_main)
        # Solo fallback when no remote worker is connected:
        assert coord.sync_global_grad_norm(2.75) == 2.75

        dl_key = pp_transport.PreSharedKey(secrets.token_bytes(32))
        dl_cfg = pp_transport.ChannelConfig(run_id="wave16c-diloco-norm", n_streams=1, recv_timeout=10.0, send_timeout=10.0)
        _host, port = coord.start_transport("127.0.0.1", 0, dl_key, allowed_peer="127.0.0.1", config=dl_cfg)
        worker = sparseloco.AsymmetricDiLoCoWorker(
            host="127.0.0.1",
            port=port,
            key=dl_key,
            worker_id="w-norm",
            config=dl_cfg,
        )
        try:
            worker.connect_and_pull(tiny_remote, timeout=10.0)
            assert coord._peer_joined.wait(timeout=5.0)
            pair_out: dict[str, float] = {}
            t_coord = threading.Thread(
                target=lambda: pair_out.__setitem__("coord", coord.sync_global_grad_norm(6.0, timeout=10.0))
            )
            t_work = threading.Thread(
                target=lambda: pair_out.__setitem__("work", worker.sync_global_grad_norm(8.0, timeout=10.0))
            )
            t_coord.start()
            t_work.start()
            t_coord.join()
            t_work.join()
            assert pair_out == {"coord": 10.0, "work": 10.0}
        finally:
            worker.close()
            coord.stop_transport()


@pytest.mark.fast
@pytest.mark.cpu_model
def test_wave25_orphans_have_production_callers_in_ast() -> None:
    """Verify all 4 Wave-25 zero-caller AST orphans now have live production call sites in orrery/*.py."""
    with _zero_mmap_zero_live_guard():
        targets = {
            ("orrery/residual_health_gate.py", "forward_step"),
            ("orrery/tool_protocol.py", "parse_tool_calls"),
            ("orrery/modeling_orrery.py", "compute_line_critic_loss"),
            ("orrery/pp_transport.py", "allreduce_scalar"),
            ("orrery/sparseloco.py", "sync_global_grad_norm"),
        }
        for rel, sym in targets:
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            call_count = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    if (isinstance(fn, ast.Name) and fn.id == sym) or (
                        isinstance(fn, ast.Attribute) and fn.attr == sym
                    ):
                        call_count += 1
            assert call_count >= 1, f"{rel}:{sym} has no AST call site in production code"

        # Also enforce LF line endings (CR == 0) across all Wave-16C touched/added files.
        touched = (
            "orrery/artifact_paths.py",
            "orrery/residual_health_gate.py",
            "orrery/tool_protocol.py",
            "orrery/modeling_orrery.py",
            "orrery/pp_transport.py",
            "orrery/sparseloco.py",
            "orrery-zero/factory/v5/build_knowledge_packs.py",
            "orrery-zero/factory/v5/sources/wikimedia_wikipedia_en.json",
            "orrery-zero/factory/v5/test_build_knowledge_packs.py",
            "tests/test_wave16c_orrery.py",
        )
        for rel_p in touched:
            raw = (REPO_ROOT / rel_p).read_bytes()
            assert b"\r" not in raw, f"CR (0x0d) byte present in {rel_p}"
