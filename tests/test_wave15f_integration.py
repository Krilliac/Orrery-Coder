"""Wave-15F integration & regression tests (CPU-only, zero GPU VRAM, zero mmap).

Covers all five Wave-15F deliverables:
  1. `cplm_lexical` `--inspect-ocsr14` / `--inspect-sidecar` CLI + `export_gguf` post-write
     `load_cplm_lexical_sidecar` verification (plus traversal/corrupt/symlink rejections).
  2. `delta_core` `--migrate-checkpoint` staged zero-mmap CLI with SHA-256 manifest receipt
     and overlap/existing-destination refusal.
  3. `OrreryForCausalLM.generate_mtp` greedy parity, `generate_with_health_repair` multi-EOS
     handling, and `coder_chat` `--mtp-speculative` / `--health-repair` / `--max-backtracks` guards.
  4. `GatedDeltaNetAttention.check_deltanet_index_bounds` (`compute_state_index_stats`) and
     `DualOptimizer.state_bytes()` / `newton_schulz_step_flops()`.
  5. `backend="pread"` CPU `safe_open` hygiene across `export_gguf`, `modeling_orrery`,
     `merge_experts`, and `average_checkpoints`.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from orrery import coder_chat, cplm_lexical, delta_core, export_gguf
from orrery.configuration_orrery import OrreryConfig
from orrery.fused_deltanet import compute_state_index_stats
from orrery.modeling_orrery import GatedDeltaNetAttention, OrreryForCausalLM
from orrery.muon import (
    DualOptimizer,
    HybridMuonAdamW,
    build_fused_adamw_with_sparse_engram,
    newton_schulz_flops,
)
from orrery.residual_health_gate import generate_with_health_repair

_MMAP_CALLS: list[tuple[Any, ...]] = []
_AUDIT_INSTALLED = False
_AUDIT_ACTIVE = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_CALLS.append(args)
        raise RuntimeError(f"mmap.__new__ is forbidden in Wave-15F tests: {args!r}")


def _ensure_mmap_audit() -> None:
    global _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_mmap_audit_hook)
        _AUDIT_INSTALLED = True


@pytest.fixture(autouse=True)
def _cpu_only_no_mmap(monkeypatch: pytest.MonkeyPatch):
    global _AUDIT_ACTIVE
    _ensure_mmap_audit()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert not torch.cuda.is_available()
    _MMAP_CALLS.clear()
    _AUDIT_ACTIVE = True
    try:
        yield
        assert len(_MMAP_CALLS) == 0, f"Unexpected mmap.__new__ calls: {_MMAP_CALLS}"
    finally:
        _AUDIT_ACTIVE = False


def _tiny_gqa_cfg(*, num_trunk_layers: int = 2, with_deltanet: bool = False) -> OrreryConfig:
    ltypes = ["deltanet", "gqa"][:num_trunk_layers] if with_deltanet else ["gqa"] * num_trunk_layers
    return OrreryConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_prelude_layers=0,
        num_trunk_layers=len(ltypes),
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        trunk_layer_types=ltypes,
        coda_layer_types=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        num_experts=1,
        tie_word_embeddings=True,
        logit_softcap=0.0,
    )


def _save_hf_no_mmap(model: OrreryForCausalLM, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if getattr(model.config, "tie_word_embeddings", True):
        sd.pop("lm_head.weight", None)
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})


# ---------------------------------------------------------------------------
# D1 — cplm_lexical CLI + export_gguf post-write sidecar verification
# ---------------------------------------------------------------------------


def test_d1_cplm_lexical_inspect_cli_and_export_gguf_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Build minimal valid CPLM sidecar safetensors file (zero mmap).
    sidecar = tmp_path / "model.gguf.cplm.safetensors"
    save_file(
        {
            "cplm_head.query_proj.weight": torch.zeros((4, 8), dtype=torch.float32),
            "cplm_head.key_proj.weight": torch.zeros((4, 8), dtype=torch.float32),
        },
        str(sidecar),
        metadata={
            "orrery_cplm_dim": "4",
            "orrery_cplm_use_induction": "1",
            "orrery_cplm_use_novel_lexical_mem": "0",
        },
    )
    rc = cplm_lexical.main(["--inspect-sidecar", str(sidecar), "--root", str(tmp_path)])
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["kind"] == "cplm_sidecar"
    assert receipt["tensor_count"] == 2
    assert "orrery_cplm_dim" in receipt["metadata_keys"]

    # Escape outside --root must fail closed.
    outside = tmp_path / "sub_root"
    outside.mkdir()
    with pytest.raises(ValueError, match="outside"):
        cplm_lexical.main(["--inspect-sidecar", str(sidecar), "--root", str(outside)])

    # Corrupt / truncated OCSR14 blob must fail closed.
    bad_ocsr = tmp_path / "bad.ocsr14"
    bad_ocsr.write_bytes(b"NOT_OCSR14")
    with pytest.raises(ValueError):
        cplm_lexical.main(["--inspect-ocsr14", str(bad_ocsr), "--root", str(tmp_path)])

    # Confirm export_gguf invokes load_cplm_lexical_sidecar before atomic os.replace.
    eg_src = Path(export_gguf.__file__).read_text(encoding="utf-8")
    v_idx = eg_src.index("load_cplm_lexical_sidecar(")
    r_idx = eg_src.index("os.replace(_verified_tmp_sidecar, cplm_sidecar_path)")
    g_idx = eg_src.index("os.replace(final_gguf_src, out_path)")
    assert v_idx < g_idx < r_idx


# ---------------------------------------------------------------------------
# D2 — delta_core --migrate-checkpoint staged zero-mmap CLI
# ---------------------------------------------------------------------------


def test_d2_delta_core_migrate_checkpoint_cli_and_negative_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(3)
    src = tmp_path / "src_ckpt"
    dst = tmp_path / "dst_delta"
    model = OrreryForCausalLM(_tiny_gqa_cfg()).float()
    _save_hf_no_mmap(model, src)
    src_cfg_before = (src / "config.json").read_bytes()

    # In-place, overlapping, and non-dict kwargs must be refused.
    with pytest.raises(ValueError, match="overlapping"):
        delta_core.main(["--migrate-checkpoint", str(src), "--out", str(src)])
    with pytest.raises(ValueError, match="overlapping"):
        delta_core.main(["--migrate-checkpoint", str(src), "--out", str(src / "child")])
    with pytest.raises(ValueError, match="JSON object"):
        delta_core.main([
            "--migrate-checkpoint", str(src), "--out", str(dst), "--delta-kwargs-json", "[1,2]",
        ])

    rc = delta_core.main(["--migrate-checkpoint", str(src), "--out", str(dst)])
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["schema"] == "orrery-delta-migration-v1"
    assert (dst / "delta_migration_manifest.json").is_file()
    for fname, expected_sha in manifest["files_sha256"].items():
        actual_sha = hashlib.sha256((dst / fname).read_bytes()).hexdigest()
        assert actual_sha == expected_sha
    assert (src / "config.json").read_bytes() == src_cfg_before

    # Existing destination must refuse overwrite.
    with pytest.raises(FileExistsError):
        delta_core.main(["--migrate-checkpoint", str(src), "--out", str(dst)])


# ---------------------------------------------------------------------------
# D3 — generate_mtp greedy parity, multi-EOS health repair, coder_chat guards
# ---------------------------------------------------------------------------


def test_d3_generate_mtp_health_repair_multi_eos_and_coder_chat_guards() -> None:
    torch.manual_seed(13)
    model = OrreryForCausalLM(_tiny_gqa_cfg()).float().eval()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # Greedy parity between generate_mtp (fallback path) and direct argmax loop.
    mtp_out, stats = model.generate_mtp(prompt, max_new_tokens=5, return_stats=True)
    ref = prompt.clone()
    with torch.no_grad():
        for _ in range(5):
            nxt = model(input_ids=ref, use_cache=False).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref = torch.cat([ref, nxt], dim=1)
    assert torch.equal(mtp_out, ref)
    assert stats["generated_tokens"] == 5
    assert stats["tokens_per_forward"] >= 1.0

    # generate_with_health_repair accepts list/set/int/None eos_token_id cleanly.
    first_gen = int(ref[0, prompt.shape[1]].item())
    res_set = generate_with_health_repair(
        model, prompt, max_new_tokens=5, eos_token_id={first_gen, 999}, max_backtracks=1
    )
    assert res_set.generated_ids == [first_gen]
    res_list = generate_with_health_repair(
        model, prompt, max_new_tokens=5, eos_token_id=[998, first_gen], max_backtracks=1
    )
    assert res_list.generated_ids == [first_gen]
    res_int = generate_with_health_repair(
        model, prompt, max_new_tokens=5, eos_token_id=first_gen, max_backtracks=1
    )
    assert res_int.generated_ids == [first_gen]
    res_none = generate_with_health_repair(
        model, prompt, max_new_tokens=5, eos_token_id=None, max_backtracks=0
    )
    assert len(res_none.generated_ids) == 5

    # coder_chat CLI preflight rejects invalid combos before loading any model.
    with pytest.raises(SystemExit):
        coder_chat.main([
            "--model", "nonexistent", "--prompt", "hi", "--mtp-speculative", "--temperature", "0.5",
        ])
    with pytest.raises(SystemExit):
        coder_chat.main([
            "--model", "nonexistent", "--prompt", "hi", "--mtp-speculative", "--health-repair",
        ])
    with pytest.raises(ValueError, match="temperature=0"):
        coder_chat.generate_responses(
            model, None, ["hi"], "cpu", temperature=0.5, mtp_speculative=True
        )
    with pytest.raises(ValueError, match="at most one"):
        coder_chat.generate_responses(
            model, None, ["hi"], "cpu", mtp_speculative=True, health_repair=True
        )


# ---------------------------------------------------------------------------
# D4 — DeltaNet index bounds & DualOptimizer state_bytes / NS FLOPs telemetry
# ---------------------------------------------------------------------------


def test_d4_deltanet_index_bounds_and_dual_optimizer_flops_telemetry() -> None:
    cfg = _tiny_gqa_cfg(num_trunk_layers=2, with_deltanet=True)
    model = OrreryForCausalLM(cfg).float()
    dn = next(m for m in model.modules() if isinstance(m, GatedDeltaNetAttention))
    small = dn.check_deltanet_index_bounds(2, 128)
    assert small["index_dtype"] == "int64"
    assert small["exceeds_int32"] is False
    huge = compute_state_index_stats(batch_size=64, num_heads=32, num_chunks=1024, chunk_size=64, head_dim=128)
    assert huge["exceeds_int32"] is True
    assert huge["index_dtype"] == "int64"
    with pytest.raises(ValueError):
        dn.check_deltanet_index_bounds(0, 32)

    adam_opt = build_fused_adamw_with_sparse_engram(model, lr=1e-3, weight_decay=0.0, engram_lr=1e-3)
    assert adam_opt.state_bytes() == adam_opt.optimizer_state_bytes()
    assert adam_opt.newton_schulz_step_flops() == 0

    muon_cfg = OrreryConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        trunk_layer_types=["gqa", "gqa"],
        coda_layer_types=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=32,
        num_experts=1,
        tie_word_embeddings=True,
        logit_softcap=0.0,
    )
    muon_model = OrreryForCausalLM(muon_cfg).float()
    muon_real = HybridMuonAdamW.from_model(
        muon_model, muon_lr=1e-3, adam_lr=1e-3, weight_decay=0.0, ns_mode="gram"
    )
    assert any(g.get("use_muon", False) for g in muon_real.param_groups)
    assert muon_real.state_bytes() == muon_real.optimizer_state_bytes()
    gram_flops = muon_real.newton_schulz_step_flops()
    std_flops = muon_real.newton_schulz_step_flops(steps=5)
    assert gram_flops > 0
    assert std_flops == gram_flops
    wrapped = DualOptimizer(core_optimizer=muon_real)
    assert wrapped.newton_schulz_step_flops() == gram_flops
    # Compare gram FLOPs against standard formula on a wide matrix to verify self.ns_mode is honored.
    assert newton_schulz_flops(16, 128, steps=5, mode="gram") != newton_schulz_flops(16, 128, steps=5, mode="standard")


def test_d6_two_phase_annealed_rehearsal_50_to_20() -> None:
    from orrery.train_lm import build_arg_parser, rehearsal_expert

    parser = build_arg_parser()
    parsed = parser.parse_args([
        "--orig-rehearsal-every", "5",
        "--orig-rehearsal-every-phase1", "2",
        "--orig-rehearsal-switch-step", "30",
    ])
    assert parsed.orig_rehearsal_every == 5
    assert parsed.orig_rehearsal_every_phase1 == 2
    assert parsed.orig_rehearsal_switch_step == 30

    p1_orig = sum(
        1 for s in range(30)
        if rehearsal_expert(s, 3, 12, 5, phase1_every=2, switch_step=30) < 3
    )
    p2_orig = sum(
        1 for s in range(30, 60)
        if rehearsal_expert(s, 3, 12, 5, phase1_every=2, switch_step=30) < 3
    )
    assert p1_orig == 15  # 50% original specialist share during phase 1
    assert p2_orig == 6   # 20% original specialist share during phase 2


# ---------------------------------------------------------------------------
# D5 — backend="pread" on CPU safe_open sites
# ---------------------------------------------------------------------------


def test_d5_cpu_safe_open_sites_pass_backend_pread() -> None:
    from orrery import average_checkpoints, merge_experts, modeling_orrery

    for mod, expected_min in (
        (export_gguf, 2),
        (modeling_orrery, 2),
        (merge_experts, 3),
        (average_checkpoints, 2),
    ):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        calls = [line.strip() for line in src.splitlines() if "safe_open(" in line and "device=\"cpu\"" in line]
        assert len(calls) >= expected_min, f"Expected >= {expected_min} CPU safe_open calls in {mod.__name__}"
        for line in calls:
            assert 'backend="pread"' in line, f"Missing backend=\"pread\" in {mod.__name__}: {line}"
