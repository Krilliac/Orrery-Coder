"""Wave-8B regression & math suite for 3x1 WSM/merge hardening and residual-matched ridge router calibration.

Covers:
  - O1 (CRITICAL): WSM path-overlap rejection (equal, ancestor, descendant, runs/checkpoint overlap)
    and atomic `<out_dir>.tmp_wsm_<pid>` staging preserving existing destination on failure.
  - O2 (HIGH): `-RepoRoot` consistency, module-origin verification, AST CLI flag preflight (including
    Wave-7 P5 CPLM flags), and git SHA receipt stamping across `merge_and_calibrate_3x1.ps1` and
    `posttrain_3x1_sft_dpo.ps1`.
  - O3 (HIGH): `merge_lineage_manifest.json` binding WSM & `moe_3x1_merged` reuse to base + 3 specialist
    fingerprints, WSM checkpoint lineage/mode, and merger script hashes (auto-rebuild & `-StrictReuse`).
  - O4 (HIGH): Verified leaf + `run.json` parent chain (rejecting ambiguous multi-trajectory scans)
    and monotonic committed `tokens_seen` WSM weighting (`coordinate_kind` recorded in receipt).
  - O10 & Stage 3B coverage: No inactive `--router-bias-mode pi` when `--tune shared-expert-outputs`
    freezes routers, plus exact `-Steps` / `-FullDatasetPass` accounting for the 33,068-pair megapack.
  - O12 & O16: Post-cast target-dtype finiteness check and `--max-ckpts 1` / 1-checkpoint passthrough.
  - Priority 6: True 1-accumulator FP64 streaming with `0.0` tensor diff vs FP64 reference and measured
    bounded private commit/allocation receipt.
  - Breakthrough #1 (`orrery/calibrate_3x1_router_ridge.py`): Zero-`mmap` load/sample/save, residual MSE
    reduction vs forced `0.5 * E_{d_t}(x_t)` teacher target, box-constrained `[0.75, 1.10]` `down_proj`
    scale fold, frozen-core invariance, and 100% pure `glm4moe` GGUF v3 export invariance.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tracemalloc
from typing import Any

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPTS_DIR = Path(r"C:\OrreryRuns\moe\scripts")
WSM_SCRIPT_PATH = SCRIPTS_DIR / "wsm_merge_expert_states.py"
MERGE_PS1_PATH = SCRIPTS_DIR / "merge_and_calibrate_3x1.ps1"
POSTTRAIN_PS1_PATH = SCRIPTS_DIR / "posttrain_3x1_sft_dpo.ps1"
MEM_RECEIPT_OUT = Path(
    r"C:\OrreryRuns\moe\ab_runs\wave6_frontier_20261225\wsm_wave8b_streaming_mem_receipt.json"
)

from orrery.average_checkpoints import make_weights
from orrery.calibrate_3x1_router_ridge import (
    DomainBatch,
    calibrate_3x1_router_ridge,
    load_orrery_checkpoint_no_mmap,
    load_safetensors_state_dict_no_mmap,
    main as ridge_cli_main,
)
from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import export_orrery_to_gguf
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.release_hygiene import copy_remote_code, scrub_release_files
from orrery.verify_coder_growth import verify_append_updates


def _load_wsm_module(mod_path: Path = WSM_SCRIPT_PATH):
    spec = importlib.util.spec_from_file_location("_wsm_wave8b_test_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_wsm_wave8b_test_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _win32_private_bytes() -> int:
    """Query current process Win32 PrivateUsage (commit charge in bytes) on Windows."""
    if os.name != "nt":
        return 0

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(pmc),
        pmc.cb,
    )
    return int(pmc.PrivateUsage) if ok else 0


def _write_tiny_tokenizer(tok_dir: Path, vocab_size: int = 320) -> dict[str, str]:
    """Create a valid self-contained ByteLevel BPE HF fast tokenizer JSON for tests & GGUF export."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    assert vocab_size >= 280
    tok_dir.mkdir(parents=True, exist_ok=True)
    specials = {
        "<pad>": 0,
        "<unk>": 1,
        "<eos>": 2,
        "<bos>": 15,
    }
    vocab: dict[str, int] = dict(specials)
    next_id = 0
    for i in range(20):
        if i not in vocab.values():
            vocab[f"<|spec_{i}|>"] = i
    next_id = 20
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    while next_id < vocab_size:
        vocab[f"tok_{next_id}"] = next_id
        next_id += 1

    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok_json = tok_dir / "tokenizer.json"
    tok.save(str(tok_json))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (tok_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    from orrery.data_pipeline import compute_tokenizer_sha256, compute_tokenizer_sidecars_sha256

    return {
        "tokenizer_sha256": compute_tokenizer_sha256(tok_dir),
        "tokenizer_sidecars_sha256": compute_tokenizer_sidecars_sha256(tok_dir),
    }


def _write_verified_uint16_manifest(
    data_dir: Path,
    tok_dir: Path,
    tok_hashes: dict[str, str],
    tokens: np.ndarray,
) -> Path:
    """Write a `verify_manifest`-compliant format-1 `train.bin` + `val.bin` + `manifest.json`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_arr = np.asarray(tokens, dtype=np.dtype("<u2"))
    val_arr = train_arr[: max(32, min(128, train_arr.size))]
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    train_bin.write_bytes(train_arr.tobytes())
    val_bin.write_bytes(val_arr.tobytes())

    train_sha = hashlib.sha256(train_bin.read_bytes()).hexdigest()
    val_sha = hashlib.sha256(val_bin.read_bytes()).hexdigest()
    manifest = {
        "format_version": 1,
        "dataset": "synthetic_wave8b",
        "split_seed": 1337,
        "vocab_size": 320,
        "eos_token_id": 2,
        "bos_token_id": 15,
        "doc_start_token_id": 15,
        "tokenizer_dir": str(tok_dir),
        "tokenizer_sha256": tok_hashes["tokenizer_sha256"],
        "tokenizer_sidecars_sha256": tok_hashes["tokenizer_sidecars_sha256"],
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 1], "train": [1, 2]},
        "token_counts": {"train": int(train_arr.size), "val": int(val_arr.size)},
        "shards": {
            "train": {
                "filename": "train.bin",
                "num_tokens": int(train_arr.size),
                "num_bytes": int(train_arr.nbytes),
                "sha256": train_sha,
            },
            "val": {
                "filename": "val.bin",
                "num_tokens": int(val_arr.size),
                "num_bytes": int(val_arr.nbytes),
                "sha256": val_sha,
            },
        },
    }
    m_path = data_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return m_path


def _make_tiny_3x1_config(vocab_size: int = 320, use_alf: bool = True) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=use_alf,
        router_aux_loss_coef=0.0,
        use_loop_cond=False,
        use_engram=False,
        logit_softcap=0.0,
        tie_word_embeddings=True,
        max_position_embeddings=256,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
    )


def _save_tiny_hf_release(
    model: OrreryForCausalLM,
    out_dir: Path,
    tok_dir: Path | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if model.config.tie_word_embeddings and k == "lm_head.weight":
            continue
        sd[k] = v.detach().to(device="cpu", dtype=dtype if v.is_floating_point() and not k.endswith("exp_probs_b") else v.dtype).contiguous()
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    cfg_dict = model.config.to_dict()
    cfg_dict["dtype"] = "bfloat16" if dtype == torch.bfloat16 else ("float16" if dtype == torch.float16 else "float32")
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    if tok_dir is not None:
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if (tok_dir / name).is_file():
                shutil.copy2(tok_dir / name, out_dir / name)
    copy_remote_code(out_dir)
    scrub_release_files(out_dir)


def _write_run_ckpt(
    run_dir: Path,
    *,
    run_id: str,
    parent: dict[str, Any] | None,
    step: int,
    tokens_seen: int | None,
    state_dict: dict[str, torch.Tensor],
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    rj = run_dir / "run.json"
    if not rj.is_file():
        rj.write_text(
            json.dumps({"layout_version": 1, "run_id": run_id, "parent": parent}, indent=2) + "\n",
            encoding="utf-8",
        )
    sf = run_dir / f"state.step{step:09d}.pt"
    payload: dict[str, Any] = {
        "format_version": 1,
        "step": step,
        "model_state_dict": state_dict,
        "extra": {"run_id": run_id, "parent": parent},
    }
    if tokens_seen is not None:
        payload["tokens_seen"] = int(tokens_seen)
    torch.save(payload, sf)
    return sf


def _run_powershell(script: Path, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    cmd = [
        "powershell",
        "-NoProfile",
        "-File",
        str(script),
        *args,
    ]
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.skipif(not WSM_SCRIPT_PATH.is_file(), reason="local workstation WSM script not present in CI")
def test_o1_wsm_rejects_overlapping_paths_and_preserves_existing_out_on_failure(tmp_path: Path) -> None:
    wsm = _load_wsm_module()
    torch.manual_seed(7)
    model = OrreryForCausalLM(_make_tiny_3x1_config())
    rel_dir = tmp_path / "specialist_root" / "release_e0"
    runs_dir = tmp_path / "specialist_root" / "runs"
    _save_tiny_hf_release(model, rel_dir)

    r1 = "20261225T010000-aaaa"
    _write_run_ckpt(runs_dir / r1, run_id=r1, parent=None, step=10, tokens_seen=1000, state_dict=model.state_dict())
    _write_run_ckpt(runs_dir / r1, run_id=r1, parent=None, step=20, tokens_seen=2000, state_dict=model.state_dict())

    # Equal, ancestor, descendant, and runs_dir overlaps must fail BEFORE deleting anything.
    for bad_out in (
        rel_dir,
        rel_dir.parent,
        rel_dir / "nested_out",
        runs_dir,
        runs_dir / r1,
    ):
        with pytest.raises(ValueError, match="overlapping"):
            wsm.run_wsm_merge(
                release_dir=rel_dir,
                runs_dir=runs_dir,
                expert_idx=0,
                out_dir=bad_out,
                mode="wsm-sqrt",
            )
        assert (rel_dir / "model.safetensors").is_file()
        assert (runs_dir / r1 / "state.step000000020.pt").is_file()

    # Existing valid `out_dir` must survive untouched if staging encounters a non-finite tensor.
    existing_out = tmp_path / "published_wsm"
    existing_out.mkdir()
    sentinel = existing_out / "keep_previous_release.txt"
    sentinel.write_text("intact", encoding="utf-8")

    bad_sd = {k: v.clone() for k, v in model.state_dict().items()}
    exp0_key = next(k for k in bad_sd if ".experts.0.down_proj.weight" in k)
    bad_sd[exp0_key][0, 0] = float("nan")
    _write_run_ckpt(runs_dir / r1, run_id=r1, parent=None, step=30, tokens_seen=3000, state_dict=bad_sd)

    with pytest.raises(RuntimeError, match="Non-finite"):
        wsm.run_wsm_merge(
            release_dir=rel_dir,
            runs_dir=runs_dir,
            expert_idx=0,
            out_dir=existing_out,
            mode="wsm-sqrt",
        )
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "intact"
    assert not existing_out.with_name(f"{existing_out.name}.tmp_wsm_{os.getpid()}").exists()


@pytest.mark.skipif(not WSM_SCRIPT_PATH.is_file(), reason="local workstation WSM script not present in CI")
def test_o4_wsm_rejects_ambiguous_multi_trajectory_and_weights_by_tokens_seen(tmp_path: Path) -> None:
    wsm = _load_wsm_module()
    torch.manual_seed(11)
    base_model = OrreryForCausalLM(_make_tiny_3x1_config())
    rel_dir = tmp_path / "exp_root" / "final_release"
    runs_dir = tmp_path / "exp_root" / "runs"
    _save_tiny_hf_release(base_model, rel_dir, dtype=torch.float32)

    # 1. Two unlinked sibling trajectories with interleaved steps & no latest.json -> MUST reject!
    sd_a = {k: torch.full_like(v, 1.0) if ".experts.0." in k else v.clone() for k, v in base_model.state_dict().items()}
    sd_b = {k: torch.full_like(v, 9.0) if ".experts.0." in k else v.clone() for k, v in base_model.state_dict().items()}
    _write_run_ckpt(runs_dir / "20261225T010000-aa11", run_id="20261225T010000-aa11", parent=None, step=10, tokens_seen=100, state_dict=sd_a)
    _write_run_ckpt(runs_dir / "20261225T010000-aa11", run_id="20261225T010000-aa11", parent=None, step=30, tokens_seen=300, state_dict=sd_a)
    _write_run_ckpt(runs_dir / "20261225T020000-bb22", run_id="20261225T020000-bb22", parent=None, step=20, tokens_seen=200, state_dict=sd_b)

    with pytest.raises(RuntimeError, match="Ambiguous"):
        wsm.run_wsm_merge(
            release_dir=rel_dir,
            runs_dir=runs_dir,
            expert_idx=0,
            out_dir=tmp_path / "out_ambig",
            mode="wsm-sqrt",
        )

    # Missing leaf `run.json` metadata must also be rejected even if `latest.json` names it.
    unverified_dir = runs_dir / "20261225T030000-cc33"
    unverified_dir.mkdir()
    torch.save({"step": 40, "tokens_seen": 400, "model_state_dict": sd_a}, unverified_dir / "state.step000000040.pt")
    (runs_dir.parent / "latest.json").write_text(
        json.dumps({"run_id": "20261225T030000-cc33", "step": 40, "path": "runs/20261225T030000-cc33/state.step000000040.pt"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Missing verified lineage metadata"):
        wsm.run_wsm_merge(
            release_dir=rel_dir,
            runs_dir=runs_dir,
            expert_idx=0,
            out_dir=tmp_path / "out_missing_meta",
            mode="wsm-sqrt",
        )

    # 2. Clean verified parent -> child chain with irregular `tokens_seen` (100, 110, 200 across steps 10, 20, 30).
    clean_root = tmp_path / "verified_root"
    clean_rel = clean_root / "orrery-from-checkpoint-expert0-20261225T050000-leaf"
    clean_runs = clean_root / "runs"
    _save_tiny_hf_release(base_model, clean_rel, dtype=torch.float32)

    vals = [10.0, 20.0, 50.0]
    sds = [
        {k: (torch.full_like(v, val, dtype=torch.float32) if ".experts.0." in k else v.clone()) for k, v in base_model.state_dict().items()}
        for val in vals
    ]
    parent_id = "20261225T040000-root"
    leaf_id = "20261225T050000-leaf"
    p_sf = _write_run_ckpt(clean_runs / parent_id, run_id=parent_id, parent=None, step=10, tokens_seen=100, state_dict=sds[0])
    # Also write an abandoned step 25 in parent after branch point step 10 -> must NOT be included!
    _write_run_ckpt(clean_runs / parent_id, run_id=parent_id, parent=None, step=25, tokens_seen=250, state_dict=sd_b)
    parent_link = {"run_id": parent_id, "step": 10, "file": str(p_sf)}
    _write_run_ckpt(clean_runs / leaf_id, run_id=leaf_id, parent=parent_link, step=20, tokens_seen=110, state_dict=sds[1])
    _write_run_ckpt(clean_runs / leaf_id, run_id=leaf_id, parent=parent_link, step=30, tokens_seen=200, state_dict=sds[2])

    out_verified = tmp_path / "out_verified_tokens"
    rec = wsm.run_wsm_merge(
        release_dir=clean_rel,
        runs_dir=clean_runs,
        expert_idx=0,
        out_dir=out_verified,
        mode="wsm-sqrt",
        max_ckpts=4,
    )
    expected_tok_weights = make_weights(3, "wsm-sqrt", None, None, tokens=[100.0, 110.0, 200.0])
    step_weights = make_weights(3, "wsm-sqrt", None, None, tokens=[10.0, 20.0, 30.0])
    assert rec["coordinate_kind"] == "tokens_seen"
    assert rec["steps"] == [10, 20, 30]
    assert rec["tokens_seen"] == [100, 110, 200]
    assert np.allclose(rec["weights"], expected_tok_weights, atol=1e-12)
    assert not np.allclose(rec["weights"], step_weights, atol=1e-2)

    merged_sd, _ = load_safetensors_state_dict_no_mmap(out_verified)
    expected_scalar = sum(w * v for w, v in zip(expected_tok_weights, vals, strict=True))
    for k, t in merged_sd.items():
        if ".experts.0." in k:
            assert torch.allclose(t, torch.full_like(t, expected_scalar), atol=1e-6)


@pytest.mark.skipif(not WSM_SCRIPT_PATH.is_file(), reason="local workstation WSM script not present in CI")
def test_o16_wsm_single_checkpoint_passthrough_and_max_ckpts_1(tmp_path: Path) -> None:
    wsm = _load_wsm_module()
    torch.manual_seed(19)
    model = OrreryForCausalLM(_make_tiny_3x1_config())
    rel_dir = tmp_path / "single_root" / "orrery-expert1-20261225T060000-r1"
    runs_dir = tmp_path / "single_root" / "runs"
    _save_tiny_hf_release(model, rel_dir, dtype=torch.float32)

    r1 = "20261225T060000-r1"
    sd1 = {k: (torch.full_like(v, 3.25) if ".experts.1." in k else v.clone()) for k, v in model.state_dict().items()}
    sd2 = {k: (torch.full_like(v, 7.50) if ".experts.1." in k else v.clone()) for k, v in model.state_dict().items()}
    _write_run_ckpt(runs_dir / r1, run_id=r1, parent=None, step=100, tokens_seen=10_000, state_dict=sd1)

    # Case A: Only 1 checkpoint exists on disk (`--max-ckpts 4`).
    out_one = tmp_path / "out_one_discovered"
    rec_one = wsm.run_wsm_merge(
        release_dir=rel_dir,
        runs_dir=runs_dir,
        expert_idx=1,
        out_dir=out_one,
        mode="wsm-sqrt",
        max_ckpts=4,
    )
    assert rec_one["passthrough"] is True
    assert rec_one["passthrough_reason"] == "single_checkpoint"
    assert rec_one["weights"] == [1.0]
    assert (out_one / "wsm_merge_receipt.json").is_file()

    # Case B: Multiple checkpoints exist, `--max-ckpts 1` selects latest cleanly without AverageError.
    _write_run_ckpt(runs_dir / r1, run_id=r1, parent=None, step=200, tokens_seen=20_000, state_dict=sd2)
    out_max1 = tmp_path / "out_max_ckpts_1"
    rec_max1 = wsm.run_wsm_merge(
        release_dir=rel_dir,
        runs_dir=runs_dir,
        expert_idx=1,
        out_dir=out_max1,
        mode="wsm-sqrt",
        max_ckpts=1,
    )
    assert rec_max1["passthrough"] is True
    assert rec_max1["steps"] == [200]
    assert rec_max1["weights"] == [1.0]
    sd_out, _ = load_safetensors_state_dict_no_mmap(out_max1)
    for k, t in sd_out.items():
        if ".experts.1." in k:
            assert torch.equal(t, torch.full_like(t, 7.50))


@pytest.mark.skipif(not WSM_SCRIPT_PATH.is_file(), reason="local workstation WSM script not present in CI")
def test_priority6_and_o12_streaming_1_accumulator_exact_fp64_parity_and_ram_bound(tmp_path: Path) -> None:
    wsm = _load_wsm_module()
    torch.manual_seed(23)
    cfg = OrreryConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        shared_expert_intermediate_size=256,
        num_prelude_layers=0,
        num_trunk_layers=4,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        trunk_layer_types=["gqa"] * 4,
        prelude_layer_types=[],
        coda_layer_types=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        use_loop_cond=False,
        use_engram=False,
        tie_word_embeddings=True,
    )
    base_model = OrreryForCausalLM(cfg)
    rel_dir = tmp_path / "perf_root" / "orrery-expert2-20261225T070000-perf"
    runs_dir = tmp_path / "perf_root" / "runs"
    _save_tiny_hf_release(base_model, rel_dir, dtype=torch.bfloat16)

    run_id = "20261225T070000-perf"
    tok_coords = [25_000_000, 50_000_000, 75_000_000, 100_000_000]
    ckpt_expert_dicts: list[dict[str, torch.Tensor]] = []
    single_expert_f64_bytes = 0
    for idx_c, tok_c in enumerate(tok_coords):
        g = torch.Generator().manual_seed(1000 + idx_c)
        # Simulate fused `gate_up_proj.weight` inside training states mapped into unfused BF16 release!
        fused_sd: dict[str, torch.Tensor] = {}
        raw_exp: dict[str, torch.Tensor] = {}
        for k, v in base_model.state_dict().items():
            if ".experts.2." in k:
                noisy = torch.randn(v.shape, generator=g, dtype=torch.bfloat16)
                raw_exp[k] = noisy
            else:
                fused_sd[k] = v.detach().to(torch.bfloat16)
        for layer_i in range(4):
            pfx = f"model.trunk.{layer_i}.ffn.experts.2."
            g_w = raw_exp[pfx + "gate_proj.weight"]
            u_w = raw_exp[pfx + "up_proj.weight"]
            d_w = raw_exp[pfx + "down_proj.weight"]
            fused_sd[pfx + "gate_up_proj.weight"] = torch.cat([g_w, u_w], dim=0)
            fused_sd[pfx + "down_proj.weight"] = d_w
            if idx_c == 0:
                single_expert_f64_bytes += (g_w.numel() + u_w.numel() + d_w.numel()) * 8
        ckpt_expert_dicts.append(raw_exp)
        _write_run_ckpt(
            runs_dir / run_id,
            run_id=run_id,
            parent=None,
            step=(idx_c + 1) * 100,
            tokens_seen=tok_c,
            state_dict=fused_sd,
        )

    weights = make_weights(4, "wsm-sqrt", None, None, tokens=[float(t) for t in tok_coords])
    ref_merged: dict[str, torch.Tensor] = {}
    for k in ckpt_expert_dicts[0]:
        acc = torch.zeros_like(ckpt_expert_dicts[0][k], dtype=torch.float64)
        for w_i, ed in zip(weights, ckpt_expert_dicts, strict=True):
            acc.add_(ed[k].to(torch.float64), alpha=float(w_i))
        ref_merged[k] = acc.to(torch.bfloat16)
    del ckpt_expert_dicts

    priv_before = _win32_private_bytes()
    tracemalloc.start()
    out_dir = tmp_path / "out_streaming_wsm"
    rec = wsm.run_wsm_merge(
        release_dir=rel_dir,
        runs_dir=runs_dir,
        expert_idx=2,
        out_dir=out_dir,
        mode="wsm-sqrt",
        max_ckpts=4,
    )
    _cur_py, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    priv_after = _win32_private_bytes()

    base_sd, _ = load_safetensors_state_dict_no_mmap(rel_dir)
    out_sd, _ = load_safetensors_state_dict_no_mmap(out_dir)
    max_expert_diff = 0.0
    max_frozen_diff = 0.0
    for k, out_t in out_sd.items():
        if ".experts.2." in k:
            diff = float((out_t.float() - ref_merged[k].float()).abs().max().item())
            max_expert_diff = max(max_expert_diff, diff)
            assert torch.equal(out_t, ref_merged[k]), f"Non-zero diff on {k}: {diff}"
        else:
            diff = float((out_t.float() - base_sd[k].float()).abs().max().item())
            max_frozen_diff = max(max_frozen_diff, diff)
            assert torch.equal(out_t, base_sd[k]), f"Frozen core tensor {k} mutated!"

    assert max_expert_diff == 0.0
    assert max_frozen_diff == 0.0

    MEM_RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    MEM_RECEIPT_OUT.write_text(
        json.dumps(
            {
                "test": "test_priority6_and_o12_streaming_1_accumulator_exact_fp64_parity_and_ram_bound",
                "checkpoints_merged": 4,
                "single_expert_fp64_bytes": single_expert_f64_bytes,
                "tracemalloc_peak_python_bytes": int(peak_py),
                "win32_private_bytes_before": priv_before,
                "win32_private_bytes_after": priv_after,
                "win32_private_bytes_net_delta": max(0, priv_after - priv_before),
                "max_expert_abs_diff_vs_fp64_ref": max_expert_diff,
                "max_frozen_core_abs_diff": max_frozen_diff,
                "coordinate_kind": rec["coordinate_kind"],
                "weights": rec["weights"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # O12: Post-cast FP16 overflow (70,000 is finite in FP64/FP32, overflows FP16 65,504 -> inf).
    fp16_rel = tmp_path / "fp16_rel"
    _save_tiny_hf_release(base_model, fp16_rel, dtype=torch.float16)
    fp16_runs = tmp_path / "fp16_runs"
    ovf_sd = {
        k: (torch.full(v.shape, 70000.0, dtype=torch.float32) if ".experts.2." in k else v.detach().float())
        for k, v in base_model.state_dict().items()
    }
    _write_run_ckpt(fp16_runs / run_id, run_id=run_id, parent=None, step=10, tokens_seen=100, state_dict=ovf_sd)
    _write_run_ckpt(fp16_runs / run_id, run_id=run_id, parent=None, step=20, tokens_seen=200, state_dict=ovf_sd)
    with pytest.raises(RuntimeError, match="Non-finite values after casting"):
        wsm.run_wsm_merge(
            release_dir=fp16_rel,
            runs_dir=fp16_runs,
            expert_idx=2,
            out_dir=tmp_path / "fp16_out_should_not_exist",
            mode="wsm-sqrt",
        )
    assert not (tmp_path / "fp16_out_should_not_exist").exists()


@pytest.mark.skipif(
    shutil.which("powershell") is None or not MERGE_PS1_PATH.is_file() or not POSTTRAIN_PS1_PATH.is_file(),
    reason="local workstation PowerShell scripts not present in CI",
)
def test_o2_and_o10_powershell_dryrun_reporoot_preflight_and_dpo_accounting(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_hashes = _write_tiny_tokenizer(tok_dir)
    base_model = OrreryForCausalLM(_make_tiny_3x1_config())
    base_dir = tmp_path / "base_3x1"
    _save_tiny_hf_release(base_model, base_dir, tok_dir)

    tokens = np.array([15] + [((i % 100) + 20) for i in range(511)], dtype=np.uint16)
    m0 = _write_verified_uint16_manifest(tmp_path / "data_e0", tok_dir, tok_hashes, tokens)
    m1 = _write_verified_uint16_manifest(tmp_path / "data_e1", tok_dir, tok_hashes, tokens)
    m2 = _write_verified_uint16_manifest(tmp_path / "data_e2", tok_dir, tok_hashes, tokens)

    fams_path = tmp_path / "calib_families.json"
    fams_path.write_text(
        json.dumps(
            [
                {"name": "e0_systems", "manifest": str(m0), "weight": 0.30},
                {"name": "e1_py_ts_web", "manifest": str(m1), "weight": 0.30},
                {"name": "opencode_instruct", "manifest": str(m2), "weight": 0.40},
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    # Construct a synthetic stale checkout lacking CPLM flags to test O2 fail-closed preflight.
    stale_repo = tmp_path / "stale_repo"
    (stale_repo / "orrery").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "orrery" / "__init__.py", stale_repo / "orrery" / "__init__.py")
    shutil.copy2(REPO_ROOT / "orrery" / "merge_experts.py", stale_repo / "orrery" / "merge_experts.py")
    shutil.copy2(REPO_ROOT / "orrery" / "verify_coder_growth.py", stale_repo / "orrery" / "verify_coder_growth.py")
    (stale_repo / "orrery" / "train_lm.py").write_text(
        "import argparse\np = argparse.ArgumentParser()\nfor f in ('--resume','--tune','--use-aux-loss-free-router',"
        "'--router-bias-mode','--router-bias-update-speed','--router-aux-loss-coef','--data-families',"
        "'--family-exhaustion','--tokenizer-dir','--out','--release-name','--total-tokens','--sr-bf16-weights',"
        "'--optim-state-dtype','--ocp-fp8-linear','--muon-ns-mode'): p.add_argument(f)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=str(stale_repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(stale_repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(stale_repo), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(stale_repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "stale"], cwd=str(stale_repo), check=True, capture_output=True)

    receipts_dir = tmp_path / "receipts"
    neutral_cwd = tmp_path / "neutral_cwd"
    neutral_cwd.mkdir()

    # 1. Stale checkout + `-EnableCplmSidecar` MUST fail closed in preflight.
    bad_res = _run_powershell(
        MERGE_PS1_PATH,
        [
            "-DryRun",
            "-RepoRoot", str(stale_repo),
            "-BaseDir", str(base_dir),
            "-CalibFamilies", str(fams_path),
            "-ReceiptsDir", str(receipts_dir),
            "-PythonExe", sys.executable,
            "-EnableCplmSidecar",
        ],
        cwd=neutral_cwd,
    )
    assert bad_res.returncode != 0
    assert "O2_MISSING_CLI_FLAGS" in (bad_res.stdout + bad_res.stderr)

    # 2. Wave-6/8B worktree + `-EnableCplmSidecar` + `-ResidualMatchRouter` MUST pass and stamp git SHA + all 4 CPLM flags.
    expected_sha = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    ok_res = _run_powershell(
        MERGE_PS1_PATH,
        [
            "-DryRun",
            "-RepoRoot", str(REPO_ROOT),
            "-BaseDir", str(base_dir),
            "-CalibFamilies", str(fams_path),
            "-ReceiptsDir", str(receipts_dir),
            "-PythonExe", sys.executable,
            "-EnableCplmSidecar",
            "-ResidualMatchRouter",
            "-ResidualMatchBeta", "0.5",
        ],
        cwd=neutral_cwd,
    )
    assert ok_res.returncode == 0, f"STDOUT:\n{ok_res.stdout}\nSTDERR:\n{ok_res.stderr}"
    merge_dry_rec = json.loads((receipts_dir / "dryrun_merge_and_calibrate_3x1.json").read_text(encoding="utf-8"))
    assert merge_dry_rec["repo_git_sha"] == expected_sha
    assert Path(merge_dry_rec["repo_root"]).resolve() == REPO_ROOT.resolve()
    assert set(merge_dry_rec["cplm_cli_flags"]) >= {
        "--use-cplm-head",
        "--cplm-dim",
        "--use-cplm-pmi-prior",
        "--use-cplm-uncertainty-gate",
    }
    assert merge_dry_rec["residual_match_router"] is True
    assert merge_dry_rec["residual_match_beta"] == 0.5
    assert merge_dry_rec["residual_match_fold_down_scale"] is False

    # 3. `posttrain_3x1_sft_dpo.ps1` O10 + 33,068-pair megapack coverage accounting.
    dpo_train = tmp_path / "dpo_train_33068.jsonl"
    dpo_val = tmp_path / "dpo_val.jsonl"
    dpo_train.write_bytes(b'{"prompt":"p","chosen":"c","rejected":"r"}\n' * 33068)
    dpo_val.write_bytes(b'{"prompt":"p","chosen":"c","rejected":"r"}\n' * 8)

    dpo_600 = _run_powershell(
        POSTTRAIN_PS1_PATH,
        [
            "-DryRun",
            "-RepoRoot", str(REPO_ROOT),
            "-SftFamilies", str(fams_path),
            "-DpoTrain", str(dpo_train),
            "-DpoVal", str(dpo_val),
            "-ReceiptsDir", str(receipts_dir),
            "-PythonExe", sys.executable,
            "-EnableCplmSidecar",
        ],
        cwd=neutral_cwd,
    )
    assert dpo_600.returncode == 0, f"STDOUT:\n{dpo_600.stdout}\nSTDERR:\n{dpo_600.stderr}"
    rec_600 = json.loads((receipts_dir / "dryrun_posttrain_3x1_sft_dpo.json").read_text(encoding="utf-8"))
    assert rec_600["repo_git_sha"] == expected_sha
    acc_600 = rec_600["stage3b_dpo_accounting"]
    assert acc_600["dpo_tune"] == "shared-expert-outputs"
    assert acc_600["routers_trainable"] is False
    assert acc_600["router_cli_flags"] == []  # O10: no inactive `--router-bias-mode pi`!
    assert acc_600["effective_pool_pairs"] == 33068
    assert acc_600["scheduled_steps"] == 600
    assert acc_600["scheduled_pair_presentations"] == 9600
    assert acc_600["full_pass_steps"] == 2067
    assert abs(acc_600["first_pass_coverage_fraction"] - (9600 / 33068)) < 1e-5

    dpo_full = _run_powershell(
        POSTTRAIN_PS1_PATH,
        [
            "-DryRun",
            "-RepoRoot", str(REPO_ROOT),
            "-SftFamilies", str(fams_path),
            "-DpoTrain", str(dpo_train),
            "-DpoVal", str(dpo_val),
            "-ReceiptsDir", str(receipts_dir),
            "-PythonExe", sys.executable,
            "-FullDatasetPass",
        ],
        cwd=neutral_cwd,
    )
    assert dpo_full.returncode == 0, f"STDOUT:\n{dpo_full.stdout}\nSTDERR:\n{dpo_full.stderr}"
    acc_full = json.loads((receipts_dir / "dryrun_posttrain_3x1_sft_dpo.json").read_text(encoding="utf-8"))[
        "stage3b_dpo_accounting"
    ]
    assert acc_full["scheduled_steps"] == 2067
    assert acc_full["scheduled_pair_presentations"] == 33072
    assert acc_full["first_pass_coverage_fraction"] == 1.0


@pytest.mark.skipif(
    shutil.which("powershell") is None or not MERGE_PS1_PATH.is_file(),
    reason="local workstation PowerShell scripts not present in CI",
)
def test_o3_lineage_manifest_rebuilds_or_fails_closed_on_specialist_change(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    _write_tiny_tokenizer(tok_dir)
    torch.manual_seed(31)
    base_model = OrreryForCausalLM(_make_tiny_3x1_config())
    base_dir = tmp_path / "moe_3x1_base"
    _save_tiny_hf_release(base_model, base_dir, tok_dir, dtype=torch.float32)

    def _make_specialist(exp_idx: int, fill_val: float, rel_dir: Path) -> None:
        m = OrreryForCausalLM(_make_tiny_3x1_config())
        m.load_state_dict(base_model.state_dict())
        with torch.no_grad():
            for name, p in m.named_parameters():
                if f".experts.{exp_idx}.down_proj.weight" in name:
                    p.fill_(fill_val)
        _save_tiny_hf_release(m, rel_dir, tok_dir, dtype=torch.float32)

    e0_root = tmp_path / "e0"
    e1_root = tmp_path / "e1"
    e2_root = tmp_path / "e2"
    _make_specialist(0, 0.25, e0_root / "orrery-from-checkpoint-expert0-v1")
    _make_specialist(1, 0.50, e1_root / "orrery-from-checkpoint-expert1-v1")
    _make_specialist(2, 0.75, e2_root / "orrery-from-checkpoint-expert2-v1")

    merged_dir = tmp_path / "moe_3x1_merged"
    receipts_dir = tmp_path / "receipts"
    common_args = [
        "-SkipPullE1",
        "-SkipWsmMerge",
        "-RepoRoot", str(REPO_ROOT),
        "-BaseDir", str(base_dir),
        "-E0Out", str(e0_root),
        "-E1Out", str(e1_root),
        "-E2Out", str(e2_root),
        "-MergedDir", str(merged_dir),
        "-ReceiptsDir", str(receipts_dir),
        "-PythonExe", sys.executable,
    ]

    r1 = _run_powershell(MERGE_PS1_PATH, common_args, cwd=tmp_path)
    assert r1.returncode == 0, f"STDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"
    manifest_v1 = json.loads((merged_dir / "merge_lineage_manifest.json").read_text(encoding="utf-8"))
    sd_v1, _ = load_safetensors_state_dict_no_mmap(merged_dir)
    assert torch.allclose(sd_v1["model.trunk.0.ffn.experts.2.down_proj.weight"], torch.full((32, 64), 0.75))

    # Add a newer E2 specialist release with fill_val = 1.50 while keeping existing `moe_3x1_merged`.
    e2_v2 = e2_root / "orrery-from-checkpoint-expert2-v2"
    _make_specialist(2, 1.50, e2_v2)
    future_ts = (e2_root / "orrery-from-checkpoint-expert2-v1").stat().st_mtime + 10.0
    os.utime(e2_v2, (future_ts, future_ts))

    # Under `-StrictReuse`, mismatch must fail closed.
    r_strict = _run_powershell(MERGE_PS1_PATH, [*common_args, "-StrictReuse"], cwd=tmp_path)
    assert r_strict.returncode != 0
    assert "StrictReuse" in (r_strict.stdout + r_strict.stderr)

    # Without `-StrictReuse`, mismatch must automatically rebuild `moe_3x1_merged` with E2 v2 weights!
    r2 = _run_powershell(MERGE_PS1_PATH, common_args, cwd=tmp_path)
    assert r2.returncode == 0, f"STDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"
    manifest_v2 = json.loads((merged_dir / "merge_lineage_manifest.json").read_text(encoding="utf-8"))
    assert manifest_v2["input_lineage_sha256"] != manifest_v1["input_lineage_sha256"]
    sd_v2, _ = load_safetensors_state_dict_no_mmap(merged_dir)
    assert torch.allclose(sd_v2["model.trunk.0.ffn.experts.2.down_proj.weight"], torch.full((32, 64), 1.50))


def test_calibrate_3x1_router_ridge_reduces_residual_error_and_preserves_gguf_invariance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    vocab_size = 320
    tok_dir = tmp_path / "tok"
    tok_hashes = _write_tiny_tokenizer(tok_dir, vocab_size=vocab_size)

    cfg = _make_tiny_3x1_config(vocab_size=vocab_size, use_alf=True)
    model = OrreryForCausalLM(cfg)

    # Make embedding subspaces clearly separate domains 0 (tokens 20..49), 1 (50..79), 2 (80..109)
    # and give experts 0, 1, 2 a shared common component + distinct domain features (Astra Section 1.1).
    with torch.no_grad():
        emb = model.model.embed_tokens.weight
        emb.normal_(0.0, 0.02)
        emb[20:50, 0:8] += 1.2
        emb[50:80, 8:16] += 1.2
        emb[80:110, 16:24] += 1.2

        for blk in model.model.trunk:
            ffn = blk.ffn
            # Uninformative initial router + non-zero ALF bias buffer (must remain untouched!).
            ffn.router.weight.normal_(0.0, 0.01)
            assert ffn.exp_probs_b is not None
            ffn.exp_probs_b.copy_(torch.tensor([0.02, -0.01, -0.01], dtype=torch.float32))
            common_down = torch.randn_like(ffn.experts[0].down_proj.weight) * 0.15
            for e_idx, exp in enumerate(ffn.experts):
                spec_down = torch.zeros_like(common_down)
                sl = slice(e_idx * 8, (e_idx + 1) * 8)
                spec_down[sl, :] = torch.randn_like(spec_down[sl, :]) * 0.35
                exp.down_proj.weight.copy_(common_down + spec_down)

    merged_dir = tmp_path / "merged_3x1"
    _save_tiny_hf_release(model, merged_dir, tok_dir, dtype=torch.float32)

    # Build stratified domain manifests for E0, E1, E2.
    rng = np.random.default_rng(123)
    t_e0 = rng.integers(20, 50, size=1024, dtype=np.uint16)
    t_e1 = rng.integers(50, 80, size=1024, dtype=np.uint16)
    t_e2 = rng.integers(80, 110, size=1024, dtype=np.uint16)
    t_e0[0] = t_e1[0] = t_e2[0] = 15
    m0 = _write_verified_uint16_manifest(tmp_path / "m_e0", tok_dir, tok_hashes, t_e0)
    m1 = _write_verified_uint16_manifest(tmp_path / "m_e1", tok_dir, tok_hashes, t_e1)
    m2 = _write_verified_uint16_manifest(tmp_path / "m_e2", tok_dir, tok_hashes, t_e2)

    fams_json = tmp_path / "families.json"
    fams_json.write_text(
        json.dumps(
            [
                {"name": "e0_systems", "manifest": str(m0), "weight": 0.34},
                {"name": "e1_py_ts_web", "manifest": str(m1), "weight": 0.33},
                {"name": "hermes_tool_think_clean", "manifest": str(m2), "weight": 0.33},
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    # beta=0.0 must be an exact identity no-op on router & down_proj weights.
    noop_model, _ = load_orrery_checkpoint_no_mmap(merged_dir, device="cpu")
    before_router_0 = noop_model.model.trunk[0].ffn.router.weight.clone()
    before_down_0 = noop_model.model.trunk[0].ffn.experts[0].down_proj.weight.clone()
    noop_batches = [
        DomainBatch(
            input_ids=torch.from_numpy(t_e0[:64].astype(np.int64)).unsqueeze(0),
            domain_ids=torch.zeros((1, 64), dtype=torch.long),
        ),
        DomainBatch(
            input_ids=torch.from_numpy(t_e1[:64].astype(np.int64)).unsqueeze(0),
            domain_ids=torch.ones((1, 64), dtype=torch.long),
        ),
        DomainBatch(
            input_ids=torch.from_numpy(t_e2[:64].astype(np.int64)).unsqueeze(0),
            domain_ids=torch.full((1, 64), 2, dtype=torch.long),
        ),
    ]
    rep_noop = calibrate_3x1_router_ridge(noop_model, noop_batches, beta=0.0, fit_expert_scales=True)
    assert torch.equal(noop_model.model.trunk[0].ffn.router.weight, before_router_0)
    assert torch.equal(noop_model.model.trunk[0].ffn.experts[0].down_proj.weight, before_down_0)
    assert abs(rep_noop["mse_reduction_ratio"] - 1.0) < 1e-6

    # Default (A/B #10-Merge recommendation): router-only, `down_proj` untouched, scales reported as 1.0.
    ro_model, _ = load_orrery_checkpoint_no_mmap(merged_dir, device="cpu")
    ro_down_before = [e.down_proj.weight.clone() for blk in ro_model.model.trunk for e in blk.ffn.experts]
    ro_router_before = ro_model.model.trunk[0].ffn.router.weight.clone()
    rep_ro = calibrate_3x1_router_ridge(ro_model, noop_batches, beta=1.0)
    assert rep_ro["fit_expert_scales"] is False
    ro_down_after = [e.down_proj.weight for blk in ro_model.model.trunk for e in blk.ffn.experts]
    assert all(torch.equal(a, b) for a, b in zip(ro_down_before, ro_down_after, strict=True))
    assert not torch.equal(ro_model.model.trunk[0].ffn.router.weight, ro_router_before)
    assert all(s == 1.0 for layer in rep_ro["layers"] for s in layer["expert_scales"])

    # Enforce ZERO `mmap` during full CLI execution of `calibrate_3x1_router_ridge`!
    import orrery.calibrate_3x1_router_ridge as ridge_mod
    import safetensors

    def _forbid_mmap(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("mmap / safe_open is forbidden in zero-mmap ridge router calibration")

    monkeypatch.setattr(safetensors, "safe_open", _forbid_mmap)
    monkeypatch.setattr(np, "memmap", _forbid_mmap)
    assert not hasattr(ridge_mod, "safe_open")

    calibrated_dir = tmp_path / "merged_3x1_ridge"
    receipt_json = tmp_path / "ridge_receipt.json"
    rc = ridge_cli_main(
        [
            "--model", str(merged_dir),
            "--out", str(calibrated_dir),
            "--data-families", str(fams_json),
            "--beta", "1.0",
            "--seq-len", "64",
            "--tokens-per-expert", "256",
            "--device", "cpu",
            "--fold-down-scale",
            "--receipt-out", str(receipt_json),
        ]
    )
    assert rc == 0
    rec = json.loads(receipt_json.read_text(encoding="utf-8"))
    assert rec["fit_expert_scales"] is True
    assert rec["routed_layers_calibrated"] == 2
    assert rec["mean_mse_after"] < 0.65 * rec["mean_mse_before"]
    for layer_rep in rec["layers"]:
        assert layer_rep["mse_after_full"] < layer_rep["mse_before"]
        for s_val in layer_rep["expert_scales"]:
            assert 0.75 <= s_val <= 1.10

    # Stop monkeypatching `safe_open` so `verify_append_updates` & `export_gguf` can run their independent checks.
    monkeypatch.undo()

    # CLI with DEFAULT args (no --fold-down-scale, default beta=1.0): only router tensors change on disk.
    default_dir = tmp_path / "merged_3x1_ridge_default"
    rc_def = ridge_cli_main(
        [
            "--model", str(merged_dir),
            "--out", str(default_dir),
            "--data-families", str(fams_json),
            "--seq-len", "64",
            "--tokens-per-expert", "256",
        ]
    )
    assert rc_def == 0
    def_rec = json.loads((default_dir / "ridge_router_calibration_receipt.json").read_text(encoding="utf-8"))
    assert def_rec["fit_expert_scales"] is False and def_rec["beta"] == 1.0
    base_sd_files, _ = load_safetensors_state_dict_no_mmap(merged_dir)
    def_sd_files, _ = load_safetensors_state_dict_no_mmap(default_dir)
    changed_default = sorted(k for k in base_sd_files if not torch.equal(base_sd_files[k], def_sd_files[k]))
    assert changed_default == sorted(k for k in base_sd_files if k.endswith(".ffn.router.weight"))
    assert len(changed_default) == 2
    assert def_rec["mean_mse_after"] < def_rec["mean_mse_before"]

    # Frozen core, shared_expert, and `exp_probs_b` must be 100% bit-identical to `merged_dir`!
    orig_sd, _ = load_safetensors_state_dict_no_mmap(merged_dir)
    cal_sd, _ = load_safetensors_state_dict_no_mmap(calibrated_dir)
    assert set(orig_sd.keys()) == set(cal_sd.keys())
    routers_moved = 0
    downs_moved = 0
    for k in orig_sd:
        if k.endswith(".ffn.router.weight"):
            assert not torch.equal(orig_sd[k], cal_sd[k])
            routers_moved += 1
        elif ".ffn.experts." in k and k.endswith(".down_proj.weight"):
            assert not torch.equal(orig_sd[k], cal_sd[k])
            downs_moved += 1
        else:
            assert torch.equal(orig_sd[k], cal_sd[k]), f"Frozen tensor {k} modified by ridge calibration!"
    assert routers_moved == 2
    assert downs_moved == 6

    growth_ver = verify_append_updates(
        merged_dir,
        calibrated_dir,
        expert_indices=[0, 1, 2],
        router_trained=True,
    )
    assert growth_ver["passed"] is True, f"verify_append_updates failed: {growth_ver}"
    assert growth_ver["router_biases_changed"] == 0

    # Export both uncalibrated and ridge-calibrated checkpoints to GGUF v3 (`glm4moe`) and verify 100% schema invariance.
    gguf_before = export_orrery_to_gguf(
        merged_dir,
        tmp_path / "before.gguf",
        outtype="f32",
        write_modelfile=False,
    )
    gguf_after = export_orrery_to_gguf(
        calibrated_dir,
        tmp_path / "after.gguf",
        outtype="f32",
        write_modelfile=False,
    )
    assert gguf_before["architecture"] == "glm4moe"
    assert gguf_after["architecture"] == "glm4moe"
    assert gguf_after["cplm_sidecar_tensors"] == 0
    assert gguf_after["tensor_count"] == gguf_before["tensor_count"]
    assert gguf_after["kv_count"] == gguf_before["kv_count"]
    assert (tmp_path / "after.gguf").stat().st_size == (tmp_path / "before.gguf").stat().st_size


@pytest.mark.skipif(not WSM_SCRIPT_PATH.is_file(), reason="local workstation WSM script not present in CI")
def test_reviewer_wsm_safe_unpickler_crashed_subdir_and_premerged_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pickle

    wsm = _load_wsm_module()
    ckpt_path = tmp_path / "state.step000000123.pt"
    payload = {
        "format_version": 1,
        "step": 123,
        "tokens_seen": 987654,
        "extra": {
            "run_id": "20261225T080000-r1",
            "metric_f32": np.float32(1.25),
            "module_marker": torch.nn.ReLU(),
        },
        "rng_state": {"numpy": np.random.get_state()},
        "model_state_dict": {"model.w": torch.randn(8, 8)},
    }
    torch.save(payload, ckpt_path)

    def _forbid_full_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("load_state_file must not run when fast zip metadata unpickler succeeds")

    with monkeypatch.context() as mp:
        mp.setattr(wsm, "load_state_file", _forbid_full_load)
        meta = wsm._peek_checkpoint_metadata(ckpt_path)
    assert meta == {"step": 123, "tokens_seen": 987654, "run_id": "20261225T080000-r1"}

    # Fallback path when _SafeMetadataUnpickler raises UnpicklingError on a weights_only-safe checkpoint.
    safe_ckpt_path = tmp_path / "state.step000000124.pt"
    torch.save(
        {
            "format_version": 1,
            "step": 124,
            "tokens_seen": 999999,
            "extra": {"run_id": "20261225T080000-r2"},
            "rng_state": {"numpy": np.random.get_state()},
            "model_state_dict": {"model.w": torch.randn(8, 8)},
        },
        safe_ckpt_path,
    )

    def _raise_unpickling(*_args: Any, **_kwargs: Any) -> Any:
        raise pickle.UnpicklingError("synthetic corrupt metadata stream")

    with monkeypatch.context() as mp:
        mp.setattr(wsm._SafeMetadataUnpickler, "load", _raise_unpickling)
        meta_fb = wsm._peek_checkpoint_metadata(safe_ckpt_path)
    assert meta_fb == {"step": 124, "tokens_seen": 999999, "run_id": "20261225T080000-r2"}

    # Unrelated crashed subdir lacking run.json must NOT block a verified release_dir/latest.json leaf.
    root = tmp_path / "runs_root"
    rel_dir = root / "orrery-expert0-20261225T080000-good"
    runs_dir = root / "runs"
    base_model = OrreryForCausalLM(_make_tiny_3x1_config())
    _save_tiny_hf_release(base_model, rel_dir, dtype=torch.float32)

    good_id = "20261225T080000-good"
    _write_run_ckpt(runs_dir / good_id, run_id=good_id, parent=None, step=10, tokens_seen=1000, state_dict=base_model.state_dict())
    _write_run_ckpt(runs_dir / good_id, run_id=good_id, parent=None, step=20, tokens_seen=2000, state_dict=base_model.state_dict())
    crashed_dir = runs_dir / "20261225T075000-crashed"
    crashed_dir.mkdir(parents=True)
    torch.save({"step": 5, "tokens_seen": 500, "model_state_dict": base_model.state_dict()}, crashed_dir / "state.step000000005.pt")

    wsm_out = tmp_path / "wsm_good_out"
    rec = wsm.run_wsm_merge(
        release_dir=rel_dir,
        runs_dir=runs_dir,
        expert_idx=0,
        out_dir=wsm_out,
        mode="wsm-linear",
        max_ckpts=2,
    )
    assert rec["leaf_run_id"] == good_id
    assert rec["steps"] == [10, 20]

    # Pre-merged reuse validation without local source release/runs_dir.
    ok_pre, reasons_pre = wsm.verify_wsm_receipt_for_reuse(
        wsm_out,
        release_dir=None,
        runs_dir=None,
        expert_idx=0,
        mode="wsm-linear",
        max_ckpts=2,
    )
    assert ok_pre is True and reasons_pre == []

    ok_bad_mode, _ = wsm.verify_wsm_receipt_for_reuse(
        wsm_out,
        release_dir=None,
        runs_dir=None,
        expert_idx=0,
        mode="wsm-sqrt",
        max_ckpts=2,
    )
    assert ok_bad_mode is False

    # Mutated shard must fail pre-merged check.
    st_path = wsm_out / "model.safetensors"
    raw = bytearray(st_path.read_bytes())
    raw[-1] ^= 0x01
    st_path.write_bytes(raw)
    ok_mut, _ = wsm.verify_wsm_receipt_for_reuse(
        wsm_out,
        release_dir=None,
        runs_dir=None,
        expert_idx=0,
        mode="wsm-linear",
        max_ckpts=2,
    )
    assert ok_mut is False

    # CLI check-wsm-reuse --premerged flag returns nonzero on mutated shard.
    rc_mut = wsm.main(
        [
            "--lineage-op", "check-wsm-reuse",
            "--premerged",
            "--wsm-dir", str(wsm_out),
            "--expert-idx", "0",
            "--mode", "wsm-linear",
            "--max-ckpts", "2",
        ]
    )
    assert rc_mut == 2


@pytest.mark.skipif(
    shutil.which("powershell") is None or not POSTTRAIN_PS1_PATH.is_file(),
    reason="local workstation PowerShell scripts not present in CI",
)
def test_reviewer_ridge_meta_assign_bf16_and_dpo_validateset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orrery.calibrate_3x1_router_ridge import _collect_calibrated_state_updates

    torch.manual_seed(55)
    cfg = _make_tiny_3x1_config(use_alf=True)
    src_model = OrreryForCausalLM(cfg)
    bf16_dir = tmp_path / "bf16_3x1"
    _save_tiny_hf_release(src_model, bf16_dir, dtype=torch.bfloat16)

    # Confirm meta + assign=True preserves BF16 checkpoint dtype without FP32 materialization.
    assign_calls: list[bool] = []
    orig_load_sd = torch.nn.Module.load_state_dict

    def _spy_load_sd(self: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        if isinstance(self, OrreryForCausalLM):
            assign_calls.append(bool(kwargs.get("assign", False)))
        return orig_load_sd(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "load_state_dict", _spy_load_sd)
    loaded, _st_dtypes = load_orrery_checkpoint_no_mmap(bf16_dir, device="cpu")
    monkeypatch.undo()

    assert assign_calls == [True]
    assert loaded.model.trunk[0].ffn.experts[0].down_proj.weight.dtype == torch.bfloat16
    assert loaded.model.trunk[0].ffn.exp_probs_b is not None
    assert loaded.model.trunk[0].ffn.exp_probs_b.dtype == torch.float32
    assert not any(t.is_meta for t in (*loaded.parameters(), *loaded.buffers()))

    # `_collect_calibrated_state_updates` must omit `down_proj.weight` when include_down_proj=False.
    router_only_updates = _collect_calibrated_state_updates(loaded, include_down_proj=False)
    assert router_only_updates
    assert all(k.endswith(".ffn.router.weight") for k in router_only_updates)
    full_updates = _collect_calibrated_state_updates(loaded, include_down_proj=True)
    assert any(".down_proj.weight" in k for k in full_updates)

    # `posttrain_3x1_sft_dpo.ps1` must reject unsupported `routers-only` for `-DpoTune`.
    res = _run_powershell(
        POSTTRAIN_PS1_PATH,
        ["-DryRun", "-RepoRoot", str(REPO_ROOT), "-DpoTune", "routers-only", "-PythonExe", sys.executable],
        cwd=tmp_path,
    )
    assert res.returncode != 0
    assert "ValidateSet" in (res.stdout + res.stderr) or "routers-only" in (res.stdout + res.stderr)

    # `merge_and_calibrate_3x1.ps1` must derive remote WSM dir name from `-WsmMode` (no hardcoded wsm_sqrt).
    ps1_text = MERGE_PS1_PATH.read_text(encoding="utf-8")
    assert 'wsm_$($WsmMode -replace \'-\', \'_\')_merged_expert' in ps1_text
    assert 'wsm_sqrt_merged_expert1' not in ps1_text


@pytest.mark.skipif(not WSM_SCRIPT_PATH.is_file(), reason="local workstation WSM script not present in CI")
def test_codeql_path_traversal_and_unpickler_global_allowlist(tmp_path: Path) -> None:
    import io
    import pickle
    import zipfile

    from orrery.calibrate_3x1_router_ridge import _read_tokens_from_manifest_no_mmap

    wsm = _load_wsm_module()

    # 1. `../outside.safetensors` rejected in WSM release fingerprinting & pre-merged receipt validation.
    evil_dir = tmp_path / "evil_rel"
    evil_dir.mkdir()
    (evil_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (evil_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.w": "../outside.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe|outside|traversal"):
        wsm.compute_release_fingerprint(evil_dir)

    bad_rec_dir = tmp_path / "bad_receipt"
    bad_rec_dir.mkdir()
    (bad_rec_dir / "wsm_merge_receipt.json").write_text(
        json.dumps(
            {
                "schema": wsm.WSM_RECEIPT_SCHEMA,
                "expert_idx": 0,
                "mode": "wsm-sqrt",
                "max_ckpts": 4,
                "wsm_script_sha256": wsm.compute_file_sha256(WSM_SCRIPT_PATH),
                "source_release_fingerprint": {"fingerprint_sha256": "abc"},
                "output_shards": [{"name": "../outside.safetensors"}],
            }
        ),
        encoding="utf-8",
    )
    ok_bad, reasons_bad = wsm.verify_wsm_receipt_for_reuse(
        bad_rec_dir, release_dir=None, runs_dir=None, expert_idx=0, mode="wsm-sqrt", max_ckpts=4
    )
    assert ok_bad is False
    assert any("Unsafe" in r or "outside" in r or "traversal" in r for r in reasons_bad)

    # 2. `../outside.safetensors` rejected in ridge loader & manifest shard reader.
    with pytest.raises(ValueError, match="Unsafe|outside|traversal"):
        load_safetensors_state_dict_no_mmap(evil_dir)

    evil_manifest_dir = tmp_path / "evil_manifest"
    evil_manifest_dir.mkdir()
    evil_manifest = evil_manifest_dir / "manifest.json"
    evil_manifest.write_text(
        json.dumps({"format_version": 1, "shards": {"train": {"file": "../outside.bin"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe|outside|traversal"):
        _read_tokens_from_manifest_no_mmap(evil_manifest, 16)

    # 3. `_SafeMetadataUnpickler` rejects dangerous globals (os.system), disallowed builtins, and ext codes.
    unpickler = wsm._SafeMetadataUnpickler(io.BytesIO(b""))
    with pytest.raises(pickle.UnpicklingError, match="Disallowed global"):
        unpickler.find_class("os", "system")
    with pytest.raises(pickle.UnpicklingError, match="Disallowed global"):
        unpickler.find_class("subprocess", "Popen")
    with pytest.raises(pickle.UnpicklingError, match="Disallowed builtin"):
        unpickler.find_class("builtins", "eval")
    with pytest.raises(pickle.UnpicklingError, match="Extension code"):
        unpickler.get_extension(1)

    class _Exploit:
        def __reduce__(self):
            return (os.system, ("echo SHOULD_NOT_RUN",))

    evil_zip = tmp_path / "evil_meta.step000000001.pt"
    buf = io.BytesIO()
    pickle.dump({"step": 1, "extra": _Exploit()}, buf)
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
    # Must refuse inside _SafeMetadataUnpickler and fail closed in load_state_file (weights_only=True).
    with pytest.raises(Exception):
        wsm._peek_checkpoint_metadata(evil_zip)
