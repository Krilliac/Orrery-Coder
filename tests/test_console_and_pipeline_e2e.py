"""End-to-end CPU subprocess tests for console.py and the full Orrery release pipeline seam.

Exercises real CLI subprocesses with zero network calls and zero GPU usage:
  1. `console.py --device cpu --local-files-only` across `--smoke`, `--chat`, and `--raw` FIM.
  2. Full release seam: save trainer states -> `export_training_core.py` ->
     `average_checkpoints.py --mode wsm-1sqrt` -> `grow_model.py` (`1->3`, `3->5 --append-experts`,
     and fine-grained `--expert-intermediate-size`) -> `export_gguf.py` (dense `qwen3` + MoE
     `glm4moe` with ResFormer `attn_value_residual=True`) -> `console.py --smoke`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from orrery.checkpointing import CheckpointRotator
from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import read_gguf_header
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.release_hygiene import copy_remote_code, scrub_release_files
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

ROOT = Path(__file__).resolve().parent.parent
TOK_CACHE = tiny_tokenizer_dir()


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["PYTHONUTF8"] = "1"
    env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
    return env


def _tiny_resformer_cfg() -> OrreryConfig:
    vocab_size = len(json.loads((TOK_CACHE / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"])
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_experts=1,
        num_experts_per_tok=1,
        use_engram=False,
        attn_value_residual=True,
        logit_softcap=0.0,
        tie_word_embeddings=True,
        max_position_embeddings=128,
    )


def _bias_printable_token(model: OrreryForCausalLM) -> None:
    """Give a real printable ASCII token a clean positive bias so tiny random-init --smoke emits non-whitespace text."""
    vocab = json.loads((TOK_CACHE / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    target_id = next(
        (tid for tok, tid in vocab.items() if tid >= 32 and tok.isalpha() and len(tok) >= 2),
        65,
    )
    with torch.no_grad():
        # Gently align output row `target_id` with positive norm weight so greedy decoding is printable, not spaces
        model.model.embed_tokens.weight[target_id].fill_(0.5)
        model.model.norm.weight.fill_(1.0)


def _save_console_ckpt(dst: Path, *, seed: int = 11) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    model = OrreryForCausalLM(_tiny_resformer_cfg()).to(dtype=torch.bfloat16).eval()
    _bias_printable_token(model)
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = TOK_CACHE / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)
    copy_remote_code(dst)
    scrub_release_files(dst)
    return model


def _run(cmd: list[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"Command failed (rc={proc.returncode}): {cmd}\n"
        f"--- STDOUT ---\n{proc.stdout[-1500:]}\n--- STDERR ---\n{proc.stderr[-1500:]}"
    )
    return proc


def test_console_cli_subprocess_cpu_smoke_chat_and_raw_fim(tmp_path: Path):
    ckpt_dir = tmp_path / "tiny_resformer_ckpt"
    _save_console_ckpt(ckpt_dir, seed=23)

    base_cmd = [
        sys.executable,
        str(ROOT / "console.py"),
        "--model",
        str(ckpt_dir),
        "--device",
        "cpu",
        "--dtype",
        "fp32",
        "--threads",
        "2",
        "--local-files-only",
    ]

    # 1. --smoke end-to-end CLI check
    smoke = _run([*base_cmd, "--smoke"])
    assert "[smoke:" in smoke.stdout
    assert "tok/s]" in smoke.stdout

    # 2. --chat single-turn ChatML CLI check
    chat = _run([*base_cmd, "--chat", "--max-new-tokens", "8", "--temperature", "0.0", "--prompt", "Hello Orrery!"])
    assert "tok/s]" in chat.stdout

    # 3. --raw IDE FIM CLI check
    fim_prompt = "<|fim_prefix|>def add(a, b):\n    <|fim_suffix|>\n<|fim_middle|>"
    fim = _run([*base_cmd, "--raw", "--max-new-tokens", "8", "--temperature", "0.0", "--prompt", fim_prompt])
    assert "tok/s]" in fim.stdout

    # 4. ci_real_1b_cpu_smoke.py local smoke driver check
    receipt_path = tmp_path / "real_smoke_receipt.json"
    _run(
        [
            sys.executable,
            str(ROOT / "orrery" / "tests" / "ci_real_1b_cpu_smoke.py"),
            "--model",
            str(ckpt_dir),
            "--threads",
            "2",
            "--dtype",
            "fp32",
            "--local-files-only",
            "--allow-repetition-loop",
            "--out-json",
            str(receipt_path),
        ]
    )
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert rec["passed"] is True and rec["token_glitch_count"] == 0


class _DummyLoader:
    def state_dict(self) -> dict[str, int]:
        return {"cursor": 0}


def test_end_to_end_export_wsm_grow_gguf_and_console_seam(tmp_path: Path):
    """Chain export_training_core -> WSM average -> grow (1->3, 3->5, fine-grained) -> GGUF -> console."""
    cfg = _tiny_resformer_cfg()
    recorded_cfg = dict(cfg.to_dict(), __recorded__=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"shards": []}\n', encoding="utf-8")

    # 1. Save two trainer states and export each via export_training_core.py
    rotator = CheckpointRotator(tmp_path / "train_out", keep_last=4)
    exported_dirs: list[Path] = []
    for step, tok_seen, seed in ((2, 1000, 31), (4, 2000, 37)):
        torch.manual_seed(seed)
        model = OrreryForCausalLM(cfg).to(dtype=torch.bfloat16)
        _bias_printable_token(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        info = rotator.save(
            step=step,
            tokens_seen=tok_seen,
            model=model,
            optimizer=opt,
            loader=_DummyLoader(),
            tokenizer_dir=TOK_CACHE,
            manifest_path=manifest_path,
            extra={"run_config": {"model_config": recorded_cfg}},
        )
        out_dir = tmp_path / f"exported_step_{step}"
        _run(
            [
                sys.executable,
                "-m",
                "orrery.export_training_core",
                "--state",
                str(info["path"]),
                "--tokenizer",
                str(TOK_CACHE),
                "--out",
                str(out_dir),
            ]
        )
        exported_dirs.append(out_dir)

    # 2. WSM checkpoint averaging (wsm-1sqrt)
    avg_dir = tmp_path / "stage2_winner"
    _run(
        [
            sys.executable,
            "-m",
            "orrery.average_checkpoints",
            "--inputs",
            str(exported_dirs[0]),
            str(exported_dirs[1]),
            "--out",
            str(avg_dir),
            "--mode",
            "wsm-1sqrt",
            "--tokens",
            "1000",
            "2000",
        ]
    )
    assert (avg_dir / "average_receipt.json").is_file()

    # 3. Grow dense -> 3-expert full-width -> 5-expert appended, plus 4-expert fine-grained quarter-width
    moe3_dir = tmp_path / "moe3"
    moe5_dir = tmp_path / "moe5"
    moe4_fg_dir = tmp_path / "moe4_fg"
    _run([sys.executable, str(ROOT / "orrery" / "grow_model.py"), "--src", str(avg_dir), "--dst", str(moe3_dir), "--num-experts", "3", "--top-k", "2"])
    _run([sys.executable, str(ROOT / "orrery" / "grow_model.py"), "--src", str(moe3_dir), "--dst", str(moe5_dir), "--num-experts", "5", "--append-experts"])
    _run(
        [
            sys.executable,
            str(ROOT / "orrery" / "grow_model.py"),
            "--src",
            str(avg_dir),
            "--dst",
            str(moe4_fg_dir),
            "--num-experts",
            "4",
            "--top-k",
            "2",
            "--expert-intermediate-size",
            "16",
        ]
    )

    # 4. Export dense stage2_winner (qwen3), appended 5-expert MoE, and fine-grained 4-expert MoE (glm4moe) to GGUF
    dense_gguf = tmp_path / "stage2_winner.gguf"
    moe5_gguf = tmp_path / "moe5_appended.gguf"
    moe_gguf = tmp_path / "moe4_fg.gguf"
    _run([sys.executable, "-m", "orrery.export_gguf", "--ckpt", str(avg_dir), "--out", str(dense_gguf), "--outtype", "bf16", "--no-modelfile"])
    _run([sys.executable, "-m", "orrery.export_gguf", "--ckpt", str(moe5_dir), "--out", str(moe5_gguf), "--outtype", "bf16", "--no-modelfile"])
    _run([sys.executable, "-m", "orrery.export_gguf", "--ckpt", str(moe4_fg_dir), "--out", str(moe_gguf), "--outtype", "bf16", "--no-modelfile"])

    dense_meta = read_gguf_header(dense_gguf)["metadata"]
    assert dense_meta["general.architecture"] == "qwen3"
    assert dense_meta["qwen3.attention.value_residual"] is True

    moe5_meta = read_gguf_header(moe5_gguf)["metadata"]
    assert moe5_meta["general.architecture"] == "glm4moe"
    assert moe5_meta["glm4moe.attention.value_residual"] is True
    assert moe5_meta["glm4moe.expert_count"] == 5
    assert moe5_meta["glm4moe.expert_shared_count"] == 1

    moe_meta = read_gguf_header(moe_gguf)["metadata"]
    assert moe_meta["general.architecture"] == "glm4moe"
    assert moe_meta["glm4moe.attention.value_residual"] is True
    assert moe_meta["glm4moe.expert_count"] == 4
    assert moe_meta["glm4moe.expert_shared_count"] == 4

    # 5. Serve the WSM-averaged stage2_winner through console.py --device cpu --smoke
    smoke = _run(
        [
            sys.executable,
            str(ROOT / "console.py"),
            "--model",
            str(avg_dir),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--threads",
            "2",
            "--local-files-only",
            "--smoke",
        ]
    )
    assert "[smoke:" in smoke.stdout
