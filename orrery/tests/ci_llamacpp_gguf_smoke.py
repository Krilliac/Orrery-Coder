"""CI smoke runner: real llama.cpp GGUF export, llama-quantize, and llama-cli CPU inference.

Builds tiny Dense (`qwen3`) and fine-grained FlexOlmo MoE (`glm4moe`) checkpoints, exports
them via `orrery.export_gguf`, quantizes them via a real `llama-quantize` binary (including
`--tensor-type` overrides), and executes real CPU token generation via `llama-completion` or
`llama-cli` to catch GGUF layout / quantization CLI / loader mismatches in CI.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header
from orrery.grow_model import grow_orrery
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir


def _find_binary(bin_dir: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        for cand in (bin_dir / name, *bin_dir.rglob(name)):
            if cand.is_file():
                return cand
    return None


def _save_tiny_gguf_ready_dense(dst: Path, tok_dir: Path) -> None:
    vocab_size = len(json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"])
    cfg = OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=256,
        intermediate_size=512,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=32,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_experts=1,
        num_experts_per_tok=1,
        use_engram=False,
        attn_value_residual=False,  # stock upstream llama.cpp (without SI patch 0004)
        logit_softcap=0.0,
        tie_word_embeddings=True,
        max_position_embeddings=256,
    )
    torch.manual_seed(42)
    model = OrreryForCausalLM(cfg).to(dtype=torch.float32).eval()
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = tok_dir / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)


def _run_llama_generate(gen_bin: Path, gguf_path: Path, lib_dir: Path) -> str:
    env = dict(os.environ)
    if sys.platform != "win32":
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev}" if prev else str(lib_dir)
    mode_flag = "--single-turn" if gen_bin.stem.lower() == "llama-cli" else "-no-cnv"
    cmd = [
        str(gen_bin),
        "-m",
        str(gguf_path),
        "-ngl",
        "0",
        "-c",
        "256",
        "-t",
        "2",
        mode_flag,
        "-p",
        "def add(a, b):",
        "-n",
        "12",
        "--temp",
        "0",
        "--seed",
        "1",
        "--ignore-eos",
        "--no-display-prompt",
    ]
    proc = subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{gen_bin.name} failed (rc={proc.returncode}) on {gguf_path.name}:\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
        )
    if not proc.stdout:
        raise RuntimeError(f"{gen_bin.name} emitted empty stdout on {gguf_path.name}")
    return proc.stdout.strip() or repr(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-bin-dir", type=Path, default=None, help="Directory containing llama-quantize and llama-completion/llama-cli")
    parser.add_argument("--dry-run", action="store_true", help="Export GGUFs and verify headers without invoking llama.cpp binaries")
    args = parser.parse_args()

    tok_dir = tiny_tokenizer_dir()
    with tempfile.TemporaryDirectory(prefix="orrery_llamacpp_ci_") as td:
        work = Path(td)
        dense_dir = work / "dense"
        moe_dir = work / "moe4_half"
        _save_tiny_gguf_ready_dense(dense_dir, tok_dir)
        grow_orrery(
            dense_dir,
            moe_dir,
            num_experts=4,
            num_experts_per_tok=2,
            expert_intermediate_size=256,
        )

        dense_f16 = work / "dense_f16.gguf"
        moe_f16 = work / "moe_f16.gguf"
        export_orrery_to_gguf(dense_dir, dense_f16, outtype="f16", write_modelfile=False)
        export_orrery_to_gguf(moe_dir, moe_f16, outtype="f16", write_modelfile=False)

        assert read_gguf_header(dense_f16)["metadata"]["general.architecture"] == "qwen3"
        moe_meta = read_gguf_header(moe_f16)["metadata"]
        assert moe_meta["general.architecture"] == "glm4moe"
        assert moe_meta["glm4moe.expert_shared_count"] == 2

        if args.dry_run:
            print(json.dumps({"status": "dry_run_ok", "dense": dense_f16.name, "moe": moe_f16.name}))
            return 0

        if args.llama_bin_dir is None:
            raise ValueError("--llama-bin-dir is required unless --dry-run is passed")

        q_bin = _find_binary(args.llama_bin_dir, ("llama-quantize", "llama-quantize.exe"))
        gen_bin = _find_binary(
            args.llama_bin_dir,
            ("llama-completion", "llama-completion.exe", "llama-cli", "llama-cli.exe"),
        )
        if q_bin is None or gen_bin is None:
            raise FileNotFoundError(f"Could not find llama-quantize ({q_bin}) and llama-completion/llama-cli ({gen_bin}) in {args.llama_bin_dir}")

        lib_dir = q_bin.parent
        env = dict(os.environ)
        if sys.platform != "win32":
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev}" if prev else str(lib_dir)

        # 1. Quantize dense F16 -> Q4_K_M with ResFormer-style --tensor-type override flag
        dense_q4 = work / "dense_q4km.gguf"
        q_res = subprocess.run(
            [str(q_bin), "--tensor-type", "blk.0.attn_v.weight=f16", str(dense_f16), str(dense_q4), "Q4_K_M"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        if q_res.returncode != 0:
            raise RuntimeError(f"llama-quantize dense Q4_K_M failed:\n{q_res.stdout}\n{q_res.stderr}")
        q4_tensors = read_gguf_header(dense_q4)["tensors"]
        # GGUF type 1 == GGML_TYPE_F16: prove --tensor-type override actually took effect
        if q4_tensors["blk.0.attn_v.weight"]["type"] != 1:
            raise RuntimeError(
                f"Expected blk.0.attn_v.weight to remain F16 (type=1), got {q4_tensors['blk.0.attn_v.weight']}"
            )
        if dense_q4.stat().st_size >= dense_f16.stat().st_size:
            raise RuntimeError(
                f"Expected quantized Q4_K_M ({dense_q4.stat().st_size} B) < F16 ({dense_f16.stat().st_size} B)"
            )

        # 2. Quantize fine-grained glm4moe F16 -> Q8_0
        moe_q8 = work / "moe_q8_0.gguf"
        q_moe = subprocess.run(
            [str(q_bin), str(moe_f16), str(moe_q8), "Q8_0"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        if q_moe.returncode != 0:
            raise RuntimeError(f"llama-quantize glm4moe Q8_0 failed:\n{q_moe.stdout}\n{q_moe.stderr}")
        if moe_q8.stat().st_size >= moe_f16.stat().st_size:
            raise RuntimeError(
                f"Expected quantized Q8_0 ({moe_q8.stat().st_size} B) < F16 ({moe_f16.stat().st_size} B)"
            )

        # 3. Run real CPU token generation on BOTH quantized GGUFs
        gen_lib_dir = gen_bin.parent
        dense_out = _run_llama_generate(gen_bin, dense_q4, gen_lib_dir)
        moe_out = _run_llama_generate(gen_bin, moe_q8, gen_lib_dir)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "quantize_bin": q_bin.name,
                    "gen_bin": gen_bin.name,
                    "dense_q4km_bytes": dense_q4.stat().st_size,
                    "moe_q8_0_bytes": moe_q8.stat().st_size,
                    "dense_sample": dense_out[:120],
                    "moe_sample": moe_out[:120],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
