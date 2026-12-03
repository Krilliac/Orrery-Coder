"""Export a Round-12 selected Orrery checkpoint to F16 GGUF using REPO/orrery/export_gguf.py.

Verifies config logit_softcap == 30.0, embeds required Orrery softcap/provenance GGUF
metadata + TOOL_CHAT_TEMPLATE for the pinned CPU Sonder runner, and checks SHA-256 & headers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.modules["fla"] = None

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
REPO = WORK / "publish-orrery" / "repository"
sys.path.insert(0, str(REPO))

from orrery import export_gguf  # noqa: E402
from orrery.posttrain_code import TOOL_CHAT_TEMPLATE  # noqa: E402


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _checkpoint_manifest(model_dir: Path) -> tuple[str, dict[str, str]]:
    single = model_dir / "model.safetensors"
    if single.is_file():
        files = {"model.safetensors": _sha256(single)}
    else:
        idx_path = model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing model.safetensors(.index.json) in {model_dir}")
        idx = json.loads(idx_path.read_text(encoding="utf8"))
        shard_names = sorted(set(idx["weight_map"].values()))
        files = {"model.safetensors.index.json": _sha256(idx_path)}
        for name in shard_names:
            files[name] = _sha256(model_dir / name)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return digest, files


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selection", type=Path, default=None, help="Optional SELECTION.json receipt path")
    p.add_argument("--name", default="Orrery dense 1.01B Round-12")
    args = p.parse_args()

    model_dir = args.model.resolve()
    out_path = args.out.resolve()
    if out_path.exists():
        raise FileExistsError(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf8"))
    softcap = float(cfg.get("logit_softcap", 0.0))
    if abs(softcap - 30.0) > 1e-6:
        raise ValueError(f"Expected checkpoint logit_softcap=30.0, got {softcap}")

    manifest_sha256, checkpoint_files = _checkpoint_manifest(model_dir)

    growth_path = model_dir / "growth.json"
    if not growth_path.is_file():
        growth_path = WORK / "orrery-round11" / "full-training" / "step-1536" / "growth.json"
    growth = json.loads(growth_path.read_text(encoding="utf8")) if growth_path.is_file() else {}
    base_sha = str(growth.get("base_sha256", "unknown"))
    adapter_sha = str(growth.get("adapter_sha256", "unknown"))

    original_tokens = export_gguf._load_tokenizer_payload
    original_writer = export_gguf.GGUFWriter

    def load_tokens(*values, **kwargs):
        payload = original_tokens(*values, **kwargs)
        payload["chat_template"] = (
            TOOL_CHAT_TEMPLATE.replace("{{ bos_token }}", "", 1)
            if payload["add_bos_token"]
            else TOOL_CHAT_TEMPLATE
        )
        return payload

    class WithOrreryMetadata(original_writer):
        def __init__(self, *values, **kwargs):
            super().__init__(*values, **kwargs)
            self.add_float32("orrery.required_final_logit_softcap", 30.0)
            self.add_string("orrery.base_sha256", base_sha)
            self.add_string("orrery.adapter_sha256", adapter_sha)
            self.add_string("orrery.checkpoint_manifest_sha256", manifest_sha256)
            self.add_string("orrery.runtime_contract", "Apply float32 30*tanh(raw_logits/30) before sampling.")

    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".gguf-export-") as scratch:
        staged = Path(scratch) / out_path.name
        try:
            export_gguf.GGUFWriter = WithOrreryMetadata
            export_gguf._load_tokenizer_payload = load_tokens
            export_info = export_gguf.export_orrery_to_gguf(
                model_dir,
                staged,
                outtype="f16",
                model_name=args.name,
                allow_softcap_drop=True,
            )
        finally:
            export_gguf.GGUFWriter = original_writer
            export_gguf._load_tokenizer_payload = original_tokens

        header = export_gguf.read_gguf_header(staged)
        meta = header["metadata"]
        if meta.get("general.architecture") != "qwen3":
            raise ValueError(f"Unexpected GGUF arch: {meta.get('general.architecture')}")
        if int(meta.get("qwen3.block_count", -1)) != int(cfg["num_hidden_layers"]):
            raise ValueError("GGUF block_count mismatch")
        if int(meta.get("qwen3.embedding_length", -1)) != int(cfg["hidden_size"]):
            raise ValueError("GGUF embedding_length mismatch")
        if int(meta.get("qwen3.feed_forward_length", -1)) != int(cfg["intermediate_size"]):
            raise ValueError("GGUF feed_forward_length mismatch")
        if abs(float(meta.get("orrery.required_final_logit_softcap", 0.0)) - 30.0) > 1e-6:
            raise ValueError("GGUF missing orrery.required_final_logit_softcap == 30.0")
        if meta.get("orrery.checkpoint_manifest_sha256") != manifest_sha256:
            raise ValueError("GGUF checkpoint manifest SHA-256 mismatch")

        gguf_sha256 = _sha256(staged)
        staged.replace(out_path)

    export_info["output_path"] = str(out_path)
    receipt = {
        "sha256": gguf_sha256,
        "source": str(model_dir),
        "config_sha256": _sha256(model_dir / "config.json"),
        "checkpoint_manifest_sha256": manifest_sha256,
        "checkpoint_files": checkpoint_files,
        "selection_path": str(args.selection.resolve()) if args.selection else None,
        "selection_sha256": _sha256(args.selection) if args.selection and args.selection.is_file() else None,
        "logit_softcap_verified": 30.0,
        "export": export_info,
        "header_verified": {
            "version": header["version"],
            "tensor_count": header["tensor_count"],
            "kv_count": header["kv_count"],
            "general.architecture": meta.get("general.architecture"),
            "qwen3.block_count": meta.get("qwen3.block_count"),
            "qwen3.embedding_length": meta.get("qwen3.embedding_length"),
            "qwen3.feed_forward_length": meta.get("qwen3.feed_forward_length"),
            "qwen3.context_length": meta.get("qwen3.context_length"),
            "orrery.required_final_logit_softcap": meta.get("orrery.required_final_logit_softcap"),
            "orrery.loop_cond_folded": meta.get("orrery.loop_cond_folded"),
            "tokenizer.ggml.add_bos_token": meta.get("tokenizer.ggml.add_bos_token"),
        },
        "seconds": round(time.monotonic() - started, 2),
    }
    out_path.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"sha256": gguf_sha256, "bytes": export_info["file_size_bytes"], "seconds": receipt["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
