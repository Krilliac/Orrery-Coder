"""Bounded forward-only sampling on the approved private Radeon workload."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib
import json
import os
import time

os.environ.update(HIP_VISIBLE_DEVICES="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "model"
EXPECTED = "45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def adapter_apply(model, path):
    import torch
    from safetensors.torch import load_file
    class Projection(torch.nn.Module):
        def __init__(self, base, a, b):
            super().__init__()
            self.weight, self.bias = base.weight, base.bias
            self.in_features, self.out_features = base.in_features, base.out_features
            self.lora_A = torch.nn.Parameter(a.to(base.weight.device))
            self.lora_B = torch.nn.Parameter(b.to(base.weight.device))
        def forward(self, value):
            f = torch.nn.functional.linear
            base = f(value, self.weight, self.bias)
            delta = f(f(value, self.lora_A.to(value.dtype)), self.lora_B.to(value.dtype))
            return base + delta.to(base.dtype)
    weights = load_file(str(path))
    modules = sorted({key.rsplit(".", 1)[0] for key in weights})
    if len(modules) != 80 or len(weights) != 160:
        raise ValueError("Expected 80 rank-eight trunk adapter projections")
    for name in modules:
        if not name.startswith("model.trunk.") or name.rsplit(".", 1)[-1] not in {"q_proj", "v_proj", "o_proj", "down_proj"}:
            raise ValueError("Unexpected adapter target")
        layer = model.get_submodule(name)
        a, b = weights[name + ".lora_A"], weights[name + ".lora_B"]
        if a.shape != (8, layer.in_features) or b.shape != (layer.out_features, 8):
            raise ValueError("Adapter shape mismatch")
        owner, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(owner), leaf, Projection(layer, a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--input-sha", required=True)
    parser.add_argument("--adapter-sha")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--deadline")
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum() or args.samples not in (1, 3):
        raise ValueError("Invalid fixed job arguments")
    started = time.monotonic()
    input_path = HERE / "inputs" / (args.tag + ".json")
    if sha(input_path) != args.input_sha:
        raise ValueError("Input SHA mismatch")
    rows = json.loads(input_path.read_text())
    if any(row.get("split") not in ("train", "dev") for row in rows):
        raise ValueError("Explicit train/dev split required")
    if len({row["split"] for row in rows}) != 1:
        raise ValueError("Do not mix train and development workloads")
    out = HERE / args.tag
    out.mkdir(exist_ok=False)
    begin = utc()
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    torch.set_num_threads(1)
    if "9060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected Radeon 9060")
    manifest = json.loads((HERE.parent / "model-manifest.json").read_text())
    for name, info in manifest["files"].items():
        if sha(BASE / name) != info["sha256"]:
            raise ValueError("Resident model bytes changed")
    assert manifest["files"]["model.safetensors"]["sha256"] == EXPECTED
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, trust_remote_code=True, dtype=torch.float32).to("cuda").eval()
    model.tie_weights()
    if args.adapter_sha:
        adapter = HERE / "adapters" / (args.tag + ".safetensors")
        if sha(adapter) != args.adapter_sha:
            raise ValueError("Adapter SHA mismatch")
        adapter_apply(model, adapter)
        model.eval()
    token = PreTrainedTokenizerFast.from_pretrained(BASE, local_files_only=True)
    backend = importlib.import_module(model.__class__.__module__).set_attention_backend(model, "auto")
    load_seconds = time.monotonic() - started
    generation_start = time.monotonic()
    eos = [token.eos_token_id, token.convert_tokens_to_ids("<|im_end|>")]
    completed, total_tokens = 0, 0
    with (out / "candidates.jsonl").open("x", encoding="utf8") as stream:
        for index, row in enumerate(rows):
            if time.monotonic() - started > args.max_seconds:
                break
            if args.deadline and datetime.now(timezone.utc) >= datetime.fromisoformat(args.deadline):
                break
            ids = token.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True, return_dict=False)
            if len(ids) + 160 > 2048:
                raise ValueError("Context length exceeded")
            taskstart, taskutc = time.monotonic(), utc()
            answers = []
            for count, sample in ((1, False), (args.samples, True)):
                torch.manual_seed(707191 + index * 13 + int(sample))
                batch = torch.tensor([ids] * count, device="cuda")
                opts = dict(max_new_tokens=160, do_sample=sample, eos_token_id=eos, pad_token_id=token.pad_token_id, use_cache=True)
                if sample:
                    opts.update(temperature=args.temperature, top_p=.95)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model.generate(input_ids=batch, attention_mask=torch.ones_like(batch), **opts)
                for sequence in result[:, len(ids):].cpu().tolist():
                    end = next((i + 1 for i, key in enumerate(sequence) if key in eos), len(sequence))
                    tail = sequence[:end]
                    total_tokens += len(tail)
                    answers.append({"text": token.decode(tail, skip_special_tokens=True).strip(), "tokens": len(tail), "token_ids": tail})
            record = {"id": row["id"], "family": row["family"], "split": row["split"], "candidates": answers, "prompt_tokens": len(ids), "prompt_token_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "task_seconds": time.monotonic() - taskstart, "task_start_utc": taskutc, "task_end_utc": utc()}
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            completed += 1
            print("TASK", completed, row["id"], round(record["task_seconds"], 2), flush=True)
    receipt = {"complete": completed == len(rows), "bounded_stop": completed < len(rows), "tasks": completed, "requested_tasks": len(rows), "input_sha256": args.input_sha, "candidate_sha256": sha(out / "candidates.jsonl"), "adapter_sha256": args.adapter_sha, "weights_sha256": EXPECTED, "worker_sha256": sha(Path(__file__)), "start_utc": begin, "end_utc": utc(), "load_verify_seconds": load_seconds, "generation_seconds": time.monotonic() - generation_start, "worker_seconds": time.monotonic() - started, "tokens": total_tokens, "master_dtype": "float32", "autocast_dtype": "bfloat16", "attention_blocks": backend, "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "split": rows[0]["split"] if rows else None}
    (out / "generation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("COMPLETE", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
