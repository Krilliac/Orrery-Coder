"""CPU-only standard Hugging Face package smoke; no checkout class imports."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError("Refusing to overwrite an existing release-smoke receipt")
    began = time.monotonic()
    report = {"kind": "independent-standard-huggingface-cpu-package-smoke",
              "started_utc": datetime.now(timezone.utc).isoformat(), "model": str(args.model.resolve()),
              "python": sys.executable, "pid": os.getpid(), "passed": False,
              "local_files_only": True, "trust_remote_code": True,
              "requested_dtype": "bfloat16", "source_class_imports": False,
              "heldout_inputs": False, "input": "Harmless synthetic check: write OK.",
              "environment": {key: os.environ.get(key) for key in
                  ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_MODULES_CACHE")},
              "stage": "imports"}
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_default_device("cpu")
        report["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
        report["threads"] = {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()}
        root = args.model.resolve(strict=True)
        report["package_metadata_sha256"] = {name: digest(root / name) for name in
            ("config.json", "tokenizer.json", "tokenizer_config.json", "export_integrity.json", "posttraining.json") if (root / name).is_file()}
        report["weights"] = [{"name": p.name, "bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(root.glob("*.safetensors"))]
        report["stage"] = "auto_tokenizer"
        token = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=True)
        native_template = token.chat_template
        if not isinstance(native_template, str) or not native_template.strip():
            raise ValueError("Package tokenizer has no native chat template")
        messages = [{"role": "user", "content": report["input"]}]
        rendered = token.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        report["tokenizer"] = {"class": type(token).__name__, "vocabulary": len(token),
            "native_chat_template_sha256": hashlib.sha256(native_template.encode()).hexdigest(),
            "native_template_renders_user_and_assistant": report["input"] in rendered and "assistant" in rendered,
            "rendered": rendered}
        encoded = token(rendered, add_special_tokens=False, return_tensors="pt")
        report["stage"] = "auto_model_load"
        started = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
            trust_remote_code=True, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        report["load_seconds"] = round(time.monotonic() - started, 4)
        model.eval()
        inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
        parameters = list(model.parameters())
        report["model_checks"] = {
            "class": type(model).__name__, "class_module": type(model).__module__,
            "config_vocabulary": model.config.vocab_size, "input_rows": inputs.weight.shape[0],
            "output_rows": outputs.weight.shape[0], "configured_tied": model.config.tie_word_embeddings,
            "tied_same_parameter": inputs.weight is outputs.weight,
            "tied_same_storage": inputs.weight.data_ptr() == outputs.weight.data_ptr(),
            "all_parameters_cpu": all(p.device.type == "cpu" for p in parameters),
            "all_buffers_cpu": all(b.device.type == "cpu" for b in model.buffers()),
            "parameter_dtypes": dict(Counter(str(p.dtype) for p in parameters)),
            "parameters": sum(p.numel() for p in parameters),
        }
        report["stage"] = "forward"
        started = time.monotonic()
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False, return_dict=True).logits
        report["forward"] = {"seconds": round(time.monotonic() - started, 4), "shape": list(logits.shape),
            "dtype": str(logits.dtype), "finite": bool(torch.isfinite(logits).all().item()),
            "max_abs": float(logits.float().abs().max().item())}
        del logits
        report["stage"] = "generate"
        started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=2, min_new_tokens=2,
                do_sample=False, use_cache=True, pad_token_id=token.pad_token_id,
                eos_token_id=token.eos_token_id)
        tail = generated[0, encoded["input_ids"].shape[1]:].tolist()
        report["generation"] = {"seconds": round(time.monotonic() - started, 4), "new_tokens": len(tail),
            "token_ids": tail, "decoded": token.decode(tail, skip_special_tokens=False), "decode": "greedy"}
        checks = report["model_checks"]
        report["cuda_initialized"] = torch.cuda.is_initialized()
        report["passed"] = all((
            report["tokenizer"]["native_template_renders_user_and_assistant"],
            len(token) == checks["config_vocabulary"] == checks["input_rows"] == checks["output_rows"],
            checks["configured_tied"], checks["tied_same_parameter"], checks["tied_same_storage"],
            checks["all_parameters_cpu"], checks["all_buffers_cpu"],
            set(checks["parameter_dtypes"]) == {"torch.bfloat16"},
            report["forward"]["finite"], report["forward"]["shape"][-1] == len(token),
            len(tail) == 2, all(0 <= index < len(token) for index in tail),
            token.chat_template == native_template, not report["cuda_initialized"],
        ))
        report["stage"] = "complete"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)[:3000], "traceback": traceback.format_exc()[-6000:]}
    report["seconds"] = round(time.monotonic() - began, 4)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with args.receipt.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "stage": report["stage"], "seconds": report["seconds"],
                      "receipt": str(args.receipt), "error": report.get("error", {}).get("message")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
