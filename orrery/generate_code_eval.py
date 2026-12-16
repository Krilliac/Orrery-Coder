"""Generate one auditable completion per evaluation prompt with Orrery or a compatible chat model."""
import argparse
import json
from pathlib import Path
import time

import torch
from transformers import PreTrainedTokenizerFast

from orrery.coder_chat import generate_responses
from orrery.coder_retrieval import ExampleIndex
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.posttrain_code import configure_chat_tokenizer
from orrery.train_lm import place_model_on_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("native", "bf16", "fp8", "mxfp8", "int4", "nvfp4"), default="bf16")
    parser.add_argument("--quantize-lm-head", action="store_true")
    parser.add_argument("--no-fast-inference", action="store_true")
    parser.add_argument("--retrieval-index", type=Path)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--attempt-prefix", help="Unique run prefix for training-only sampled attempts")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    device = torch.device(args.device)
    if args.dtype in ("fp8", "mxfp8", "int4", "nvfp4") and device.type != "cuda":
        parser.error(f"--dtype {args.dtype} requires --device cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    rows = [json.loads(line) for line in args.prompts.read_text(encoding="utf8").splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expect a nonempty set of uniquely named prompts")
    tokenizer = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True))
    load_kw = {"dtype": torch.bfloat16} if (device.type == "cuda" and args.dtype != "native") else {}
    model = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True, **load_kw)
    place_model_on_device(model, device, "cpu" if model.config.use_engram else "off")
    model.tie_weights()
    _cuda_attn = "auto" if getattr(torch.version, "hip", None) is not None else "cudnn"
    set_attention_backend(model, _cuda_attn if device.type == "cuda" else "auto")
    if device.type == "cuda":
        from orrery.low_precision import configure_cuda_inference

        configure_cuda_inference(
            model,
            device,
            args.dtype,
            quantize_lm_head=args.quantize_lm_head,
            use_fast_inference=(not args.no_fast_inference),
        )
    torch.manual_seed(args.seed)
    index = ExampleIndex(args.retrieval_index) if args.retrieval_index else None
    start = time.monotonic()
    with args.out.open("x", encoding="utf8") as target:
        for off in range(0, len(rows), args.batch_size):
            group = rows[off:off+args.batch_size]
            prompts = [r["messages"] if "messages" in r else r["prompt"] for r in group]
            if index:
                prompts = [index.messages(p,tokenizer,model.config.max_position_embeddings,args.max_new_tokens)
                           for p in prompts]
            answers = generate_responses(model, tokenizer, prompts, args.device,
                                         max_new_tokens=args.max_new_tokens,temperature=args.temperature)
            for row, answer in zip(group, answers, strict=True):
                record={"id":row["id"],"completion":answer}
                if args.attempt_prefix:
                    record["attempt_id"]=args.attempt_prefix+"-"+str(row["id"])
                target.write(json.dumps(record, ensure_ascii=False)+"\n")
            target.flush()
    if index:
        index.close()
    print(json.dumps({"tasks":len(rows),"seconds":round(time.monotonic()-start,2),"greedy":args.temperature==0,
                      "temperature":args.temperature,"seed":args.seed,
                      "retrieval":str(args.retrieval_index) if index else None}))


if __name__ == "__main__":
    main()
