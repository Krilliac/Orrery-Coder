import os
"""Compare final-position output projection through the ordinary greedy generation API."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

import torch

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-option", action="store_true",
                        help="Measure the patched logits_to_keep API in place of the scoped research hook")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids

    torch.set_num_threads(2)
    model = OrreryForCausalLM.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    tokenizer = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True), True
    )
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    selected = list(range(0, 24, 3))
    prompts = [
        torch.tensor([conversation_token_ids(tokenizer, tasks[i]["messages"], True)], device="cuda")
        for i in selected
    ]

    def keep_last(module, inputs):
        return (inputs[0][:, -1:, :],)

    def invoke(ids, mode, method):
        kwargs = {"logits_to_keep": int(method == "last")} if args.native_option else {}
        if mode == "prefill":
            return model(ids, use_cache=True, **kwargs).logits[:, -1].clone()
        # A fixed token count makes timings comparable even if BF16 rounding changes an early EOS.
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             do_sample=False, use_cache=True, min_new_tokens=16, max_new_tokens=16,
                             pad_token_id=tokenizer.pad_token_id, **kwargs)
        return out[:, ids.shape[1]:]

    def workload(method, mode, inputs):
        hook = model.lm_head.register_forward_pre_hook(keep_last) if method == "last" and not args.native_option else None
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tic = time.perf_counter()
            values = [invoke(ids, mode, method) for ids in inputs]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tic
            return values, elapsed * 1000 / len(inputs), torch.cuda.max_memory_allocated()
        finally:
            if hook is not None:
                hook.remove()

    methods = ("all", "last")
    torch.cuda.set_device(0)
    report = {"hardware": torch.cuda.get_device_name(0), "parameters": sum(p.numel() for p in model.parameters()),
              "task_indices": selected, "prefix_lengths": [p.shape[1] for p in prompts],
              "batch": 1, "repeats": 5, "new_tokens": 16, "bf16": True, "native_option": args.native_option}
    with torch.inference_mode():
        for mode in ("prefill", "generate"):
            for method in methods:
                workload(method, mode, prompts[:2])
            times = {m: [] for m in methods}
            peaks = {m: [] for m in methods}
            for repeat in range(5):
                order = list(methods) if repeat % 2 == 0 else list(reversed(methods))
                permutation = list(range(len(prompts)))
                random.Random(821 + repeat).shuffle(permutation)
                batch = [prompts[i] for i in permutation]
                outputs = {}
                for method in order:
                    values, ms, peak = workload(method, mode, batch)
                    times[method].append(ms)
                    peaks[method].append(peak)
                    outputs[method] = [v.cpu() for v in values]
                    del values
                if repeat == 0:
                    reference = list(zip(outputs["all"], outputs["last"]))
                    if mode == "prefill":
                        agreement = sum(int(a.argmax() == b.argmax()) for a, b in reference)
                        delta = max(float((a.float() - b.float()).abs().max()) for a,b in reference)
                        checks = {"exact_top1": agreement, "max_abs_logit_difference": delta}
                    else:
                        checks = {"identical_sequences": sum(int(torch.equal(a,b)) for a,b in reference),
                                  "identical_token_positions": sum(int((a == b).sum()) for a,b in reference)}
            report[mode] = {"mean_ms_per_prompt_by_trial": times,
                            "median_ms_per_prompt": {m: statistics.median(v) for m,v in times.items()},
                            "peak_allocated_bytes_by_trial": peaks, "comparison": checks}
            print(mode, report[mode]["median_ms_per_prompt"], checks, flush=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
