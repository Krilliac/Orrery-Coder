import os
"""Compare frozen intermediate readouts against every ordinary native model prediction."""
import argparse
import json
from pathlib import Path
import sys

import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    from orrery.modeling_orrery import OrreryForCausalLM

    torch.set_num_threads(2)
    model = OrreryForCausalLM.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    old = json.loads(args.results.read_text(encoding="utf8"))
    fixed, gate = old["policies"]["fixed"], old["policies"]["adaptive"]
    assert fixed["type"] == "fixed" and gate["type"] == "gate"
    taps = {}
    def save_at(layer):
        def save(_, inputs, outputs):
            taps[layer] = outputs[0][:, -1:, :]
        return save
    layers = {fixed["depth"]-2, fixed["depth"], gate["depth"]}
    handles = [model.model.trunk[k-1].register_forward_hook(save_at(k)) for k in layers]
    def logits(h):
        z = model.lm_head(model.model.norm(h))
        cap = model.config.logit_softcap
        return (cap * torch.tanh(z / cap)).float().flatten()
    report = {}
    try:
        for split in ("dev", "confirmation"):
            archived = {r["id"]:r for r in old["synthetic_"+split+"_rows"]}
            counts = {p: {"correct": 0, "agrees_with_native": 0, "matches_archived_prediction": 0,
                          "gains": 0, "losses": 0, "max_tied": 0} for p in ("native", "fixed", "adaptive")}
            exits = 0
            for line in (args.data / (split+".jsonl")).read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                ids = torch.tensor([r["input_ids"]], device="cuda")
                z = model(ids, use_cache=False).logits[0,-1].float()
                h=taps[fixed["depth"]]
                z_fixed = logits(h+fixed["alpha"]*(h-taps[fixed["depth"]-2]))
                z_gate = logits(taps[gate["depth"]])
                v = z_gate.topk(2).values
                early = float(v[0]-v[1]) >= gate["threshold"]
                exits += int(early)
                pred_native = int(z.argmax())
                a = archived[r["id"]]["lead"]
                historic = {"native": a["20/0"], "fixed": a[f"{fixed['depth']}/{fixed['alpha']}"],
                            "adaptive": a[f"{gate['depth']}/0"] if early else a["20/0"]}
                native_hit = pred_native in r["target_token_ids"]
                for name, vec in (("native",z), ("fixed",z_fixed), ("adaptive",z_gate if early else z)):
                    pred = int(vec.argmax())
                    hit = pred in r["target_token_ids"]
                    c = counts[name]
                    c["correct"] += int(hit)
                    c["agrees_with_native"] += int(pred == pred_native)
                    c["matches_archived_prediction"] += int(pred == historic[name])
                    c["max_tied"] += int((vec == vec.max()).sum().item()>1)
                    c["gains"] += int(hit and not native_hit)
                    c["losses"] += int(native_hit and not hit)
            report[split] = {"cases":len(archived), "policies":counts, "early_exits":exits}
    finally:
        for handle in handles:
            handle.remove()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
