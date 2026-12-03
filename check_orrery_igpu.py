# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch-directml==0.2.5.dev240914", "transformers==4.49.0", "numpy<2"]
# ///
"""Compare a tiny FP32 Orrery training step on the workstation Radeon and CPU."""

import argparse
import copy
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.dont_write_bytecode = True

import torch
import torch_directml


def train_one_step(model, tokens):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
    loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        updated_loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
    return torch.stack([loss.detach(), updated_loss]).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Directory containing the orrery package")
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    if not (checkout / "orrery" / "modeling_orrery.py").is_file():
        parser.error(f"Could not find the Orrery model under {checkout}")
    sys.path.insert(0, str(checkout))
    from orrery import OrreryConfig, OrreryForCausalLM

    names = [torch_directml.device_name(i).rstrip("\x00") for i in range(torch_directml.device_count())]
    matches = [i for i, name in enumerate(names) if name == "AMD Radeon(TM) Graphics"]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one workstation Radeon iGPU. DirectML reported {names}")
    index = matches[0]
    device = torch_directml.device(index)
    print(f"DirectML adapter {index}: {names[index]} ({device})")

    torch.manual_seed(1234)
    torch.set_num_threads(1)
    config = OrreryConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_trunk_layers=1,
        num_recursions=1, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=16, tie_word_embeddings=True,
    )
    cpu = OrreryForCausalLM(config).float().train()
    radeon = copy.deepcopy(cpu).to(device)
    initially_tied = radeon.get_input_embeddings().weight is radeon.get_output_embeddings().weight
    print(f"Embeddings shared immediately after device move: {initially_tied}")
    radeon.tie_weights()
    assert radeon.get_input_embeddings().weight is radeon.get_output_embeddings().weight
    assert all(p.device == device for p in radeon.parameters())

    tokens = torch.tensor([[1, 11, 5, 16, 7, 31, 3, 2], [1, 15, 4, 13, 22, 18, 12, 2]])
    reference = train_one_step(cpu, tokens)
    actual = train_one_step(radeon, tokens.to(device))
    torch.testing.assert_close(actual, reference, rtol=2e-4, atol=1e-5)
    assert actual[1] < actual[0], f"Training loss did not decrease: {actual}"

    reference_params = dict(cpu.named_parameters())
    gpu_params = dict(radeon.named_parameters())
    assert gpu_params.keys() == reference_params.keys()
    max_error = 0.0
    for name, param in gpu_params.items():
        ref = reference_params[name]
        assert (param.grad is None) == (ref.grad is None), name
        if ref.grad is not None:
            assert param.grad.device == device, name
            torch.testing.assert_close(param.grad.cpu(), ref.grad, rtol=1e-3, atol=2e-5)
        result = param.detach().cpu()
        torch.testing.assert_close(result, ref.detach(), rtol=1e-3, atol=2e-5)
        max_error = max(max_error, (result - ref.detach()).abs().max().item())
    print(f"PASS: AMD loss {actual[0]:.6f} -> {actual[1]:.6f}, max weight error vs CPU {max_error:.3g}")


if __name__ == "__main__":
    main()
