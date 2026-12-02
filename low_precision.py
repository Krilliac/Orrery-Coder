"""In-memory, groupwise INT4 for Orrery inference with native CPU lookup."""
def pack_large_linears(model, device):
    import torch
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    from torchao.quantization.quant_api import Int4PackingFormat

    if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise ValueError('The tiled INT4 kernel requires a BF16-capable CUDA device.')
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError('Expected tied input and output embeddings.')

    def eligible(module, name):
        return (isinstance(module, torch.nn.Linear)
                and name.rsplit('.', 1)[-1] in {
                    'gate_proj', 'up_proj', 'down_proj', 'q_proj', 'k_proj', 'v_proj', 'o_proj'}
                and module.in_features % 128 == 0 and module.out_features % 8 == 0)

    chosen = [layer for name, layer in model.named_modules() if eligible(layer, name)]
    if not chosen:
        raise ValueError('No compatible attention or feed-forward projections.')
    config = Int4WeightOnlyConfig(group_size=128, set_inductor_config=False,
                                  int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D)
    with torch.no_grad():
        quantize_(model, config, filter_fn=eligible)
    if not all(hasattr(layer.weight, 'qdata') and hasattr(layer.weight, 'scale_and_zero') for layer in chosen):
        raise RuntimeError('Some selected projections did not receive packed weights.')
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise RuntimeError('Quantization changed the tied embedding.')
    if model.model.engram is not None and model.model.engram.table.weight.device.type != 'cpu':
        raise RuntimeError('Quantization changed the CPU lookup placement.')
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
