"""Summarize the matched native-model inference runs without exposing workstation paths."""
from pathlib import Path
import json
HERE = Path(__file__).resolve().parent
P = HERE / 'resource-probe'

def read(name):
    return json.loads((P/name).read_text(encoding='utf8'))

def main():
    names = [('FP32', 'cuda-released-1b.json'),
             ('BF16', 'cuda-released-1b-true-bf16.json'),
             ('Mixed INT4', 'cuda-released-1b-packed-int4.json')]
    source = {}
    lines = ['# Lower-memory inference on Orrery 1.14B', '',
             'One RTX 5070 Ti ran the same released 1,142,031,361-parameter checkpoint in three weight formats. '
             'All runs used a single request, greedy generation, BF16 compute where applicable, and KV caching. '
             'The 234,881,024-parameter lookup table stayed in system RAM.', '',
             '| Format | GPU weights | CPU lookup | Short peak | Near-full peak | Whole-board peak |',
             '|---|---:|---:|---:|---:|---:|']
    for label,filename in names:
        j=read(filename)
        assert j['status']=='complete' and len(j['workloads'])==2
        assert j['loaded_parameters']['total_parameters']==1142031361
        source[label]=j
        sets = j['loaded_parameters']['devices']
        short,near=j['workloads']
        assert (short['prompt_tokens'],near['prompt_tokens'],near['max_new_tokens'])==(29,1984,32)
        peaks=j['sampling']['board_memory']['sampled_peak_used_bytes_by_physical_index']
        values=(sets['cuda:0']['parameter_bytes'],sets['cpu']['parameter_bytes'],
                short['cuda_peak']['peak_allocated_bytes'],near['cuda_peak']['peak_allocated_bytes'],max(peaks.values()))
        lines.append('| '+label+' | '+' | '.join(f'{v/2**30:.2f}' for v in values)+' |')
    q=source['Mixed INT4']['loaded_parameters']
    lines.extend(['', 'All memory values are GiB. The short request used 29 prompt tokens and a 32-token generation allowance. '
                  'The near-full request used 1,984 prompt tokens with the same allowance. The two request peaks cover live '
                  'Torch allocations and include GPU weights. The whole-board peak includes model loading, in-memory conversion, '
                  'the driver, display and other processes.',
                  '',f"The INT4 run packed {q['logical_quantized_parameters']:,} attention and feed-forward weights across "
                  f"{q['packed_layers']} projections. Group size was 128. GPU weight storage includes tile padding, scales and zero points. "
                  "Tied input/output embeddings, routers and the CPU table used BF16. All measured formats started from the same native download.",
                  '', 'For a 27-billion-parameter model, ideal four-bit packing requires 13.5 GB (12.57 GiB) for raw weights. '
                  'Actual formats also store quantization metadata and may keep certain layers at higher precision. '
                  'Context, concurrent requests and runtime buffers determine the remaining VRAM requirement. '
                  'Google reports 14.1 GB for the weights of its INT4 Gemma 3 27B. [Google Gemma measurements](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/)',
                  '', 'The earlier 11.07 GiB peak for Orrery 1.14B was measured during training. That workload also stored activations and optimizer state.'])
    (P/'PRECISION.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':main()
