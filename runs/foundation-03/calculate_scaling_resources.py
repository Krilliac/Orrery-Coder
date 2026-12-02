"""Recompute Orrery sizing from native meta tensors; never load model weights.

Run with the local Torch/Transformers environment. CUDA is hidden before imports.
Only --write-report mutates a file, and that file is scaling-resources.md.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'worktree'
sys.path.insert(0,str(WORK))
import torch
torch.set_num_threads(1)
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.sparse_lowrank import configure_sparse_lowrank
from orrery.muon import HybridMuonAdamW

GIB=1024**3
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def preset(name):
    tree=ast.parse((WORK/'orrery/train_lm.py').read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PRESETS' for t in n.targets))
    # Evaluate only the literal preset assignment, with no trainer import/startup.
    presets=eval(compile(ast.Expression(node.value),'native-preset-metadata','eval'),{'__builtins__':{},'dict':dict})
    return OrreryConfig(vocab_size=32768,**presets[name])
def shape_row(label,config,expected):
    with torch.device('meta'):model=OrreryForCausalLM(config)
    assert all(t.is_meta for t in model.state_dict().values())
    s=model.parameter_summary();assert s['total_params']==expected,(label,s)
    n=s['total_params'];e=s['engram_table_params'];g=n-e
    result={'label':label,'config':{k:getattr(config,k) for k in ['hidden_size','intermediate_size','num_trunk_layers','num_experts','num_experts_per_tok','engram_num_buckets','engram_dim','engram_num_heads']},
            'parameters':s,'weight_bytes':{'bf16_all':2*n,'fp32_all':4*n,'bf16_gpu_with_cpu_table':2*g,'bf16_cpu_table':2*e,'fp32_gpu_with_cpu_table':4*g,'fp32_cpu_table':4*e},
            'bf16_adam_fully_trainable_bytes_assuming_fp32_moments':12*n,
            'bf16_adam_with_extra_fp32_master_bytes':16*n,
            'fp32_adam_fully_trainable_bytes':16*n,
            'kv_cache_bytes_batch1_seq2048_bf16':2*config.num_trunk_layers*2048*config.num_key_value_heads*config.head_dim*2}
    if config.num_experts==1:
        opt=HybridMuonAdamW.from_model(model)
        m=sum(p.numel() for group in opt.param_groups if group.get('use_muon') for p in group['params'])
        a=n-m
        result['dense_muon']={'muon_parameters':m,'adam_parameters':a,'fp32_weights_grad_bf16_muon_momentum_fp32_adam_moments_bytes':10*m+16*a,'optimizer_only_bytes':2*m+8*a}
        del opt
    else:
        counts=configure_sparse_lowrank(model,8,train_engram_val_proj=True)
        assert all(t.is_meta for t in model.state_dict().values())
        t=counts['trainable'];r=counts['routers'];v=counts['engram_val_proj'];f=counts['low_rank_factors']
        assert f==config.num_trunk_layers*config.num_experts*8*(config.intermediate_size+config.hidden_size)
        result['rank8_with_router_and_val']={**counts,'fp32_trainable_weight_bytes':4*t,'adam_moment_bytes':8*t,'gradient_bytes':4*t,
                 'adapter_state_weights_plus_optimizer_bytes':12*t,
                 'total_resident_weight_grad_optimizer_bytes':2*(n-r-v)+16*t,
                 'gpu_weight_grad_optimizer_floor_bytes':2*(g-r-v)+16*t,
                 'cpu_frozen_table_bytes':2*e,
                 'without_val_trainable_parameters':t-v}
        per=3*config.hidden_size*config.intermediate_size*config.num_trunk_layers
        result['single_expert_branch_placement']={'one_complete_routed_expert_all_layers_parameters':per,
                'gpu_bf16_weight_bytes_only':2*(g-(config.num_experts-1)*per),
                'cpu_bf16_table_plus_inactive_experts_bytes_only':2*(e+(config.num_experts-1)*per),
                'scope':'Existing fixed single-expert training branch; changes top-k forward behavior, not general inference offload'}
    del model
    return result

def collect():
    specs=[('shipped dense 214M',OrreryConfig.from_pretrained(ROOT/'runs/tools-experience/best',local_files_only=True),213953536),
           ('shipped MoE 1.142B',OrreryConfig.from_pretrained(ROOT/'runs/1b-tools/best',local_files_only=True),1142031361),
           ('538M stock3B dense core',preset('3b-core'),537997312),('stock3B sparse',preset('3b'),3056315393),
           ('1.124B stock9B dense core',preset('9b-core'),1124193280),('stock9B sparse',preset('9b'),8785445889)]
    c=preset('9b');c.num_experts=25;c.engram_num_buckets=43253760
    specs.append(('proposed same-backbone 27.43B',c,27425817601))
    shapes=[shape_row(*s) for s in specs]
    historic=ROOT.parent/'orrery-ladder-sizing-20261201'
    previous=read(historic/'same_trunk_shapes.json')
    for i,label in [(5,'9B'),(6,'27B')]:
        old=next(x for x in previous if x['label']==label)
        assert shapes[i]['parameters']['total_params']==old['total']
        assert shapes[i]['parameters']['active_params_per_token']==old['active']
    measured=read(ROOT/'runs/foundation-03/resource-probe/resource-summary.json')
    pilots={n:read(historic/n/'summary.json') for n in ['3bcore-b32','9bcore-b32']}
    runends={}
    for label in ['small-cpt-clean','wide-cpt','small-sft']:
        path=ROOT/'runs/foundation-03'/label/'metrics.jsonl'
        selected=None
        if path.exists():
            with path.open(encoding='utf-8') as f:
                for line in f:
                    try:r=json.loads(line)
                    except json.JSONDecodeError:continue
                    if r.get('event') in ('run_end','train'):selected=r
        if selected:runends[label]={k:selected[k] for k in ['event','step','tokens','session_tokens','tokens_per_sec','seconds','peak_device_allocated_bytes','time_utc'] if k in selected}
    paths=[WORK/'orrery'/n for n in ['configuration_orrery.py','modeling_orrery.py','train_lm.py','muon.py','sparse_lowrank.py','posttrain_code.py','stream_grow_coder.py','grow_dense_core.py']]
    paths += [historic/'same_trunk_shapes.json',historic/'3bcore-b32/summary.json',historic/'9bcore-b32/summary.json',ROOT/'runs/foundation-03/resource-probe/resource-summary.json']
    paths += [ROOT/'runs/tools-experience/best/config.json',ROOT/'runs/1b-tools/best/config.json',Path(__file__).resolve()]
    paths += [ROOT/'runs/foundation-03'/label/'metrics.jsonl' for label in runends]
    assert not torch.cuda.is_initialized(), 'Metadata sizing must never initialize CUDA'
    return {'calculated_utc':datetime.now(timezone.utc).isoformat(),'device':'meta only; CUDA hidden','units':'GiB = 1024**3 bytes',
            'models':shapes,'measured_inference':measured,'measured_core_training_pilots':{k:{a:v[a] for a in ['model_parameters','measured_steps','throughput','peak_alloc_mib','peak_reserved_mib']} for k,v in pilots.items()},
            'current_observed_training':runends,'input_sha256':{str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else '../'+str(p.relative_to(ROOT.parent)):digest(p) for p in paths}}

def report(j):
    lines=['# Orrery scaling and workstation resource floors','',f"Recomputed {j['calculated_utc']} using native **meta-device tensors only**, one CPU thread, CUDA hidden, no checkpoint payload loading. GiB means 2^30 bytes. This is a sizing audit, not a new model run or a trained 9B/27B claim.",'',
    'The workstation has a 16 GB-class RTX 5070 Ti and 30.9 GiB total physical host RAM. Available RAM is smaller and changes with other processes; the recent heavy-CPU preflight recorded only 2.9 GiB free and correctly declined larger inference loads. Pagefile commit is not extra physical RAM or equivalent inference performance. The older sizing report\'s requirement to materialize source and destination simultaneously is superseded for the new streamed paths, but weight placement and training activations still limit runtime.','',
    '## Exact parameters and weight-only floors','',
    'GPU assumes every non-Engram parameter stays on the accelerator and only the table stays on CPU, matching the current all-expert low-rank trainer. “GPU/core” includes all stored routed experts, routers and Engram projections; it is not the original dense core or nominal parameters read by one token. Dense/MoE parameters share tied embedding storage. Disk columns are raw native weight payloads, excluding headers, tokenizer, receipts, checkpoint retention and adapters.','',
    '| Model | Total parameters | Active/token accounting | BF16 disk/all | FP32 disk/all | BF16 GPU/core | BF16 CPU table |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in j['models']:
        s=r['parameters'];w=r['weight_bytes']
        lines.append(f"| {r['label']} | {s['total_params']:,} | {s['active_params_per_token']:,} | {w['bf16_all']/GIB:.3f} | {w['fp32_all']/GIB:.3f} | {w['bf16_gpu_with_cpu_table']/GIB:.3f} | {w['bf16_cpu_table']/GIB:.3f} |")
    lines+=['','Active/token is a shape-based read-count convention: shared FFN plus top-k experts and selected table rows, not measured FLOPs, bandwidth or required storage. Different tokens can select different experts. A low active count does not let the current runtime omit the remaining expert bank. In these released snapshots the lookup table remained frozen and the value projection untrained; its capacity alone is not evidence of useful learned memory.','',
    '## Rank-8 routed-output tuning','',
    'The implemented mode trains FP32 A/B factors on every routed down projection, FP32 routers, and optionally the FP32 Engram value projection. The table and all base expert weights stay frozen. The table below includes the optional value projection, as in the operational 3B configuration. Counts come from the real configure_sparse_lowrank on meta tensors, not an invented LoRA target list.','',
    '| Sparse model | Factors | Routers | Optional value projection | Total trainable | FP32 trainable weights | Adam moments | GPU weights + gradients + optimizer floor | CPU frozen table |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in j['models']:
        if 'rank8_with_router_and_val' not in r:continue
        a=r['rank8_with_router_and_val']
        lines.append(f"| {r['label']} | {a['low_rank_factors']:,} | {a['routers']:,} | {a['engram_val_proj']:,} | {a['trainable']:,} | {4*a['trainable']/GIB:.3f} | {8*a['trainable']/GIB:.3f} | {a['gpu_weight_grad_optimizer_floor_bytes']/GIB:.3f} | {a['cpu_frozen_table_bytes']/GIB:.3f} |")
    lines+=['','For rank r, factors = layers × experts × r × (FFN width + hidden width). FP32 trainable storage uses 4 bytes/parameter, gradients another 4, Adam moments another 8; no extra FP32 master copy is needed because these trainable parameters already are FP32. Frozen native weights use BF16. The exact combined floor is 2 × (native parameters − routers − optional value projection) + 16 × trainable parameters; GPU excludes the frozen CPU table. Disabling value-projection tuning subtracts that projection from trainable state and leaves it frozen BF16. Rank 16 doubles only the factor count. A resumable adapter checkpoint stores trainable weights and optimizer state (~12 bytes/trainable parameter), plus metadata; it still depends on the exact frozen base. Merged native exports contain full ordinary weights, not just the adapters.','',
    'These floors exclude activations, attention workspaces, autograd temporaries, logits, KV state, dtype casts, allocator reserve, framework/driver context and desktop usage. Freezing parameters does not remove activation gradients needed to reach trainable downstream adapters. Low-rank tuning saves optimizer/gradient memory, not the full expert-bank weight storage. Pure batch-1, 2,048-position BF16 GQA K/V payloads are only 0.031/0.039/0.047 GiB for the 16/20/24-layer geometries; that is a cache-array calculation, not the measured total context overhead.','',
    '## Full dense training state assumptions','',
    '| Dense core | FP32 Adam weights + gradients + 2 moments | Actual Muon/Adam partition state floor | Muon/Adam optimizer only |','| --- | ---: | ---: | ---: |']
    for r in j['models']:
        if 'dense_muon' not in r:continue
        m=r['dense_muon'];lines.append(f"| {r['label']} | {r['fp32_adam_fully_trainable_bytes']/GIB:.3f} | {m['fp32_weights_grad_bf16_muon_momentum_fp32_adam_moments_bytes']/GIB:.3f} | {m['optimizer_only_bytes']/GIB:.3f} |")
    lines+=['','FP32 Adam is 16 bytes/parameter (4 weights + 4 gradients + 8 moments). The current dense CUDA Muon implementation keeps BF16 momentum for its eligible hidden matrices, while embeddings/norms/small parameters use FP32 Adam moments: 10 bytes per Muon parameter and 16 per Adam parameter including FP32 weights/gradients. The script uses the actual optimizer grouping. BF16 weights/gradients with FP32 Adam moments would be 12 bytes/parameter, or 16 with an additional FP32 master; those are assumptions, not the current dense trainer precision contract. These theoretical minima omit FP8 scaled-weight caches and Newton–Schulz/compile/activation workspaces. Sparse full-table training can allocate full FP32 moment tensors even with row-only updates; a lazy update is not necessarily lazy storage.','',
    'For perspective, hypothetical full-parameter Adam training of stock9B would require 65.46 GiB for FP32 moments alone and 98.18 GiB for BF16 weights/gradients plus moments, before a separate FP32 master. For the proposed 27.43B those values are 204.34 and 306.51 GiB. These assume every parameter, including the table, is trainable and gradients/moments are fully materialized; they are not the frozen-table rank-8 mode above.','',
    '## Existing measured inference','',
    '[Resource summary](resource-probe/resource-summary.json), each underlying single-user receipt and its dtype are the measurements below. No new GPU probe was run. Near-full context means 1,984 prompt tokens and 32 generated tokens; short means 29 prompt tokens and 22–32 generated. Whole-board samples include the desktop/other consumers and are not model-only allocations.','',
    '| Measured model / dtype | Native weights on disk | GPU parameters | CPU parameters | Short / near-full Torch allocated peaks | OS process peak working set / commit | Sampled whole-board peak |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in j['measured_inference']['gpu']:
        peaks=[w['torch_peak_allocated_gib'] for w in r['workloads']]
        lines.append(f"| {r['label']} / {r['dtype']} | {r['weights_on_disk_gib']:.3f} | {r['gpu_parameter_gib']:.3f} | {r['cpu_parameter_gib']:.3f} | {peaks[0]:.3f} / {peaks[1]:.3f} | {r['process_peak_ws_gib']:.3f} / {r['process_peak_commit_gib']:.3f} | {r['sampled_whole_board_peak_gib']:.3f} |")
    lines+=['','The released 214M/1B and wide-core measurements were FP32, while the stock3B control was BF16: do not compare their byte totals as an architecture-only effect. CPU-only short inference recorded 1.543 GiB working-set / 1.959 GiB commit for released FP32 214M, and 2.761 / 3.192 GiB for FP32 538M. Large CPU loads were not run after the low-RAM preflight.','',
    '## Measured dense throughput versus time extrapolation','',
    'The earlier same-workstation compiled FP8/Muon pilots used sequence length 1,024 and 32,768 input tokens/update. The 538M core used microbatch 4 × accumulation 8 (eight warmed updates); the 1.124B core used 1 × 32, activation checkpointing and unbatched Newton–Schulz (six warmed updates). These are short throughput pilots, not trained model releases.','',
    '| Core pilot | Warm tokens/s | Torch allocated / reserved peak GiB | Extrapolated hours per 1B dense-core tokens |','| --- | ---: | ---: | ---: |']
    for k,v in j['measured_core_training_pilots'].items():
        lines.append(f"| {k} | {v['throughput']:,.0f} | {v['peak_alloc_mib']/1024:.3f} / {v['peak_reserved_mib']/1024:.3f} | {1e9/v['throughput']/3600:.2f} |")
    lines+=['','Current foundation logs also recorded these snapshots (run-end rates and last train rates retain their original event labels):','', '```json',json.dumps(j['current_observed_training'],indent=2),'```','',
    'The clean 214M continuation ran at ~48.9K tokens/s. The latest wider-core run-end rate is ~19.4K tokens/s; its token total spans resumed sessions. The 214M SFT peak is about 6.94 GiB allocated for its recorded configuration. Workload shape, padding, precision, checkpointing and compile settings all matter. None of these numbers is a measured all-expert 9B/27B training rate, and hours-per-billion omit startup, validation, writes, sparse adaptation and model-quality validation.','',
    '## What the new implementation changes','',
    '- `grow_dense_core.py` transfers wider dense weights using indexed source tensors and bounded output groups, rather than retaining full source and destination models together. It still materializes individual output tensors and an output shard group; it is not zero-memory growth.',
    '- `stream_grow_coder.py` builds dense-to-sparse outputs from meta shapes and bounded source/output slabs. Its current contract starts from a dense core without an existing expert bank or Engram. It does not migrate a trained 9B router/expert bank into the 27B design.',
    '- `sparse_lowrank.py` exports ordinary native weights using bounded FP32 merge slabs, with adapter/optimizer resume state kept separately. This removes a second full merged-model allocation. It does not eliminate the model already resident for training, or make a 51 GiB model fit in 16 GiB.',
    '- The all-expert trainer detaches the Engram table before GPU transfer so no transient GPU table copy is needed. It deliberately places every routed expert on GPU for this mode. The existing fixed single-expert branch can park inactive experts in CPU RAM but changes the forward route; it is not transparent top-2 inference offload.',
    '',
    '## Feasibility on this workstation','',
    'The 214M and 538M dense cores and stock3B inference have real local execution evidence. The 1.124B core has a measured training pilot that fits the 16 GB-class GPU with its recorded memory-saving configuration, but that is not a trained stock9B release.',
    '',
    'For stock9B, keeping only Engram on CPU lowers BF16 GPU weights from 16.36 to 12.93 GiB and uses 3.44 GiB CPU table storage. Rank-8 tuning adds relatively little optimizer state, but runtime/activation reserve can still exceed the remaining GPU space. It is a plausible bounded configuration to test with small microbatches/checkpointing and measured headroom, not a proved fit or throughput claim. Transparent dynamic expert offload, CPU inference, or validated quantization could change placement; their speed and correctness need measurements.',
    '',
    'For the proposed 27.43B design, BF16 weights alone are 51.08 GiB: 40.77 GiB non-Engram plus 10.31 GiB table. This exceeds even 16 + 30.9 = 46.9 GiB of nominal combined GPU/host physical capacity before the OS, runtime or activations. Parking enough expert weights on CPU cannot solve that aggregate shortage. Streaming construction can write such an artifact to disk without making it runnable. Larger physical RAM, multiple devices, validated weight quantization, or a tested disk-backed expert runtime is required. Disk/pagefile offload might avoid a hard capacity error at very high latency, but is not an established performant path here. Ideal packed 8-bit/4-bit payloads would be ~25.54/~12.77 GiB before scales/metadata/workspace; those are arithmetic bounds, not a supported native quantized 27B release. Engram-heavy table-only growth is a different capacity allocation and should not be confused with the proposed 25-expert design.',
    '',
    'A 9B or 27B completion ETA needs a working placement, measured sustained tokens/s, an actual training-token budget and independent quality targets. Dense-core pilot rates alone do not provide it.','',
    '## Reproduce and audit','',
    '```powershell',r'& C:\Users\Nathan\Desktop\astra_construct0\.venv-cuda\Scripts\python.exe runs/foundation-03/calculate_scaling_resources.py --write-report','```','',
    'Run from this experiment root, or invoke the script by absolute path. Without `--write-report` it emits exact byte counts and metadata as JSON on stdout. The script uses only native meta shapes, preset/config metadata and small existing receipts. It does not load safetensors payloads, initialize CUDA, generate code, or read evaluation questions/answers. Input hashes bind this report to the implementation and measurements below; changing live metrics can refresh the snapshot.','',
    '```json',json.dumps(j['input_sha256'],indent=2),'```','']
    return '\n'.join(lines)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--write-report',action='store_true');args=parser.parse_args()
    result=collect()
    if args.write_report:
        out=Path(__file__).with_name('scaling-resources.md');out.write_text(report(result),encoding='utf-8')
        print(json.dumps({'report':str(out),'models':len(result['models']),'meta_only':True,'source_hashes':len(result['input_sha256'])}))
    else:print(json.dumps(result,indent=2))
