# Orrery research documentation

Orrery is a decoder-only language model family trained **from scratch** (no distillation, no teacher or
judge model in the loop, no pre-trained weights). This folder is the research record: how the model is
built, how it is trained, what data it sees, what was measured on which hardware, what went wrong and how
it was resolved. It is written for researchers auditing or extending the work.

| Doc | Contents |
|---|---|
| [01_model_architecture.md](01_model_architecture.md) | Config, layer types, attention (GQA, QK-norm, RoPE), SwiGLU, MoE/Engram/MTP options, presets and exact parameter counts, growth path |
| [02_training_system.md](02_training_system.md) | `train_lm.py` end to end: flags, optimisers (Muon/AdamW), WSD schedule, FP8, compile, loader, checkpoint/resume validation, verified-hash data cache, GGUF export |
| [03_data_pipeline.md](03_data_pipeline.md) | Corpus, tokenizer (`tok32k_v1`), document-disjoint splits, shard format and manifest, verification |
| [04_experiments.md](04_experiments.md) | E0–E3 design and results, kernel profile, gate and main runs, compute scaling |
| [05_platforms.md](05_platforms.md) | NVIDIA (RTX 5070 Ti, Windows) and AMD (RX 9060 XT: Windows ROCm, WSL2 ROCDXG) stacks and benchmarks; failure tracing on Node1; rented-GPU survey |
| [06_pitfalls.md](06_pitfalls.md) | 22 catalogued traps (symptom → mechanism → resolution → verification) |
| [07_methodology_and_integrity.md](07_methodology_and_integrity.md) | From-scratch policy, independent verification against training-code sabotage, experimental hygiene, reproduction |
| [08_nvidia_vs_amd.md](08_nvidia_vs_amd.md) | Side-by-side NVIDIA vs AMD: hardware, stacks, measured throughput, FP8 format compatibility, operational differences, portability rules |
| [09_external_architecture_notes.md](09_external_architecture_notes.md) | Ideas from published models (Inkling 2 Mini looped MoE) mapped onto Orrery; candidate experiments |
| [10_post_training_notes.md](10_post_training_notes.md) | External work to consider for post-training (model-driven context management), checked against the from-scratch policy |
| [11_e0_e1_results.md](11_e0_e1_results.md) | Consolidated, recomputed E0 and E1 results: per-eval loss table and chart, Muon vs AdamW throughput cost, winner rule and outcome, caveats, aborted-arm incident, number-to-source index |

Pre-existing design documents in `docs/` (DESIGN, DERIVATION, RESEARCH, GGUF, IMPLEMENTATION_PLAN, …)
describe intent; where they disagree with this folder, this folder reflects the code at the commit it
names and the measurements as run.

```mermaid
flowchart LR
  D["03 data"] --> T["02 training system"]
  A["01 architecture"] --> T
  T --> E["04 experiments"]
  P["05 platforms"] --> E
  E --> M["main run → growth"]
  X["06 pitfalls"] -.-> T & P & E
  I["07 integrity"] -.-> T & E
```

Conventions: code references are `orrery/<file>.py:<line>` at commit `91a7421f` unless stated; times are
CST; "measured" means a logged run or benchmark exists and is named; "estimate" means derived from
datasheets or arithmetic.


## Source and status

These research notes are a historical snapshot imported from original commit `0c0aaecb52b4fdf936be86d63a8c3ffd851ec58b`. Numerical results describe the recorded experiments; they have not been rerun as validation of the current package. The chart is the original SVG source. Local benchmark and monitoring directories are written as role-based placeholders.

The runnable package lives in `orrery/`. The independent downstream harness is available with `python -m orrery.eval_downstream --help`; it requires explicit local, hash-manifested datasets and never downloads them automatically. Data preparation and per-document scoring are provided by `orrery/build_holdout.py` and `orrery/score_docs.py`. No benchmark datasets, actor transcripts, checkpoint payloads or machine logs are included with these notes.
