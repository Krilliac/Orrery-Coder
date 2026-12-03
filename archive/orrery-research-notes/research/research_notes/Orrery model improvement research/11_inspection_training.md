# Orrery training-system inspection (static read; nothing run on the GPU)

Source: deep-solver (Fable) read-only inspection of `C:/Users/Nathan/Desktop/astra_construct0/orrery/` on 2026-11-28, saved by the coordinating session (the inspector's role could not write files). Line references are as of that read; AG is still editing the tree.

**Coordinator verification (read-only, done):** `hf_release/_tokenizer_cache/tokenizer.json` — vocab 16,384, `unk_token: None`, **57 of 256 byte-level symbols missing**: 0x00-0x09 except LF, 0x0B-0x1F (incl. TAB 0x09, CR 0x0D), 0x7B `{`, 0x7F, 0xC0, 0xC1, 0xD2, 0xD4, 0xDC-0xDF, 0xEE, 0xF1-0xFF. No token contains `{`; `}` exists. Confirmed.

## Summary by severity
1. **S1 Tokenizer defective** (verified above): no `initial_alphabet` passed to `BpeTrainer` (`train_lm.py:634-638`); trained on the first 12,000 FineWeb-Edu `sample-10BT` docs (~14M tokens). Characters without a byte symbol are most likely silently dropped (unverified by execution: check `tok.decode(tok.encode("a{b}\tc"))`). A long run would freeze this tokenizer into every shard and checkpoint.
2. **S1 Only 20.0M training tokens on disk** (`data_cache/manifest.json`: 20,000,847 tokens, 16,773 docs). One epoch every ~11 min at 30k tok/s; sequential cursor with silent wrap, no shuffle, epoch never logged (`data_pipeline.py:562-577`).
3. **S1 No checkpoints by default**: `--save-state-every` defaults to 0 (`train_lm.py:1071`); one path overwritten, no rotation (`:1233`); no NaN guard before save; no save on exception/Ctrl-C (`finally` only closes loader, `:1609-1611`); metrics and HF export only after the loop (`:1593`).
4. **S2 "Muon −0.79 nats at equal clock" not evidence at scale**: one seed, 90 s, 10.5-12.7M tokens, 30M model; AdamW tried at 6e-4 and 1.2e-3 only and improves monotonically with LR, so its optimum was never bracketed.
5. **S2 SparseLoCo never run across two machines**: only `tests/test_orrery.py:210-253` (two CPU models in one process over 127.0.0.1, 3 rounds). No launcher instantiates the coordinator; default bind 127.0.0.1 (`sparseloco.py:182`).
6. **S2 DyLU not implemented**: only in docstrings; `--sync-every` is static; `local_steps` only logged (`sparseloco.py:167`); data split into equal contiguous halves (`data_pipeline.py:463-468`).
7. **S2 Bandwidth claim omits the downlink**: each sync pulls the full bf16 model (`sparseloco.py:120-127, 256-269`): ~394 MB at 197M, ~2.25 GB at 1.125B vs 30-281 MB push. AG's "~30 MB, 0.11 s/round" (`astra_heterogeneous_training_architecture.md:152-170`) counts only the push.
8. **S2 `--compile --coordinator` likely fails on first pull**: blocks compiled (`train_lm.py:1152-1157`) before `worker.pull` → `load_state_dict(strict=True)` (`sparseloco.py:262`) with `_orig_mod` keys (cf. `checkpointing.py:42-56`). Unverified by execution.
9. **S2 "30k tok/s, 9 h per 1B tokens"** comes from `verify_1b_pipeline.py`: 3 warm-up + 12 timed steps (~6.4 s). The 20-step `train_lm` run of the same 197M model: 26,286 tok/s (10.6 h/1B). No sustained measurement.
10. **S2 SmolLM2-360M / Qwen-0.5B-class is out of reach on this budget**: 4T tokens at 30k tok/s ≈ 4.1 years. Realistic target: GPT-2-small/medium-class LM at 3-10B tokens (1.2-4.4 days).
11. **S3 Muon maths is correct** (Keller Jordan quintic NS, Moonlight RMS scale) — static read plus existing parity tests.
12. **S3 Engram: no measured quality gain** (val 5.4200 with vs 5.4194 without at 5M tokens; at 90 s Engram-off better 4.516 vs 4.781). CPU table uses non-sparse `nn.Embedding` (`modeling_orrery.py:835`) → dense gradient each backward: ~940 MB at 1b, ~7.4 GB at 9b.
13. **S3 "Engram 2.67× less VRAM"** = table-on-GPU vs table-on-CPU (717 vs 269 MB, the 448 MB gap is exactly the bf16 table; old 100.7M core), not a saving vs no Engram.
14. **S3 Resume exactness** only proven CPU, tiny model, 8 steps, `atol=1e-6` (`tests/test_data_resume.py:403-554`); docstring says "bitwise-exact" (`checkpointing.py:4`). Resume args not validated; tok/s wrong after resume (`train_lm.py:1384, 1571`).
15. **S3 Model card over-claims**: tags `flexolmo`, `engram`, `gated-deltanet`, `sparseloco` and a "bundled DyLU + SparseLoCo coordinator" sentence on every checkpoint incl. pure-GQA tiny (`train_lm.py:853-860, 869`).

## 1. Muon (`muon.py`)
- NS: quintic (3.4445, −4.7750, 2.0315), 5 steps, Frobenius pre-norm eps 1e-7, wide transpose (`:36-69`) = Keller Jordan reference. NS bf16 on CUDA, fp32 on CPU; momentum buffer bf16 on CUDA (`:600, :620`); `load_state_dict` restores dtypes (`:520-548`).
- Momentum 0.95 Nesterov (`:389-390`, `:603-604`), equivalent to the lerp form after orthogonalisation. Update scale `0.2*sqrt(max(rows, cols))` (`:606, :630`) = Moonlight. Decoupled WD 0.05 (`:607-648`). Shape-bucket batching correct (`:612-648`).
- Routing (`:444-464`): Muon on 2D weights with min dim ≥32 excluding embed/lm_head/router/alpha_proj/beta_proj (covers q/k/v/o, FFN, experts, Engram key/val proj, MTP proj). AdamW+decay: other ≥2D (router, conv, loop-conditioner). AdamW no decay: embeddings, norms, biases, gates. Engram table: sparse row-only Adam at 2× Adam LR, no decay (`:498-507`).
- **Embeddings are tied** (`configuration_orrery.py:71`, `modeling_orrery.py:1391`; 197,176,320 − 180,389,888 = 16.79M = one 16384×1024 matrix). "Untied" in the presets refers to layers (no weight-tied recursion), not embeddings.
- Schedule (`train_lm.py:683-699`): linear warmup 60 steps (`:1033`), WSD flat then linear decay to 0.1× over last 15% of `--steps`; one multiplier for all groups; grad clip 1.0 (`:1346`).
- M2: `muon_lr=4e-3` is 6.7× `adam_lr` (`:1038-1039`) on top of the Moonlight scale (which exists so Muon can reuse the AdamW LR). Per-element update RMS 8e-4/step. Only sweep 4e-3 vs 2e-3 (with Adam LR changed together): 4.781 vs 4.803, one seed, inside seed noise (0.02-0.04).
- M3: NS cost fixed per step: ~4.5 TFLOP vs ~26 TFLOP per 16,384-token step at 1b-core ≈ 15% (static estimate; optimiser timers not CUDA-synced, `:724-726`). Tiny-model data: AdamW 141.5k tok/s vs Muon 117.1k.
- M4: bf16 momentum likely fine, untested vs fp32 over a real run (saves 344 MB at 197M).
- M5: zero-init loop-conditioner gamma/beta receive WD (`:461-462`); every Linear std 0.02, no residual-scaled / zero-init output projections (`modeling_orrery.py:1045-1052`).

## 2. SparseLoCo / DiLoCo (`sparseloco.py`)
- Outer: Nesterov SGD lr 0.7, momentum 0.9 (`:100-101, :162-164`). Each push applied immediately, no cross-worker averaging, no weighting by local steps. Staleness scale `1/(1+0.5*staleness)` (`:153-155`) → with 2 alternating workers effective outer LR permanently ≈0.47 per push.
- Compression (`:28-74`): per-tensor top-k (CLI default 0.05, `train_lm.py:1077`; docstring says 3%), int8 values, int32 indices, `np.savez_compressed`; tensors ≤2048 elements sent dense fp16. Error feedback correct, no decay.
- Bandwidth at 2.5 GbE (~280 MB/s): 197M: push 30-49 MB + pull 394 MB ≈ 1.6 s wire; 1.125B: push 169-281 MB + pull 2.25 GB ≈ 9 s. Plus uncounted CPU costs (single-threaded deflate, CPU top-k, fp32 copies, `torch.save` under lock): estimated 5-10 s/round at 197M vs 53 s training per 100 steps. Unverified.
- Host RAM: worker holds anchor, error feedback, delta, current copy in fp32 (~3-4 GB at 197M, ~18 GB+ at 1.125B); coordinator weights+momentum+delta (~13.5 GB at 1.125B). Both won't fit together on the 31 GB main PC.
- Nothing persisted: coordinator has no save/load; anchor/EF not in training checkpoint (`checkpointing.py:182-193`).
- Minor: tied embedding sent as two keys; int32 index cap; HTTP has no auth and reads unbounded Content-Length (`:210-211`).
- From memory, unverified: the SparseLoCo paper uses chunked top-k, 2-bit quantisation, EF decay and no outer momentum — this implementation differs on all four.
- Call: keep it off the critical path; best case ~1.36× raw tokens at a 2.75× speed asymmetry, minus DiLoCo's two-replica penalty, for ROCm-on-Windows risk. Flip only if Node1 measures ≥60% of 5070 Ti throughput with a working ROCm stack.

## 3. Data pipeline
- Tokenizer: byte-level BPE 16,384, `min_frequency=2`, first 12,000 docs of `sample-10BT` (`train_lm.py:607-652`); specials pad 0, bos 1, eos 2, unk 3. Missing byte symbols (verified above). No reserved chat tokens; `\n` in exactly one token. ~15% more tokens/doc than GPT-2 (1,192 vs ~1,034 from memory) → per-token loss not comparable to published numbers; recommend 32,768 (still uint16).
- Documents `<bos> ids <eos>` (`data_pipeline.py:276-281, 329-333`); contiguous packing without cross-document masking. Tokenizer post-processor adds no BOS at inference (`train_lm.py:915`) → train/inference mismatch.
- No shuffle; ~14 adjacent docs per 8×2048 batch; epochs replay identical order.
- Splits disjoint by doc index and verified (`data_pipeline.py:94`) — sound.
- Validation = first `val_batches×batch×seq` tokens of `val.bin` (`:696-706`); slice changes with batch/seq → runs with different shapes aren't evaluated on the same tokens.
- `prepare_shards` writes one `train.bin` in one pass, no append/resume.
- Licence: card `license: mit`, names FineWeb-Edu ODC-By 1.0 (`train_lm.py:848, 861-862, 895, 926`); add dataset revision + CommonCrawl terms.

## 4. Checkpoint / resume (`checkpointing.py`)
- Saves cleaned model state, optimiser, step, tokens, loader cursor/epoch, all RNGs, tokenizer/manifest hashes (`:182-193`). Atomic `.tmp` + `os.replace` (`:195-198`), no fsync.
- Unsafe defaults (S1 above). Resume inputs not validated (`--steps`, batch, seq, grad-accum, schedule, preset, optimiser); schedule depends on `args.steps` (`:1268`).
- Disk: ~1.3 GB/state at 197M, ~7-8 GB at 1.125B; ample space.

## 5. Experiment evidence
| Claim | JSON shows | Verdict |
|---|---|---|
| Muon −0.79 nats equal clock | 4.781 vs AdamW 5.575 (1.2e-3) / 5.708 (6e-4); seed 42, 90 s, 30M model, 8,192 tok/step | Direction plausible, magnitude unsupported (under-tuned baseline) |
| All-SDPA beats hybrid | 3 seeds seq 512, 75 s: 4.790±0.019 vs 5.034±0.025; equal 10M tok 4.9345±0.038 vs 5.0384±0.009; hybrid led at 2M/5M | Supported at 6L/30M/10M tokens only |
| Engram 2.67× less VRAM | 717.2 vs 269.2 MB; gap = bf16 table | True by construction, not vs no-Engram |
| 30k tok/s, 9 h/1B | 12 timed steps ~6.4 s | Optimistic, no sustained run |
- Equal-clock handled fairly (warm-up before clock, eval excluded: `run_experiments.py:332-399, 926-944`). Stage 2/3 use time-based WSD (final after decay); finalists use fixed 2000-step horizon stopping ~1,450 (before decay) → final losses not comparable across tables.
- Recursion losing 1.1 nats at equal clock is mostly its 2.4× throughput penalty; per-token gap at 5M is 0.12. MTP −0.047 nats single seed.
- `e2e_1b_pipeline.json` is a plumbing check (~0.5M tokens total); no quality evidence for growth/FlexOlmo/Engram; joint 1.125B throughput never measured.
- MFU at 30,650 tok/s: 1.585 GFLOP/token incl. attention (6N: 1.183) → 48.6 TFLOPS (36.3 by 6N; ~57 with NS). vs 88 TFLOPS dense bf16: 41-65%; vs 176: 21-32%. Denominator to be fixed by an 8192² bf16 matmul benchmark. Headroom ≈1.3-1.8×.

## 6. Realistic budget
- 197M core: 1B tokens 9.1-10.6 h; 10B tokens 3.8-4.4 days (+2-5% eval/ckpt).
- Fixed 4-day budget (~1.7e19 FLOPs at ~50 TFLOPS): compute-optimal ≈380M params, 7.5B tokens.
- Recommendation: 197M core, one pass of `sample-10BT` (~11.5B tokens at this tokenizer, 4-5 days), gated by a 1B-token run (~10 h). Expect HellaSwag ≈0.30-0.38.
- 1.125B grown: at 10B tokens = 9 tok/param, no measured benefit; Chinchilla min ~22B tokens (8.5-13 days). Not recommended for the first release unless a 1B-token A/B shows the grown model ahead of the dense core at equal wall-clock.

## 7. Top 10 improvements (ranked)
1. Rebuild tokenizer before anything long: `initial_alphabet=ByteLevel.alphabet()`, 32,768 vocab, train on ≥1 GB sampled across the dataset, reserve 32-64 specials incl. chat markers, BOS post-processor.
2. Build the real corpus: multi-shard `sample-10BT` (≥10B tokens), doc-level shuffle at prep, per-epoch random offset, log epoch, abort on wrap unless `--allow-epochs`.
3. Safe checkpointing: every 30 min by default, keep last 2 + milestones, fsync, abort on non-finite loss, save on exception/Ctrl-C, JSONL metrics, periodic safetensors export, validate resume args.
4. Raise tokens/step to 32-65k (grad-accum 2-4), then re-sweep `muon_lr` {1e-3, 2e-3, 4e-3} for 200M tokens each including decay.
5. Take SparseLoCo off the critical path; use Node1 for zero-sync work (evals, LR sweeps, tokenisation, expert branches). If kept: delta/compressed downlink, averaged rounds, coordinator CLI + persistence, strip `_orig_mod`, real speed-proportional local steps and data split, dedupe tied key.
6. Comparable evaluation: fixed 1-2M-token val slice independent of batch/seq; bits-per-byte; HellaSwag / small lm-eval set at milestones.
7. Ship the dense core first; defer FlexOlmo growth and Engram until a 1B-token A/B shows a gain; if Engram stays, sparse / row-captured gradients.
8. Schedule hygiene: key WSD on tokens; auto-save pre-decay checkpoint; decay to ~0 for release.
9. Fair optimiser test: bracket AdamW {1.2e-3, 2.4e-3, 4.8e-3} × 3 seeds × ≥100M tokens, or drop the "−0.79 nats" claim.
10. Measure throughput properly: 30-min sustained run, bf16 matmul peak, synced optimiser timers, whole-model compile, fix post-resume tok/s, remove unearned card tags.

## Checks that prove the fixes
- Tokenizer: round-trip a string with all 256 byte values + `{}`, TAB, CR; assert all 256 byte symbols in vocab.
- Data: manifest tokens ≥ planned run; wrap raises; two epochs differ in offset.
- Checkpoint: kill mid-run and resume with GPU loss continuity; inject NaN and confirm last good state survives; changed `--batch-size` on resume raises.
- Batch/LR: synced step-time A/B 16k vs 65k tokens/step; equal-token sweep table with decay.
- SparseLoCo (if kept): two-process loopback with 197M reporting s/round and bytes each way, then over 10.77.0.x; one `--compile --coordinator` run.

## Not verified
Tokenizer drop behaviour on encode (one call); `_orig_mod` strict-load failure; NS ≈15% of step; sync wall time; 88 vs 176 TFLOPS denominator; SmolLM2/Qwen/SparseLoCo paper figures and `sample-10BT` size (from memory); sustained throughput.
