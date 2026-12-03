# Orrery architecture inspection (static read; nothing run in the tree)

Source: deep-solver (Fable) read-only inspection of `C:/Users/Nathan/Desktop/astra_construct0/orrery/` on 2026-11-28, saved by the coordinating session (the inspector's role could not write files). The inspector's only executions were a numpy script in its own scratchpad and reads of the local llama.cpp (`D:/ollama/runtimes/PrismML-Eng/llama.cpp` @ f40a7bf69) and `.venv-cuda` site-packages. `M` = `orrery/modeling_orrery.py`. Line refs as of that read; AG is still editing.

## Summary by severity
1. **HIGH — The expert merge is not FlexOlmo.** Router is random N(0,0.02), frozen in every branch (`train_router=False`, `train_lm.py:1131`), never trained, never merged (`merge_experts.py:106` copies only `.experts.<idx>.`). Merged model's loss was never measured.
2. **HIGH — Engram is provably inert in the pipeline as run**: `val_proj=0` at grow, then frozen in every expert stage → its 235M params contribute exactly 0.
3. **HIGH — "1.125B" is not comparable to a 1B dense model**: ~475M active per token; the e2e artifact has 3 of 5 experts at zero (`expert2_untouched_norm: 0.0`) and an inert Engram.
4. **HIGH — Pure-PyTorch DeltaNet chunk solver numerically unstable at chunk 64** (M:443-448, repeated-squaring inverse of (I+M) in fp32, then bf16). Hits Orrery-Long whenever `fla` is absent / non-CUDA / head_dim<16 (M:512-526) — i.e. typical HF downloaders and possibly the AMD box.
5. **HIGH — Host-RAM leak in `--train-expert`**: Engram touched-bucket list appended whenever training with a CPU table (M:907-913) but drained only by the sparse-Engram optimizer group (`muon.py:731-733`), which exists only if the table is trainable (`muon.py:497`); ~262 KB per 4×2048 step.
6. **MED — `generate()`** slices to the last token whenever a cache exists (M:1597-1598); generate tests check shape only.
7. **MED — Engram injected before block 0** (M:1241-1242), so its "context-aware" gate sees only the bare token embedding (M:923-926); all heads and n-gram orders share one table (M:835, 914); dense ~0.94 GB gradient per backward (non-sparse `nn.Embedding`).
8. **MED — MoE aux loss summed over layers** (M:1254, 1274, 1289) and added to `.loss` (M:1571-1572), which `train_lm.py:1342` trains on, even when the router is frozen (gradient-free constant ≈0.16 at 16 layers). Aux stats include padded positions (M:803-806).
9. **MED — `grow_model` fail-open**: strict load checks the model against its own state dict (`grow_model.py:83, 155`); growing N>1 → more experts or changing `engram_dim` leaves new tensors random with no error (`:97, :121`); non-integer bucket expansion silently lossy (`:137-141`).
10. **MED — README param counts wrong** for `3b-core` (code 512,831,488 vs README ~497M) and `1b-long-core` (218,532,736 vs ~210M); preset test bounds ±12-15% (`tests/test_orrery.py:427-437`).
11. **MED — GGUF mapping matches the local llama.cpp fork source but nothing loads a GGUF in llama.cpp or compares logits**; tests parse with the exporter's own reader (`tests/test_gguf_export.py:110`).
12. **Embeddings tied in every preset** (`configuration_orrery.py:71`); AG's "untied" = no weight-tied recursion.
13. **Upcycle exactly lossless on logits and trainable** (down_proj gets gradient at step 0; gate/up get zero until down_proj moves, LoRA-like) — but the test never asserts expert gradients (`tests/test_orrery.py:414-420`).
14. **LOW** — non-prime hash modulus 1,835,008 = 7×2^18 (21 cross-head bigram collisions vs 0.83 expected in a 3M-n-gram sample; prime gives 1); `a ^ b + c` precedence (M:873, 875) valid but not as read; dead/misnamed options.
15. **Highest-value next step**: equal-GPU-hour control of dense-core continuation vs upcycle + merge before any more MoE/Engram work.

## 1. Correctness
- **Attention/causality/RoPE/GQA: no bug.** Causal + padding masks correct incl. all-masked-row guard (M:704-726); QK-RMSNorm before RoPE (M:697-698); half-split RoPE (M:130-137); positions from mask cumsum (M:1225). Real tests: future-token perturbation (`tests/test_orrery.py:93-104`), left/right-pad parity incl. cached step (`tests/test_model_correctness.py:316-387`).
- **DeltaNet doubling inverse — numpy repro at C=64 fp32 vs float64:**

| Keys | Doubling error | Forward-substitution error |
|---|---|---|
| cos 0.12, β 0.5 (init-like) | 1.7e-7 | 7e-9 |
| cos 0.5, β 0.5 | 4.6e-3 | 9e-10 |
| random cos≈0.3, β 0.9 | 6e-2 | 8e-8 |
| cos 0.9, β 0.5 | 39 | 1e-8 |
| random cos≈0.8, β 0.9 | 2e6 | 1e-7 |

  Tests use chunk 8/16 at init only (`tests/test_orrery.py:52-70`, `tests/test_model_correctness.py:608-615`). FLA 0.6.0 calls themselves are valid.
- **Cache/generate**: last-token slice drops tokens with a user prefix cache + >1 new tokens; `num_recursions` mismatch between prefill/decode silently truncates history (M:1245-1290); `inputs_embeds` silently skips Engram (M:1241); `return_dict=False`, `output_hidden_states` swallowed (M:1183-1184).
- **MoE**: softmax top-k renormalise standard (M:778-781); no capacity/dropping; full-MoE path `mask.any()`/`nonzero` per expert per layer (M:795-797) syncs and breaks compile (branch fast path avoids it).
- **Engram**: causal (t, t-1, t-2 + causal conv; M:861-863, 235-268). Plain `model.to("cuda")`/`device_map` moves the "CPU" table to GPU; only `place_model_on_device` protects it (`train_lm.py:555-590`).
- **Init**: all Linear N(0,0.02) incl. residual output projections (M:1045-1052); no depth scaling / zero-init. Double `post_init` safe only due to re-apply block (M:1123-1135, 1402).
- **Softcap** consistent across the three loss paths (M:1316, 1339, 1519). Real GPU loss is FLA fused path (M:1333-1343); never compared to exact CE on CUDA; may NaN on an all-ignored batch (unverified).
- **torch.compile hazards**: RoPE cache mutated in forward (M:86-95); `.item()` when `position_ids` given without `max_pos` (M:123); Engram list append side effect.
- **Dead/misnamed**: `use_value_residual` is a gated embedding skip, not value-residual attention (M:1292-1293); `_no_weight_decay` never read (M:307-308); `loop_cond` at one recursion is a redundant affine (M:963); MTP docstring's "+15-25% sample efficiency" unsupported (M:1371).

## 2. Upcycle and merge
- Lossless: shared expert = old FFN, expert down_proj 0 (`grow_model.py:98-117`); Engram val_proj + conv bias 0 (`:121-130`); e2e `max_diff 0.0` (loss differs by the aux constant).
- Unverified: Muon's orthogonalised first update on a zero matrix may cause a step-1 loss jump — log loss steps 0-5 after grow.
- Merge: each expert trained only on tokens a random hyperplane router sends it; after merge it fires on other domains' tokens it never saw. With top-2, two experts each trained in isolation (other absent/zero, M:784-790) are summed. FlexOlmo (arXiv 2507.07024) trains each expert against the frozen public model with a learned router embedding then concatenates; BTX (arXiv 2403.07816) fine-tunes the router after mixing. Orrery has neither. Merge tests assert tensor equality only (`tests/test_orrery.py:201-207`, `tests/test_gguf_export.py:281-285`).

## 3. Parameter counts (hand-computed; 1b-core and 1b match e2e JSON)
| Preset | Code | README |
|---|---|---|
| tiny | 30,683,712 | ~30.7M ok |
| 1b-core | 197,176,320 | ~197M ok |
| 1b | 1,125,254,145 | ~1.12B ok |
| 1b-long-core | 218,532,736 | ~210M wrong |
| 1b-long | 1,146,610,561 | ~1.14B ok |
| 3b-core | 512,831,488 | ~497M wrong |
| 3b | 3,031,149,569 | ~3.02B |
| 9b-core | 1,090,638,848 | ~1.09B ok |
| 9b | 8,751,891,457 | ~8.77B |

`1b` breakdown: tied embedding 16.8M, attention 41.9M, shared FFN 138.4M, routed experts 692.1M (top-2 active = 276.8M), Engram 234.9M (token reads 4 rows × 128). Active ≈475M/token; FFN compute = three dense FFNs. README "Core VRAM ~197M" contradicts `parameter_summary` (890M, M:1458). At 1-10B tokens, 1.1B params = 1-9 tokens/param vs ~20 Chinchilla; 197M core at 10B = ~50.

## 4. HF and GGUF
- HF verified only on transformers 5.24.1 (branches on `cache` field M:23; dict `_tied_weights_keys` M:1391); pin `transformers>=5.24`. Results depend on whether `fla` is installed. `grow_model.py:160-162` / `merge_experts.py:143-145` copy current package source into checkpoints (not the training-time source). `engram_device: "cpu"` baked into config. Tokenizer `models.BPE()` with no unk and no ByteLevel initial alphabet (`train_lm.py:631-638`).
- GGUF vs local llama.cpp fork: `qwen3` op order matches (q/k RMS norm before RoPE, tied output when `output.weight` absent, 1/sqrt(head_dim)); `glm4moe` (optional q/k norm, post_attention_norm as FFN pre-norm, NEOX RoPE, softmax gating, weight normalisation, shared-expert sum) matches M:771-809. Unverified vs mainline llama.cpp. Guards fail closed for Engram/DeltaNet/recursion/softcap (`export_gguf.py:473-505`).
- Silently breaks: `--allow-softcap-drop` keeps argmax but changes probabilities (raw 20 trained as 17.5, 30 as 22.8); merged MoE ships zero experts as dead weight; no logit-parity test (AG transcript lists llama-server check as still to do).

## 5. Test quality
Real: causality, cached-decode parity, padding parity, native-vs-fallback GQA, chunked CE vs materialised CE (CPU), branch fast path vs full MoE at post-grow state, trust_remote_code reload.
Checks that stop checking: generate shape-only (`tests/test_orrery.py:284`, `tests/test_model_correctness.py:508`); `test_gated_deltanet_fla_cuda_matches_recurrent` never asserts FLA was used (`tests/test_orrery.py:73-90`); CUDA-only tests skip/return early (`tests/test_model_correctness.py:183, 617`); fused loss never vs exact CE; merge tests check bytes not function; grow strict load is a self-load; bucket-expansion test asserts `isfinite` for an exact case (`tests/test_orrery.py:353-357`); preset bounds too wide; GGUF writer vs own reader; DeltaNet parity only at init with small chunk.

## 6. Top 10 improvements (ranked)
1. **Gate MoE/Engram on a control**: equal GPU-hours of `1b-core` continued vs grow+experts+merge; add merged validation CE to the e2e JSON (sparse upcycling needs substantial extra training to beat dense continuation, arXiv 2212.05055; AG's own `engram_off` won equal-clock).
2. **Deeper, thinner core**: ~28-32 layers at d=768-896 for the same ~200M instead of 16×1024 (MobileLLM arXiv 2402.14905; Qwen3-0.6B = 28 layers at 1024). One 2-seed equal-clock test.
3. **If MoE stays**: train router row e in branch e (hook zeroes other rows), splice rows at merge; post-merge router-only calibration on mixed data (81,920 router params at 1b, ~1.4 GB bf16 with all experts); consider top-1.
4. **Engram: fix or drop for ≤10B-token presets**: inject after block 2; per-head tables with distinct prime sizes; `nn.Embedding(sparse=True)` or manual row grads; a stage that actually trains it.
5. **Zero-init or depth-scale residual output projections** (`o_proj`, `down_proj`) — GPT-2 scaled init; modded-nanogpt zero-init with Muon.
6. **Replace the doubling inverse** with `torch.linalg.solve_triangular(eye + M, cat([rhs_w, rhs_u]), upper=False, unitriangular=True)` in fp32, then cast.
7. **Fix leak and loss accounting**: guard M:907 with `self.table.weight.requires_grad`; average aux over MoE layers and skip when router has no grad; log `ce_loss`.
8. **generate correctness**: slice by `input_ids[:, cache.get_seq_length():]`; raise on slot-count mismatch and on `inputs_embeds` with Engram.
9. **One softcap line for release**: softcap 0 default for anything shipped as GGUF (never ablated here); fp32 final hidden before `lm_head` at inference.
10. **Fail-closed grow/merge**: account every destination tensor (copied / upcycled / zero-init) else raise; raise on non-multiple bucket growth; ship the checkpoint's own source files.

## Checks that prove the fixes
- Solver: correlated keys (cos≈0.9, β bias +3), C=64, T=128; chunkwise vs `_step_recurrent` within 1e-3 — must fail on current code.
- Leak: after 50 `--train-expert` steps, `len(engram._touched_bucket_chunks) == 0`.
- Engram live: `val_proj.weight.norm() > 0` in released checkpoint, and val CE with Engram zeroed is worse.
- Merge: merged val CE ≤ best single branch and ≤ equal-clock dense control on a mixed val set.
- Generate: `generate(do_sample=False)` == manual full-recompute argmax loop, incl. left-padded batch of 2.
- Loss path: fused loss vs materialised CE on CUDA with softcap 30 within 1e-3.
- GGUF: llama-server logits vs PyTorch fp32 on 3 prompts, max diff <1e-2, for qwen3 and glm4moe.
- Counts: preset test asserts the exact integers above.
