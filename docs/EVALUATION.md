# Quality baseline and frozen anchor (zero-core-1b-gqa lineage)

`python -m orrery.quality_baseline` measures HF-format Orrery checkpoints the same way every time, so that
checkpoints from the local and cloud phases can be compared. It writes one JSON receipt and one markdown receipt per checkpoint. It
reuses the existing evaluators and adds no new benchmark framework:

| Piece | Reused code |
|---|---|
| Anchor scoring: token-weighted CE, document masking, scored-byte accounting | `orrery.train_lm.evaluate_val` and `build_val_byte_table_with_reason` |
| Document encoding of the anchor | `orrery.document_prompts` (the same literal encoding as the shard builder's `encode_documents`) |
| Model loading, Python prompts and assembly, Wilson intervals | `orrery-zero/eval/run_e1_harness.py` |
| Program assembly and execution (isolation backends or explicit native mode) | `orrery-zero/eval/multilang/run_multilang_eval.py`, `executors.py` |
| Gold-span BPB | `orrery-zero/eval/likelihood_code_eval.py` |
| Replay signal and noise across checkpoints | `orrery-zero/eval/snr.py` |
| Eval set provenance (registry entry and frozen sha256) | `orrery-zero/factory/import_external/decon.py`, `config/eval_registry.json`, `config/public_eval_manifest.json` |

The design follows review items F05 (current-checkpoint quality baseline) and F06 (frozen anchor across
phases). The protocol is in §11 of that review and the field contract in §12.

## 1. Build the anchor once

```
python -m orrery.quality_baseline build-anchor --shard-manifest <SHARDS>/manifest.json --out <ANCHOR_DIR>
```

- **Source.** The anchor comes from the per-language held-out files of the shard set (`heldout_<lang>.jsonl`). These
  files are split from training by repository. Each file must match the sha256 recorded in the shard manifest, or the build stops.
- **Selection.** The builder takes documents of 1 to `--max-doc-chars` characters (default 32,768). It orders them by
  `sha256(seed, lang, sha1)`, so file order has no effect, and takes them until the text reaches `--chars-per-language`
  characters (default 65,536). The seed is set with `--seed` (default 0).
- **Output.** The builder writes `anchor_docs.jsonl` and `anchor_manifest.json`. The manifest records the content hash
  (`docs_sha256`; its first 16 hex digits are the `anchor_id`), the source hashes, the selection rule and per-language counts.
- **Immutability.** A rebuild into the same directory that gives identical content does nothing. A rebuild with
  different content is refused. `run` checks the content hash again before it scores anything.
- **Deterministic.** The same shard set and arguments always give the same `docs_sha256`, so a copy in a scratch
  folder is as good as the original.
- **The pinned v4 build.** The anchor built from `pretrain_shards_ml_v4` with default arguments is
  `bbaf474dcb120b0d` (`docs_sha256 bbaf474dcb120b0d1e94b88ca5f874f4df49dd788ffca4e0f8ba670a21dd3836`). It holds 867 documents
  and 1.81 MB of text, which packs into 238 rows of 2,048 tokens over 25 languages. The anchor holds held-out source code, so
  keep it outside the repository.

## 2. Run

```
python -m orrery.quality_baseline run --checkpoints <CKPT_A> [<CKPT_B> ...] --anchor <ANCHOR_DIR> --out-dir <OUT> \
    [--quick | --full] [--device cpu | cuda | cuda:N] [--dtype auto | float32 | bfloat16] \
    (--isolation windows-sandbox | wsl | auto  |  --allow-unsandboxed-exec)
```

| Option | Meaning |
|---|---|
| `--quick` (default) | 2 anchor rows per language (50 rows) and the first 20 HumanEval+, 20 MBPP+, 10 MultiPL-E C++, 10 MultiPL-E C#, 10 Bash and 10 PowerShell problems (80 problems) |
| `--full` | every anchor row (238 rows) and every problem (164 + 378 + 161 + 158 + 100 + 100 = 1,061) |
| `--parts anchor pass1 gold controls` | run a subset of the parts |
| `--anchor-languages`, `--anchor-rows-per-language`, `--suites`, `--limit-per-suite` | make the run smaller. Quick rows are a prefix of full rows, and the quick problems are the first N in dataset order |
| `--replay N` | score the anchor N times on one loaded checkpoint |
| `--plan` | load the first checkpoint, time one anchor row and a short greedy decode, print estimates for quick and full, and stop |
| `--seq-len` (2048), `--window` (2048), `--max-new-tokens` (384) | anchor row length, the evaluated generation and gold window, and the generation budget |
| `--evalsets-root` | root of the public eval exports (default `$ORRERY_PUBLIC_EVAL_ROOT`) |
| `--threads N` | number of torch CPU threads |

The device and dtype default to `cpu` and `float32`. On `cuda` the dtype defaults to `bfloat16`, and evaluation uses bf16
autocast as the trainer's validation does. Checkpoints and data are only read. The run writes only under `--out-dir`.

### Code execution

Generated code runs only through `executors.run_program`. Either an isolation backend is selected (`--isolation`, or
`ORRERY_EXEC_ISOLATION`; see `orrery-zero/exec_isolation/README.md`), or native execution is enabled explicitly with
`--allow-unsandboxed-exec`. Native mode has job-object resource limits but no file, network or account isolation. With
neither, every suite is reported `UNMEASURED` (the anchor and gold-span BPB still run). The receipt records the backend in
`settings.execution_backend`.

## 3. What a receipt contains

`<OUT>/<label>.baseline.json` and `.md` per checkpoint, `<OUT>/<label>/samples.jsonl`, and `<OUT>/baseline_index.json`.

- **Identity.**
  - The sha256 of every top-level file of the checkpoint (weights, config, tokenizer files, remote code files).
  - A `stage_receipt.json` beside the checkpoint, if there is one, is read and its `safetensors_sha256` is checked
    against the weights. Training progress is taken from that receipt and nowhere else. Without one it stays `unknown`.
  - The source commit and a dirty flag, the torch, transformers and tokenizers versions, the device, the dtype and the
    command (with paths replaced by portable labels).
  - The timings and the peak working set.
- **Numeric mode.**
  - The device type, the parameter dtypes, autocast, the float32 matmul precision and the thread count.
  - The intra-document attention backend (default `sdpa`, so that CPU and GPU use the same masking math).
  - The evaluated window, kept separate from the config's `max_position_embeddings` (32,768 here, while training used 2,048).
- **Anchor.**
  - The anchor id and hashes, and a `tokenizer_matches_shard_tokenizer` flag.
  - `seq_len`, batch size, the row limit and the `scored_rows_sha256` of the exact token rows scored.
  - Masking. Each document is encoded as `<|file_sep|>` id + `{path}\n{code}` + `<eos>`. Each language's stream is cut into
    rows of `seq_len` tokens, and the trailing partial row is dropped and counted. The scored targets are `x[:, 1:]` of
    each row, as in `evaluate_val`. Special tokens count 0 bytes; path headers count as text.
  - Total NLL, scored tokens and bytes, BPB and macro BPB.
  - For each language: the same totals and the NLL of each batch, for paired comparisons.
  - `replay`: the BPB and NLL of each pass, their standard deviation and range, and whether the passes are bitwise identical.
- **pass@1** (greedy, one sample per problem). Prompts are `<|file_sep|>{path}\n{prompt}` encoded with special tokens
  off: no `<bos>` and no chat format.
  - Python uses the E1 harness prompts (`prompt.rstrip()`, MBPP `# Task:` header) and E1 assembly. The other languages
    use `run_multilang_eval`'s assembly (prompt + completion cut at the first stop + tests).
  - Per suite:
    - the pass rate with a 95 % Wilson interval over the full selected denominator. Problems that are over the window,
      hit an infrastructure error or have no toolchain count as failures and are reported separately.
    - parse success: `ast.parse` for Python, with nothing executed; the executor's compile phase for C++ and C#; "not
      measured" for Bash and PowerShell.
    - stop behaviour (`ended_by`: `eos`, `file_sep`, `stop_string`, `length` or `window`), the EOS rate, the
      output-limit rate and the number of immediate EOS.
    - repetition: `rep4 = 1 - distinct/total` token 4-grams; a sample is repetitive at `rep4 >= 0.5` with at least 32 tokens.
    - the dataset's registry id, sha256, revision and selected problem ids.
  - `samples.jsonl` keeps every prompt id list, the generated ids, the raw text, the part of the completion used and the
    program's sha256.
- **Gold-span BPB.** The likelihood of the reference completion, scored with `likelihood_code_eval`. Items over the window
  are excluded and counted, never truncated. MultiPL-E has no reference solutions, so it is `UNMEASURED` there.
  Decontamination is not re-checked by this runner: `likelihood_code_eval` records the Bash and PowerShell suites as not covered by the
  corpus decontaminator.
- **Controls.** These run once per invocation, with repo-authored input. Every reference solution must pass, and a
  deliberate wrong answer must fail:
  - Python returns `None`;
  - C++ returns `{}` and C# returns `default`, both of which compile and then fail;
  - Bash and PowerShell echo a marker string.

  A reference solution that fails, or a wrong answer that passes (a weak test), sets `ok: false`.
- **Index.** `baseline_index.json` lists the anchor BPB of every checkpoint. `anchor_comparable` is true only when all
  of them scored the same rows in the same numeric mode. With two or more checkpoints and `--replay` of at least 2, the
  index also has a `snr.compute_snr` table. Its noise is the replay noise of one fixed checkpoint (`equal-artifact`), not
  the noise near the end of a training run. The `SNR >= 1` rule in `snr.py` is a local proposal, not a sourced threshold.

## 4. Comparability rules

- Compare anchor BPB only when `scored_rows_sha256`, the numeric mode and `seq_len` are equal. CPU fp32, CPU bf16 and
  CUDA bf16 are three different numeric modes.
- Anchor BPB is not the trainer's `val_bpb`. The local and cloud validation slices are separate series with different
  contents (TRAINING.md §6.3). The anchor is a third fixed slice that every checkpoint is scored on.
- Before you decide between two candidates, measure replay variability on the hardware you will use (`--replay 3`), then
  declare a non-regression margin. On CPU fp32 the replays measured so far are bitwise identical, so the noise that
  matters there is the noise between documents and tasks, not replay noise.
- pass@1 counts on quick subsets have wide intervals (with n = 20 and 0 passes, the upper bound is 0.16). Use gold-span
  BPB and anchor BPB while pass rates are near zero.

## 5. Measured speed (CPU) and estimates

Measured on 2026-12-10 against `1b-stage-2.25B-relay/hf`: 2.224 B global tokens, step 12,600, weights sha256 `7215bfa7…`.
The machine is a 12-core desktop CPU with 12 torch threads.

| Mode | Anchor row (2,048 tokens) | Greedy decode | Peak working set |
|---|---:|---:|---:|
| CPU float32 | 5.9 s (smoke, 5 rows × 2 passes) to 8.4 s (`--plan`) | 5.4 to 7.5 tokens/s | 4.9 to 5.3 GiB |
| CPU bfloat16 (autocast) | 4.9 s | 8.5 tokens/s | 3.1 GiB |

| Size | Anchor (one pass, fp32) | Generation, all runs reaching 384 tokens | Generation, smoke-like lengths (about 120 tokens) | Execution |
|---|---:|---:|---:|---:|
| `--quick` (50 rows, 80 problems) | 5 to 7 min | about 72 min | about 25 min | about 2 min |
| `--full` (238 rows, 1,061 problems) | 24 to 33 min | about 16 h | about 5 to 6 h | about 10 to 15 min (g++ and dotnet builds, `--workers 4`) |

Use `--plan` to measure on another machine or device. **No GPU figure here has been measured.** On a 16 GB
GPU the anchor should take minutes, and generation is limited by the cost of each step of HF `generate`. Run `--plan
--device cuda` before you rely on any GPU estimate.

## 6. Known limits

- Native Bash on Windows is Git Bash, which has no `rev` and lacks other util-linux tools. A model answer that uses them fails
  there, but would pass under the WSL isolation backend. Record the backend with every Bash score.
- The HumanEval+ and MBPP+ tests import `numpy`. Native mode uses the evaluating interpreter (`sys.executable -I`), so
  numpy must be installed there. Whether the isolation guests have numpy has not been checked.
- Not covered by this runner yet: short code-context tasks and fixed infilling (FIM) tasks (both listed in F05). Add
  them only when a decision needs them.
- It has not been checked whether the anchor's held-out repositories are also outside the cloud relay's staged training family.
