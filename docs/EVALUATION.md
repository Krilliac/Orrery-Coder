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
  Each hashed row holds the document only (`lang`, `path`, `text`, `sha1`, `repo`, `license`), so the id depends on the
  documents and their order and on nothing else. Where each document sat in its held-out file (`source_file`,
  `source_line`) is listed in the manifest's `doc_sources`, outside the hash.
- **Immutability.** A rebuild into the same directory that gives identical content does nothing. A rebuild with
  different content is refused. `run` checks the content hash again before it scores anything.
- **Deterministic.** The same shard set and arguments always give the same `docs_sha256`, so a copy in a scratch
  folder is as good as the original.
- **The pinned v4 build.** The anchor built from `pretrain_shards_ml_v4` with default arguments is
  `18f8b5d64c7b2f56` (`docs_sha256 18f8b5d64c7b2f56289b95a1203f539a44cb773bbb974775154ce8d1e7e8a7c0`). It holds 867 documents
  and 1.81 MB of text, which packs into 238 rows of 2,048 tokens over 25 languages. The anchor holds held-out source code, so
  keep it outside the repository. The earlier id `bbaf474dcb120b0d` is the same 867 documents in the same order, from
  before the row locations were moved out of the hash; its token rows and BPB are identical, but `compare` treats the two
  ids as different anchors, so score new checkpoints on `18f8b5d64c7b2f56`.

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
| `--execution-environment LABEL` | a label for where code runs (for example `disposable-gcp-vm`), recorded next to the execution backend in every receipt. It grants nothing: native execution still needs `--allow-unsandboxed-exec` |
| `--gold-decontamination-check` / `--no-gold-decontamination-check`, `--eval-freeze PATH`, `--ack-unavailable` | the gold-span decontamination check (on by default), a written eval freeze to verify instead of freezing the registry now, and acceptance of a freeze that lists unavailable evals, all as in `likelihood_code_eval` |
| `--training-manifest PATH` | the shard manifest of the checkpoint's training set, checked against the anchor's repository split (see "Training overlap" below) |

The device and dtype default to `cpu` and `float32`. On `cuda` the dtype defaults to `bfloat16`. Autocast applies to
anchor scoring only, and follows the trainer's validation rule (`train_lm.evaluate_val` → `training_autocast`): bf16
autocast on CUDA, and on CPU only when the parameters are bf16 (`--dtype bfloat16`). A CPU float32 run uses no
autocast. Generation and gold-span scoring never use autocast; they run in the parameter dtype. The receipt records the
result in `numeric_mode.autocast`. Checkpoints and data are only read. The run writes only under `--out-dir`.

### Code execution

Generated code runs only through `executors.run_program`. Either an isolation backend is selected (`--isolation`, or
`ORRERY_EXEC_ISOLATION`; see `orrery-zero/exec_isolation/README.md`), or native execution is enabled explicitly with
`--allow-unsandboxed-exec`. Native mode has job-object resource limits but no file, network or account isolation. With
neither, every suite is reported `UNMEASURED` (the anchor and gold-span BPB still run). The receipt records the backend in
`settings.execution_backend` (native mode names the containment and OS: a Windows job object, or rlimits plus a process
group on POSIX) and the `--execution-environment` label in `settings.execution_environment`. Each suite and each control
entry carries both fields as well. The runner reads the isolation selection once and passes it in its settings; the
process environment is changed only around executor calls (the executors read `ORRERY_EXEC_ISOLATION` and nothing else),
and the old value is restored afterwards.

### Running on a disposable Linux VM

The full run is meant for a throwaway Linux VM (for example a GCP CPU VM), with no Windows Sandbox. Native execution
on the VM is still native execution, so the run is started with `--allow-unsandboxed-exec` and labelled
`--execution-environment disposable-gcp-vm`. `orrery-zero/ops/quality_baseline_vm.sh` does the whole recipe. It only
reads the repository (bytecode caching is off; the venv, caches and outputs live outside the checkout).

0. **Create a throwaway VM with no credentials** and delete it after the run. Model-generated code runs natively on
   it, so it must have no service account and no API scopes, for example
   `gcloud compute instances create qb-run --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud
   --machine-type=<type> --no-service-account --no-scopes`, and afterwards
   `gcloud compute instances delete qb-run` once the receipts are copied off.
1. **Pack the inputs on the source machine** (Linux, macOS or Git Bash on Windows). Only what the run reads is copied:
   the eval registry's `evalsets`, `scratch` and `work` files (the gold-span contract freezes the whole registry, so
   every registered file must be present) plus the export's `manifest.json`, the anchor's two files, and per checkpoint
   `config.json`, `model*.safetensors` (and `model.safetensors.index.json`), `tokenizer*`, `generation_config.json`,
   `special_tokens_map.json`, `*.py` and a sibling `stage_receipt.json`. Dotfiles (`.env`, ...) are never copied.

   ```
   EVALSETS=<public eval export> ANCHOR=<ANCHOR_DIR> SCRATCH=<coder scratch tree> WORK=<work root>    [TRAINING_MANIFEST=<SHARDS>/manifest.json]        orrery-zero/ops/quality_baseline_vm.sh pack bundle.tar <run-a>/hf [<run-b>/hf ...]
   ```

   Each checkpoint goes to `checkpoints/<parent dir name>/<dir name>`, so its label is unchanged. Its identity block
   hashes only the copied files, so a checkpoint dir with extra files (a README, optimizer state) shows a different
   file list on the VM; the weights fingerprint is the same.
2. **Copy the repository and the bundle to the VM**, for example `gcloud compute scp bundle.tar qb-run:~` and a
   `git clone` (or `git archive`) of the commit to evaluate. The receipt records the commit and whether the tree is dirty.
3. **Set up and run** (Ubuntu 22.04 or 24.04; needs `sudo` and network for the packages):

   ```
   ORRERY_QB_DISPOSABLE_VM=1 orrery-zero/ops/quality_baseline_vm.sh all ~/bundle.tar ~/qb_out --full
   ```

   `run` and `all` refuse to start unless `ORRERY_QB_DISPOSABLE_VM=1` is set. `all` is `setup`, then extracting the
   bundle into a new `mktemp -d` directory outside the checkout, then `run <bundle dir> <out dir> [args...]`; the steps
   can also be called one at a time. `run` sets `ORRERY_PUBLIC_EVAL_ROOT=<bundle>/evalsets`,
   `ORRERY_EVAL_SCRATCH_ROOT=<bundle>/scratch`, `ORRERY_EVAL_WORK_ROOT` and `ORRERY_WORK_ROOT` to `<bundle>/work`
   (so the gold-span contract can freeze the registry) and `CUDA_VISIBLE_DEVICES=-1` unless it is set, and calls:

   ```
   python -m orrery.quality_baseline run --checkpoints <bundle>/checkpoints/*/* --anchor <bundle>/anchor        --out-dir <OUT> --evalsets-root <bundle>/evalsets --allow-unsandboxed-exec        --execution-environment disposable-gcp-vm --threads $(nproc) [--training-manifest <bundle>/training_manifest.json]        [args...]
   ```

   It exits with the runner's code (3 for an infrastructure error, 4 for a requested suite that was not measured).
4. **Copy the receipts off and delete the VM.**

`setup` installs, on Debian or Ubuntu:

| Need | Package |
|---|---|
| Python 3 and a venv (3.12.10 was used here) | apt `python3`, `python3-venv`, `python3-pip`; the venv is `$QB_VENV`, default `~/.venv-orrery-qb` |
| Model and evaluation code | the CPU wheel of `torch==2.14.1` (`https://download.pytorch.org/whl/cpu`), then pip `-r requirements.txt` |
| HumanEval+ / MBPP+ tests (they import numpy) | pip `numpy==2.5.5` (the `requirements-training.txt` pin), in the same venv |
| C++ (MultiPL-E C++) | apt `g++` |
| C# (MultiPL-E C#) | apt `dotnet-sdk-8.0` from the Ubuntu archive. The Microsoft repository (added for PowerShell) is pinned below the archive for `dotnet*` packages, so the two sources are not mixed |
| PowerShell suite | apt `powershell` from the Microsoft package repository (`packages-microsoft-prod.deb` for the image's `VERSION_ID`) |
| Bash suite | `bash`, `coreutils`, `util-linux` and `bsdextrautils` (`rev`, `column`, `hexdump`) |
| Source commit in receipts | apt `git` |

On Linux the existing executors find each toolchain on `PATH`: `g++ --version` (C++), `dotnet --version` (C#; the
target framework is taken from the major version, and the restored project template is cached under
`$ORRERY_MULTILANG_CACHE_DIR`, which `run` sets to `~/.cache/orrery/multilang` unless it is set), `pwsh --version`
(PowerShell), and `bash` from `PATH`. Python samples run with the evaluating interpreter (`sys.executable -I`). This
is exercised by the Linux managed-runtime CI and by the `qb1212c` benchmark-VM smoke described below.

Before the full run, check that `ORRERY_QB_DISPOSABLE_VM=1 orrery-zero/ops/quality_baseline_vm.sh run <bundle> <out> --parts controls` reports
`result: passed` for every suite (and `partial` for MultiPL-E). A toolchain that is missing shows up there as
`UNMEASURED` with the probe's reason, and the run exits 4. The first C# control runs `dotnet restore` once for the
cached template. The C# project disables NuGet audit and uses a freshly recreated empty local package source.
The shipped template restored successfully inside the no-network unit with Ubuntu's apt .NET SDK in CI.

### Verified managed-runtime smoke

PR #2 (4188a30) merged the C#/PowerShell execution fix. Run `qb1212c` completed on 2026-12-12 and checked the
1.00B-labelled checkpoint at step 6,196 and 1,045,823,488 committed tokens. It selected 10 model problems and
10 negative controls from each of `multipl_e_cs` and `powershell_suite`, plus 10 PowerShell reference solutions.
Its `orrery-quality-baseline-v1` receipt identifies the weights by SHA-256
`4418fb5bc749a5a9a0bbef7b8c11278ca2c7b86d977a2d8a5d81857fcc6c4b24`.

| Check | MultiPL-E C# | PowerShell |
|---|---:|---:|
| Negative controls caught | 10/10 | 10/10 |
| Reference controls passed | No reference solutions supplied | 10/10 |
| Model samples passed | 0/10 | 0/10 |
| Model infrastructure errors / skipped toolchain | 0 / 0 | 0 / 0 |
| Controls result / suite validity | `partial` / `false` | `passed` / `true` |

C# negative controls compiled and ran before failing. Its 0/10 model count is therefore a measured execution
outcome, but the missing reference solutions still prevent a valid suite. This smoke does not establish full-suite
performance or a stage-gate pass. Earlier runs with C# infrastructure errors or skipped toolchains remain invalid.
The receipt's source commit `86b15cecde249aa18cc8da5d8f51ed01f7d4c9e1` has the same Git tree as the bundled
`d71b318` source. Preserve the checkpoint hash and recorded execution context when reusing a result.

## 3. What a receipt contains

`<OUT>/<label>.baseline.json` and `.md` per checkpoint, `<OUT>/<label>/samples.jsonl`, and `<OUT>/baseline_index.json`.

- **Identity.**
  - The sha256 of every top-level file of the checkpoint (weights, config, tokenizer files, remote code files). The
    config and `*.safetensors` digests and the combined `weights_fingerprint` come from
    `quant_gate_protocol.checkpoint_fingerprint`, the fingerprint the likelihood eval and the quant gate record.
  - A `stage_receipt.json` beside the checkpoint, if there is one, is read and its `safetensors_sha256` is checked
    against the weights. Training progress is taken from that receipt and nowhere else. Without one it stays `unknown`.
  - The source commit and a dirty flag, the torch, transformers and tokenizers versions, the device, the dtype and the
    command (with paths replaced by portable labels, including `--opt=PATH` forms).
  - The config's `bos_token_id` and `eos_token_id`. A model with `intra_doc_mask` whose `bos_token_id` is not the
    `<|file_sep|>` id is refused, as `train_lm` refuses it on `--resume`: its mask would never open a new document.
  - A `stage_receipt.json`'s `hf_repo` is not copied (it is shown as omitted).
  - Labels are settled for every checkpoint before anything is written. Two checkpoints whose directories give the
    same label get the first 8 hex digits of their weights sha256 appended, and the same directory listed twice is refused.
    Labels are compared case-folded, because they name files and Windows and macOS file systems ignore case: `run-0`
    and `RUN-0` count as the same label.
  - The timings and the peak working set.
- **Numeric mode.**
  - The device type, the parameter dtypes, autocast, the float32 matmul precision and the thread count.
  - The intra-document attention backend (default `sdpa`, so that CPU and GPU use the same masking math).
  - The evaluated window, kept separate from the config's `max_position_embeddings` (32,768 here, while training used 2,048).
- **Anchor.**
  - The anchor id and hashes, and a `tokenizer_matches_shard_tokenizer` flag.
  - `seq_len`, batch size, the row limit and the `scored_rows_sha256` of the exact token rows scored. Each row hash
    covers the row shape (`n_rows x seq_len`) as well as the token ids, so the same stream cut at another `seq_len`
    never shares a hash.
  - Masking. Each document is encoded as `<|file_sep|>` id + `{path}\n{code}` + `<eos>`. Each language's stream is cut into
    rows of `seq_len` tokens, and the trailing partial row is dropped and counted. The scored targets are `x[:, 1:]` of
    each row, as in `evaluate_val`. Special tokens count 0 bytes; path headers count as text.
  - Total NLL, scored tokens and bytes, BPB and macro BPB.
  - For each language: the same totals and the NLL of each batch, for paired comparisons.
  - `replay`: the BPB and NLL of each pass, their standard deviation and range, and whether the passes are bitwise identical.
  - `training_overlap` (also written into `anchor_manifest.json` by `build-anchor`). The anchor's held-out files are
    split from their own shard set's training split by repository, so that train split is `disjoint by repo split`
    (when the shard manifest records `heldout_repo_list_sha256` and `split_manifest_sha256`). Any other training set
    (for example the cloud `pretrain_v4_fim` family) is `unverified`, unless `--training-manifest PATH` names its shard
    manifest and that manifest's `generation`, `heldout_repo_list_sha256` and `split_manifest_sha256` all equal the
    anchor source's. Then the status is `disjoint by repo split`; if they differ it is `mismatch`.
- **pass@1** (greedy, one sample per problem). Prompts are `<|file_sep|>{path}\n{prompt}` encoded with special tokens
  off: no `<bos>` and no chat format.
  - Python uses the E1 harness prompts (`prompt.rstrip()`, MBPP `# Task:` header) and E1 assembly. The other languages
    use `run_multilang_eval`'s assembly (prompt + completion cut at the first stop + tests).
  - Decoding uses an explicit `GenerationConfig` (`do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`,
    `no_repeat_ngram_size=0`, `min_length=0`), recorded in `pass_at_1.generation_config`. The checkpoint's own
    `generation_config.json` is replaced on load (what was replaced is recorded), so it cannot change the greedy path.
  - Per suite:
    - `valid`, `controls` and `validity_reason`. A suite is valid only when its controls ran and passed and none of
      its model samples ended in `infra_error` or `skipped_toolchain` (those are harness failures, so the pass rate
      would understate the model by an unknown amount). With negative controls only (MultiPL-E has no reference
      solutions) the controls are `partial` and the suite is not valid. The markdown shows validity next to each suite.
    - A requested suite whose dataset is missing or fails its freeze check still gets an entry: `status: UNMEASURED`,
      `valid: false` and the `reason`, and the receipt lists it in `suites_unavailable`.
    - the pass rate with a 95 % Wilson interval over the full selected denominator. The generation budget is
      `run_e1_harness.plan_new_tokens(window, prompt_len, max_new_tokens)`. A prompt that leaves no room is
      `over_window`, and the suite's `over_window` record (`problems`, `names`, `denominator`) has the same shape as in
      `run_multilang_eval`. Problems that are over the window,
      hit an infrastructure error or have no toolchain count as failures and are reported separately.
    - parse success: `ast.parse` for Python, with nothing executed; the executor's compile phase for C++ and C#; "not
      measured" for Bash and PowerShell. A compile-phase timeout (`[compile timeout]`) counts as not compiled; a
      timeout while the compiled program ran counts as compiled; infrastructure errors, skipped toolchains and isolation
      wall-limit timeouts are left out and counted as `unknown`.
    - stop behaviour (`ended_by`: `eos`, `file_sep`, `stop_string`, `length` or `window`), the EOS rate, the
      output-limit rate and the number of immediate EOS.
    - repetition: `rep4 = 1 - distinct/total` token 4-grams; a sample is repetitive at `rep4 >= 0.5` with at least 32 tokens.
    - the dataset's registry id, sha256, revision and selected problem ids.
  - `samples.jsonl` keeps every prompt id list, the generated ids, the raw text, the part of the completion used and the
    program's sha256. Every row goes through `artifact_paths.portable_value`, like the receipt, and a text field that
    was blanked (usually an executor `stderr_tail`) is listed in `redacted_fields`. The token ids are never redacted,
    so the model's text can still be decoded from them.
  - **Redaction is whole-string and fails closed.** A string that is one path token (no whitespace, no `": "`) becomes
    its `portable_path` label (`<WORK>/...` under the repository, else `<WORK>/external/<16 hex digits>/<file name>`,
    with `input` as the name when the basename may be a user's directory: a component holding `users` or `home`, the
    UNC host and share included, a parent named `media`, `scratch`, `data` or `Volumes`, or a UNC share root),
    and the label is checked again. Any other string in which the detector finds a local path becomes
    `<local diagnostic redacted>` as a whole. The detector over-matches on purpose for anything that names this
    machine or its user, and never lists what may come before a path (a positive allowlist fails open):
    - a drive letter anywhere (`C:` and a separator, also glued to a flag such as `-IC:` or `/FoC:`), a
      drive-relative path (a drive letter not glued to a word, a colon and a directory name), the `?` and `.`
      extended prefixes and UNC paths, and `//server/`, with any host (`10.0.0.5`, `_srv`) and whatever comes before
      it; the only exemption is a URL scheme's `://`. Integer division (`n//2`, `a = b//c`) has no trailing `/` and is
      kept, but code shaped like `//x/` (bash `${t//x/}`, or `data[n//2-1]+data[n//2])/2`) is blanked: a diagnostic or
      completion text holding it loses its text in the receipt, and the token ids in `samples.jsonl` still hold it;
    - a `home`, `Users` or `root` directory and a profile folder (`AppData`, `OneDrive...`, `Desktop`, `Documents`,
      `Downloads`) between two separators, anywhere, any case;
    - a local POSIX root (`/tmp`, `/var`, `/srv`, `/opt`, `/mnt`, `/media`, `/Volumes`, `/private`, `/run`,
      `/scratch`, `/data`, `/workspace`) whose `/` does not continue a path segment (it is not after a letter, digit,
      `_`, `.` or `-`), so after a backtick, `<`, `>`, `2>`, `|`, `@`, quotes, brackets, `=`, `:`, whitespace or at the
      start, and glued to `-I`, `-L`, `-isystem`, `-iquote`, `-o`, `/Fo`, `/Fe`, `/I` or `--option=`; the root must end
      at `/`, the end, or a character that cannot continue a name;
    - a quoted `/` followed by anything but a space, and any other absolute POSIX path: a `/` that does not continue a
      segment or close an expression, followed by a non-separator (a Unicode letter included);
    - a `file:` URL, percent-encoded `%5C`, `%2F` and `C%3A`, `~/` and `~name/`;
    - the literal values of `tempfile.gettempdir()`, `$HOME` and `$USERPROFILE` when not glued to a preceding name
      character (`orrery-zero/tmp_cache` is not `/tmp`), 3 characters or more, any case;
    - the local user name (`$USERNAME`, `$USER`, `$LOGNAME` and the last component of `$HOME`, 3 characters or
      more) anywhere in the text, any case, glued forms included (`nathanq2`, `xnathanq`, `nathanq_x`);
    - a user name that is a stock account name (`root`, `ubuntu`, `user`, `admin`, `runner`, `runneradmin`,
      `vagrant`, `ec2-user`, `debian`, `pi`) only as a whole lowercase word, `-` and `_` counted as part of a word:
      on a cloud VM or CI image these also name a distro or a role in ordinary text, so `g++ (Ubuntu
      13.2.0-23ubuntu4)`, `ubuntu-latest` and `evalsets_root` are kept while `user=ubuntu@host` is blanked, and the
      account's home directory is caught by the path rules. Running as `root` therefore blanks every string with the
      word `root` (dozens of the committed strings would be); the VM script runs as the login user.

    A `..` segment after a `<WORK>` label makes the label count as an absolute path. A diagnostic tail is checked
    again after it is cut, and blanked if the cut tail now reads as a path.

    Repo-relative paths that receipts record (`orrery/data_pipeline.py`, `orrery-zero/factory/data/x.json`,
    `orrery-zero/ops/run_status.py`, and this module's own `<WORK>/...` labels) are never touched. A guard test runs
    `portable_value` over every string of the committed json, jsonl and md files under `orrery/` and `orrery-zero/`:
    every repo-relative path, and every string that names no drive, UNC path, user or profile directory, `~/` or
    absolute path, comes back unchanged. The one listed exception is that `//x/` code trade-off (5 strings in
    `bash_suite.jsonl` and `coding_holdout.json` today).
    A string over 4,096 characters that contains a separator is blanked without being parsed. `Path` objects
    and bytes are redacted as text, and sets become lists. Executor stderr (and the `dotnet restore` error) is redacted before it
    is cut to its tail, so a cut does not start inside a path the detector would have seen whole; a path that the
    executor's own output buffer already cut is checked like any other text. Every other `portable_value` user (the likelihood report, the multilang and
    E1 receipts, the ladder and corpus receipts) gets the same rule.
  - **The trade-off:** a diagnostic that mentions a local path loses all of its text (the assertion or compiler error
    with it), and the runner keeps no raw copy: neither the receipt nor `samples.jsonl` holds the unredacted stderr. To
    see why a sample failed, rebuild its program from `samples.jsonl` (the prompt and the completion used) and run it
    locally. A requested suite whose dataset error was blanked keeps a path-free summary as its `reason`.
- **Gold-span BPB.** The likelihood of the reference completion, scored with `likelihood_code_eval`. Items over the window
  are excluded and counted, never truncated. MultiPL-E has no reference solutions, so it is `UNMEASURED` there. The block
  reuses the likelihood eval's own checks:
  - `contract`: `likelihood_code_eval.build_eval_contract` over the files actually scored. Each must be a registry
    entry whose frozen sha256 equals the file's digest, and the eval freeze must build (or verify, with `--eval-freeze`).
    It fails closed. Freezing the registry needs every registry root to resolve: `ORRERY_PUBLIC_EVAL_ROOT`,
    `ORRERY_EVAL_SCRATCH_ROOT` and the work root. `--evalsets-root` does not set them.
  - `decontamination`: with `--gold-decontamination-check` (the default), the frozen-registry `DeconSuite`, wrapped in
    `RegistryDecontaminator`, is asked whether each gold document would be dropped from the corpus. `numbers_usable` is
    true only when every set is fully blocked. When the contract fails, nothing is checked and `numbers_usable` is false.
  - `identity` and `comparability`: `build_identity` and `comparability`, as in a likelihood report. `compare` applies
    `reports_comparable` to two gold-span blocks.
- **Controls.** These run once per invocation, with repo-authored input. Every reference solution must pass, and a
  deliberate wrong answer must fail:
  - Python returns `None`;
  - C++ returns `{}` and C# returns `default`, both of which compile and then fail;
  - Bash and PowerShell echo a marker string.

  References and wrong answers go through the same assembly as model output. For Python that is the E1 assembly: the
  HumanEval+ reference is the text after the stripped prompt, and an MBPP+ reference that is a single
  `def <entry_point>` is fed in as a completion. An MBPP+ reference with imports, helpers or other top-level code cannot
  be emitted as one completion (the E1 stop markers would cut it), so it runs as the raw program instead. On the frozen
  export that is 75 of 378 problems, and `canonical.via` counts both kinds.

  A wrong answer counts as caught only when it ends `fail` or `compile_error`. A timeout, an infrastructure error or a
  skipped toolchain is `inconclusive`. `result` is `passed`, `partial` (no references; every negative caught),
  `failed` (a reference failed, a wrong answer passed, or a negative was inconclusive) or `not run`.
- **Eval set freeze.** EvalPlus and MultiPL-E files are checked by `decon.check_public_eval_file`, which fails unless
  the registry entry is under the `evalsets` root and the file matches the committed public manifest and the export's
  `manifest.json`. The repo's Bash and PowerShell suites are pinned by the sha256 of their LF-normalised bytes
  (`REPO_SUITE_SHA256_LF`, equal to the git blob), so CRLF and LF checkouts verify alike.
- **Index.** `baseline_index.json` lists the anchor BPB of every checkpoint. `anchor_comparable` is true only when all
  of them have the same anchor comparability key (see §4). With two or more checkpoints and `--replay` of at least 2, the
  index also has a `snr.compute_snr` table. Its noise is the replay noise of one fixed checkpoint (`equal-artifact`), not
  the noise near the end of a training run. The `SNR >= 1` rule in `snr.py` is a local proposal, not a sourced threshold.

## 4. Comparability rules

- Compare anchor BPB only when the anchor comparability key is equal: the anchor docs sha256, `scored_rows_sha256`,
  `seq_len`, the document masking, the device type, the parameter dtypes, autocast and the resolved intra-document
  backend (`numeric_mode.intra_doc_backend.resolved`). CPU fp32, CPU bf16 and CUDA bf16 are three different numeric modes.
- pass@1 of a suite is compared only when the dataset sha256, the selected problem ids, the window, `max_new_tokens`,
  the framing, the generation config, the execution backend and environment, the toolchain version, `--timeout`,
  `--compile-timeout`, `--workers` (parallel programs share the machine, so the worker count can turn a pass into a
  timeout) and the numeric mode are equal, and only when the suite is valid in both receipts with no `infra_error` or
  `skipped_toolchain` sample (checked again by `compare`, so an older receipt that still says `valid` is refused too).
- The Node probe appends `--disable-wasm-trap-handler` to the recorded JS toolchain version when Node accepts
  the flag. TS uses the same Node settings. Both executors pass the flag so WebAssembly type stripping can start
  under the existing address-space cap. Receipts with different JS/TS toolchain strings across this change are
  incomparable under the version rule above. Re-run both candidates with the same harness instead of relabelling
  old receipts. A completion cache contains generated text; reused completions still need execution under the
  current toolchain before they produce a new execution receipt.
- The multilang report and quality-baseline PowerShell suite entry include `pwsh_crash_banner_fails`. It counts
  scored `fail` samples whose captured stderr contains PowerShell's crash banner. It is informational and does not
  alter pass rates, status counts or infrastructure classification.
- `compare` applies these rules to receipts from any invocations:

  ```
  python -m orrery.quality_baseline compare --receipts <OUT_A>/<label>.baseline.json <OUT_B>/<label>.baseline.json [--out cmp.json]
  ```

  It reports every pair. A comparable pair gets its BPB delta (total and per language) and its pass@1 deltas. A pair
  that is not comparable is refused, with the fields that differ, and the command exits 2. It also exits 2 when nothing
  at all was comparable (`comparable: 0`, for example receipts with no measured part in common).
- Exit codes: `run` exits 3 when any execution (model sample or control) ended in an infrastructure error, else 4 when
  a requested suite was not measured (`suites_unavailable`: its dataset was missing or failed its freeze check, or, with
  execution permitted, its toolchain was missing or some of its samples were skipped for a missing toolchain);
  `compare` exits 2 as above; otherwise 0.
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

**Threads.** Measured 2026-12-10 with `--plan` on the same desktop: at 4 threads an anchor row takes 17.3 s and greedy decode runs at 8.9 tokens/s; at 8 threads 8.1 to 8.4 s and 7.4 to 8.1 tokens/s. Decode is bound by one token at a time and does not scale with threads; the anchor does. For a many-checkpoint run, several processes with few threads each beat one with many. A one-VM GCP plan, signed-URL launch and cost table: `orrery-zero/ops/gcp/README.md`.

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
- Overlap with a training set other than the anchor's own shard set is only as good as the manifests: pass that set's
  shard manifest as `--training-manifest`, or the receipt says `unverified`.
