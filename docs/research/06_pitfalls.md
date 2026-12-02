# 06 — Pitfalls, failure modes and their resolutions

> Historical research snapshot; see [source and status](README.md#source-and-status).

A catalogue of every trap met while building and running Orrery on Windows/Linux and NVIDIA/AMD
hardware, written so that a reader can recognise the symptom, understand the mechanism, and reuse the fix.
Each entry: **Symptom → Mechanism → Resolution → How we verified it**. Entries are grouped by layer.

A general lesson runs through many of them: *a check that stops checking is indistinguishable from a check
that passes, and it reports the reassuring value.* Where a fix was verified, the entry says how the broken
state would have looked.

| ID | Layer | One-line summary |
|---|---|---|
| P-01 | CUDA env | `CUDA_VISIBLE_DEVICES=""` does not hide the GPU on this stack; `-1` does |
| P-02 | Data | Full SHA-256 of 19.5 GB on every launch idled the GPU for several minutes (approximate) |
| P-03 | Data | A hash cache must not be trusted in the mode meant to refresh it |
| P-04 | Checkpoint | Whole-dict config compare blocked resuming older states |
| P-05 | Checkpoint | Shape overrides combined with `--resume` were silently ignored |
| P-06 | Tests | Tests read an untracked tokenizer cache and passed only on one machine |
| P-07 | Training | Per-step host syncs and the NaN guard: cost accepted deliberately |
| P-08 | ROCm/Windows | Second (unsupported) GPU visible → access violation on first kernel |
| P-09 | ROCm/Windows | Process hangs at exit holding VRAM |
| P-10 | ROCm/Windows | INT8 `_int_mm` crashes the process; `fnuz` FP8 unsupported |
| P-11 | ROCm/Windows | No flash/mem-efficient SDPA kernels; no Triton → no `torch.compile` |
| P-12 | ROCm/Windows | fp32 GEMM pathologically slow at large sizes |
| P-13 | AMD hardware | eGPU drops off the bus; driver resets; hard resets mis-attributed |
| P-14 | Orchestration | First E1 arm aborted in-process (cuDNN OOM); separately, background jobs die with the controlling session |
| P-15 | Windows shell | `powershell -Command -` reads stdin line-by-line and truncates multi-line pipelines |
| P-16 | Windows shell | `cmd` parses pipes inside `ssh host "wsl -- bash -lc '…|…'"` |
| P-17 | Windows PnP | Phantom device entries share a friendly name with the live device |
| P-18 | Debugging | Kernel live dumps analysed without matching symbols |
| P-19 | Data policy | Policy change mid-implementation: stop the lane, verify nothing landed |
| P-20 | Measurement | Throughput contaminated by an unrelated GPU tenant |
| P-21 | ROCm/WSL2 | First kernel on gfx1200 via ROCDXG hangs → TDR → card falls into Code 43 |
| P-22 | CUDA/cuDNN | A cuDNN SDPA failure under VRAM pressure is fatal: no fallback inside a selected kernel |

---

## P-01 — `CUDA_VISIBLE_DEVICES=""` does not hide the GPU

- **Symptom.** Test lanes launched with `CUDA_VISIBLE_DEVICES=""` "to run on CPU" used the GPU during
  experiment arm `e0_cudnn_s1` (the overlap is from the operator's record). What the artefact shows is brief
  throughput dips in that arm (interval rate 28,454 tok/s at step 1425 and 40,355 at step 1525, against a
  median of 45,740); its session average is 43,992 tok/s vs 45,719 for the clean seed-2 arm, but its steady
  median is within 0.4 % of that arm's 45,919 (`exp_runs/e0_cudnn_s1/metrics.jsonl`; `04_experiments.md` §3).
- **Mechanism (inferred).** The empty value appears to have been treated as unset, so all devices stayed
  visible. An alternative not excluded: the shell or process-creation path dropped the empty-assigned variable
  before Python started, so the library never saw `""`. The two cannot be told apart from what was observed
  (GPU use by lanes launched this way); `-1` is an invalid ordinal and is documented to hide every device.
- **Resolution.** All CPU-only lanes use `CUDA_VISIBLE_DEVICES=-1`. Recorded in the shared agent-operations
  guide so future lanes inherit it.
- **Verification.** `torch.cuda.is_available()` returning `False` under `-1` is the check recorded when this
  entry was written (not re-run for this revision). The contaminated arm is flagged in `04_experiments.md`;
  its loss is unaffected and its median throughput is retained as a second cuDNN sample.

## P-02 — Startup idle from re-hashing the dataset

- **Symptom.** Roughly 5 minutes of 0 % GPU utilisation at every launch of a training run (approximate,
  observed during manual launches; the duration was not logged).
- **Mechanism.** Uncached verification (`verify_manifest(use_cache=False)`) hashed all 99 files (98 train
  shards + `val.bin`; the 98 train shards hold 9,767,530,710 tokens × 2 bytes = ~19.5 GB) with SHA-256 before
  the first step. With the cache, the launch logs read "Data verification (cached): 0 hashed, 99 trusted from
  cache".
- **Resolution.** Verified-hash sidecar (`.verified_sha256.json`) keyed by manifest digest and, per file,
  size + `mtime_ns` + inode (and `ctime` on POSIX only, where it is meaningful). `--verify-data cached`
  re-hashes only files whose key changed; `--verify-data full` re-hashes everything and refreshes the cache.
  Commits `d99d2ef0`, `88a720cc`.
- **Verification.** `orrery/tests/test_verify_cache.py` covers: bumping one file's mtime by 5 s re-hashes that
  file only (`test_touched_mtime_rehashes_that_file_only`, line 98); changing a byte *and* moving the mtime
  raises `SHA-256 mismatch`, twice, and the failed file is not cached under its new mtime (line 111, assertions
  to line 126); a cache entry with a wrong size or inode forces a re-hash (`test_cache_size_or_inode_mismatch_rehashes`,
  line 138); a file whose mtime moves, or that is swapped for a different inode, *while it is being hashed* is not
  recorded (lines 248 and 263). No test flips a byte while preserving size, mtime and inode: that case is
  not detected on Windows by design (ctime is the creation time there, so no ctime check is made;
  `02_training_system.md:382`, help text at `orrery/train_lm.py:1714-1716`: "An in-place edit preserving size
  and mtime defeats cached"). `--verify-data full` is the remedy.

## P-03 — The cache refresh mode trusted the cache

- **Symptom (review finding).** In `full` mode, if deleting the old sidecar failed, the code could fall back
  to trusting it — a "full" check that did not fully check.
- **Resolution.** `verify_manifest(use_cache=True, trust_cache=False)` for `full`: it always hashes, then
  rewrites the cache. A boolean in the version field (`True == 1` in Python) is rejected by
  `type(version) is not int`. Commits `88a720cc`, `91a7421f`.
- **Verification.** Tests that make the unlink fail and assert every file is still hashed
  (`test_full_mode_ignores_an_unwritable_valid_cache`, `test_trust_cache_false_refreshes_without_reading`);
  tests for the version check (`test_unknown_cache_version_is_no_cache`). The review note that surviving
  mutants were each killed by a new test is not archived and the commit messages do not enumerate mutants; no
  mutation run was repeated for this revision, so read it as "the tests above were added in response to the
  review", not as a mutation score.

## P-04 — Older training states could not be resumed

- **Symptom.** After adding shape-override flags, resuming a state written before them failed the
  architecture-equality check.
- **Mechanism.** The resume validator compared the saved `architecture` dict to the current one as a whole;
  old states lacked the new keys.
- **Resolution.** `checkpointing.validate_resume_config` compares nested dicts key by key, and
  `_check_resume` fills keys missing from a legacy record from that record's own preset
  (`num_attention_heads`, `num_key_value_heads`, `residual_init="scaled"`). Commits `a6e7c7cb`, `91a7421f`.
- **Verification.** Regression tests with synthetic legacy records; a deliberately mismatched head count
  is still refused.

## P-05 — Overrides ignored on resume

- **Symptom (design review).** `--hidden-size` etc. together with `--resume` would have been parsed and
  then silently ignored, because the architecture comes from the checkpoint.
- **Resolution.** `_refuse_overrides_with_resume` turns the combination into an error. Shape overrides
  apply only to fresh runs; head_dim must be a multiple of 8 (kernel alignment).

## P-06 — Tests that only passed on one machine

- **Symptom.** `test_data_resume` and `test_gguf_export` read an untracked `_tokenizer_cache` directory.
- **Resolution.** `orrery/tests/tokenizer_fixture.py` builds a 512-token byte-level BPE in a temporary directory;
  the tests are now self-contained (commit `91b29e1c`).

## P-07 — Host syncs in the training step (accepted cost)

The fixes branch adds exactly one host synchronisation per optimizer step (non-finite loss / grad-norm
guard). Profiling shows GPU idle 2.4 % of wall with 7 gaps > 1 ms in 20 profiled steps
(`profile_runs/prof_adamw/summary.txt`; the summary's "40" counts annotations, see `04_experiments.md` §5), so
the guard's cost is within noise. The profiled code version is not recorded (the `orrery-profile` worktree no
longer exists), so the profile cannot be tied to the fixes-branch commit that added the guard. The guard is
kept because it stops a diverged run from writing a poisoned checkpoint. This and the
other deliberate behavioural deltas (pinned-ring CUDA events in the loader, depth-scaled residual init,
WSD decay to 0 instead of 10 %, MoE aux loss skipped when the router is frozen) were handed to an
independent reviewer (a different model family) as "expected, quantify but do not flag" — see
`07_methodology_and_integrity.md`.

## P-08 — ROCm on Windows: the integrated GPU poisons the process

- **Symptom.** `torch.randn(..., device="cuda:1")` on the RX 9060 XT terminates Python with
  `Exception Code: 0xC0000005` inside `amdhip64_7.dll!hipLaunchKernel`.
- **Mechanism.** Node1 exposes two HIP devices: `0` = Radeon 780M iGPU (gfx1103, not supported by the
  ROCm 7.2.1 Windows PyTorch build) and `1` = RX 9060 XT (gfx1200). With both visible, the first kernel
  launch faults even when targeting device 1.
- **Resolution.** `HIP_VISIBLE_DEVICES=1` before Python starts; the 9060 then appears as device 0.
- **Verification.** Same one-line matmul succeeds; full benchmark runs.

## P-09 — ROCm on Windows: process hangs at exit

- **Symptom.** The benchmark wrote its final JSON but the process never exited; 5.4 GB stayed allocated on
  the card (visible in the GPU-memory counter for the 9060's adapter LUID).
- **Resolution.** Treat results as complete once the results file is closed; stop the process by PID after
  confirming its command line (`Win32_Process.CommandLine` contains the script name). Never kill by
  process name on a shared machine.

## P-10 — ROCm on Windows: unsupported integer and FP8 variants

- `torch._int_mm` (INT8) → process crash (0xC0000005). Skipped by default (`BENCH_INT8` opt-in).
- `torch.float8_e4m3fnuz` → `HIPBLAS_STATUS_NOT_SUPPORTED`. gfx12 uses the OCP formats; `float8_e4m3fn`
  and `float8_e5m2` work (≈115 TFLOPS at n=4096, relative error 0.3 %).

## P-11 — ROCm on Windows: no fast attention, no compiler

- `SDPBackend.FLASH_ATTENTION` and `EFFICIENT_ATTENTION` → `RuntimeError: No available kernel`. Only the
  MATH path runs (76.5 ms forward for B=8, H=16, S=1024, D=64 — ~0.2 TFLOPS).
- `torch.compile` → `TritonMissing`. AMD's Windows release notes also state "No ML training support" and
  that only PyTorch (not the full ROCm stack) is shipped.
- **Consequence.** The 9060 cannot serve forward-heavy roles on Windows. **Resolution path:** ROCm 7.2.1
  inside WSL2 via the DXG bridge (`librocdxg`), whose PyTorch/Triton builds carry the Linux kernels
  (status in `05_platforms.md`).

## P-12 — ROCm on Windows: fp32 GEMM collapse

fp32 matmul: 8.2 TFLOPS at n=4096 but 0.6 TFLOPS at n=8192 (1.98 s per GEMM). bf16/fp16 drop less
(69 → 41 TFLOPS). Mechanism not established (candidates: a poor rocBLAS/hipBLASLt solution for that size,
or clock/power throttling). Rule: no fp32 GEMMs on this card; use bf16 or FP8.

## P-13 — AMD eGPU instability and mis-attributed resets

- **Symptom.** The 9060 intermittently showed Code 43; the host (Node1) needed repeated restarts.
- **Evidence.** 14 days of System events and `%SystemRoot%\LiveKernelReports`:
  - `Kernel-Power 41` / `EventLog 6008` unclean shutdowns (5 on 2026-11-28) — **mostly manual power cycles
    by the operator**, not crashes; no BugCheck or minidump accompanies them.
  - Real GPU faults, from `kd !analyze -v` on the WATCHDOG live dumps:
    `0x141 VIDEO_ENGINE_TIMEOUT_DETECTED` (2026-11-26 18:05, 2026-11-28 09:43) — engine hang/TDR;
    `0x193 VIDEO_DXGKRNL_LIVEDUMP`, reason 0x801, status `0xC000000E` (STATUS_NO_SUCH_DEVICE)
    (2026-11-28 01:31) — the device vanished;
    `0x1B0 VIDEO_MINIPORT_FAILED_LIVEDUMP` "Add device failed"/"Start device failed", `0xC0000001`
    (08:36, 10:03, 10:36) — the driver could not bring the card up after reboot (the Code 43 state).
  - The card's PCI subsystem ID changed from `SUBSYS_A4931DA2` (Sapphire) to `SUBSYS_B0221F4C` (the host
    board vendor), visible as a phantom PnP entry — consistent with a link/bridge problem.
  - `TdrDelay=30`, `TdrDdiDelay=60` are set (Windows default TdrDelay is 2 s): a GPU hang freezes the
    display for 30 s before recovery, which is easily mistaken for a hard lock-up.
- **Interpretation.** Hang → device lost → failed start on next boot is the signature of a PCIe link or
  power-delivery problem (dock, OCuLink cable/riser, card power), not a driver bug.
- **Resolution.** Persistent trace (`GpuWatch9060`, §05) captures the next event with its lead-up;
  physical reseat recommended; wait ≥ 60 s before power-cycling.

## P-14 — First E1 arm aborted in-process; detached relaunch

- **Symptom.** The first launch of E1 arm `e1_adamw_1.2e-3` stopped about 18 minutes in (15:30:16 CST
  `run_start`, 15:48:15 CST abort, step 1498). It was not killed from outside: `metrics.jsonl`
  (`exp_runs/failed_e1_adamw_1.2e-3_session_end/`) ends with an `abort` event, `reason: "exception"`:
  `RuntimeError: cuDNN SDPA execution failed with error code ["CUDNN_BACKEND_API_FAILED"] … err 2 out of memory
  != cudaSuccess :: cudaGetFuncBySymbol(&func, (void *)symbol) … CUDNN_STATUS_EXECUTION_FAILED_CUDART`.
  `log.txt` then has three `CUDA warning: out of memory (function ~CUDAEvent)` lines, `Exception in pinned
  allocator free(), rethrowing`, `Unhandled exception caught in c10/util/AbortHandler.h`, a native stack and
  `exit=127` (the trainer's return code as recorded by `run_arm2.sh`; why it was 127 was not investigated).
  The failure is in-process, ~18 minutes after launch.
- **Mechanism (inference, not established).** At about the same time a desktop browser (Zen) froze the
  workstation (operator's account). A second GPU tenant taking VRAM on a 16 GB card while the trainer already
  held ~14.7 GB (whole-GPU memory 14,667 MiB for most of the run, 15,216 MiB in the last sample, card total
  16,303 MiB; `gpu.csv` has no per-process breakdown) would produce exactly a CUDA out-of-memory error inside
  cuDNN. A short spike between 5-second samples or growth in the trainer itself is not excluded. See P-22 for the
  failure-handling side and `04_experiments.md` §4 for the numbers.
- **Separate operational point: session-owned background jobs.** The agent session ended after the abort
  (operator's account), and the queue did not proceed to the next arm. Because `run_arm2.sh` always exits 0, a
  surviving queue would have moved on, which supports the inference that the queue died with the session (the
  empty `e1_queue.log.failed1` is uninformative: the queue prints nothing during normal progress). The lesson stands
  independently of the OOM: long queues are started as detached OS processes (`Start-Process bash …
  -WindowStyle Hidden`), not as session-owned background tasks; the failed arm directory is renamed, not
  deleted, and the queue re-runs it. The relaunch ran detached (`run_start` 15:57 CST) and the arm completed.
  Persistent node services (the GPU trace) run as SYSTEM scheduled tasks with restart on failure.

## P-15 — `powershell -Command -` truncates multi-line scripts

Piping a script to `powershell -Command -` over SSH executed only up to the first pipeline that continued
on the next line, with no error. **Resolution:** copy the script to the node (`scp`) and run it with
`-File` (and `-ExecutionPolicy RemoteSigned`; never `Bypass`).

## P-16 — Nested quoting through `ssh` → `cmd` → `wsl` → `bash`

`ssh node "wsl -- bash -lc 'a | head'"` failed with `'head' is not recognized`: the remote default shell is
`cmd`, which consumed the `|`. Output of `wsl -l` is UTF-16 (NUL bytes) and trips `grep`.
**Resolution:** write the bash script locally, normalise to LF, `scp` it to the node, run
`wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/…/script.sh`; strip `\0` and `\r` from output.

## P-17 — Phantom PnP devices with the same name

`Get-PnpDevice -Class Display` returned a live `RX 9060 XT` (`OK`) and a non-present one
(`CM_PROB_PHANTOM`) with the same friendly name; a name-keyed map reported the device as `Unknown`.
**Resolution:** skip `CM_PROB_PHANTOM`, key by name + instance-ID tail.

## P-18 — Live-dump analysis without symbols

`kd -z WATCHDOG-*.dmp -c "!analyze -v"` returned `nt_wrong_symbols` for every dump: the bug-check code
and parameters are reliable, but the faulting module and adapter (9060 vs 780M) are not. Running several
`kd` instances in parallel on a fresh symbol cache also produced empty outputs. **Resolution:** run
serially; report only bug-check codes and arguments; obtain matching symbols before attributing a module.

## P-19 — Policy change mid-implementation

The data policy was tightened (exclude post-LLM-era web text by Common Crawl dump date) and then relaxed
(AI-written static text allowed; only a co-training "teacher/judge" model is excluded) within one
afternoon. The dump-cutoff implementation lane was stopped by task ID; `git status` on the branch was
confirmed clean, so nothing partial landed, and `shards_v1` (all dumps) remains the main-run data.

## P-20 — Throughput measured while sharing the GPU

Any GPU tenant (tests, a second experiment, a desktop app using the GPU) biases tok/s. Each arm samples
`nvidia-smi` utilisation/memory/power into `gpu.csv`, which shows load but not which process caused it;
arms known to have overlapped another GPU job are labelled (P-01; the profile-sweep run `base_adamw` also shows another process on the GPU, `04_experiments.md` §5) and their medians, not their session averages, are used.
Open improvement: log `nvidia-smi --query-compute-apps` per sample so foreign tenants are recorded.

## P-21 — ROCm in WSL2 (ROCDXG) hangs the RX 9060 XT on the first kernel

- **Setup.** WSL2 Ubuntu 24.04, `amdgpu-install` 7.2.1 `--usecase=rocm --no-dkms`, `librocdxg` 1.2.2
  (`rocdxg-roct_1.2.2_amd64.deb`, sha256 `28ded125…702d541` matched GitHub's asset digest), PyTorch
  2.9.1+rocm7.2.1 (AMD "lw" wheel) + Triton 3.5.1, `HSA_ENABLE_DXG_DETECTION=1`. `rocminfo` lists both
  agents (gfx1103 780M, gfx1200 RX 9060 XT); `torch.cuda` enumerates both.
- **Symptom.** With `HIP_VISIBLE_DEVICES=1`, the benchmark never produced its first result; the Python
  process spun at ~300 % CPU. The Node1 trace (`GpuWatch9060`) recorded a WER `LiveKernelEvent` and a new
  `WATCHDOG-20261128-1700.dmp` 30 s after launch: bug check **0x141 VIDEO_ENGINE_TIMEOUT_DETECTED**. A
  minimal retry (`torch.ones(16)` on the 9060) produced a second 0x141 at 17:13:34. Afterwards HIP (Windows
  and WSL) enumerated only the 780M, and PnP showed the 9060 as `CM_PROB_FAILED_POST_START` (Code 43);
  `pnputil /restart-device` did not recover it and left it administratively disabled (`CM_PROB_DISABLED`, Code 22) across a
  warm reboot; `pnputil /enable-device` then produced `CM_PROB_FAILED_ADD` (Code 31) — the same "Add device
  failed" state as the earlier 0x1B0 live dumps. A warm reboot does not power-cycle the external GPU; recovery
  needs a full power cycle of the host **and** the eGPU enclosure.
- **Contrast.** The same card ran the full Windows-native benchmark (~10 min of sustained GEMM/FP8 load)
  without a single TDR on the same afternoon.
- **Interpretation (provisional).** The DXG-bridged ROCm runtime submits work that the gfx1200 engine never
  completes; the 30 s `TdrDelay` then resets the engine, and recovery fails on this eGPU. Whether the trigger
  is ROCDXG on gfx1200, the device-index mapping under DXG (`HIP_VISIBLE_DEVICES=1`), or the marginal eGPU
  link (P-13) is not yet separated. Note the PCI subsystem ID flipped back to `SUBSYS_A4931DA2` after the
  device restart.
- **Next experiments.** (1) After reboot, one WSL kernel with only `ROCR_VISIBLE_DEVICES` unset and the
  780M disabled in Windows; (2) the same with the default `TdrDelay`; (3) native Linux boot on Node1 (no DXG)
  to separate the bridge from the hardware.
- **Practical rule.** Until resolved, the 9060 is used only through Windows-native ROCm, and every WSL GPU
  attempt is made with the trace running and a reboot budget.

## P-22 — cuDNN SDPA failure under VRAM pressure is fatal (no fallback inside a selected kernel)

- **Symptom.** The first E1 arm aborted at step 1498 with `RuntimeError: cuDNN SDPA execution failed … err 2 out
  of memory … CUDNN_STATUS_EXECUTION_FAILED_CUDART` (P-14; `exp_runs/failed_e1_adamw_1.2e-3_session_end/`). The
  process then died in the pinned-allocator and abort handlers; no result was written.
- **Mechanism.** `--attn-backend cudnn` builds the priority list `[CUDNN_ATTENTION, EFFICIENT_ATTENTION, MATH]`
  (`orrery/modeling_orrery.py:693-699` documents it and the function body returns it just below). SDPA falls
  back to the next entry only at *selection* time, when a backend rejects the input (for example cuDNN with
  fp32); "an error raised inside a kernel after it was selected is not retried". An out-of-memory raised while
  cuDNN executes its plan is such an error, so it propagates and ends the run. The trigger (a second GPU tenant
  taking VRAM) is an inference; see P-14. Headroom is small in any case: whole-GPU memory was 14,667 MiB for most
  of the aborted arm and reached 15,941 MiB (of 16,303 MiB) in the relaunch, whose idle baseline was already
  1,694 MiB (`gpu.csv`).
- **Mitigation options (open; none implemented).** (1) More headroom: a smaller micro-batch (`s1024_b12a3` peaks
  at 11,187 MiB allocated vs 13,457 for b16 a2, at −0.6 % throughput in the profile sweep, `04_experiments.md`
  §5) or FP8, whose E0 arm peaked at 12,141 MiB whole-GPU memory. (2) Not running other GPU applications
  (browsers with hardware acceleration, test lanes) during a run, and recording foreign GPU tenants in
  `gpu.csv` (see P-20). (3) Catching the error around the training step and retrying that step with the
  efficient backend, which would need a way to reset the backend list on the modules at run time and a decision
  about whether a step that failed part-way is safe to repeat. (4) Periodic state saves so that an abort loses
  minutes rather than the run (`--save-state-every 0` in the experiment launcher disables them, which is
  acceptable for 80-minute arms but not for the main run).
- **How we verified it.** From the artefacts only: the abort event and log lines, and the source docstring. The
  mitigation options have not been tried.
