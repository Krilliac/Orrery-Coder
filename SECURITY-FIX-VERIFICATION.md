# Orrery security fixes and verification

## Round 2

The integrator reported 1,416 core, 92 tool-use, 37 eval, 179 factory and 89 ladder tests passing on native Windows for the round-one diff. The table below records separate checks on the round-two changes. No committed manifest was regenerated. The Markdown renderer read its inputs from this checkout.

| Item | Implementation | Proving test and result |
|---|---|---|
| B1 | `orrery/execution_guard.py` distinguishes an absent environment variable from a blank selection. `tooluse/eval_tooluse.py` checks an explicit selection before task setup, including for an authored oracle. | `test_explicit_empty_isolation_refuses` covered empty and whitespace-only values with both flag settings. `test_invalid_selection_refuses_oracle_before_task_setup` intercepted setup. Both passed. Before the changes the first test observed native permission with the flag, and the oracle reached setup. |
| S1 | `orrery/process_containment.py`, `orrery/cpp_mutator.py`, `tooluse/sandbox.py` and `eval/multilang/executors.py` protect cleanup before reader startup, release a created Job on later API failure, retain at most 64 KiB per MSVC stream and leave a still-blocked reader responsible for closing its pipe. | `test_exceptional_reader_or_wait_failure_closes_container`, `test_later_job_api_exception_closes_every_created_handle`, `test_cpp_verification_bounds_captured_output` and `test_cleanup_does_not_close_pipe_owned_by_live_reader` passed. Before the fixes the injected exceptions skipped cleanup, the C++ mock reached unbounded `communicate`, and the caller tried to close a live reader's pipe. |
| S2 | `execution_guard.py`, `tooluse/{protocol,eval_tooluse}.py` and `eval/multilang/{executors,run_multilang_eval}.py` define capability discovery and per-request stream and wall limits. The host checks byte lengths before decoding, bounds legacy strings, rejects late replies and judges completion. The trusted adapter must bound transport reads and stop its guest at the deadline. | `test_backend_toolchain_discovery_drives_eval`, `test_backend_discovery_drives_main_and_self_check`, `test_guest_shell_works_without_host_discovery`, `test_oracle_default_shell_uses_guest_capabilities` and the raw-byte, deadline and adapter-mutation tests in `test_backend_round2.py` passed. The earlier paths consulted host tools, accepted oversized output or dispatched with an invalid deadline. Fixtures supplied their own capabilities and outcomes. |
| S3 | `tooluse/sandbox.py` resolves the Store alias with a fixed discovery command and sets the child’s local application-data directory to the sandbox home. | `test_store_pwsh_alias_is_resolved_during_discovery` and `test_pwsh_profile_paths_are_redirected` failed before the fix and passed afterward. The managed environment exposed no installed pwsh for a live launch. |
| S4 | `orrery/_posix_exec_limits.py` preserves the inherited real-user process limit. The bootstrap and process helpers document per-process resource limits and signaling the original POSIX process group. Descendants that leave that group are outside the kill guarantee. | `test_posix_bootstrap_preserves_ambient_user_process_limit` compares the inherited limit with the limit reported by a benign child after bootstrap and exec. Windows skipped this semantic test. In a separate mocked-resource check, the current bootstrap preserved a (640, 2048) limit. Reinstating the old cap changed it to (32, 32). |
| S5 | `factory/{build_multilang_shards,corpus_paths}.py` validate split languages, path components, link counts and the combined-heldout and manifest destinations. `tooluse/sandbox.py` checks ancestor roots and hardlinks, uses no-follow opens where available and checks the opened file before truncation. Path-based checks require single-writer ownership. | `test_split_honors_path_check`, `test_path_checks_directory_components_before_parent_step`, `test_write_file_refuses_hardlink_before_truncation` and `test_work_helpers_refuse_linked_roots` passed. Earlier code omitted checks or accepted the fixture. No-follow descriptor flag checks skip on Windows. |
| S6 | `orrery/{data_pipeline,train_lm}.py` and `factory/{build_pretrain_corpus,build_multilang_shards}.py` write tokenizer references relative to each runtime manifest, including subset manifests. New producers refuse cross-volume or account-disclosing paths before output. The reader accepts legacy local absolute values and refuses publication labels before tokenizer build. | `test_prepare_manifest_tokenizer_path_from_different_cwd`, `test_multilang_runtime_manifest_uses_relative_tokenizer`, `test_pretrain_manifests_rebase_tokenizer_for_subsets`, `test_training_refuses_public_tokenizer_label_before_build` and legacy absolute-path coverage passed. The old producer wrote a display label, and the old consumer reached the intercepted build. |
| S7 | `orrery/artifact_paths.py` supplies the external work root for the multilingual fetcher and shard builder. `ORRERY_WORK_ROOT` overrides discovery. The raw corpus and download scratch share the external corpus parent. | `test_multilang_cli_defaults_share_external_corpus` and `test_corpus_work_root_override` failed on the mismatched old defaults and now pass. Tests parsed CLI arguments without downloading. |
| S8 | `factory/test_publication_security.py` unions branch additions with Git's untracked, nonignored inventory. It invokes the upload scanner in `hf_cloud/orrery_cloud_train.py`, including its binary metadata handling. | Before the fix the scan accepted an untracked synthetic root-home fixture. `test_untracked_home_path_uses_the_upload_policy` now detects that class in UTF-16. The real branch inventory also passed. |
| S9 | `factory/fetch_multilang_corpus.py` rejects named files under the POSIX root home. IPv6 redaction consumes and validates a complete dotted-quad IPv6 literal before the IPv4 pass. | Five new cases in `test_fetch_security.py` failed before the fix. All five passed, including mapped, compatible, full-prefix and scope-qualified forms with exactly one counted replacement. |
| N1 | Regenerated `orrery-zero/PHASE1-RESULTS.md` from the checked-in receipts. The renderer changed one checkpoint label. | `render_phase1_results.py --check` exited 1 before regeneration and 0 afterward. The resulting document passed the upload scanner. `test_phase1_report_matches_receipts_and_is_publishable` exercises both checks. |
| N2 | `orrery/tests/test_wasi_factory.py` has a separate production tokenizer check with an explicit missing-artifact skip. `ladder/test_run_ladder.py` checks both portable receipt fields and respects the configured work root when locating optional data. | With a synthetic 512-token fixture at the configured production path, the old test passed silently and the new production check failed at the expected 32,768-token assertion. With a separate synthetic multilingual tokenizer, the old ladder assertion failed on the saved portable label and the corrected end-to-end test passed. The real production artifact was outside this run. |

### Round 2 commands

All test commands ran under the user's specified interpreter. Scratch, caches and temporary directories were redirected inside the checkout. The full-suite runner recorded each suite separately under `.secfix-run/r2-full-*`.

```powershell
. ./.secfix-run/env.ps1
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:ORRERY_WORK_ROOT = "$env:ORRERY_TEST_SCRATCH/work"
$py = Join-Path $env:USERPROFILE 'Desktop/astra_construct0/.venv-cuda/Scripts/python.exe'
& ./.secfix-run/round2-final.ps1
& $py orrery-zero/scripts/render_phase1_results.py --check
$focused = @(
    'orrery-zero/tooluse/test_backend_round2.py'
    'orrery-zero/tooluse/test_containment_round2.py'
    'orrery-zero/tooluse/test_security_execution.py'
    'orrery-zero/factory/test_corpus_manifest_paths.py'
    'orrery-zero/factory/test_fetch_security.py'
    'orrery-zero/factory/test_publication_security.py'
    'orrery/tests/test_security_wasi_hardening.py'
    'orrery/tests/test_wasi_factory.py::test_production_code_tokenizer_v2'
)
& $py -m pytest -p no:cacheprovider -q --tb=short @focused
```

The runner invoked `python -m pytest -p no:cacheprovider -q --tb=short --junitxml=<suite-xml> <suite>` once for each of `orrery/tests`, `orrery-zero/tooluse`, `orrery-zero/eval`, `orrery-zero/factory` and `orrery-zero/ladder`. Optional tokenizer controls used a separate checkout-local `ORRERY_WORK_ROOT` with synthetic fixtures.

### Round 2 results and failure ledger

| CPU pytest target | Passed | Failed | Setup errors | Skipped |
|---|---:|---:|---:|---:|
| Focused regression command above | 147 | 0 | 0 | 4 |
| `orrery/tests` | 1,404 | 11 | 4 | 89 |
| `orrery-zero/tooluse` | 92 | 27 | 0 | 17 |
| `orrery-zero/eval` | 33 | 2 | 0 | 11 |
| `orrery-zero/factory` | 204 | 0 | 0 | 3 |
| `orrery-zero/ladder` | 88 | 0 | 0 | 37 |

The core total includes failing subtests. Pytest separately reported 47 passing subtests. I compared full failure and error node IDs from these five runs with the saved round-one managed-host logs. All 43 distinct IDs already occurred in round one. Git Bash shared-memory access, Windows multiprocessing pipes, isolated Python child reloads, and tests requiring scratch outside the checkout account for the previously recorded failures. Both eval failures were Bash cases. The four focused skips cover real POSIX process limits, two no-follow descriptor flag checks, and the production code tokenizer. The native Windows figures supplied by the integrator apply to round one.

The focused tests also caught issues during this round. Final corrections covered a synthetic linked work root, a parent-directory component following a link, ownership of pipes whose readers are still alive, guest-only shell discovery, oracle startup with an invalid selection and non-finite deadlines. The corresponding checks passed after correction. The separate undersized-tokenizer negative control failed at the expected vocabulary-size assertion. The ladder control completed the measured run and verified both portable receipt fields. A change from a display label to a runtime path required updating one old shard-manifest expectation.

Daybreak Blue access was unavailable in this session. An independent Codex reviewer examined the defensive changes and rechecked the corrections, including the last oracle selection change. The external Windows Sandbox and WSL adapters remain the next lane's work. Final checks compiled all 45 changed Python files in memory and passed `git diff --check`. Git HEAD stayed at `a1c85b1`, the index was empty, and both excluded exporter files had empty diffs. The six round-one JSON edits retained timestamps from before this round.

## Round 1 record

The changes are uncommitted on `claude/orrery-security-fixes`, based on `a1c85b1b892d2cb712212f425b8f87c1846096be`. All work and temporary output were confined to the security-fixes lane. The live Orrery-Zero data directory and the two exporter source files were excluded.

## Findings and evidence

Paths in this table are relative to the checkout. Test names refer to the files listed under Commands.

| Finding | Changed code and behavior | Proving tests and result |
|---|---|---|
| A | `orrery/execution_guard.py`, `orrery-zero/tooluse/{eval_tooluse,protocol}.py`, and `orrery-zero/eval/multilang/{executors,run_multilang_eval}.py`. Native policy/model execution requires `--allow-unsandboxed-exec` and warns on stderr. The built-in tool-use oracle can run its authored steps. External completion files use the model execution gate. No isolation backend ships enabled. | Default-denial tests intercepted the executor and policy dispatcher. Both reached the mocked native entry point on the old code and refused before dispatch after the change. Two additional tests failed on a stub that refused registered adapters. The working hook dispatched to a benign fake adapter and kept nonce judging on the host. All 18 execution regressions passed. |
| B | `orrery/process_containment.py`, `orrery-zero/tooluse/{sandbox,protocol,build_sft}.py`. Windows assigns a suspended child to a Job Object before resuming. Failure terminates it. Limits are 2 GiB per job, 32 active processes, and 120 seconds of job CPU. The parent enforces the wall deadline. The file helper accepts at most 1 MiB per write and 16 MiB cumulative per workspace. Setup output, policy errors and SFT drop reasons pass through anonymization. | `test_failed_job_assignment_never_resumes`, `test_job_has_memory_process_and_cpu_limits`, `test_write_file_caps_single_and_total_bytes`, `test_policy_error_is_anonymized`, and `test_setup_failure_hides_temp_root_and_account` passed. The baseline regression run failed each case. The byte limits govern helper writes. Native programs still have the filesystem access of the executing account. |
| C | `orrery/process_containment.py`, `orrery/_posix_exec_limits.py`, and multilingual `executors.py`. Windows uses suspended launch and the same Job Object limits. POSIX starts a new session and applies address-space, CPU, process and file-size limits before native exec. Cleanup signals the process group. Tool environments omit account and machine identifiers, redirect profiles, and disable Go module fetching and toolchain downloads. | Windows launch ordering, POSIX bootstrap arguments, scrubbed profile variables and readonly/offline Go options passed. The Windows native path ran locally. The POSIX bootstrap was tested with mocked process creation on this Windows host. |
| D | Multilingual `executors.py` and `run_multilang_eval.py`, `orrery/{wasm_python_eval,wasi_factory}.py`, and `orrery-zero/eval/run_e1_harness.py`. Passing requires successful exit and the current completion marker as the last stdout line. WASI distinguishes stderr from stdout. | `test_exit_zero_requires_completion_token_as_final_line`, the benign early-exit case, and `test_wasi_completion_requires_final_stdout_line` passed. A direct run of the hash-verified WASI interpreter accepted `double(4) == 8` and rejected `double(4) == 7`. Code sharing an interpreter can inspect its frames, constants or arguments. The marker detects incomplete execution and does not authenticate adversarial execution. |
| E | `orrery-zero/factory/{corpus_paths,fetch_multilang_corpus,build_multilang_shards}.py`. Validate language keys and Windows device names before constructing paths. Reject symlinks, reparse-point ancestors and multiply linked output files. Download components also reject Windows-trimmed suffixes and forbidden characters. | Recovery traversal, split-manifest language, linked output, real hardlink and Windows filename tests passed. Four additional Windows-component cases reproduced missing validation before the review correction. An owner-controlled output root is still required if another process could concurrently replace a parent directory. |
| F | Path labels live in `orrery/artifact_paths.py`. Producers changed in `orrery/{code_tokenizer,data_pipeline}.py`, A1, E1, multilingual evaluation and tokenization, the corpus builders, held-out splitter and ladder reader, Node1, and SFT. `orrery-zero/hf_cloud/orrery_cloud_train.py` scans staging and release inputs and submits private snapshots of the exact checked bytes. Release receipts redact local diagnostics. | The branch-additions scan, input path checks, mocked source replacement between collection and commit, private-content refusal, and release receipt/upload regressions passed. On the old path the mocked Hub received the replaced bytes. The release checks reproduced a private path in a receipt and acceptance of a private file before the fix. |
| G | `orrery-zero/factory/{fetch_multilang_corpus,build_pretrain_corpus}.py`. All HF list/size/download requests use the explicit dataset commit. State records source identity per repository and rejects incompatible resumes. Pretraining canonicalizes source names before seed exclusion, requires reviewed licenses and hashes exact input JSONL bytes as it reads them. | Pinning of list, size and download calls, changed-revision refusal, multi-dataset resume, normalized seed rejection, unknown license and input hashes passed. All Hub interactions in tests were mocked. Existing processed state without revision provenance needs a fresh output directory. |
| H | `orrery-zero/factory/fetch_multilang_corpus.py`. Enforce the configurable download limit, default 2 GiB, with and without a server-supplied length. Process Parquet row groups in batches and measure text and metadata sizes in Arrow before converting accepted values to Python. | Tests for announced length, streaming overrun, batch iteration, oversize text and oversize metadata passed. PyArrow must still decode its current batch before measuring column values. |
| I | `orrery-zero/factory/fetch_multilang_corpus.py`. Future admissions filter token and credential formats, password-bearing connection strings and named home paths. IP redaction recognizes IPv6. | Synthetic provider-key, JWT, Bearer, connection-string, home-path and IPv6 tests passed. No existing corpus was rebuilt or rewritten. |
| J | Explicit exceptions enforce split and loader checks in the pretrain/shard builders, response overlap in the original corpus builder, WASI decontamination and final response integrity, SFT family separation, suite sizes, A1 matched configuration, sizing totals and release smoke checks. | Optimized-Python tests cover response overlap, contaminated pretrain splits, WASI decontamination and final-response verification. A separate test injects a wrong loader batch shape and requires an explicit exception. The old optimized gates allowed the invalid cases to proceed. |
| K | `orrery/cpp_mutator.py`, `orrery/wasi_factory.py`, shared process containment. MSVC compile and run phases get a minimal environment and tree-wide timeouts. Bundle paths are validated before workspace use and reads use the existing regular-file and link checks. | Mocked MSVC environment, lifecycle and deadline checks and pre-read/pre-write path checks passed. A native benign MSVC fixture returned 2 for the incorrect program and 0 for the corrected program, with `verified=True`. |

### Publication scope

The F producer changes span `orrery/{artifact_paths,code_tokenizer,data_pipeline}.py` and these modules under `orrery-zero/`: `ablation/run_a1_matched_trunk.py`, `eval/run_e1_harness.py`, `eval/multilang/run_multilang_eval.py`, `factory/{build_multilang_shards,build_orrery_zero_corpus,build_pretrain_corpus,fetch_multilang_corpus,split_heldout_by_overlap,train_multilang_tokenizer}.py`, `hf_cloud/orrery_cloud_train.py`, `ladder/run_ladder.py`, `node1/run_node1_zero_ablation.py`, and `tooluse/build_sft.py`. The J gates are in the three factory builders, `orrery/wasi_factory.py`, `tooluse/build_sft.py`, `eval/multilang/build_suites.py`, `ablation/run_a1_matched_trunk.py`, `sizing/plan_dual_node_presets.py`, and `train/smoke_orrery_zero_phase1.py`.

Before rewriting the six named files, I checked tracked references and searched the base tree for the SHA-256 of their original bytes, including CRLF variants. I found no verifier of those exact files. Four of the six were JSON artifacts. The remaining two were the fetch source and the WASI test fixture.

Two older artifacts also contained home paths and were selected by default for staging. After the same digest check I updated their path labels in `orrery-zero/factory/{DECONTAMINATION-PROOF-ZERO,FACTORY-MANIFEST}.json`. A structural comparison of all six changed JSON artifacts verified that only path labels changed. Original checksums, measurements and counts are preserved.

The excluded `orrery/export_gguf.py` and `orrery/export_hf_qwen3.py` still expose resolved paths through `modelfile_path` and `output_dir`. Those fields need the exporter owner's follow-up. In `train_lm.py`, the absolute path in local telemetry goes through the existing `publishable_metrics` sanitizer before both writes to published training metrics.

The existing Node1 result JSON and cloud `SETUP.md` still contain home-path literals inherited from `899ddd4`. The branch added no such lines to either file. The branch-additions scan covers files added since that base.

## Commands

Executed from the lane in PowerShell. The interpreter was the requested `astra_construct0/.venv-cuda/Scripts/python.exe`. The local environment script sets CPU-only mode, offline HF access, in-tree temporary directories and tool caches. The Windows test runner uses inherited ACLs only for scratch directories under that designated temporary root. Python's owner-only mode on this workstation otherwise prevents the managed test process from reading its own pytest directory. The architecture setting was verified against `sysconfig.get_platform() == "win-amd64"`.

```powershell
. ./.secfix-run/env.ps1
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:ORRERY_WORK_ROOT = "$env:ORRERY_TEST_SCRATCH/work"
$py = Join-Path $env:USERPROFILE 'Desktop/astra_construct0/.venv-cuda/Scripts/python.exe'

& $py -m pytest -p no:cacheprovider -q --tb=short orrery/tests
& $py -m pytest -p no:cacheprovider -q --tb=short orrery-zero/tooluse orrery-zero/eval/multilang orrery-zero/factory orrery-zero/eval/test_e1_harness.py orrery-zero/ladder orrery-zero/sizing

& $py -m pytest -p no:cacheprovider orrery-zero/tooluse/test_security_execution.py -q --tb=short
& $py -m pytest -p no:cacheprovider orrery/tests/test_security_wasi_hardening.py -q --tb=short
& $py -m pytest -p no:cacheprovider orrery-zero/factory/test_fetch_security.py orrery-zero/factory/test_fetch_multilang_corpus.py orrery-zero/factory/test_build_multilang_shards.py -q --tb=short
& $py -m pytest -p no:cacheprovider -q --tb=short orrery-zero/factory/test_publication_security.py
& $py -m pytest -p no:cacheprovider -q --tb=short orrery-zero/tooluse/test_security_execution.py orrery/tests/test_security_wasi_hardening.py orrery-zero/factory/test_fetch_security.py orrery-zero/factory/test_build_multilang_shards.py orrery-zero/factory/test_fetch_multilang_corpus.py orrery-zero/factory/test_publication_security.py

git -c core.safecrlf=false diff --check
git diff --cached --name-only
```

The execution replay loaded the original four execution modules from `git show a1c85b1:<path>` and exercised mocks. It returned 10 expected failures. Current corpus tests were copied beside the base fetch and shard modules. Those tests returned 42 expected failures and 15 passes. Publication tests reproduced five failures before the initial fixes. Later targeted runs covered the release, snapshot, optimized split and additional path cases. The WASI/path regressions returned eight failures before hardening, the separate MSVC case failed before containment, and the old optimized final-response gate proceeded past the invalid message. Only benign fixtures and local Hub substitutes were used.

```powershell
& $py .secfix-run/check_execution_red.py
& $py -m pytest -p no:cacheprovider -q --tb=short .secfix-run/fetch-baseline/test_fetch_security.py .secfix-run/fetch-baseline/test_build_multilang_shards.py
& $py -m pytest -p no:cacheprovider -q --tb=short .secfix-run/publication-baseline/test_old_cloud.py::test_upload_reads_the_checked_snapshot
& $py .secfix-run/recheck_base.py
```

The two direct runtime probes used these benign inputs under the same CPU environment.

```powershell
@'
import json
from orrery.cpp_mutator import verify_cpp_pair_with_msvc
r = verify_cpp_pair_with_msvc("int value(){return 0;}", "int value(){return 1;}",
                              "return 0", "return 1", "int main(){return value()==1 ? 0 : 2;}",
                              allow_unsandboxed_exec=True)
print(json.dumps(r))
'@ | & $py -

@'
import sys
from orrery.wasi_factory import SCRATCH_EVAL_DIR
root = SCRATCH_EVAL_DIR / 'wasm'
sys.path.append(str(root / 'runtime-env/Lib/site-packages'))
from orrery.wasm_python_eval import _GuestRuntime
judge = _GuestRuntime(root / 'runtime')
for expected, check in [(True, 'assert double(4)==8'), (False, 'assert double(4)==7')]:
    result = judge.check('def double(x): return 2*x', [check])
    print(result['status'], result['passed'])
    if result['passed'] != expected:
        raise SystemExit(1)
'@ | & $py -
```

## Verification results

| CPU run | Result |
|---|---|
| Combined security regressions and affected corpus tests, including the final adapter change | **184 passed** in 16.56 s |
| `orrery/tests` | 1,404 passed, 88 skipped, 11 failures including subtests, four setup errors, 47 passing subtests |
| Tool-use, multilingual, factory, E1, ladder and sizing tests after the adapter recheck | 356 passed, 64 skipped, 29 failed |
| Same failing test IDs replayed against the archived base | 39 failures including subtests, four errors, three passes and two passing subtests |

With subtests grouped by pytest node ID, 42 of the 43 failing IDs in the two final broad runs also failed on the base. The remaining test, `test_zerogpu_daily_harvest_quota_ledger_and_workflows`, deliberately requires its ledger outside the checkout. It passed in the archived checkout with a sibling temporary directory under this lane. Its normal run placed the ledger inside the checkout to honor the write boundary.

### Failure ledger

| Status | Evidence |
|---|---|
| Environment-limited | Git Bash reported Win32 error 5 when creating shared memory. Shell, trajectory, oracle and multilingual Bash cases consequently failed on both revisions. |
| Environment-limited | Multiprocessing pipe creation returned WinError 5 for the deadline test and WASI pool. Restoring the missing AMD64 architecture variable allowed Wasmtime to load. The in-process WASI checks passed, while the pool still encountered the pipe denial. |
| Environment-limited | Isolated model reloads remove `PYTHONPATH` and lose the scratch ACL setup. The child traceback confirmed a WinError 5 from `tempfile` during cleanup. The standalone cloud-bootstrap test found the enclosing checkout above its in-tree temporary script. Both failures reproduced on the base. |
| Resolved | Mixed Windows slash spelling broke the C# cache-directory string-prefix assertion in the first broad run. The test checks path ancestry and passed in the final run. |
| Resolved | The first suite setup hit owner-only pytest directory ACLs. Redirecting test scratch and using the managed directory's inherited ACL resolved ordinary fixture creation. The first baseline collector also truncated a parameterized node ID at a space. The corrected replay ran all selected IDs. |
| Local scratch retained | `.secfix-run/` holds the local test environment, baseline copies and raw evidence. `.security-tmp/` holds scratch from the initial attempts. Automatic command review blocked recursive cleanup as “blocked by policy,” and the managed ACL denied a direct directory deletion. Both directories are ignored by Git. |

The final review rechecked the upload snapshot, Windows path component validation and backend dispatch corrections. `git diff --check` passed, all 41 changed or new Python source/test files compiled in memory, the staging area was empty, and both excluded exporters had empty working diffs.

## Boundaries retained

- Checkpoint authenticity and signing remain an owner decision.
- Cached verification still has the stated same-size, same-mtime in-place edit limitation.
- The evaluator still uses local toolchain availability for language selection. A future backend with a different toolchain inventory will need its own availability reporting.
- External-benchmark decontamination has not been added to the multilingual path. The smallest check is to pin each applicable benchmark revision, index its prompts, reference code and tests using the existing normalized overlap checks, and check every admitted multilingual training document before tokenization. Require nonempty coverage of each expected suite, record suite digests and match counts, and prove rejection with one known overlapping fixture.
- The specialized Daybreak model was unavailable on this account. The implementation and final targeted review used the available Codex workers. The real MSVC check passed, but its preflight reported CAUTION and one running compiler. It should have been serialized with that process.
