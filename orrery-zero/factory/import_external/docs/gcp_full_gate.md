# Stage 2 full import gate on Google Cloud

Design, evidence, rehearsal numbers, cost and the exact launch commands for running `stack_v3_train_fresh` over all 8,192
prefiltered Stack v3 shards. Code: `import_external/sharded.py`, `cli.py` (`gate-shards`, `merge-shards`, `--input-layout`),
`ops/gcp/gate_job.py`, `ops/gcp/gate_vm_startup.sh`. Paths are relative to `orrery-zero/` (the repository root holds it). Line
numbers are those of the commit this file was written on.

Nothing here has run on GCP. Every number is marked **measured** (here, locally, this session) or **assumed**.

## 1. Design

### Input layout and prefilter parity

* The gate reads the prefilter's output, not the raw dataset: one parquet row per file, repository fields copied in
  (`ops/gcp/stackv3_prefilter.py:3-12`). The prefilter keeps the 25 Stage 1 languages (`LABELS`, `:23-29`), permissive
  licences and non-vendored files; it keeps every date, because the gate applies the date window later. It drops only rows
  the gate would drop anyway ("coarse, lossless-for-the-gate").
* `--input-layout file_rows` selects `StackV3FileRowsAdapter` (`factory/import_external/adapters/stack_v3_train.py:236-293`).
  It builds rows with the same `_file_row` as the repository-row layout (`:169`, called at `:289`), so the language alias map and
  `prefilter_languages` check (`:174-182`), the licence fields and the vendor flag reach every gate unchanged. Unit = parquet row
  group (`unit_rows`, `:251`), row id `<source>:<relative file>#<row group>:<k>` (`:289`).
* Consequence for the report: the `lang_scope` gate sees zero drops (the prefilter already removed other languages). The gate
  flags a zero-drop gate as an anomaly, so the run needs an acknowledgement (section 3).
* Parity is not proven against the raw layout on the same data; see the 1,830 vs 1,829 note in section 2.

### Phase split and why it is equivalent to one run

`sharded.py:1-30` states the argument; the code that implements it:

* The only state Phase A carries from row to row is the in-run exact dedup (`RunContext.run_k2`, `runner.py:252-258`,
  `dedup.py:490-492`) and the set of repositories flagged by a decon hit. Every other gate judges a row on its own.
* Phase A (`gate_shard`, `sharded.py:168-215`) runs one task (some row groups of one input file) with its own `run_k2`.
* `merge_shards` (`sharded.py:464`) replays the in-run dedup across tasks in the order a single run reads them
  (`plan_cross_shard_dups`, `:363`; `build_merged_journal`, `:396`): a row that passed exact dedup in its task but whose K2 is
  held by a KEEP row of an earlier task becomes `exact_dedup:dup_in_run`, its counters are re-booked, and a decon hit of a
  row that became a duplicate no longer flags its repository. It then concatenates survivors, rejects and signatures with global
  `seq` and `sig_idx` and calls the unchanged Phase B / C, `runner.finish_run` (`runner.py:480`).
* Only `first_fail` mode without sampling or `--max-rows` is sharded (`sharded_option_problems`, `:66`); sampling and row caps
  would be per-task quotas, not global ones.
* Tests (`factory/import_external/tests/test_sharded.py`): `:103` sharded run publishes exactly what a single run publishes;
  `:135` cross-shard plan; `:150` merge refuses missing, incomplete, overlapping or foreign shards; `:177` idempotent and
  resumable; `:196` partition and task plan; `:262` file-rows adapter matches the repository layout after the real prefilter;
  `:306`, `:328` replay fields and the decon-on-duplicate case.
* Measured: section 2.

### Outputs

* Phase A task, `<work>/<task>/out/`: `survivors.jsonl.gz`, `rejects.jsonl.gz`, `signatures.u32`, `shard.json` (identity,
  counters, units, adapter stats, canary report, sha256 of every file), then `DONE` (sha256 of `shard.json`), written last
  (`sharded.py:100-125`, `:200-215`). A task without a valid `DONE` is redone.
* On GCS: `gs://BUCKET/RUN/phase_a/<task>/out/{files,DONE}` (DONE uploaded last), `vm/<i>.DONE` or `vm/<i>.FAILED`,
  `logs/<role>/`, `merge.DONE` or `merge.FAILED`, and the published family under `gs://BUCKET/RUN/family/`
  (`<out>/human_model_selected/stack_v3_train_fresh/import-gate-<version>/`, same layout as a single `run`).
* The family differs from a single run's only in `GATE-REPORT.json` (new `sharded` section: task count, shard-list sha256,
  `phase_a_seconds_total`; the same `sharded` entry is in `FAMILY-MANIFEST.json`, `sharded.py:531`) and the generation id.

### Determinism and resume

* Task plan: `plan_tasks` (`sharded.py:220`) cuts one file's row groups into runs of at most `--task-rows` rows; task name
  `<file>.uFIRST-LAST` (`:243`). Assignment is static and size-balanced: `assign` (`:249`) sorts by size descending then name and
  gives each to the least-loaded worker, so every worker and VM computes the same plan from the same inputs. VMs get files with
  the same function over the prefilter's `kept_files` (`ops/gcp/gate_job.py` `vm-files`).
* Resume, three levels: a task resumes mid-way from its unit journal (`sharded.py:168-180`); a finished task is skipped
  (`shard_done`); a VM recreated after deletion restores its finished tasks from the bucket
  (`ops/gcp/gate_vm_startup.sh`, one rsync, then `gate_job.py verify-shards`; a task that does not verify is deleted and recomputed) before running, and uploads new ones in batches every 2 minutes and at the end (`upload_done`). A
  failed task never stops the others (`cli.py:263-272`); the script then writes `vm/<i>.FAILED` and the merge refuses an input
  file without a finished task (`gate_job.py shard-list`, plus the merge's own coverage check).
* Task plan: before any worker starts, every Phase A VM writes its sorted planned task names (`gate_job.py plan-tasks`, the same
  `sharded.planned_tasks` call, `--task-rows` and inputs as its `gate-shards` workers; byte-identical on a rerun) and uploads
  them to `gs://BUCKET/RUN/plan/<vm-index>.txt`. The merge VM downloads `plan/*.txt`, requires exactly `vm-count` files (so
  `vm-count` is mandatory metadata for the merge too), concatenates them and passes `--planned-tasks` to `gate_job.py
  shard-list`. That refuses: a missing plan file, an input file with no planned task, a finished task nobody planned, and any
  planned task without a DONE marker (a file with 2 of its 3 tasks done fails, the missing ones listed). A missing plan
  fails the merge loudly; there is no fallback to the weaker one-task-per-file check.
* Decontamination of unanalyzable source: a document whose AST analysis hits `RecursionError` or the parser's `MemoryError`
  ("Parser stack overflowed") is dropped with reason `decontam_unanalyzable` (`wasi_factory.py` `check_document`,
  `_check_test_io`, `check_coding_item`). It is counted like any other decon drop under the key `decon:decontam_unanalyzable`
  in `counters` (per `(source, language)` `dropped`, and the gate's `dropped` reasons) of each task's `shard.json` and of the
  merged `GATE-REPORT.json`. A worker also survives any other exception in one task (that task stays without DONE).
* Code identity: the VM passes the bundle's commit (`--code-commit`); every `shard.json` records it and `merge-shards` refuses a
  shard gated by another commit (`sharded.py`, test `test_merge_refuses_a_shard_gated_by_another_code_commit`). The journal
  format is versioned (`state.JOURNAL_VERSION` 2): a journal from before the replay fields was written is refused, not resumed.
  A rerun of only some tasks under a newer commit needs the explicit allowance `merge-shards --allow-code-commit <sha>`
  (repeatable; metadata `allow-commits=sha1;sha2` on the merge VM). The merge then accepts shards of its own commit plus the
  declared ones (never a shard with no recorded commit); every other identity field (eval freeze, v4 index, gate version,
  configuration, units) stays strict, and the report's `sharded` section records `code_commit`, `allowed_code_commits` and
  `shards_by_code_commit` (also one line in `GATE-REPORT.md`). Use it only when the old shards cannot differ under the new code.
  `GATE_VERSION` was deliberately **not** bumped: it names the family directory (`runner.py:56`), the token-report and notices
  globs (`cli.py:399-415`, `notices.py:24`), the v4 index manifest, and is asserted by several tests, while no production
  journal of the old format exists.
* The merge is skipped when `merge.DONE` exists (`gate_vm_startup.sh:146`).
* Bundle: `gate_job.py pack` runs the gate's own `canary` command under an audit hook, so the bundle holds every eval file and
  historical exclusion manifest the gate really opens, plus `git archive` of the committed tree and the eval freeze. The v4
  index is not in the bundle (3.6 GB, already in the bucket, same manifest sha256 `6056330d...`); the VM verifies it against
  the bundle.

## 2. Rehearsal (local, CPU, stand-in freeze)

Input: the first 3 prefiltered shards of the real prefilter output (`part-00000..00002`), 23,706 file rows, 1,133 repositories.

| run | result | status |
|---|---|---|
| single `run` over the 3 files | 1,563 kept files, 129 output files | measured |
| 3 workers `gate-shards` (10 tasks, `--task-rows 3000`) + `merge-shards` | 1,563 kept, 129 files; every file byte-identical to the single run except `GATE-REPORT.json` and `.md` (sharded section) | measured |
| shard 0 alone, sharded (4 tasks) | 1,830 kept; Phase B repo cap 121, near-dup 109, decon repo 4 | measured |
| shard 0 alone, single `run` on the prefiltered file | 1,830 kept; 123 output files byte-identical to the sharded run except the two report files | measured |
| the earlier probe on the raw shard 0 (`stage2_fresh_data.md:112`) | 1,829 kept; repo cap 123, decon repo 3 | taken from that doc |

Why 1,830 and not 1,829: the same prefiltered file gives 1,830 through both the sharded and the single path, so the sharding
is not the cause. The probe ran the raw repository-row layout. Phase B selects by seeded keys of the row id
(`runner.py:351`, `:368`; `caps.py:50`; `apply_repo_cap` takes the same seed), and the row id differs between the layouts
(`<repo row>` vs `<file>#<row group>:<k>`), so the repo cap and the near-duplicate winners differ by one or two rows (cap
123 vs 121, decon repo 3 vs 4). This follows from the code; it was not re-run on the raw shard here (the raw shard is not on
this machine), so treat it as the explanation, not a measurement.

The kept count is not additive across inputs: 1,830 for shard 0 alone, 1,563 for the three shards, because Phase B caps are
global (repo cap 5,145 in the 3-shard run).

Startup script, tested under WSL2 Ubuntu 24.04 with stubbed `gcloud` / `curl` / `poweroff` serving a local directory as the
bucket, real bundle and real v4 index (section 5 has what it does not prove):

* `phase_a` vm 0 of 2 and vm 1 of 2 over two prefiltered files (4 + 3 tasks): `vm/0.DONE`, `vm/1.DONE`, 7 task outputs in
  `phase_a/`, logs in `logs/phase_a-<i>/`, `poweroff` called.
* Restart on the same disk: all tasks skipped (workers log `2 of 4 tasks` and compute nothing). Restart on a wiped disk:
  4 tasks restored from the bucket, nothing recomputed.
* Missing input in the bucket: `vm/1.FAILED` with `download failed: <file>`, logs uploaded, `poweroff` called.
* `merge`: `merge.DONE`, family published to `family/`; rerun after `merge.DONE`: `merge.rerun`, no recompute.
* The family equals a local `merge-shards` over the same 7 task outputs (computed on Windows): 125 files, all byte-identical
  except `GATE-REPORT.json` (`phase_a_seconds_total` only).
* Re-run after the batching, hardening and code-commit changes (bundle packed at the merged HEAD, `vm-count=1`, 2 inputs,
  7 tasks): Phase A uploaded the tasks in two batched passes (one outputs call, one DONE call each), `vm/0.DONE`; a wiped-disk
  restart restored and verified 7 of 7 tasks and recomputed none; `merge` produced a family equal to the local merge
  (125 files, only `GATE-REPORT.json` differs) and removed a stale `merge.FAILED`. The stub bucket has no `rm` for the stale
  `vm/0.FAILED` of that run (added to the stub afterwards); the real `gcloud storage rm` was exercised below.
* Real `gcloud` against the bucket (tiny writes under `gate_dryrun/`, deleted afterwards, no VMs): `gcloud storage rsync -r
  <local tree> gs://B/phase_a` keeps the `<task>/out/<file>` layout; `rsync -r gs://B/phase_a <local dir>` restores the same
  layout; `ls "gs://B/phase_a/*/out/DONE"` lists the DONE objects and exits 1 when nothing matches; `rsync` of a missing source
  exits 1; `cp - gs://...` writes a marker; `rm` of a missing object exits 1 (the script ignores it); `cp a b gs://.../dir/`
  copies into the directory; `cp -r gs://.../out <dir>/` creates `<dir>/out/`. `cp -I` flattens everything into one destination
  directory, so it cannot keep the per-task layout and the script uses `rsync` instead. `--exclude` is a regex over the local
  path, which has `\` separators on Windows, so the script uses `.*DONE$` (no slash) and DONE was held back in that test.
* Package pins on Linux: torch installed from the CPU index (`2.14.1+cpu` for the bundle's `2.14.1+cu130`), the rest `--no-deps`
  from the bundle's list; `triton-windows` and `nvidia-*` are skipped by the script. `fla-core`, `flash-linear-attention` and
  `torchao` install and import without triton (CPU); torchao prints "Failed to load ... .so" lines into the worker logs, harmless.
  `pip check` reports `hf-xet` and `typer` as unmet declared dependencies of `huggingface_hub` / `transformers`; the gate does not
  use them.
* The fallback that installs `google-cloud-cli` (snap, then apt) when `gcloud` is missing was exercised: it installed 595.0.0
  from snap and the script carried on.

## 3. Flags the full run needs

Passed through the `gate-args` metadata, in `gate_vm_startup.sh` appended after `--accept-stand-in-freeze`:

```
--ack-anomaly fetch_verify_decode=text_is_inline_in_the_parquet
--ack-anomaly ai_marker=no_AI_marker_found
--ack-anomaly lang_scope=prefiltered_to_the_25_languages_before_the_gate
```

* `fetch_verify_decode`: the parquet holds the file text inline, so the fetch / verify / decode gate has nothing to drop.
* `ai_marker`: no explicit AI marker (co-author trailer, generator banner) found in the data. Unmarked AI code is not
  detected (see `stage2_fresh_data.md`, "Known limits").
* `lang_scope`: new for the prefiltered input, zero drops by construction. This is a policy choice: see `DECISIONS.md`.
* Without an ack, `merge-shards` stops with `gate anomalies not acknowledged` (seen in the rehearsal before the third ack was added).
* `--accept-stand-in-freeze` is always passed by the script. It is required while the eval freeze holds a stand-in file.

### NON-CANONICAL freeze caveat

The freeze used in the rehearsal (and in the bundle packed from it) holds one stand-in:
`orrery-zero/eval_cache/mbpp_sanitized_test.jsonl` is replaced by MBPP task ids 11 to 510 from `evalsets/mbpp`, "a superset of
the sanitized test set", because the real file is not on this machine. Decontamination is therefore not proven canonical:
the report and `FAMILY-MANIFEST.json` carry `non_canonical_eval_freeze`, and building tokens, shards or repo documents from the
family needs `--accept-stand-in-freeze` again (`cli.py:296-298`, `:320-329`). The stand-in is a superset, so it can only
over-remove relative to the real file, not under-remove; that reasoning is not a test. Before the family feeds a training
run, the real file should be located, the freeze rebuilt, and the gate rerun or a decon-only pass done. Pack the bundle with
that freeze to remove the flag.

## 4. Cost and time

Inputs (measured, from the prefilter's `stats.jsonl` in the bucket): 8,192 shards, 0 errors, 2,266,878,160 files before and
**65,505,912 kept files / 367.5 GB kept text** after the prefilter; 56.0 GB of parquet. Median shard 5,906 kept files, largest
667,211.

Phase A rate, measured on the rehearsal: 23,706 rows in 240.5 s of summed task time = **about 99 rows/s per worker** (Windows,
3 processes on a 24-thread machine); the WSL run measured 15,373 rows in 132.6 s = 116 rows/s (2 workers). A restart that
skipped every task took about 3 minutes of wall time (v4 index sync, exclusion registry, canaries: start-up per worker process).

| item | estimate | basis |
|---|---|---|
| Phase A core-time | 65.5 M / 99 = 662,000 s = **184 core-hours** | measured rate x measured rows |
| Phase A wall on **one n2-highmem-16** (16 workers, `min(nproc, MemTotal / mem-per-worker-gb)` = min(16, 128 / 5) = 16) | 184 / 16 = 11.5 h at the measured rate; **plan 12 to 20 h** | assumed: n2 vCPUs are hyperthreads, so a worker is slower than on this machine; plus the up-front download of 56 GB and uploads |
| Phase A cost | 16 h x about 1.05 USD/h = **about 17 USD** (range 12 to 21) | assumed on-demand price (16 vCPU + 128 GB, us-central1); check the price calculator |
| Merge VM, n2-highmem-16 | **assumed 2 to 6 h, about 2 to 6 USD**; memory unmeasured | measured only on 7 tasks: 2 min 54 s wall, 3.1 GB peak RSS (mostly fixed start-up); the 65.5 M-row merge holds about 20 M survivors, whose 512-byte signatures alone are about 10 GB |
| Disks | 400 GB + 500 GB pd-balanced for the run's hours, a few USD | assumed sizes: inputs 56 GB, task outputs about 50 GB, venv and v4 index about 10 GB |
| Bucket reads / writes, same region | no egress; storage of Phase A outputs and family a few USD per month | assumed |
| Download of the family to the owner's machine | tens of GB at about 0.12 USD/GB, **about 3 to 8 USD** | assumed size, tier pricing |
| **Total** | **about 25 to 40 USD, wall time about 14 to 26 h including the merge** | assumed |

Phase A uploads are batched: every pass (2 minutes) is one `gcloud storage rsync` of all finished tasks' outputs and one of
their `DONE` markers (about 8,800 tasks in all, so a per-task `cp` would have meant 17,600 `gcloud` starts).

The Phase B / C merge is the one step whose memory has not been measured at scale. If it fails with an out-of-memory error, stop
the merge VM, change its machine type and start it. The project allows 16 vCPU for the gate, so that means more memory per vCPU, not more vCPUs: `gcloud compute instances set-machine-type gate-merge --zone=$ZONE --custom-vm-type=n2 --custom-cpu=16 --custom-memory=256GB --custom-extensions` (flags not tried here). Then start it:
the script resumes and repeats only the merge.

### Quotas (read-only `gcloud` checks on the project used for the prefilter)

* `CPUS_ALL_REGIONS` limit **32**, and Google denied an increase. The limit is shared with a 16-vCPU benchmark VM that runs
  at the same time, so the gate gets **16 vCPU: one n2-highmem-16 (16 vCPU, 128 GB)** for Phase A, and the same type for the
  merge, after the Phase A VM is deleted (16 + 16 = 32). A larger VM, or a second one, would be refused. Before each create,
  `gcloud compute instances list` must show only the benchmark VM. The worker count adapts: `P = min(nproc, MemTotal in GB /
  mem-per-worker-gb)` (`gate_vm_startup.sh`, Phase A block), so the same script runs on any machine type. us-central1 `CPUS`
  and `N2_CPUS` limits are 200; `IN_USE_ADDRESSES` is 8 (the VM needs the internet for `apt` and `pip`).
* `PREEMPTIBLE_CPUS` is 0 in us-central1, so the commands below use standard VMs. Spot would cut the price by more than half and
  the script resumes after a preemption (`instances start`), but whether Spot VMs draw on the regular quota here is not verified.
* Machine type and quota are different limits: confirm the zone has n2-highmem-16 capacity.

## 5. What the tests do not show

* No GCP run. The stubs replace `gcloud storage cp|ls|rsync|rm` and the metadata server. The storage calls the script makes
  were checked once against the real bucket (section 2), but not the instance side: metadata server, startup-script
  execution, the service account's storage scope. The prefilter job's first attempt logged `cannot read job files`, which
  looks like a storage scope problem: the commands below pass the read-write storage scope explicitly.
* Whether Google's Ubuntu 24.04 image ships `gcloud`: I could not confirm it from the image documentation, so the script
  checks `command -v gcloud` and installs `google-cloud-cli` with snap, then apt (section 2: the snap path works on a plain
  Ubuntu 24.04). If neither works the script powers off with no marker; look at the serial console.
* Phase A memory per worker (`mem-per-worker-gb`, default 5) is a guess; the script sets workers = min(vCPUs, RAM / 5).
* Spot preemption and `instances start` resume were tested as "restart on the same disk", not with a real preemption.

## 6. Launch commands

Owner's machine, `bash`. Replace placeholders; project, bucket and zone are not in this repository. The prefilter output,
`stats.jsonl` and the v4 index are already under the bucket (`stackv3_prefilter/out`, `stackv3_prefilter/job/stats.jsonl`,
`import_state/import_state_v4_rebuilt_2026-12-10/v4idx`); the script's defaults point there.

```bash
# --- 0. variables
export PROJECT=<gcp-project-id> BUCKET=<bucket-name-without-gs://> ZONE=us-central1-a   # same region as the bucket
export RUN=gate-$(date -u +%Y%m%d)   # one directory per attempt under gs://$BUCKET/
export REV=3f58bb9bee8b439807d9e7cbe16bc2352c08b796   # --revision of the Stack v3 dataset the prefilter read
export N=1   # vm-count: one Phase A VM
export MT=n2-highmem-16   # machine type; 16 vCPU is what is left of the 32-vCPU project quota next to the benchmark VM
gcloud config set project "$PROJECT"

# --- 1. only the benchmark VM may be running (CPUS_ALL_REGIONS is 32, $MT takes 16): check the list
gcloud compute instances list --format="value(name,status)"

# --- 2. pack the bundle from the committed branch (clean tree). The ORRERY_* roots are the data roots of the gate:
#        ORRERY_PUBLIC_EVAL_ROOT, ORRERY_EVAL_SCRATCH_ROOT, ORRERY_EVAL_WORK_ROOT, ORRERY_WORK_ROOT (see gate_job.py)
mkdir -p canary_in && gcloud storage cp "$(gcloud storage ls gs://$BUCKET/stackv3_prefilter/out/ | head -1)" canary_in/
python orrery-zero/ops/gcp/gate_job.py pack --out ./gate_bundle -- canary --source stack_v3_train_fresh \
    --input-layout file_rows --input ./canary_in --revision $REV --v4-index <local v4idx dir> --eval-freeze <eval_freeze.json>
python -c "import tarfile;tarfile.open('gate_bundle/gate_bundle.tar.gz').extractall('gate_bundle_x',filter='data')"
python orrery-zero/ops/gcp/gate_job.py verify --bundle gate_bundle_x/bundle --v4-index <local v4idx dir>

# --- 3. upload the bundle (the only upload; about 85 MB)
gcloud storage cp gate_bundle/gate_bundle.tar.gz gate_bundle/BUNDLE.json gs://$BUCKET/$RUN/bundle/

# --- 4. the gate flags, one file (avoids shell and metadata quoting)
cat > gate_args.txt <<'EOF'
--ack-anomaly fetch_verify_decode=text_is_inline_in_the_parquet --ack-anomaly ai_marker=no_AI_marker_found --ack-anomaly lang_scope=prefiltered_to_the_25_languages_before_the_gate
EOF

# --- 5. Phase A: ONE $MT VM (this creates a billable resource: run only when you mean to)
gcloud compute instances create gate-a-0 --zone=$ZONE --machine-type=$MT \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=400GB --boot-disk-type=pd-balanced \
  --scopes=https://www.googleapis.com/auth/devstorage.read_write \
  --metadata=role=phase_a,bucket=$BUCKET,run=$RUN,revision=$REV,vm-index=0,vm-count=$N,expect-shards=8192 \
  --metadata-from-file=startup-script=orrery-zero/ops/gcp/gate_vm_startup.sh,gate-args=gate_args.txt

# --- 6. wait / poll (the VM powers itself off at the end, status TERMINATED)
gcloud storage ls gs://$BUCKET/$RUN/vm/                       # 0.DONE when finished; 0.FAILED: read its logs
gcloud storage ls "gs://$BUCKET/$RUN/phase_a/*/out/DONE" | wc -l   # tasks finished and uploaded so far (about 8,800 in all)
gcloud storage cat gs://$BUCKET/$RUN/logs/phase_a-0/run.log | tail -5   # pushed every 2 minutes
gcloud compute instances list --format="table(name,status)"
gcloud compute instances get-serial-port-output gate-a-0 --zone=$ZONE | tail -30   # if it died before writing a marker
# a stopped VM with no marker (crashed, preempted): gcloud compute instances start gate-a-0 --zone=$ZONE   (it resumes)
# a failed run: fix the cause (see logs/phase_a-0/), then start it again; do not go on to the merge

# --- 7. delete the Phase A VM once vm/0.DONE exists (this frees the 16 vCPU the merge VM needs), then confirm only the benchmark VM is left
gcloud compute instances delete gate-a-0 --zone=$ZONE --quiet
gcloud compute instances list --format="value(name,status)"   # only the benchmark VM before step 8

# --- 8. merge: 1 x $MT (the script refuses to merge while a prefiltered file has no finished task)
gcloud compute instances create gate-merge --zone=$ZONE --machine-type=$MT \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=500GB --boot-disk-type=pd-balanced \
  --scopes=https://www.googleapis.com/auth/devstorage.read_write \
  --metadata=role=merge,bucket=$BUCKET,run=$RUN,revision=$REV,vm-count=$N,expect-shards=8192 \
  --metadata-from-file=startup-script=orrery-zero/ops/gcp/gate_vm_startup.sh,gate-args=gate_args.txt
gcloud storage ls gs://$BUCKET/$RUN/merge.DONE gs://$BUCKET/$RUN/merge.FAILED   # one of them appears
gcloud storage cat gs://$BUCKET/$RUN/logs/merge/run.log | tail -5

# --- 9. delete the merge VM
gcloud compute instances delete gate-merge --zone=$ZONE --quiet

# --- 10. download (reports first, then the family)
mkdir -p family_out
gcloud storage cp -r "gs://$BUCKET/$RUN/family/human_model_selected/stack_v3_train_fresh/*/FAMILY-MANIFEST.json" family_out/
gcloud storage cp -r gs://$BUCKET/$RUN/family family_out/
# optional, once the family is checked: gcloud storage rm -r gs://$BUCKET/$RUN/phase_a
```

Optional metadata keys, each a key of its own next to `gate-args` (not part of it): `allow-commits` (merge VM only: `sha1;sha2`,
see "Rerunning part of a finished run"), `parallel`, `mem-per-worker-gb`, `task-rows`
(default 20000), `keep-running=1` (do not power off, for debugging), `v4`, `stats` and `inputs` (bucket locations); the header of
`gate_vm_startup.sh` lists them.

## Rerunning part of a finished run (after a code fix)

Case: a Phase A attempt finished most tasks under commit `OLD`, some workers died, and a fix (commit `NEW`) must complete the
rest without recomputing the finished ones. The finished tasks stay in `gs://BUCKET/RUN/phase_a/`; Phase A restores them,
verifies them (`verify-shards`) and runs only the tasks without a DONE marker.

Why mixing is allowed here: a task that finished under `OLD` contained no document that raised, so the new guards (deterministic
`decontam_unanalyzable` drop instead of an exception) cannot change its output; the per-task exception handler and the
`planned_tasks` refactor change no output either. Do not use the allowance for a change that can alter outputs.

The operator must check the whole `OLD..NEW` diff of gate code (`git diff OLD NEW -- orrery-zero orrery`), not only the
fix branch. For the run that prompted this, `OLD..NEW` also contains commits 81088ba, d6c6285 and 0536977, which touch
`langscope`, `licence`, `adapters/stack_v3_train`, `spec` and `extra_langs`. Reading (by code review, not by a run): they do not
change `stack_v3_train_fresh` output, because its config lists only the 25 canonical languages, `extended_for` is False and
the `_NEW_LANGS` branches never fire. Re-read the diff for any other run.

1. Commit the fix on a clean tree and note `NEW` (`git rev-parse HEAD`) and `OLD` (the commit in the finished tasks' `shard.json`).
2. Pack a new bundle at `NEW` (step 2 of the commands above, same freeze and v4 index) and upload it over the run's bundle:
   `gcloud storage cp gate_bundle/gate_bundle.tar.gz gate_bundle/BUNDLE.json gs://$BUCKET/$RUN/bundle/`.
3. Phase A VM: `gcloud compute instances add-metadata gate-a-0 --zone=$ZONE --metadata-from-file=startup-script=orrery-zero/ops/gcp/gate_vm_startup.sh`
   (the startup script is copied into the instance metadata when it is created, so a restarted VM runs the OLD script until
   this is done), then `gcloud compute instances start gate-a-0 --zone=$ZONE`. On start the script compares the bucket's
   `BUNDLE.json` sha256 with the one it cached (`/opt/gate/bundle.sha`), re-fetches and swaps the bundle when they differ,
   verifies it, and logs `bundle fetched|cached: ... commit <sha>` in `logs/phase_a-<i>/run.log`. It writes `plan/<i>.txt`
   again, restores and verifies the finished tasks, and works through the rest. Every Phase A VM of the run must have run
   once under the new script (a VM with nothing left to do still writes its plan), or the merge refuses the missing plan.
4. When every `vm/<i>.DONE` exists, create the merge VM with `vm-count=$N` and `allow-commits` set to the full 40-hex sha of
   `OLD` (several: `OLD1;OLD2`). Quote the value, or the `;` ends the shell command:
   `--metadata="role=merge,bucket=$BUCKET,run=$RUN,revision=$REV,vm-count=$N,allow-commits=<OLD 40-hex>,expect-shards=8192"` plus the same
   `--metadata-from-file=startup-script=...,gate-args=gate_args.txt`. The merge's own commit is the new bundle's.
5. After the merge, read `family/.../GATE-REPORT.json` `sharded`: `allowed_code_commits` is `[OLD]` and `shards_by_code_commit`
   shows how many shards each commit gated.
