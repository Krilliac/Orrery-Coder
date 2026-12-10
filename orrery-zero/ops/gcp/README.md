# Quality baseline on one disposable GCP CPU VM

Files here: `export_cloud_snapshot.py` (HF export of a cloud-relay snapshot), `qb_gcp.py` (operator side: bundle, upload,
launch, fetch), `qb_vm_startup.sh` (the GCE startup script), `test_qb_vm_startup.sh` (offline test of the startup script).
The measurement itself is `python -m orrery.quality_baseline` (docs/EVALUATION.md); `../quality_baseline_vm.sh` installs
the toolchains and wraps it. Nothing here creates a GCP resource unless you pass `--execute` or paste the printed command.

## Credential design (why signed URLs)

Model-generated code runs natively on the VM, so the VM is created with `--no-service-account --no-scopes` and holds no
credential at all: it cannot use `gcloud`, and the metadata server hands it no token. Everything crosses the boundary through
V4 **signed URLs** that you mint on your machine and put in the instance metadata:

* GET URLs for `repo.bundle`, `common.tar` and `ckpt-<label>.tar` (names and sha256 are in the metadata; the VM verifies every
  download and stops on a mismatch).
* One PUT URL per output object the run may write (`<mode>.<label>.out.tgz`, `.log`, `.status`, `undertrained.<label>.json`,
  `vm.log`, `DONE`, `FAILED`). A leaked URL can overwrite one named object until it expires and can read nothing else.
* URLs expire (default 48 h, at most 7 days). Metadata is readable by code on the VM, so treat the URLs as exposed
  to it; that is acceptable only because each names a single object and verb, and expires.
* The code under test runs as the unprivileged user `qb`; the repository, venv and bundle are root-owned and read-only to it.
  `block-project-ssh-keys` is set and OS Login is off. `--max-run-duration` plus `--instance-termination-action=DELETE` and an
  in-VM watchdog bound the cost of a stuck run.

Alternatives rejected: a service account on the VM (credentials next to untrusted code), a public bucket, HMAC keys.

### One-time signer setup (yours; IAM changes, not done by these scripts)

`gcloud storage sign-url` for a user account needs a service account to sign with. Checked read-only on 2026-12-10:
`natew94@gmail.com` is **denied** `iam.serviceAccounts.getAccessToken` on the default compute service account, so signing
fails until you either

* (recommended) create `qb-signer` (no project roles), grant it `roles/storage.objectAdmin` on the bucket, and grant yourself
  `roles/iam.serviceAccountTokenCreator` on it, or
* grant yourself `roles/iam.serviceAccountTokenCreator` on the compute default service account (broader: that account is Editor).

Then pass `--signer <that service account email>`.

## Steps

All paths are yours; `<PY>` is the repository's Python. CPU only.

1. **Exports.** One command per checkpoint (final end-of-relay checkpoint: the same command with its step):

   ```
   HF_HUB_DISABLE_XET=1 <PY> orrery-zero/ops/gcp/export_cloud_snapshot.py --run-dir <RUN_DIR> --tok-dir <TOKENIZER_DIR> \
       --cloud-step <N> --work-dir <SCRATCH_DIR>
   ```

   It downloads the state at the commit that uploaded it when the snapshot's `state/` is empty (checking size and sha256 against
   the repo's LFS record), exports with `checkpoint_pipeline.export_state_to_hf_and_gguf(with_gguf=False)`, runs the CPU smoke
   and writes `exports/1b-stage-<X.XX>B-cloud/{hf,stage_receipt.json}`. Global tokens = handoff 2,224,160,768 + cloud step x 262,144.
   It refuses an existing export directory and writes nothing else under the run directory.
2. **Bundle** (local; commit first, the VM runs a git bundle of the commit):

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py bundle --out <BUNDLE_DIR> --evalsets <EVALSETS> --anchor <ANCHOR_DIR> \
       --scratch <SCRATCH_ROOT> --work <WORK_ROOT> --token-histogram <token_histogram.npy> \
       --checkpoints <EXPORTS>/1b-stage-1.00B/hf <EXPORTS>/1b-stage-2.25B-relay/hf <EXPORTS>/1b-stage-2.90B-cloud/hf <EXPORTS>/1b-stage-4.28B-cloud/hf
   ```

   The histogram is that of `pretrain_shards_ml_v4r1` (the restamp keeps token ids, so it is the v4 histogram). Without it the
   under-trained-token scan is skipped.
3. **Upload** (this writes to the bucket; run the printed command yourself or add `--execute`):

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py upload --bucket orrery-stage2-971622685722 --run <RUN> --bundle-dir <BUNDLE_DIR>
   ```
4. **Launch** (signs the URLs, writes the metadata files, prints the `gcloud compute instances create` command):

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py launch --bucket orrery-stage2-971622685722 --run <RUN> --bundle-dir <BUNDLE_DIR> \
       --project project-62cc8508-92ef-4dc9-b3f --zone us-central1-a --instance qb-1 --machine-type n2-standard-16 \
       --signer <SIGNER_SA_EMAIL> --mode quick \
       --checkpoints 1b-stage-1.00B 1b-stage-2.25B-relay 1b-stage-2.90B-cloud 1b-stage-4.28B-cloud \
       --full-checkpoints 1b-stage-2.25B-relay 1b-stage-4.28B-cloud
   ```

   `--mode quick --full-checkpoints ...` runs quick on all four (4 processes, 4 threads each), then full on the listed ones
   (2 processes, 8 threads each) on the same VM. Add `--execute` to create the VM.
5. **Watch and fetch.** Objects appear under `gs://<BUCKET>/<RUN>/out/` as each process finishes; `vm.log` is refreshed every 5 minutes.
   `DONE` or `FAILED` is the last object; the VM then powers off (the instance stays, stopped, until `--max-run-duration`
   deletes it; delete it yourself earlier with `gcloud compute instances delete qb-1`).

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py fetch --bucket orrery-stage2-971622685722 --run <RUN> --dest <LOCAL_DIR> --execute
   ```
6. **Later checkpoint (end of relay).** Repeat step 1 for its step, step 2 with only that export (a new bundle directory;
   `common.tar` and `repo.bundle` are rebuilt, that is fine) and launch with a new `--run`, `--mode quick --full-checkpoints <label>`.

Exit codes: a run that ends with 4 (a suite not measured) or 3 (infrastructure error) is reported in `<mode>.<label>.status`
and makes the marker `FAILED`; its receipts are still uploaded.

## Time and cost: the one-VM plan (CPUS_ALL_REGIONS = 32, 16 taken by the data gate)

Measured on the 12-core desktop (fp32, `1b-stage-2.25B-relay`, `--plan`, one process):

| threads | anchor row (2,048 tokens) | greedy decode |
|---:|---:|---:|
| 4 | 17.3 s | 8.9 tokens/s |
| 8 | 8.1 to 8.4 s | 7.4 to 8.1 tokens/s |

Decode does not scale with threads (it is bound by one token at a time); the anchor does (about linearly). So many
processes with few threads beat few with many: 4 x 4 threads for quick, 2 x 8 threads for full. Peak working set 5.3 GiB per
process (4 processes: about 21 GiB, so `n2-standard-16` with 64 GB is enough; no highmem needed).

Per checkpoint at desktop speed (`f = 1`): quick = anchor 50 rows 14 min + generation 80 problems x 384 tokens at most 58 min
(about 20 min at smoke-like lengths of 120 tokens) + gold about 5 min + execution about 2 min: **0.7 to 1.3 h**. Full (8 threads,
2 processes) = anchor 238 rows about 33 min + generation 1,061 x 384 at most 14 h (about 4.4 h at 120 tokens) + gold about 40
min + execution 10 to 15 min: **about 6 to 15.5 h**. The 16 vCPUs of an N2 are 8 cores with hyperthreads and slower per thread than this desktop;
scale by `1/f` with `f` between 0.5 and 1 (UNVERIFIED, nobody has measured this VM type; the first quick phase will show it:
compare its anchor row time in `vm.log`/receipt timings to 17 s).

| Phase | f = 1 | f = 0.6 |
|---|---:|---:|
| setup (apt, torch, dotnet, pwsh) and downloads | 0.2 h | 0.2 h |
| quick on 4 checkpoints in parallel | 0.7 to 1.3 h | 1.2 to 2.2 h |
| full on 2 checkpoints in parallel | 6 to 15.5 h | 10 to 26 h |
| total wall | 7 to 17 h | 11.5 to 28 h |
| cost at about $0.78/h (n2-standard-16, on-demand list price, UNVERIFIED) | about $5.5 to $13 | about $9 to $22 |

Running the two full processes one after the other would take twice as long (decode is per process), so run them at once.
Not implemented: splitting one checkpoint's pass@1 suites over several processes (`--suites`) would shorten the full phase
further but yields several receipts per checkpoint that `compare` cannot merge. The end-of-relay checkpoint adds one more
quick+full run of the same size (one process each, so about the same wall time as above, run alone).

The default `--workers 4` per process (compile and test jobs) is recorded in the receipts; with four processes at once the
program-execution timeouts see a busier machine than a single local run. Pass `--extra-args "--workers 2"` to all runs if you
want a fixed, lower value, and keep it the same for every run you intend to compare.

## Offline test

`bash orrery-zero/ops/gcp/test_qb_vm_startup.sh` (WSL or Linux): metadata and signed URLs are `file://` URLs, the run is a stub.
It checks DONE, FAILED, the thread split, quick-then-full and the sha256 refusal. It does not exercise apt, the venv or the
real `quality_baseline` run (those are covered by `quality_baseline_vm.sh` on a real VM, not yet run on Linux).

## Notes from the 2026-12-10 preparation

* Local checks: `--plan` at 4 and 8 threads (table above), a `--quick --limit-per-suite 2 --anchor-rows-per-language 1` smoke on
  `1b-stage-2.25B-relay` (anchor BPB 0.622 on 25 rows, gold-span BPB for 4 suites, `weights_match` true). No isolation backend is
  provisioned on the dev machine (no `exec_isolation.json`, no `orrery-exec` WSL distro), so the smoke ran without execution
  and every pass@1 suite reported `UNMEASURED`; code execution is proven only by the VM first run, which should start with
  `--extra-args "--parts controls"`-style checking of one process if you want to see the toolchains pass before the long run.
* The under-trained-token scan runs on every checkpoint in seconds (embedding table only) when `token_histogram.npy` is in the bundle.
  `recall_probes.py` and `arith_probes.py` are libraries without a CLI (they need a harness such as the ladder or quant gate to
  call them); they are not part of this run.
* The remote-code `.py` files in a cloud export are copied from the repository at export time and differ from the 2.25B export's;
  the evaluator loads the in-package model class, and the receipt records their hashes.
