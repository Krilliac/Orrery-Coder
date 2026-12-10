# Quality baseline on one disposable GCP CPU VM

Files here: `export_cloud_snapshot.py` (HF export of a cloud-relay snapshot), `qb_gcp.py` (operator side: bundle, upload,
launch, fetch), `qb_vm_startup.sh` (the GCE startup script), `test_qb_vm_startup.sh` (offline test of the startup script, including a root-only isolation case).
The measurement itself is `python -m orrery.quality_baseline` (docs/EVALUATION.md); `../quality_baseline_vm.sh` installs
the toolchains and wraps it. Nothing here creates a GCP resource unless you pass `--execute` or paste the printed command.

## Credential design (why signed URLs, why resumable sessions)

Model-generated code runs natively on the VM, so the VM is created with `--no-service-account --no-scopes` and holds no
credential at all: it cannot use `gcloud`, and the metadata server hands it no token. Everything crosses the boundary through
V4 **signed URLs** that you mint on your machine and put in the instance metadata:

* GET URLs for `repo.bundle`, `common.tar` and `ckpt-<label>.tar` (names and sha256 are in the metadata; the VM verifies every
  download and stops on a mismatch). Used at boot only.
* One **POST** URL per output object, signed with `x-goog-resumable: start`, `x-goog-if-generation-match: 0` (write-once) and
  `x-goog-content-length-range: 0,<cap>` (default 512 MiB). Signing through service-account impersonation is capped at **12 h**
  (gcloud `sign_url.py`), and runs take 7 to 28 h, so the VM, as root and at boot, opens one resumable upload session per output
  object; each session URI (valid about a week, its own capability) is kept in a root-only directory and later receives one PUT.
  Consequence: every object is **write-once**. `vm.log` and each `<mode>.<label>.log` are uploaded once, at the end; progress goes
  out as numbered objects `progress.NN.txt`, one per hour (a log of the last 100 VM lines and the tail of each running log).
  `--url-hours` defaults to and is capped at 12; it only has to cover the boot.
* `--region` is the bucket's location, read once under your own credentials (`gcloud storage buckets describe`). Real gcloud
  errors are printed, not summarised.
* URLs in the metadata are readable by anything that can reach the metadata server, which is why the next point exists.

Isolation on the VM (all checked before any model-generated code runs; a failed check ends the run with `FAILED`):

* one unprivileged user per checkpoint (`qb1..qbN`), private home, private `TMPDIR` and private 700 output directories (created
  with `install -d -o <user>` before any such code runs), so checkpoints cannot read or tamper with each other's results; their
  processes are killed (`pkill -KILL -u`, repeated until none is left) before their output is archived, and they are listed in
  `/etc/cron.deny` and `/etc/at.deny` so no job outlives that;
* `iptables` and `ip6tables` owner rules per uid: reject DNS on loopback, accept loopback, reject everything else (this also covers
  169.254.169.254). The script verifies, as those users, that the metadata server and `storage.googleapis.com` are unreachable
  (curl must fail with "no name", "refused" or "timeout"; any other result is inconclusive and fails the run), after positive
  controls: root must reach both probes, `runuser` must work, and each user must be able to run curl and read its own `/proc` entry,
  that `/proc/1/cmdline` is unreadable (`/proc` is remounted `hidepid=invisible`), and that `service-accounts/` in the metadata
  server is 404 or empty. Root keeps egress for the uploads. No URL or URL JSON is ever put in an argument vector (curl reads it
  from stdin with `-K -`; JSON travels in environment variables) and children get a clean `env -i` environment;
* the repository, venv and bundle are root-owned and read-only to those users; `block-project-ssh-keys` is set and OS Login is off;
* the in-VM watchdog fires at `--max-hours` (default 40); `--max-run-duration` is `max-hours + 1 h`, only a backstop.
* Not isolated: a kernel exploit by generated code reaches the VM (which holds nothing but the write-once session URIs) and the
  one-shot egress; a first C# control may need network for `dotnet restore` (blocked for these users; if that suite shows
  `infra_error`, pre-warm the template cache as root in a follow-up).

Alternatives rejected: a service account on the VM (credentials next to untrusted code), a public bucket, HMAC keys.

### One-time signer setup (yours; IAM changes, not done by these scripts)

Checked read-only on 2026-12-10: bucket `orrery-stage2-971622685722` is in `US-CENTRAL1` with **uniform bucket-level access
enabled** (so IAM Conditions work), and `natew94@gmail.com` is **denied** `iam.serviceAccounts.getAccessToken` on the default compute
service account. Create a dedicated signer limited to the `qb/` prefix:

```
gcloud iam service-accounts create qb-signer --project project-62cc8508-92ef-4dc9-b3f
gcloud storage buckets add-iam-policy-binding gs://orrery-stage2-971622685722 \
    --member=serviceAccount:qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com --role=roles/storage.objectAdmin \
    --condition='expression=resource.name.startsWith("projects/_/buckets/orrery-stage2-971622685722/objects/qb/"),title=qb-prefix-only,description=quality baseline runs only'
gcloud iam service-accounts add-iam-policy-binding \
    qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com --member=user:natew94@gmail.com \
    --role=roles/iam.serviceAccountTokenCreator
```

(The signer needs no project role; the first binding is the only storage permission it gets, and only under `qb/`: it can read
and create objects there, which is all the signed GET and resumable-start URLs need; it cannot list the bucket.)

**State found on 2026-12-10 (read-only `gcloud storage buckets get-iam-policy`):** `qb-signer` exists, is enabled, and holds
`roles/storage.objectAdmin` on the bucket **without a condition** (in the same binding as the default compute service account),
so today it can sign URLs for every object in the bucket. Replace that binding with the conditional one above before the first
launch:

```
gcloud storage buckets remove-iam-policy-binding gs://orrery-stage2-971622685722 \
    --member=serviceAccount:qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com --role=roles/storage.objectAdmin \
    --condition=None
```

then run the `add-iam-policy-binding ... --condition=...` line above.
**After the run**, disable it (`gcloud iam service-accounts disable <signer>`; `launch` prints the line), which also invalidates
any signed URL still in the VM's metadata. Re-enable it for the next run.

All objects live under `gs://<BUCKET>/qb/<run>/{bundle,out}/`. `--run` and checkpoint labels must match
`^[A-Za-z0-9][A-Za-z0-9._-]*$` (no `/`, no `..`), and `launch` refuses a `--run` whose `out/` already holds objects.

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
   It refuses an existing export directory, an unsafe `--label` and a `--work-dir` inside the run directory.
2. **Bundle** (local; commit first):

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py bundle --out <BUNDLE_DIR> --evalsets <EVALSETS> --anchor <ANCHOR_DIR> \
       --scratch <SCRATCH_ROOT> --work <WORK_ROOT> --token-histogram <token_histogram.npy> \
       --checkpoints <EXPORTS>/1b-stage-1.00B/hf <EXPORTS>/1b-stage-2.25B-relay/hf <EXPORTS>/1b-stage-2.90B-cloud/hf <EXPORTS>/1b-stage-4.28B-cloud/hf
   ```

   `repo.bundle` is a **single parentless commit** of the tree (no history is shipped); its message names the source commit, and
   the VM's receipts record that single commit. The histogram is that of `pretrain_shards_ml_v4r1` (the restamp keeps token ids).
3. **Upload** (writes to the bucket; run the printed command yourself or add `--execute`):

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py upload --bucket orrery-stage2-971622685722 --run <RUN> --bundle-dir <BUNDLE_DIR>
   ```
4. **Launch** (signs the URLs, writes the metadata files, prints the `gcloud compute instances create` command; with `--execute` it
   runs it and deletes the metadata files, which hold the signed URLs):

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py launch --bucket orrery-stage2-971622685722 --run <RUN> --bundle-dir <BUNDLE_DIR> \
       --project project-62cc8508-92ef-4dc9-b3f --zone us-central1-a --instance qb-1 --machine-type n2-standard-16 \
       --signer qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com --mode quick \
       --checkpoints 1b-stage-1.00B 1b-stage-2.25B-relay 1b-stage-2.90B-cloud 1b-stage-4.28B-cloud \
       --full-checkpoints 1b-stage-2.25B-relay 1b-stage-4.28B-cloud
   ```

   Quick runs on all four (4 processes x 4 threads), then full on the listed ones (2 x 8 threads) on the same VM.
5. **Watch and fetch.** `progress.NN.txt` appears hourly; per-process objects as each finishes; `DONE` or `FAILED` is last. The VM
   then powers itself off, **which only stops it: it is NOT deleted** (do not count on `--max-run-duration` for a VM that is
   already stopped; its disk is billed until you delete it). Delete it once the receipts are copied (`fetch --instance qb-1
   --zone us-central1-a --project ...` prints the exact command):

   ```
   <PY> orrery-zero/ops/gcp/qb_gcp.py fetch --bucket orrery-stage2-971622685722 --run <RUN> --dest <LOCAL_DIR> --execute
   gcloud compute instances delete qb-1 --zone us-central1-a --project project-62cc8508-92ef-4dc9-b3f
   gcloud iam service-accounts disable qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com
   ```

   `fetch` unpacks every `*.out.tgz` itself with `tarfile` filter `data` into a new empty directory; **never untar them by hand**
   (they were written by a VM that ran model output).
6. **Later checkpoint (end of relay).** Repeat step 1 for its step, step 2 with only that export (a new bundle directory) and
   launch with a new `--run`, `--mode quick --full-checkpoints <label>`.

A run that ends with exit 4 (a suite not measured) or 3 (infrastructure error) is reported in `<mode>.<label>.status` and makes the
marker `FAILED`; its receipts are still uploaded.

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

`bash orrery-zero/ops/gcp/test_qb_vm_startup.sh` (Linux or WSL; as root it also creates test users, installs and removes iptables
rules and remounts `/proc`, then cleans up): GET URLs are `file://`, uploads go to a local HTTP server that speaks the resumable
protocol and rejects a session start without the signed headers. Cases: DONE with the thread split and the histogram scan;
FAILED with receipts still uploaded; sha256 refusal; unsafe label refusal; a listed service account; a non-numeric metadata
value; and (root, in private mount and pid namespaces) per-checkpoint users for the runs and the histogram scan, output ownership
and mode, iptables/ip6tables rules, hidepid, the egress probes with root egress kept, root-only sessions, plus two fail-closed
cases (a control probe root cannot reach; a probe the run users can reach). It does not exercise apt, the venv or the real
`quality_baseline` run, and cannot prove GCS accepts the signed headers (UNVERIFIED until the first launch).

## Notes from the 2026-12-10 preparation

* Local checks: `--plan` at 4 and 8 threads (table above), a `--quick --limit-per-suite 2 --anchor-rows-per-language 1` smoke on
  `1b-stage-2.25B-relay` (anchor BPB 0.622 on 25 rows, gold-span BPB for 4 suites, `weights_match` true). No isolation backend is
  provisioned on the dev machine, so the smoke ran without execution and every pass@1 suite reported `UNMEASURED`; code
  execution is first exercised on the VM. To see the toolchains pass before the long run, launch once with
  `--extra-args "--parts controls"`.
* The under-trained-token scan runs on every checkpoint in seconds (embedding table only) when `token_histogram.npy` is in the bundle.
  `recall_probes.py` and `arith_probes.py` are libraries without a CLI; they are not part of this run.
* The remote-code `.py` files in a cloud export are copied from the repository at export time and differ from the 2.25B export's;
  the evaluator loads the in-package model class, and the receipt records their hashes.
