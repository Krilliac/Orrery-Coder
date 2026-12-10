# Quality baseline on one disposable GCP CPU VM

Files here: `export_cloud_snapshot.py` (HF export of a cloud-relay snapshot), `qb_gcp.py` (operator side: bundle, upload,
launch, fetch), `qb_vm_startup.sh` (the GCE startup script), `qb_probe.py` (its isolation probes and their judge), `test_qb_vm_startup.sh` (offline test of the startup script, including a root-only isolation case).
The measurement itself is `python -m orrery.quality_baseline` (docs/EVALUATION.md); `../quality_baseline_vm.sh` installs
the toolchains and wraps it. Nothing here creates a GCP resource unless you pass `--execute` or paste the printed command.

## Credential design (why signed URLs, why resumable sessions)

Model-generated code runs natively on the VM, so the VM is created with `--no-service-account --no-scopes` and holds no
credential at all: it cannot use `gcloud`, and the metadata server hands it no token. Everything crosses the boundary through
V4 **signed URLs** that you mint on your machine and put in the instance metadata:

* GET URLs for `repo.bundle`, `common.tar` and `ckpt-<label>.tar` (names and sha256 are in the metadata; the VM verifies every
  download and stops on a mismatch). Used at boot only.
* One **POST** URL per output object, signed with `x-goog-resumable: start` and `x-goog-if-generation-match: 0` (write-once).
  GCS ignores `x-goog-content-length-range` on a POST, so the size cap (`--max-object-mb`, default 512 MiB) is enforced on the VM:
  every file is `stat`ed before its PUT, and an output directory is measured (`du --apparent-size`, at most 4x the cap) and archived
  before that, both by the checkpoint's own user under `timeout` (root never opens a path in a directory that user controls; the
  bytes reach root on a pipe, cut at the cap). The headers are plain `KEY=VALUE,...`: `gcloud.cmd` hands `%*` to cmd.exe unquoted, which strips
  `^` (so gcloud's `^:^` delimiter escape cannot be used) and would act on `& | < > %`. Signing through service-account impersonation is capped at **12 h**
  (gcloud `sign_url.py`), and runs take 7 to 28 h, so the VM, as root and at boot, opens one resumable upload session per output
  object; each session URI (valid about a week, its own capability) is kept in a root-only directory and later receives one PUT.
  Consequence: every object is **write-once**. `vm.log` and each `<mode>.<label>.log` are uploaded once, at the end; progress goes
  out as numbered objects `progress.NN.txt`, one per hour (a log of the last 100 VM lines and the tail of each running log).
  `--url-hours` defaults to **2** (cap 12); it only has to cover the boot. Right after opening the sessions the VM drops the URL
  variables and uploads `progress.00.txt`; when that object exists, remove the URLs from the instance metadata with the
  `gcloud compute instances remove-metadata <instance> --keys=qb-get-urls,qb-put-urls` line that `launch` prints (it is not run
  for you: `launch --execute` only creates the instance). At the end the VM cancels every session that received no object
  (`DELETE` on the session URI; only a 499 or 204 answer counts as cancelled, anything else is logged; so a run that wrote
  `DONE` can no longer write `FAILED` and vice versa) and deletes the URIs; a second boot does the same after its `FAILED`;
  `fetch` refuses a run that holds both markers anyway. `upload` sends exactly the parts named in `bundle.sha256.json` plus that
  file, nothing else from the bundle directory (which also holds the `launch-*` metadata directories with live URLs).
* `--region` is the bucket's location, read once under your own credentials (`gcloud storage buckets describe`). Real gcloud
  errors are printed, not summarised.
* URLs in the metadata are readable by anything that can reach the metadata server, and cloud-init keeps a world-readable copy
  of the attributes in `/run/cloud-init/instance-data.json`; that is why the next section exists.

Isolation on the VM (all checked before any model-generated code runs; a failed or inconclusive check ends the run with `FAILED`):

* **Run once.** The first boot writes a root-only marker; any later boot (a reboot, a restart) uploads `FAILED` if it still can and
  powers off without touching users or directories. The instance is created with `--no-restart-on-failure`, and run users that
  already exist stop the run.
* **Step 0, before any run user exists:** `instance-data.json` is deleted and `/run/cloud-init` and `/var/lib/cloud` become 0700.
* **A transient systemd unit per (phase, checkpoint)** runs everything untrusted (the run and the under-trained-token scan) as that
  checkpoint's own user (`qb1..qbN`, no login shell, `cron.deny`/`at.deny`):
  `PrivateNetwork` (no route at all: no metadata server, no storage, no DNS), `/run` replaced by an empty tmpfs (no D-Bus socket, no
  systemd-resolved varlink socket, so resolved cannot be used as a DNS channel; no cloud-init data, no snapd), `ProtectProc=invisible`,
  `ProtectSystem=strict` with only the checkpoint's own output directory (`NoExecPaths`) and a fresh home per phase writable
  (home keeps exec: the C# template is built under the multilang cache there), `/tmp` and `/var/tmp` bound to the checkpoint's own
  per-phase directories, `ProtectHome`, a private 1 GiB `/dev/shm`, `PrivateDevices`, `PrivateIPC`, `NoNewPrivileges`, an empty capability set, `RestrictNamespaces`, `RestrictSUIDSGID`,
  `LockPersonality`, the `Protect{KernelTunables,KernelModules,KernelLogs,ControlGroups,Clock,Hostname}` set,
  `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6` (INET only reaches the unit's own loopback), `SystemCallFilter=@system-service`
  minus `io_uring_setup io_uring_enter io_uring_register` (and `kernel.io_uring_disabled=2` for the whole VM, set before any run
  user exists) with `SystemCallErrorNumber=EPERM` (a blocked call fails instead of killing the process: node, for one, probes io_uring and dies
  with SIGSYS otherwise), and per unit `MemoryMax` (85% of RAM / parallel), `CPUQuota` (CPUs / parallel) and `TasksMax=4096`.
  The unit is stopped through its cgroup (`systemctl kill`/`stop`), and its output is archived only after the unit is gone and the
  user has no process left; otherwise neither the output nor the unit's log is uploaded and the run is `FAILED`.
* **One file system per checkpoint.** Each checkpoint's output, homes and temp directories live on its own fixed-size ext4 image
  (`--label-mb`, default 4096 MiB, loop-mounted `nosuid,nodev`; `launch` requires all of them plus 2 GB to fit in half of
  `--disk-gb`), so a checkpoint that fills its space fails alone and cannot starve the VM's disk, the uploads or the others.
* **Probes, each negative after its positive control** (`qb_probe.py`, judged in `vm.log`): as root on the host, resolvectl,
  `busctl --system list` and a varlink `ResolveHostname` call must work, the probe host must resolve, and the metadata server and
  a storage IPv4 literal must be reachable. Inside a unit with the same settings, resolvectl, busctl and varlinkctl must fail with
  "No such file or directory", name resolution must fail, and TCP to the metadata server, the IPv4 literal and an IPv6 literal must
  fail with `ENETUNREACH` (a loopback connect inside the unit must work, so the failures are not a broken socket layer).
  `/proc/1` must be invisible, and `io_uring_setup` must fail with `EPERM`. Inside the unit the probe also walks `/` (without
  `/proc` and `/sys`, never following links): it `connect()`s to every socket file, and none may accept (root's walk must connect
  to at least one: the control). The unit's `/run` is empty, so the walk alone would see little: every socket root connected
  to is also tried by path inside the unit, and each must be refused with `ENOENT`, `EACCES`, `ECONNREFUSED` or `EPERM`. It tries to create a file in every directory, and the directories where that works must be
  exactly the output directory, the home, `/tmp`, `/var/tmp`, `/dev/shm` and `/dev/mqueue`, with `/tmp` and `/var/tmp` on the
  checkpoint's own file system. A **secret scan** looks for one signed URL's signature (passed on stdin, never in argv) in every
  readable file under `/run /etc /var/lib /var/log /tmp /var/tmp /dev/shm /home`, as each user through `runuser` and inside the
  unit; it must find nothing, while root's scan must find a root-only canary with the same string.
* Defence in depth on the host: `iptables`/`ip6tables` owner rules per uid (DNS on loopback rejected, loopback accepted,
  everything else rejected) and `/proc` remounted `hidepid=invisible`. The metadata server must list no service account (404 or
  empty). The inputs (repository, venv, bundle; extracted with `--no-same-permissions`) must hold no world-writable or set-id file.
  Root keeps egress for the uploads. No URL or URL JSON is ever put in an argument vector, and the units get `env -i`, no stdin
  and no other inherited descriptors.
* `block-project-ssh-keys` is set and OS Login is off; the in-VM watchdog fires at `--max-hours` (default 40) and kills every unit;
  `--max-run-duration` is `max-hours + 1 h`, only a backstop.
* Toolchains checked under exactly these unit settings (WSL Ubuntu 24.04, systemd 255): g++ with threads, Python
  multiprocessing (`Pool`, `ProcessPoolExecutor`), node, bash, rev, git, `/dev/shm`. **UNVERIFIED: dotnet and pwsh** (not installed
  there); if a C# or PowerShell suite reports `infra_error` with permission errors, the seccomp filter or `ProtectSystem` is the
  first suspect: relax only that property and record why here. A first C# control may also need network for `dotnet restore`,
  which the unit does not have (pre-warm the cache as root in a follow-up).
* Not isolated: a kernel exploit by generated code reaches the VM (which then holds the write-once session URIs and root's egress).
* **Accepted residual: same-checkpoint receipt integrity.** Code generated by checkpoint X runs as X's user and can rewrite X's
  own output (scores, samples, receipts) before it is archived. It cannot touch another checkpoint's output, the uploads or the
  markers, and each phase starts with a fresh home, but the numbers for X are only as trustworthy as X's own generated code is
  harmless. Treat an implausible receipt as suspect and rerun that checkpoint rather than trusting it.
* Logs: control characters are stripped from `vm.log` and the `progress.NN.txt` objects. The per-checkpoint `<mode>.<label>.log`
  files are uploaded as written (untrusted output): open them with a pager or editor, never `cat` them to a terminal. The
  under-trained-token scan logs to `undertrained.<label>.log` on the VM (its tail is in the progress objects), not to `vm.log`.

Alternatives rejected: a service account on the VM (credentials next to untrusted code), a public bucket, HMAC keys.

### One-time signer setup (yours; IAM changes, not done by these scripts)

Checked read-only on 2026-12-10: bucket `orrery-stage2-971622685722` is in `US-CENTRAL1` with **uniform bucket-level access
enabled** (so IAM Conditions work), and `natew94@gmail.com` is **denied** `iam.serviceAccounts.getAccessToken` on the default compute
service account. Create a dedicated signer limited to the `qb/` prefix:

```
gcloud iam service-accounts create qb-signer --project project-62cc8508-92ef-4dc9-b3f
gcloud storage buckets add-iam-policy-binding gs://orrery-stage2-971622685722 \
    --member=serviceAccount:qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com --role=roles/storage.objectViewer \
    --condition='expression=resource.name.startsWith("projects/_/buckets/orrery-stage2-971622685722/objects/qb/"),title=qb-prefix-only,description=quality baseline runs only'
gcloud storage buckets add-iam-policy-binding gs://orrery-stage2-971622685722 \
    --member=serviceAccount:qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com --role=roles/storage.objectCreator \
    --condition='expression=resource.name.startsWith("projects/_/buckets/orrery-stage2-971622685722/objects/qb/"),title=qb-prefix-only,description=quality baseline runs only'
gcloud iam service-accounts add-iam-policy-binding \
    qb-signer@project-62cc8508-92ef-4dc9-b3f.iam.gserviceaccount.com --member=user:natew94@gmail.com \
    --role=roles/iam.serviceAccountTokenCreator
```

(The signer needs no project role. Its only storage permissions are these two conditional bindings, both limited to `qb/`:
`objectViewer` for the signed GETs and `objectCreator` for the resumable starts. With `if-generation-match: 0` nothing is ever
overwritten, so it needs neither delete nor update.)

**State (read-only `gcloud storage buckets get-iam-policy`):** the two conditional bindings above are **applied** (as of
2026-12-10 22:47Z, re-read the same evening): `qb-signer` holds only `roles/storage.objectViewer` and
`roles/storage.objectCreator` on the bucket, both with the `qb-prefix-only` condition; the unconditional
`roles/storage.objectAdmin` it held earlier that day is gone. Re-check before each launch:

```
gcloud storage buckets get-iam-policy gs://orrery-stage2-971622685722 --format=json
```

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

`bash orrery-zero/ops/gcp/test_qb_vm_startup.sh` (Linux or WSL). GET URLs are `file://`, uploads go to a local HTTP server that
speaks the resumable protocol and rejects a session start with the wrong headers (including a length range). Cases 1-7 need no
privileges: DONE with the thread split, the histogram scan, quoted extra arguments, the cloud-init copy removed, the unused
sessions cancelled (DELETE) and no session URI left, `progress.00.txt` right after the sessions open, no control character in
`vm.log`; a second boot (silent after a finished run, FAILED while a session is left); FAILED with receipts; sha256 refusal; unsafe label; a listed service account and a non-numeric value; the
on-VM size cap. Cases 8-13 need root, systemd and outbound network (`wsl -d Ubuntu-24.04 -u root -- bash ...`; the test runs in
a mount namespace with its own `/proc` where only its work dir under `/var/lib` is shared with systemd, so the units see the
label file systems; it removes its users, groups, mounts, rules, deny entries, `safe.directory` entries and units on exit, and
leaves the real `kernel.io_uring_disabled` alone, so the unit's seccomp filter is what the io_uring check proves): the full run
in sandbox units with the judge passing every control and every negative probe (io_uring, socket files, the exact writable
set), each label on its own nosuid,nodev ext4, ownership and modes, the iptables rules, hidepid, no unit or process left; a
reference unit getting `ENETUNREACH`; and four fail-closed cases (a control target root cannot reach, a world-readable copy of a
signed URL, run users that already exist, a listening host socket file outside `/run`). It does not exercise
apt, the venv, dotnet, pwsh or the real `quality_baseline` run, and cannot prove GCS behaviour (UNVERIFIED until the first launch).
`orrery/tests/test_qb_gcp.py` covers the operator side, including a `.cmd` shim that records the exact arguments gcloud receives
for the signing calls and the instance create, hostile archives for `fetch` (including Windows device names and trailing dots or
spaces), `fetch` refusing a run with both DONE and FAILED, and `upload` sending only the bundle parts.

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
