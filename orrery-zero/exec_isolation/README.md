# Isolated execution of model-generated code (Windows Sandbox and WSL)

Everything a model or policy produces that Orrery *executes* (tool-use eval `orrery-zero/tooluse`, multi-language eval
`orrery-zero/eval/multilang`) can run in an isolation backend instead of natively. The gate is
`orrery/execution_guard.py`: without `--allow-unsandboxed-exec` or `ORRERY_EXEC_ISOLATION` the code refuses to run.

| `ORRERY_EXEC_ISOLATION` | what runs the code |
|---|---|
| `windows-sandbox` (primary) | a disposable Hyper-V VM (Windows Sandbox): no network, toolchains read-only, one read-write exchange folder |
| `wsl` (secondary) | a dedicated, locked-down WSL2 distro (`orrery-exec`), every job under bubblewrap, no shared file system |
| `auto` | per job: tool use, `ps1` and `cs` -> windows-sandbox; other languages -> wsl; otherwise refuse |

`run_multilang_eval.py --isolation windows-sandbox|wsl|auto` sets the variable and forces `--workers 1` (one VM, one job at a
time). A backend that cannot start, fails a check, or returns anything it does not understand **refuses**; no code path
falls back to native execution.

## Setup (integrator)

### windows-sandbox
1. As Administrator: `Enable-WindowsOptionalFeature -Online -FeatureName Containers-DisposableClientVM -All`, reboot.
   (The `wsb` command needs Windows 11 24H2+; older builds use `WindowsSandbox.exe <file>.wsb`, selected automatically when `wsb.exe`
   is absent.) Only one Windows Sandbox can run per host: close any open Sandbox window first.
2. `copy exec_isolation.template.json exec_isolation.json` (this folder; git-ignored) or point `ORRERY_EXEC_CONFIG` at a file.
   Fill `windows_sandbox.toolchains.<name>.host_path` with the **root** of each installed toolchain. It is mapped read-only at
   `C:\toolchains\<name>`; the executable locations inside it are `TOOLCHAIN_EXES` in `orrery/exec_isolation/config.py`
   (override per toolchain with `exes`). Blank entries stay unmapped and the languages that need them report unavailable.

   | name | needed for | root contains |
   |---|---|---|
   | `python` (required: runs the in-VM runner) | `py` | `python.exe` (an install, not a venv; the whole folder is mapped) |
   | `git` | `sh`, tool-use `bash`, `git` need | Git for Windows root (`usr\bin\bash.exe`, `cmd\git.exe`) |
   | `pwsh` | `ps1`, tool-use `pwsh` | PowerShell 7 root (`pwsh.exe`) |
   | `node` | `js`, `ts` (node >= 22.6) | `node.exe` |
   | `mingw` | `c`, `cpp`, tool-use `cxx` need | `bin\g++.exe`, `bin\gcc.exe` |
   | `rust` | `rs` | a toolchain dir with `bin\rustc.exe` (not the rustup proxy); linker: mingw (gnu target) or `msvc`/`winsdk` plus `env` (`LIB`, `INCLUDE`, `PATH` additions) |
   | `go`, `java`, `lua`, `php`, `ruby` | `go`, `java`, `lua`, `php`, `rb` | `bin\go.exe`, `bin\javac.exe`+`bin\java.exe`, `lua.exe`, `php.exe`, `bin\ruby.exe` |
   | `dotnet` (+ `tfm`, e.g. `net8.0`) | `cs` | `dotnet.exe` (SDK); restore runs offline inside the VM |

   Mapping guard (allowlist plus deny scan, `orrery/exec_isolation/mapping.py`): refused are UNC, extended-length (`\\?\`) and `\\localhost\C$`
   aliases, drive roots, folders that contain the user profile, the temp folder or this repository, links/junctions inside the tree, and
   trees that hold `.ssh`, `.aws`, `.azure`, `.config\gh`, `.cache\huggingface`, `.cargo\credentials*`, `.git-credentials`, `.netrc`, an `.npmrc` with a
   token, browser profiles or `AppData\Roaming`; files named `id_*` (an SSH identity: `id_rsa_work`, `id_work.2024`, ... every `id_` name and any suffix is refused; the one allowlisted extension is `.msg`, the stock locale file `id_id.msg`), `*.key`, `*.ppk`, `*.pfx`,
   `*.p12`, `*.jks`, `*.p8`, `*.pk8`, `*.kdbx`, `ssh_host_*_key`, `*_rsa`, `*_ed25519`, `*_ecdsa`, `*_dsa`, `deploy_key*`, `.pypirc`, `.env*` (so `.envrc` too); any `.pem`/`.crt`/`.cer`/`.asc`/`.der`
   file that holds a private key (and, scanned the same way, any file of up to 64 KiB with no extension or a `.json`, `.txt` or `.bak` one; a larger file of those kinds is neither scanned nor refused): the WHOLE file is read in overlapping chunks (a key appended after a long CA chain is found) and searched for the
   PEM header (`-----BEGIN ... PRIVATE KEY-----`, encrypted or not), the RFC 4716 header (`---- BEGIN SSH2 ENCRYPTED PRIVATE KEY ----`), PuTTY and
   OpenSSH new-format markers, in plain bytes AND as UTF-16 text (LE or BE, with or without a BOM: PowerShell 5.1 and Notepad write UTF-16); a DER
   file is recognised by its ASN.1 prefix (short, 1-3 byte and BER indefinite lengths); this check runs only on the scanned suffixes and small files above, whatever their name within those: an unencrypted PKCS#8 / RSA / DSA / EC private key, an EncryptedPrivateKeyInfo
   whose algorithm is PBES2 or another PKCS#5 / PKCS#12 PBE (OIDs 1.2.840.113549.1.5.1-13 and 1.2.840.113549.1.12.1.1-6), and a PKCS#12 file (version 3)
   under a `.cer`/`.der` name. In the small files a JSON private key is found too: `"private_key":` (a service-account file) or a JWK that has both `"kty"` and `"d"`. Only those forms are detected; other encodings (base64 inside another format, compressed or archived keys) are not,
   which is why the next paragraph matters. A scanned-suffix file larger than 64 MiB is refused, never skipped. Certificates and public CA bundles are
   fine, so a stock Python and Git for Windows pass; the one exception is the standard library's own test data under `Lib\test` and
   `Lib\idlelib\idle_test`, which holds throw-away keys, and only when the mapped folder is a CPython install (`python.exe` and `Lib\os.py`).
   **The deny list cannot catch every secret format** (a service-account JSON, a key pasted into a `.txt`, an `.ovpn` profile, `secring.gpg`, ...):
   the safe practice is to map only toolchain installs, never a folder that also holds documents, projects or credentials. A hard-linked file is refused only when another of its names (found with
   `FindFirstFileNameW`) lies outside the mapped folder; links among files of the same toolchain are normal (Git for Windows has many). Inside the
   user profile only `AppData\Local\Programs\<tool>` and `.rustup\toolchains\<tool>` may be mapped, and no other profile (anything beside your profile
   under its parent folder) ever is. `exes` overrides must be plain relative paths (no `..`, quotes or shell metacharacters). The scan is bounded (400k
   entries) and refuses when it cannot finish.
3. Smoke test: `set ORRERY_WSB_E2E=1 && python -m pytest -p no:cacheprovider orrery/tests/test_exec_isolation_wsb_e2e.py -q -s`
   (prints the measured boot time; the first boot is typically 10-30 s and is paid once per batch).

### wsl
1. Download an Ubuntu WSL rootfs, record its SHA-256, then run `provision_wsl.ps1 -RootfsPath <file> -RootfsSha256 <hash> -InstallDir <dir>`.
   It imports a new distro (never touches an existing one), writes `/etc/wsl.conf` (`interop`, `appendWindowsPath`, `automount`,
   `mountFsTab` off, `generateResolvConf=false`), creates the non-sudo user `orrery`, installs bubblewrap and the toolchains, clears the
   interop / append-PATH / automount flags in the distro's registry entry and prints `wsl.runner_sha256` to pin in the config and the
   `.wslconfig` memory cap (below). No runner is installed in the distro: the host sends its own runner sources on every call. Ubuntu 24.04's `nodejs` is 18, so `ts` is
   reported unavailable until a newer Node is installed.
2. The backend re-verifies at every batch start and refuses if anything fails: the registry flags (host-side, not spoofable by the distro)
   have interop, append-PATH and automount cleared; the in-distro self-check (interop binfmt absent, no `/mnt/c` or drive mounts,
   `cmd.exe` not runnable, wsl.conf locked down, user is not root/sudo, bubblewrap works, bubblewrap accepts `--seccomp`/`--disable-userns`/`--size`,
   `socket(AF_VSOCK)` and `unshare(CLONE_NEWUSER)` fail under the job filter); the distro is WSL2, not the default and not a general-purpose
   name; `runner_sha256` (if pinned) equals the hash of the sources the host is about to send. One process at a time may use the distro
   (host lock, `wsl.lock_timeout_s`).
   Recommended `%UserProfile%\.wslconfig` (the cap is for the whole WSL2 utility VM, shared with your other distros): `[wsl2]` `memory=8GB`
   `processors=4` `swap=0`, then `wsl --shutdown`. Without it a job's memory pressure competes with the host.
3. Smoke test: `set ORRERY_WSL_E2E=1 && python -m pytest -p no:cacheprovider orrery/tests/test_exec_isolation_wsl_e2e.py -q -s`.

## How it works

* Windows Sandbox: the host holds a host-wide lock (file lock in `exchange_root`), checks that no other sandbox runs, creates a fresh
  exchange folder under the host temp root, writes the `.wsb` configuration (Networking, vGPU, audio/video input, printer and clipboard
  redirection disabled, protected client on, `MemoryInMB`, toolchains and the runner read-only, the exchange folder the only read-write
  mapping, a `LogonCommand` that starts `win_runner.py`) and starts it with `wsb start --config` (or `WindowsSandbox.exe`).
  **Default: a fresh VM for every job** (`trusted_input_batching: false`). A VM is reused for up to `max_batch_jobs` (default 25) jobs only when
  you set `trusted_input_batching: true`, which states that every job comes from trusted input (oracle / ground-truth runs). Never batch
  model- or policy-produced code: a job inside a reused VM runs as the VM's administrator and can tamper with later jobs. The VM is also
  replaced after any timeout, any job the guest flags as dirty, any invalid or unauthenticated result. The replacement boots in the
  background while the caller works. Nothing under the exchange folder is deleted while a VM may be running (job directories stay until
  the VM is stopped); the whole exchange is deleted only after the VM is confirmed stopped, with a deletion that never follows a link.
* Starting the runner: with the `wsb` CLI the runner is started as System with `wsb exec --id <id> -r System -c ...` (there is no
  LogonCommand; ExistingLogin would need `wsb connect`); with the legacy `WindowsSandbox.exe` a `LogonCommand` starts it as the sandbox logon
  user, an administrator that lacks the privilege to start processes as another user, so **the legacy driver is refused while `job_user` is on**
  (install `wsb.exe`, or set `windows_sandbox.job_user` to false knowingly: jobs then run as that administrator). Before it says ready the runner checks that no non-loopback address and no default route exist and refuses otherwise; the host
  checks the same report. `Networking` is spelled `Disable` in `.wsb` XML (legacy driver) and `Disabled` for the CLI
  (`windows_sandbox.cli_networking_value`, default `Disabled`); which spelling the installed `wsb` accepts is verified by the e2e test, and a
  wrong spelling that leaves a network visible fails closed through the runtime check.
* Result authentication: the host writes a random per-boot key to `exchange/boot.key` before boot; the runner reads and deletes it, proves
  possession in `ready.json` (HMAC of a per-boot nonce) and writes `result.mac = HMAC(key, job id + result.json bytes)` as the last file of
  every job. The host ignores `result.json` until `result.mac` exists and verifies it; a result written early, written for another job or
  signed with a different key is refused and the VM is replaced.
* A job is a directory `jobs/<random 128-bit>/` with `in.bundle` (work/home/tmp trees, tool use only) and `spec.json` (written last). The
  runner copies the input to `C:\sandbox` on the guest's own disk (never run inside the mapped folder), runs each step in a kill-on-close job
  object (active-process and memory ceilings), always kills the tree after a step, and publishes `out.bundle` and then `result.json`
  atomically. WSL jobs use the same engine; the request is one stdin stream and the reply one framed stdout stream (random nonce, lengths,
  SHA-256).
* Everything that comes back is parsed by `orrery/exec_isolation/wire.py` and `guest/bundle.py`: expected filenames only, links/junctions/
  non-regular files refused, size caps before reading and before base64 decoding, closed JSON schema (no extra keys, no duplicate keys, no
  NaN, bool is not int), skipped steps only after a failure, bundle names validated (relative, portable, no `..`, no drives, no reserved
  names, no case-fold duplicates, three allowed top-level directories) and written with exclusive creation into a staging directory that
  is swapped in with rollback. No path in a result is ever followed on the host.
* Tool-use state: `work/`, `home/` and `tmp/` of the host `Sandbox` root go in before each `run` call and the changed trees come back, so
  multi-call tasks see their earlier files. Script file paths are scrubbed to the shell name inside the guest, as natively.

## Threat model and residual risks

Trusted: the host, the repository code, the mapped toolchains' contents (they are read-only but readable by jobs), the runner.
Untrusted: the model's code, everything the guest returns, files it creates.

* The Hyper-V boundary (windows-sandbox) or, for wsl, the shared WSL2 utility VM and Linux kernel plus bubblewrap/user namespaces/seccomp are
  what stand between a job and the host. A kernel escape in WSL reaches the other distros' memory, not the Windows host; a Hyper-V
  escape would reach the host. WSL's NAT network is irrelevant inside `--unshare-net`.
* **Windows Sandbox guest user.** The runner itself runs as System (`wsb` CLI) or the sandbox logon administrator (legacy driver), but
  every job runs as a **fresh local standard user** created by the runner for that job (random name and password, `Users` group only,
  never Administrators): the runner denies that user the exchange folder (the runner source folder is a read-only mapping of repository code: it is readable and is NOT given an ACL entry, which would otherwise touch host files), grants it only `C:\sandbox` (modify), starts the job
  under its token inside the kill-on-close job object, and afterwards kills its processes, deletes the scheduled tasks created meanwhile,
  revokes the ACL entries and deletes the account. The runner does all exchange I/O itself, so a job cannot read the per-boot key (it is
  in System memory), cannot write `result.json`/`result.mac`, and cannot reach other jobs. Before saying ready the runner creates a test
  user and PROVES the confinement as that user: creating a file in the exchange folder and in its `jobs` folder
  must each fail with ACCESS_DENIED, as must reading, opening for write, renaming and deleting a host-created file in it (mapped-folder ACLs may not be
  enforced, so nothing is assumed; the probes run in a child process under the job's own token, the path a job takes, and open files and directories with backup semantics, so a read-only file reads as `error:readonly` and "a directory is not a file" is no denial), `whoami /groups` must show no
  administrator or high-integrity token, and the mapped `python -I -B -S -c 1` must start (toolchain readable, desktop usable); otherwise it refuses to
  start. Each job user also gets an NTFS disk quota of 2 GiB on the guest's system volume (`fsutil quota`); the job user is also made the OWNER of every file under `C:\sandbox` after the inputs are written (`icacls /setowner /T` without `/C`, before the first step; icacls exits 0 even when files failed, so its failure count is parsed and the owner of every entry is read back with `GetNamedSecurityInfo`, and any difference refuses the job), because NTFS charges quota to the file owner and the inputs are written by System; the work folder also gets an OWNER RIGHTS entry (modify) so that the owner of a file cannot use the implicit owner rights to rewrite its DACL. A job can still set an explicit protected DACL on a file it creates; that is not prevented. If it denies the runner, the runner's cleanup or its tree walk fails, which is a `NotQuiet` result or an over-quota result, so the sample is untrusted (fail-closed, never trusted). Both UNVERIFIED until the e2e run. A previous job's files that cannot be removed make the next sample untrusted, not an abort. If the quota cannot be set the job is
  refused. The job process inherits only its three standard handles (a handle list), nothing else the runner holds open. After the last step the
  user's account is disabled (`UF_ACCOUNTDISABLE`) and the runner's copy of its token closed, then its tasks are deleted and its processes are killed
  in a loop BEFORE the work tree is read back. The runner records every process with its owner SID and its creation time (from
  `NtQuerySystemInformation`, which needs no process handle) before the user exists; each pass lists the tasks (the scheduler's list AND the files under
  `System32\Tasks`, which also shows a task the scheduler hides; a directory listing needs no read access to them), deletes the new ones, enumerates the processes
  (after the deletion), kills the user's processes (on every pass, seen or not), lists the tasks once more and enumerates the processes a last time. A pass is
  quiet only when it found no new task, had no task or kill error and no process: a process owned by the job user is alive, so is one whose owner cannot be read
  (fail closed), and so is a baseline pid whose owner is now the job user or differs from before. A baseline pid is exempt only while its creation time is
  unchanged (a reused pid is a new process); an unreadable owner is exempt only when SeDebugPrivilege is held; only a process that has really exited is ignored.
  The runner enables `SeDebugPrivilege` only while it lists processes (and switches it off again) so that owners can be read, and writes whether it got it to `runner.log` in the exchange folder
  (`debug_privilege=True|False`). The process list raises rather than truncate. At the end of each step the job object is terminated and its active-process count must be 0 before
  the handle is closed (otherwise the VM is marked dirty). Listing `System32\Tasks` needs the runner to be System or an administrator (it is in both drivers); where it cannot, the sample fails as not quiet. Samples whose guest data cannot be stored on the host (a path too long for the host, a name that collides with an NTFS 8.3 alias; names containing `~<digit>` are refused) fail as untrusted samples; a `timeout_s` below the backend's own floor is a timeout, never a run abort. Host reads of guest files open the handle with `FILE_FLAG_OPEN_REPARSE_POINT` and check the handle, not a path. Toolchain folders may not lie inside the repository, temp or exchange folder, package-manager configs (`.npmrc`, `npmrc`, `pip.ini`, `pip.conf`) are scanned whole for tokens and `user:password@` URLs. Without an isolation backend the multilang eval no longer probes host compilers unless `--allow-unsandboxed-exec` is given. A scheduled task that appears during a job is recorded as the fatal problem `new-task` (it is still deleted) and the sample comes back not quiet and is counted. Availability risk: if Windows itself writes to `System32\Tasks` while a job runs, ordinary samples will come back not quiet; the e2e run must measure how often that happens before this is relied on. The loop is bounded; if it never goes quiet, or a task listing, deletion, kill or the account disable fails, no tree is returned and that
  sample fails as untrusted (`untrusted_result`), the VM is replaced and the eval goes on. The number of such samples is counted per run
  (`WsbSession.summary()["not_quiet_samples"]`) and logged as a warning when the session closes; it never aborts the run. Not done: accounting
  through a persistent Windows job object (each step has its own job object, closed with the step), so the process list is the only evidence. Any later failure refuses the job. With `trusted_input_batching` each job leaves one deny entry (for its deleted
  user) on the exchange folder, so `max_batch_jobs` is capped at 200. There is no fallback to running as the runner: `windows_sandbox.job_user` (default true) can be switched off for debugging only and
  the host refuses a runner that does not report an active job user while it is on. The job token is an INTERACTIVE logon (`LOGON32_LOGON_INTERACTIVE`), so it carries the INTERACTIVE SID: a COM server registered `RunAs=Interactive User` could be activated for it. Switching to a batch logon (`LOGON32_LOGON_BATCH`) needs `SeBatchLogonRight` granted to the account (Users do not hold it by default) and could not be proven safe without a guest run, so it was not done; the preflight (`python -I -B -S -c 1` as the user) would refuse to start if it broke. UNVERIFIED until the e2e run: ACLs on the mapped
  (shared) folders, `LogonUser` interactive logon in the sandbox, `CreateProcessAsUser` from the runner, readability of the read-only
  toolchain mappings by that user.
  The remaining exposures are the hypervisor boundary and kernel bugs reachable by a standard user. Default is still one fresh VM per job;
  `trusted_input_batching` is for oracle runs only.
* Disk: the exchange folder lives on the host (`exchange_root`, default the temp dir). A job no longer writes there (job user), the
  runner's own output is bounded by the bundle limits, and the host refuses to start a job when the exchange volume has less than
  `min_free_mb` (default 2048) free. It also checks the volume that holds the Windows Sandbox's own disk, taken to be the one with `%ProgramData%`
  (UNVERIFIED: the differencing disk is documented under `ProgramData\Microsoft\Windows\Containers`; no VM was available to confirm it). When that folder cannot be found, a warning is logged once per session and only the exchange volume is checked. For hostile or large workloads put `exchange_root` on a dedicated volume or VHD so a full disk cannot
  affect the host system volume.
* Network-off is checked at runtime in a locale independent way (PowerShell JSON: `Get-NetIPAddress` for IPv4 and IPv6 and the two default
  routes); IPv6-only networks, non-English Windows and unparseable output all count as "not isolated". The CLI driver spells every "off"
  element with one verified spelling (`cli_disable_value`, default `Disabled`; Networking has `cli_networking_value`; any element can be
  overridden in `cli_element_values`); the legacy `.wsb` file uses `Disable`.
* "VM stopped" (legacy `WindowsSandbox.exe`) is a heuristic: no Windows Sandbox host process (including `vmmemWindowsSandbox`), no
  Sandbox compute system in `hcsdiag list` (when that tool exists), and a 3 s quiet grace period. With the `wsb` CLI the answer comes from
  `wsb list --raw` (JSON, running states only; any other output counts every listed id as running). An unclear `wsb start` stops only the
  sandboxes that appeared since just before it (one the owner opened by hand is never stopped; the start is refused and reported), otherwise
  the session is marked stuck. `hcsdiag list` needs elevation: run unelevated it exits 27 and is then treated as NO information (the process
  table and the grace period decide), never as "a sandbox is running".
* A completion token can still be printed by the program itself (it is part of the source it runs); isolation does not change that.
* Exchange folder: the host parses guest-controlled bytes (see above). A parser bug is the remaining exposure; the parsers are small, strict
  and covered by hostile-input tests, but they run in the host Python process. Deleting guest-writable trees is only done after the VM is
  confirmed stopped, and never follows a link; if a deletion cannot finish, the tree is left in place.
* WSL jobs: bubblewrap runs with `--unshare-all --disable-userns`, a seccomp filter passed with `--seccomp` (only AF_UNIX/AF_INET/AF_INET6
  sockets, so no `AF_VSOCK` to the Hyper-V host or other VMs; no `clone`/`unshare` with `CLONE_NEWUSER`; `clone3` answers ENOSYS; foreign
  syscall ABIs are denied; also denied with EPERM/ENOSYS: io_uring (its IORING_OP_SOCKET makes AF_VSOCK sockets in-kernel and never passes socket()),
  setns, bpf, perf_event_open, userfaultfd, keyrings, kexec, module loading, handle syscalls, the whole mount family, ptrace, process_vm_*, iopl/ioperm,
  quotactl, swap, reboot, acct, lookup_dcookie, and `socketpair` outside AF_UNIX/AF_INET/AF_INET6; everything else stays allowed on purpose, an
  allowlist would break the toolchains) and a refusal at batch start if the installed bubblewrap does not understand those flags or the probes fail.
  The runner itself (outside bubblewrap) is the unprivileged `orrery` user and keeps its own sockets; the filter applies to jobs only.
  Provisioning also writes `2` to `/proc/sys/kernel/io_uring_disabled` at every distro start (the `[boot]` command; procps is not installed) and
  the self-check reports it. That setting belongs to the shared WSL2 kernel: it applies to EVERY WSL2 distro on the machine until `wsl --shutdown`.
  Also denied: modify_ldt, syslog, uselib, pidfd_getfd, process_madvise, quotactl_fd, fanotify_init, kcmp.
* Shared CPU/RAM/disk: `/tmp` and `/dev/shm` inside a job are tmpfs limited to 64 MiB each, and the job tree (`/sandbox`) is its own
  tmpfs capped by the KERNEL at 256 MiB (`size=`, the `max_tree_mb` rlimit) and 65,536 files (`nr_inodes=`). The runner is not root and has
  no sudo, so it makes a private user + mount namespace for itself (`unshare(CLONE_NEWUSER | CLONE_NEWNS)`, its uid and gid mapped to
  themselves, the same kernel facility bwrap's own sized tmpfs needs) and mounts that tmpfs over the job directory under
  `/var/tmp/orrery-jobs` before the inputs are written; the mount exists only in that namespace and vanishes with the runner on every exit
  path. A write past the size, or a file past the inode cap, fails with ENOSPC inside the job whatever it does with names, renames, parents,
  hard links or files it unlinked while keeping them open, so nothing is walked to enforce it. Over quota (the step's `truncated` flag and an
  `[orrery] job filesystem full ... over quota` line in its stderr, with the filesystem's own byte and file counts) means the filesystem had
  no free block or no free inode at a 50 ms poll or at the end of the step, and the job's session is killed at once; a job that hits ENOSPC
  and frees the space again between two polls is not reported (it never held more than the cap). A job filesystem that cannot be mounted
  refuses the job (`QuotaUnavailable`); one that stays mounted after the job marks the result dirty. The self-check runs every probe in that
  same namespace and adds two: `job_quota` (a job in a 1 MiB, 64-file filesystem must get ENOSPC for a 4 MiB write and for a flood of empty
  files) and `read_only_root`. The second exists because bwrap's own root, its `/dev` and the `/usr/lib/wsl` mask are tmpfs mounts with
  no size cap that the job's uid owns (bubblewrap 0.9.0 source): they are made read-only with `--remount-ro` after every other mount (not
  recursive, so `/dev/shm`, `/dev/pts` and `/sandbox` keep their own flags), leaving the capped job filesystem and the sized `/tmp` and
  `/dev/shm` as the only places a job can write. The job tree is RAM of the shared WSL2 VM, bounded by its cap. `memfd_create`, `memfd_secret` and SysV `shmget` are denied by the seccomp filter (anonymous or shared RAM that is not charged to the job filesystem); no provisioned runtime is known to need them, which only the e2e run can confirm. The job parent is created `0700` and an existing one is refused unless it is a real directory owned by the runner and not writable by group or other; job roots older than 30 minutes (a crashed runner) are removed at the start of the next job. A new WSL session restarts the distro before its first verification (inside `verify()`, after the host lock is taken and after every identity check: dedicated name, non-default, WSL2, registry flags and runner hash; a refused distro is never terminated, and neither is one at close unless the last verification passed those checks), and a terminate that fails at close is recorded (`close_errors`) and logged; a restart that was owed but skipped at close because the last verification did not pass the identity checks is logged too. The tool-use `write_file` refuses names the bundle would refuse (`~<digit>`, device names, trailing dot or space, `<>"|?*:`); a file such a name left in the tree anyway fails that sample as untrusted, it does not abort the run; these calls are counted (`untrusted_tooluse_samples` in the session summary, a warning at close). wsl rlimits (CPU, AS, NPROC, FSIZE, NOFILE) are per process, not a cgroup, so a fork storm of many small processes is bounded by
  NPROC and the wall-clock kill, not by memory accounting. Memory pressure on the WSL2 utility VM is bounded only by the `.wslconfig` cap above
  (a host setting you must apply; the provisioning script prints it).
* WSL mounts the Windows driver store at `/usr/lib/wsl` regardless of automount; the runner masks it with a tmpfs inside every job and the
  self-check ignores that path. The runner process, outside bubblewrap, runs as the unprivileged `orrery` user in a distro that has network
  access (jobs do not). Whether WSL2 honours the registry flags and `wsl.conf` options (interop, append-PATH, automount) is **unverified**:
  the host refuses unless the registry flags are cleared and the in-distro self-check passes, and the e2e module checks behaviour.
* Leftover files in the job directory that a job made unreadable are made owner-accessible and deleted; if they still cannot be deleted the result is
  marked dirty and the distro is terminated and re-verified before the next job.
* Legacy `WindowsSandbox.exe` mode cannot list other instances; "VM stopped" is decided from the host process table (Windows Sandbox
  processes), never from the launcher exiting, and an unreadable process table counts as "still running". A pre-opened Sandbox window is not
  detected earlier than the runner handshake.
* **AF_HYPERV (hvsocket) to host services** is a residual exposure of the Windows Sandbox guest: the guest keeps its Hyper-V integration
  channels (and any hvsocket service the host registers), which no `.wsb` setting turns off. It is not network traffic, so the network-off
  check does not see it; the job user cannot reach the exchange folder or other jobs' data, but a job can open hvsocket connections to host services
  that accept them.
* A stuck VM (cannot be confirmed stopped) keeps the host lock and the exchange folder and blocks further starts until the process exits.
* A hostile sample that overruns its wall budget is a timed-out sample (the VM or distro is replaced), not an aborted eval.

## Differences from native ground truth (windows-sandbox)

Same binaries (mapped from the host) and the same layout (`C:\sandbox\{work,home,tmp}`; Git Bash sees `/c/sandbox/work`), but:
* All families: files are re-created in the VM on every call, so modification times, creation times and inode numbers change; links and hard
  links are not transferred; the executable bit is not meaningful on NTFS (as natively). Timeouts end `min(2 s, 25 %)` earlier than requested
  because transfer and teardown must fit the host's wall budget. Output over the caps is cut inside the guest (flagged `truncated`).
* `env_query`, tasks printing machine facts (`whoami`, `hostname`, `systeminfo`, `uname -a`, `$env:COMPUTERNAME`, OS build): the guest
  is a different Windows instance (account `WDAGUtilityAccount`, 24H2+ guest image). Environment values the task sets itself are identical.
* `build_run`: `cxx` uses the mapped mingw `g++`, `csharp` uses the guest's own .NET Framework `csc.exe`; compiler messages can differ if the
  guest build differs from the host's.
* `missing_tool` (`hide`): the guest builds a copy of the PATH directory without the tool (cached for the VM's life), as natively; for `pwsh`
  `hide` has no effect, as natively. `git_query`, `dup_cleanup`, `config_edit`, `file_search`, `csv_sum`, `json_query`, `log_agg`,
  `text_transform`, `delete_tmp`: no known difference beyond the above (e2e compares each family's canonical solution against the natively
  generated expectation).
* Error text that names a toolchain location shows `C:\toolchains\<name>\...` instead of the host's install path (the native run rewrites host
  prefixes to `/opt/toolchain`).
* `scripts > 30000` characters for `pwsh` are refused (as natively, but as a backend refusal rather than a tool error).

## Differences (wsl)

Only bash and the Linux-capable languages. Paths are `/sandbox/...` (not `/c/sandbox/...`), GNU coreutils/bash versions differ from Git Bash,
line endings and executable bits are POSIX, tools such as `jq`/`rg` follow what the distro installs, `cxx` is the distro `g++`. Any task that
needs `cmd`, Windows PowerShell semantics, `csharp`/MSVC or the languages `ps1`/`cs` is refused ("needs windows-sandbox"). The wsl e2e module
reports bash tasks that differ from the native expectation instead of hiding them.

## Not verified on the authoring host

No Windows Sandbox or the `orrery-exec` distro existed when this was written (feature enabled, host not yet rebooted), so the following were
written from documentation and fake-layer tests only and need the e2e runs: `wsb exec --id <id> -r System -c ...` (runner start as System; the
runner reaching ready); the `Networking` spelling the CLI accepts (`Disabled` vs `Disable`); whether WSL2 honours the registry flags and
`wsl.conf` settings; that the installed bubblewrap supports `--seccomp`, `--disable-userns` and `--size` (the batch refuses otherwise); the
real `AF_VSOCK` and `unshare -U` denial; the per-job user machinery as a whole (`LogonUser`, `CreateProcessAsUser`, the ACL entries on the
mapped folders and the preflight probes, `fsutil quota enforce/modify` for a local account, `CreateProcessAsUserW` under a handle list, the
mapped python starting under that user's token and desktop); that WSL2 honours `command=/bin/sh -c '...'` in `[boot]`; the Windows Sandbox process names used to confirm a legacy stop; that `route print`/`ipconfig` parse
as the network check expects in the guest; the exact `wsb start/list/stop` output and the `wsb list --raw` JSON shape (an id is any GUID in
the text) and whether `--config` takes XML text or a file path (`cli_config_mode`); `<VGpu>` and the other `.wsb` element names; offline
`dotnet restore` in the VM; the msys/Git Bash path behaviour in the guest; bubblewrap under WSL2's kernel; `/proc/mounts` contents used by
the WSL self-check. Unit tests: `orrery/tests/test_exec_isolation_*.py` (fake layers only; no VM, no WSL, no model code).
