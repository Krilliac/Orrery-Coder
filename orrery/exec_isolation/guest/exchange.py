"""Exchange-folder protocol of the Windows guest runner (stdlib only, platform independent so the unit tests can drive it
with a scripted executor). See ``win_runner.py`` for the file layout."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time

try:
    from . import jobcore
except ImportError:  # run as a top-level script inside the guest
    import jobcore  # type: ignore[no-redef]

MAX_SPEC_BYTES = 1 << 20
MAX_BUNDLE_BYTES = 48 << 20
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
KEY_BYTES = 32


def result_mac(key: bytes, job: str, raw_result: bytes) -> bytes:
    """HMAC-SHA256 that binds a result file to its job id. The runner writes it to ``result.mac`` AFTER ``result.json``;
    the host accepts a result only when this marker verifies (a job that cannot read the per-boot key cannot forge it)."""
    return hmac.new(key, b"orrery-result\0" + job.encode("ascii") + b"\0" + raw_result, hashlib.sha256).digest()


def ready_proof(key: bytes, nonce: str) -> str:
    return hmac.new(key, b"orrery-ready\0" + nonce.encode("ascii"), hashlib.sha256).hexdigest()


def take_key(path: str) -> bytes | None:
    """Read the per-boot key the host left at ``path`` and delete the file. None when absent or malformed."""
    data = read_capped(path, KEY_BYTES + 1)
    try:
        os.unlink(path)
    except OSError:
        return None
    return data if data is not None and len(data) == KEY_BYTES else None


# ---- network-off check -------------------------------------------------------------------------------------------
# Locale independent: the guest asks PowerShell for JSON (Get-NetIPAddress for IPv4 and IPv6, Get-NetRoute for the two default
# routes). No text of a localized `ipconfig` / `route print` is ever parsed. Anything empty, failed or unparseable is a problem.
ADDRESS_COMMAND = ("Get-NetIPAddress -AddressFamily IPv4,IPv6 -ErrorAction Stop | Select-Object IPAddress | "
                   "ConvertTo-Json -Compress")
ROUTE_COMMAND = ("Get-NetRoute -ErrorAction Stop | Where-Object { $_.DestinationPrefix -in '0.0.0.0/0','::/0' } | "
                 "Select-Object DestinationPrefix,NextHop | ConvertTo-Json -Compress")


def _json_items(text: str) -> list | None:
    text = text.strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else None


def network_problems(addresses_json: str | None, routes_json: str | None) -> list[str]:
    """Why the VM does not look network-isolated. Empty list = only loopback / link-local addresses and no IPv4 or IPv6 default
    route. Fail-closed: missing, empty-address or unparseable output is itself a problem."""
    import ipaddress
    problems: list[str] = []
    if addresses_json is None or routes_json is None:
        return ["network state could not be read"]
    addresses = _json_items(addresses_json)
    routes = _json_items(routes_json)
    if addresses is None or routes is None or not all(isinstance(item, dict) for item in addresses + routes):
        return ["network state could not be parsed"]
    if not addresses:
        problems.append("no addresses reported (not even loopback)")
    for item in addresses:
        text = item.get("IPAddress")
        try:
            ip = ipaddress.ip_address(str(text).split("%", 1)[0])
        except ValueError:
            problems.append("unparseable address")
            continue
        if not (ip.is_loopback or ip.is_link_local):
            problems.append("non-loopback ipv6 address" if ip.version == 6 else "non-loopback ipv4 address")
    if routes:
        problems.append("default route present")
    return sorted(set(problems))


def read_capped(path: str, limit: int) -> bytes | None:
    try:
        with open(path, "rb") as handle:
            data = handle.read(limit + 1)
    except OSError:
        return None
    return data if len(data) <= limit else None


def atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


def process_job(job_dir: str, executor, *, sandbox_root: str, tokens: dict[str, str], passthrough: dict[str, str],
                mirror=None, snapshot=None, settle_s: float = 0.2, key: bytes | None = None) -> None:
    """Run the job in ``job_dir`` and publish ``out.bundle`` (if any), then ``result.json`` and last ``result.mac``."""
    job = os.path.basename(job_dir)
    out_bundle = None
    try:
        raw = read_capped(os.path.join(job_dir, "spec.json"), MAX_SPEC_BYTES)
        spec = json.loads(raw) if raw else None
        if not isinstance(spec, dict) or spec.get("job") != job:
            raise jobcore.SpecError("spec does not match job directory")
        bundle_path = os.path.join(job_dir, "in.bundle")
        in_bundle = None
        if os.path.exists(bundle_path):
            in_bundle = read_capped(bundle_path, MAX_BUNDLE_BYTES)
            if in_bundle is None:
                raise jobcore.SpecError("input bundle too large")
        before = snapshot() if snapshot else {}
        prepared = False
        try:
            if hasattr(executor, "prepare"):
                executor.prepare()  # e.g. create the per-job unprivileged user; a failure here refuses the job
                prepared = True
            result, out_bundle = jobcore.run_job(spec, in_bundle, sandbox_root, executor, sep="\\", pathsep=";", tokens=tokens,
                                                 passthrough_env=passthrough, mirror=mirror,
                                                 after_steps=getattr(executor, "quiesce", None))
        finally:
            if prepared:
                executor.finish()  # kills the user's processes, deletes its tasks and the account (adds to executor.dirty on failure)
        reasons = list(getattr(executor, "dirty", []))
        if hasattr(executor, "dirty"):
            executor.dirty.clear()
        if snapshot:
            time.sleep(settle_s)
            extra = [name for pid, name in snapshot().items() if pid not in before]
            if extra:
                reasons.append("leftover-process:" + ",".join(sorted(set(extra)))[:80])
        result["dirty_reasons"] = sorted(set(reasons))[:8]
        result["dirty"] = bool(reasons)
    except jobcore.NotQuiet:  # the host fails this sample as untrusted and replaces the VM
        result, out_bundle = jobcore.error_result(job, jobcore.NOT_QUIET), None
    except Exception as exc:  # the host treats an error result as a dirty VM
        result, out_bundle = jobcore.error_result(job, type(exc).__name__), None
    if out_bundle is not None:
        atomic_write(os.path.join(job_dir, "out.bundle"), out_bundle)
    raw_result = json.dumps(result).encode("utf-8")
    atomic_write(os.path.join(job_dir, "result.json"), raw_result)
    if key is not None:  # completion marker, last: the host ignores result.json until it verifies
        atomic_write(os.path.join(job_dir, "result.mac"), result_mac(key, job, raw_result))


def pending_jobs(jobs_dir: str, done: set[str]) -> list[str]:
    """Job directories that carry spec.json but no result.json yet (and were not handled by this runner)."""
    try:
        names = sorted(os.listdir(jobs_dir))
    except OSError:
        return []
    found = []
    for name in names:
        path = os.path.join(jobs_dir, name)
        if (name in done or not JOB_ID.match(name) or os.path.islink(path) or not os.path.isdir(path)
                or not os.path.isfile(os.path.join(path, "spec.json"))):  # a result file written by a job never hides a job
            continue
        found.append(path)
    return found
