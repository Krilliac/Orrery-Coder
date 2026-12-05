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
_IPV4 = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")


def network_problems(route_text: str | None, ipconfig_text: str | None) -> list[str]:
    """Why the VM does not look network-isolated. Empty list = no non-loopback address and no default route.
    Fail-closed: missing output or unparsable content is itself a problem."""
    problems: list[str] = []
    if route_text is None or ipconfig_text is None:
        return ["network state could not be read"]
    for line in route_text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "0.0.0.0" and parts[1] == "0.0.0.0" and parts[2] != "0.0.0.0":
            problems.append("default route present")
            break
    for line in ipconfig_text.splitlines():
        lowered = line.lower()
        if "address" not in lowered or ":" not in line or "mac" in lowered or "physical" in lowered:
            continue
        match = _IPV4.search(line.split(":", 1)[1])
        if not match:
            if re.search(r"[0-9a-f]{1,4}:[0-9a-f:]+", line.split(":", 1)[1].strip(), re.I) and "ipv6" in lowered                     and not line.split(":", 1)[1].strip().lower().startswith(("::1", "fe80")):
                problems.append("non-loopback ipv6 address")
            continue
        first, second = int(match.group(1)), int(match.group(2))
        if first != 127 and not (first == 169 and second == 254):
            problems.append("non-loopback ipv4 address")
    if not route_text.strip() and not ipconfig_text.strip():
        problems.append("network state output was empty")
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
        result, out_bundle = jobcore.run_job(spec, in_bundle, sandbox_root, executor, sep="\\", pathsep=";", tokens=tokens,
                                             passthrough_env=passthrough, mirror=mirror)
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
                or not os.path.isfile(os.path.join(path, "spec.json")) or os.path.exists(os.path.join(path, "result.json"))):
            continue
        found.append(path)
    return found
