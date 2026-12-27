"""Date evidence and the date gate.

Only evidence with ``provable_upper_bound=True`` counts: the timestamp of a snapshot or commit that contains
this exact content, so the content existed by then. Dates written inside the file are never evidence.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Protocol

from .framework import DateEvidence, Gate, GateResult, Row, RunContext

_GIT_ENV_STRIP = frozenset({
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR",
    "GIT_SUPER_PREFIX", "GIT_PREFIX",
})


def clean_git_env() -> dict[str, str]:
    """Environment for read-only ``git -C <repo>`` calls: strips repo-override variables so an enclosing
    git hook or worktree wrapper cannot redirect ``-C`` to another repository, and disables terminal prompts."""
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


class DateProvider(Protocol):
    name: str

    def evidence(self, row: Row) -> list[DateEvidence]: ...


def parse_timestamp(value: Any) -> Optional[datetime]:
    """Epoch seconds or milliseconds (detected by magnitude), or an ISO-8601 string -> aware UTC datetime."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if v != v or v <= 0:
            return None
        if v >= 1e11:  # 1e11 s is year ~5138; 1e11 ms is 1973: ms timestamps of any real file exceed it
            v /= 1000.0
        try:
            return datetime.fromtimestamp(v, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if s.isdigit():
            return parse_timestamp(int(s))
        try:
            d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    return None


class UltraDataFileTimestampProvider:
    """``source_meta.file_meta.file_timestamp`` (GitHub-metadata grade). Reads ``row.upstream['file_timestamp']``."""
    name = "ultradata.file_timestamp"

    def evidence(self, row: Row) -> list[DateEvidence]:
        d = parse_timestamp(row.upstream.get("file_timestamp"))
        return [DateEvidence("file_timestamp", d, True, self.name)] if d else []


class StackV3FileTimestampProvider:
    """Per-file timestamp of a Stack v3 record. Reads ``row.upstream['file_timestamp']`` set by the adapter. Same
    GitHub-metadata grade as the UltraData one (its reliability on the real data is still to be verified)."""
    name = "stackv3.file_timestamp"

    def evidence(self, row: Row) -> list[DateEvidence]:
        d = parse_timestamp(row.upstream.get("file_timestamp"))
        return [DateEvidence("file_timestamp", d, True, self.name)] if d else []


class GitCommitDateProvider:
    """Committer date of the pinned commit; reads ``row.upstream['commit_date']`` set by the adapter."""
    name = "git.commit_date"

    def evidence(self, row: Row) -> list[DateEvidence]:
        d = parse_timestamp(row.upstream.get("commit_date"))
        return [DateEvidence("commit_date", d, True, self.name)] if d else []


class _LookupProvider:
    """Interface providers that need data this lane cannot fetch. With no ``lookup`` they yield nothing."""
    name = "lookup"
    provable = True
    kind = "lookup"

    def __init__(self, lookup: Optional[Callable[[Row], Optional[datetime]]] = None):
        self.lookup = lookup

    @property
    def available(self) -> bool:
        return self.lookup is not None

    def evidence(self, row: Row) -> list[DateEvidence]:
        if self.lookup is None:
            return []
        d = parse_timestamp(self.lookup(row))
        return [DateEvidence(self.kind, d, self.provable, self.name)] if d else []


class StackV2MetaProvider(_LookupProvider):
    """the-stack-v2 by ``blob_id``: committer/revision date. Blocked until the-stack-v2 terms are accepted."""
    name, kind = "stackv2.committer_date", "stackv2_committer_date"


class StackV1MembershipProvider(_LookupProvider):
    """Blob present in The Stack v1 (``hexsha``): existed by the v1 snapshot date."""
    name, kind = "stackv1.membership", "stackv1_membership"


class MetadataJoiner(_LookupProvider):
    """RefineCode meta / sha1_git -> Stack v2 join for sources with no repo or date column."""
    name, kind = "metadata.join", "metadata_join"


class GhArchiveRepoCreatedProvider(_LookupProvider):
    """Offline GH Archive index: repo creation proves existence of the repo only (a lower bound): tag, no pass."""
    name, kind = "gharchive.repo_created", "repo_created"
    provable = False


def load_gharchive_repo_created_index(
    index_path: Path,
    *,
    allowed_root: Optional[Path] = None,
    expected_version: str | int | None = None,
    expected_dataset_id: str | None = None,
    max_bytes: int = 16 * 1024 * 1024,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Load an approved offline local JSON or TSV GH Archive repo-created lookup index.

    Returns ``(repo_to_timestamp_str, index_meta)``. Rejects symlinks/reparse points and oversized files.
    """
    p = Path(index_path)
    if "\x00" in str(p):
        raise ValueError(f"NUL byte in GH Archive index path: {p!r}")
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
    root_real = os.path.realpath(str(allowed_root) if allowed_root is not None else os.path.dirname(os.path.abspath(str(p))))
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    cand_abs = os.path.abspath(str(p))
    if os.path.normcase(cand_abs) != os.path.normcase(root_real) and not os.path.normcase(cand_abs).startswith(os.path.normcase(root_pfx)):
        raise ValueError(f"GH Archive index escapes allowed_root {root_real}: {p}")
    rel = os.path.relpath(cand_abs, root_real)
    cur = root_real
    if rel not in ("", "."):
        for part in Path(rel).parts:
            if part == "..":
                raise ValueError(f"GH Archive index traverses outside {root_real}: {p}")
            cur = os.path.join(cur, part)
            if os.path.lexists(cur):
                st_c = os.lstat(cur)
                if stat.S_ISLNK(st_c.st_mode) or (int(getattr(st_c, "st_file_attributes", 0) or 0) & reparse_flag):
                    raise ValueError(f"Refusing symlink or reparse point in GH Archive index path: {cur}")
    idx_real = os.path.realpath(cand_abs)
    if (idx_real != root_real and not idx_real.startswith(root_pfx)) or not os.path.normcase(idx_real).startswith(os.path.normcase(root_pfx)):
        raise ValueError(f"GH Archive index resolves outside allowed_root {root_real}: {p}")
    st_l = os.lstat(idx_real)
    if stat.S_ISLNK(st_l.st_mode) or (int(getattr(st_l, "st_file_attributes", 0) or 0) & reparse_flag):
        raise ValueError(f"Refusing symlink or reparse point for GH Archive index: {p}")
    if not stat.S_ISREG(st_l.st_mode):
        raise ValueError(f"GH Archive index must be a regular file: {p}")
    if int(st_l.st_size) > max_bytes:
        raise ValueError(f"GH Archive index ({st_l.st_size} bytes) exceeds cap ({max_bytes})")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(idx_real, flags)
    try:
        st_f = os.fstat(fd)
        if not stat.S_ISREG(st_f.st_mode) or (st_f.st_dev, st_f.st_ino, st_f.st_size) != (
            st_l.st_dev, st_l.st_ino, st_l.st_size
        ):
            raise ValueError(f"GH Archive index changed during open: {p}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(max_bytes + 1)
    finally:
        os.close(fd)
    if len(raw) > max_bytes:
        raise ValueError(f"GH Archive index exceeds cap ({max_bytes}): {p}")

    text = raw.decode("utf-8")
    mapping: dict[str, str] = {}
    version: Any = None
    dataset_id: Any = None
    if p.suffix.lower() == ".json":
        doc = json.loads(text)
        if not isinstance(doc, dict):
            raise ValueError("GH Archive JSON index must be an object")
        version = doc.get("version")
        dataset_id = doc.get("dataset_id")
        repos_obj = doc.get("repos")
        if not isinstance(repos_obj, dict):
            raise ValueError("GH Archive JSON index missing 'repos' object")
        for repo_key, ts_val in repos_obj.items():
            if isinstance(repo_key, str) and repo_key.strip() and ts_val is not None:
                mapping[repo_key.strip().lower()] = str(ts_val).strip()
    elif p.suffix.lower() == ".tsv":
        for line_no, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                meta_part = stripped[1:].strip()
                if meta_part.startswith("version="):
                    version = meta_part.split("=", 1)[1].strip()
                elif meta_part.startswith("dataset_id="):
                    dataset_id = meta_part.split("=", 1)[1].strip()
                continue
            parts = stripped.split("\t")
            if len(parts) < 2:
                raise ValueError(f"Malformed TSV line {line_no} in GH Archive index: expected repo<TAB>timestamp")
            repo_key, ts_val = parts[0].strip().lower(), parts[1].strip()
            if repo_key and ts_val:
                mapping[repo_key] = ts_val
    else:
        raise ValueError(f"Unsupported GH Archive index format {p.suffix!r}; expected .json or .tsv")

    if expected_version is not None and (version is None or str(version) != str(expected_version)):
        raise ValueError(
            f"GH Archive index version mismatch: expected {expected_version!r}, got {version!r}"
        )
    if expected_dataset_id is not None and dataset_id != expected_dataset_id:
        raise ValueError(
            f"GH Archive index dataset_id mismatch: expected {expected_dataset_id!r}, got {dataset_id!r}"
        )
    meta = {
        "index_format": p.suffix.lower().lstrip("."),
        "version": version,
        "dataset_id": dataset_id,
        "repo_count": len(mapping),
    }
    return mapping, meta


def build_default_date_resolver(
    providers: Iterable[Any] = (),
    *,
    gharchive_index_path: Optional[Path] = None,
    gharchive_allowed_root: Optional[Path] = None,
    gharchive_expected_version: str | int | None = None,
    gharchive_expected_dataset_id: str | None = None,
) -> tuple["DateResolver", dict[str, Any]]:
    """Compose ``DateResolver`` with optional offline ``GhArchiveRepoCreatedProvider`` lower-bound evidence.

    Because ``GhArchiveRepoCreatedProvider.provable`` is ``False``, adding it enriches ``collect()`` audit
    metadata without altering ``bucket_window()`` or ``bucket()`` admission decisions.
    """
    composed = list(providers)
    meta: dict[str, Any] = {
        "gharchive_enabled": False,
        "gharchive_index": None,
        "gharchive_hits": 0,
        "gharchive_misses": 0,
        "gharchive_unparseable": 0,
    }
    if gharchive_index_path is not None:
        index_map, idx_meta = load_gharchive_repo_created_index(
            Path(gharchive_index_path),
            allowed_root=gharchive_allowed_root,
            expected_version=gharchive_expected_version,
            expected_dataset_id=gharchive_expected_dataset_id,
        )

        def _lookup(row: Row) -> Optional[datetime]:
            repo_raw = getattr(row, "repo", None) or (row.upstream.get("repo") if isinstance(row.upstream, dict) else None)
            if not isinstance(repo_raw, str) or not repo_raw.strip():
                meta["gharchive_misses"] += 1
                return None
            raw_ts = index_map.get(repo_raw.strip().lower())
            if raw_ts is None:
                meta["gharchive_misses"] += 1
                return None
            parsed = parse_timestamp(raw_ts)
            if parsed is None:
                meta["gharchive_unparseable"] += 1
                return None
            meta["gharchive_hits"] += 1
            return parsed

        composed.append(GhArchiveRepoCreatedProvider(lookup=_lookup))
        meta["gharchive_enabled"] = True
        meta["gharchive_index"] = idx_meta
    return DateResolver(composed), meta


def git_commit_date(repo_dir: Path, commit: str) -> datetime:
    """Committer date of ``commit`` in a local git repo (``git show -s --format=%cI``)."""
    out = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo_dir), "show", "-s", "--format=%cI", commit],
        capture_output=True, text=True, check=True, timeout=60, env=clean_git_env())
    d = parse_timestamp(out.stdout.strip())
    if d is None:
        raise ValueError(f"unparseable commit date for {commit}")
    return d


class DateResolver:
    def __init__(self, providers: Iterable[Any] = ()):
        self.providers = list(providers)

    def collect(self, row: Row) -> list[DateEvidence]:
        ev = list(row.date_evidence)
        for p in self.providers:
            ev.extend(p.evidence(row))
        return ev

    def bucket_window(self, row: Row, not_before: date, not_after: Optional[date]) -> tuple[str, Optional[DateEvidence]]:
        """-> ("in_window"|"before_window"|"after_window"|"undated", deciding evidence). ``not_after`` is inclusive of
        its whole day."""
        provable = [e for e in self.collect(row) if e.provable_upper_bound and e.value is not None]
        if not provable:
            return "undated", None
        best = min(provable, key=lambda e: e.value)  # type: ignore[arg-type,return-value]
        if best.value < _day_start(not_before):  # type: ignore[operator]
            return "before_window", best
        if not_after is not None and best.value >= _day_start(not_after) + timedelta(days=1):  # type: ignore[operator]
            return "after_window", best
        return "in_window", best

    def bucket(self, row: Row, cutoff: date) -> tuple[str, Optional[DateEvidence]]:
        """-> ("pre_cutoff"|"post_cutoff"|"undated", deciding evidence)."""
        cut = datetime(cutoff.year, cutoff.month, cutoff.day, tzinfo=timezone.utc)
        provable = [e for e in self.collect(row) if e.provable_upper_bound and e.value is not None]
        if not provable:
            return "undated", None
        best = min(provable, key=lambda e: e.value)  # type: ignore[arg-type,return-value]
        return ("pre_cutoff" if best.value < cut else "post_cutoff"), best  # type: ignore[operator]


def _day_start(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


class DateGate(Gate):
    """Gate 5. Quarantines (never drops) rows that are not provably before the cutoff, or (``window`` mode) whose earliest
    provable evidence date is outside ``[not_before, not_after]``. The window judges an evidence date (for Stack v3 the
    repository snapshot time), not when the code was written."""
    id = "date"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        resolver: DateResolver = ctx.date_resolver or DateResolver()
        policy = ctx.spec.date_policy
        if policy.mode == "window":
            return self._check_window(row, resolver, policy)
        bucket, ev = resolver.bucket(row, policy.cutoff)
        row.tags.add(f"date:{bucket}")
        if ev is not None:
            row.upstream["date_bound"] = ev.value.isoformat() if ev.value else None
            row.upstream["date_evidence"] = ev.origin
        if bucket == "pre_cutoff" or policy.mode == "report_only":
            return self.keep(bucket=bucket)
        return self.quarantine(bucket, cutoff=policy.cutoff.isoformat())

    def _check_window(self, row: Row, resolver: DateResolver, policy: Any) -> GateResult:
        bucket, ev = resolver.bucket_window(row, policy.not_before, policy.not_after)
        row.tags.add(f"date:{bucket}")
        if ev is not None:
            row.upstream["date_bound"] = ev.value.isoformat() if ev.value else None
            row.upstream["date_evidence"] = ev.origin
        if bucket == "in_window" or (bucket == "undated" and policy.allow_undated):
            return self.keep(bucket=bucket)
        return self.quarantine(bucket, not_before=policy.not_before.isoformat(),
                               not_after=policy.not_after.isoformat() if policy.not_after else None)
