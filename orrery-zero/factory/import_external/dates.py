"""Date evidence and the date gate.

Only evidence with ``provable_upper_bound=True`` counts: the timestamp of a snapshot or commit that contains
this exact content, so the content existed by then. Dates written inside the file are never evidence.
"""
from __future__ import annotations

import os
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
