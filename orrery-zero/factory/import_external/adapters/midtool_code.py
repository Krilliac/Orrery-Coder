"""MidTool-Mix code manifest (local jsonl rows: owner, repo, path, commit_sha, sha256, ...).

The dataset is gated and its schema was never seen, so the required columns below are an assumption asserted on
the first read (UNVERIFIED). Contents are never taken from the dataset text: ``GithubCommitFetcher`` (interface)
returns the raw bytes at ``commit_sha`` and the row is admitted only when ``sha256(raw) == sha256`` column.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Protocol

from ..dates import GitCommitDateProvider, parse_timestamp
from ..framework import Row
from ..intake import ContentFetcher, SchemaError

REQUIRED = ("owner", "repo", "path", "commit_sha", "sha256")
BLOCKED = ((r"(?:^|/)native_agent_traj/", "blocked_path"), (r"(?:^|/)(?:web|pdf)(?:/|$)", "blocked_path"),
           (r"(?:^|/)(?:prompts?|instructions?|evals?)(?:/|$)", "blocked_path"))
CHUNK = 5000


class GithubCommitFetcher(Protocol):
    """Interface: raw bytes of ``path`` at ``commit_sha`` (admission is by sha256, checked in the fetch gate)."""

    def fetch(self, row: Row) -> bytes: ...


class RepoLicenseResolver(Protocol):
    def resolve(self, owner: str, repo: str, commit_sha: str) -> Optional[list[str]]: ...


class RepoSignals(Protocol):
    def is_ai_repo(self, owner: str, repo: str) -> bool: ...


class MidtoolCodeAdapter:
    name = "midtool_code"
    path_blocklist = BLOCKED

    def __init__(self, manifest: Path, *, fetcher: Optional[ContentFetcher] = None,
                 commit_date: Optional[Callable[[str, str, str], Any]] = None,
                 licences: Optional[RepoLicenseResolver] = None, signals: Optional[RepoSignals] = None):
        self.manifest = Path(manifest)
        self._fetcher, self._commit_date, self._licences, self._signals = fetcher, commit_date, licences, signals
        self._cache: Optional[list[str]] = None

    def _lines(self) -> list[str]:
        if self._cache is None:
            self._cache = [ln for ln in self.manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return self._cache

    def units(self) -> list[str]:
        n = len(self._lines())
        return [f"{i:08d}" for i in range(0, n, CHUNK)]

    def date_providers(self) -> list[Any]:
        return [GitCommitDateProvider()]

    def fetcher(self) -> Optional[ContentFetcher]:
        return self._fetcher

    def rows(self, unit_id: str) -> Iterator[Row]:
        start = int(unit_id)
        for k, ln in enumerate(self._lines()[start:start + CHUNK], start):
            d = json.loads(ln)
            missing = [c for c in REQUIRED if c not in d]
            if k == 0 and missing:
                raise SchemaError(f"manifest missing columns {missing}")
            up: dict[str, Any] = {"commit_sha": d.get("commit_sha"), "sha256": d.get("sha256")}
            if missing:
                up["missing_fields"] = missing
            if any(key.startswith("augment") and d[key] for key in d):
                up["blocked_reason"] = "augmentation"
            owner, repo = str(d.get("owner", "")), str(d.get("repo", ""))
            if self._signals and self._signals.is_ai_repo(owner, repo):
                up["blocked_reason"] = "repo_ai_signal"
            if self._commit_date and d.get("commit_sha"):
                up["commit_date"] = parse_timestamp(self._commit_date(owner, repo, d["commit_sha"]))
                if up["commit_date"] is not None:
                    up["commit_date"] = up["commit_date"].isoformat()
            lic = self._licences.resolve(owner, repo, d["commit_sha"]) if self._licences and d.get("commit_sha") else None
            if lic is None:
                label = "unknown"  # no resolver, no commit, or the resolver could not tell: quarantined, never "no_license"
            elif not lic:
                label = "no_license"  # the resolver looked and found no licence
            else:
                label = "permissive"
            size = d.get("size") or d.get("size_bytes") or d.get("length_bytes")
            yield Row(row_id=f"{self.name}:{owner}/{repo}@{d.get('commit_sha')}:{d.get('path')}", source=self.name, lang=None,
                      path=str(d.get("path", "")), repo=f"{owner}/{repo}", text=None, upstream=up,
                      licence_meta={"license_type": label, "detected_licenses": lic or []},
                      utf8_bytes_meta=int(size) if size is not None else None)
