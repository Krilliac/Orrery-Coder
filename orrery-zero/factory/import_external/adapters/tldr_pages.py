"""tldr-pages at a pinned commit of a local clone (English ``pages/<platform>/*.md`` only).

Refuses (``PinError``, exit 2): HEAD different from the pin, a dirty working tree, a pin whose committer date is not
before the cutoff. ``pages.<lang>/`` directories are ignored. Command lines (backtick lines) feed the shell-skeleton
decontamination; a destructive command drops the whole page (``destructive_command``).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any, Iterator

from ..dates import GitCommitDateProvider, clean_git_env, git_commit_date
from ..framework import Row
from ..spec import SpecError

_CMD = re.compile(r"^`([^`\n]{1,400})`\s*$", re.M)
_PLACEHOLDER = re.compile(r"\{\{([^{}\n]{1,80})\}\}")
_DESTRUCTIVE = re.compile(
    r"(?:^|[;&|]\s{0,3})(?:sudo\s+)?(?:rm\s|dd\s|mkfs[.\w]*\s|shred\s|wipefs\s|fdisk\s|shutdown\b|reboot\b|halt\b|"
    r"chmod\s+-R\s+0?777\s+/|chown\s+-R\s+\S+\s+/(?:\s|$)|:\(\)\s*\{|git\s+clean\s+-[a-z]*f|del\s+/[a-z]\b|format\s+[a-z]:)")


class PinError(SpecError):
    """Wrong pin, dirty tree or post-cutoff commit (exit 2)."""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
        capture_output=True, text=True, check=True, timeout=120, env=clean_git_env(),
    ).stdout


class TldrPagesAdapter:
    name = "tldr_pages"
    path_blocklist: tuple[tuple[str, str], ...] = ()

    def __init__(self, clone_dir: Path, pin: str, cutoff: Any, *, drop_destructive: bool = True):
        self.dir = Path(clone_dir)
        self.pin = pin
        self.drop_destructive = drop_destructive
        try:
            head = _git(self.dir, "rev-parse", "HEAD").strip()
            dirty = _git(self.dir, "status", "--porcelain").strip()
        except (subprocess.SubprocessError, OSError) as exc:
            raise PinError(f"{clone_dir} is not a usable git clone: {exc}") from None
        if head != pin:
            raise PinError(f"HEAD {head} is not the pinned commit {pin}")
        if dirty:
            raise PinError("working tree is dirty")
        try:
            self.commit_date = git_commit_date(self.dir, pin)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            raise PinError(f"{clone_dir}: cannot read commit date for {pin}: {exc}") from None
        from datetime import datetime, timezone
        cut = datetime(cutoff.year, cutoff.month, cutoff.day, tzinfo=timezone.utc)
        if self.commit_date >= cut:
            raise PinError(f"pinned commit dated {self.commit_date.isoformat()} is not before the cutoff {cutoff}")

    def units(self) -> list[str]:
        base = self.dir / "pages"
        return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.is_dir() else []

    def date_providers(self) -> list[Any]:
        return [GitCommitDateProvider()]

    def fetcher(self) -> None:
        return None

    @staticmethod
    def commands(text: str) -> list[str]:
        return [_PLACEHOLDER.sub(lambda m: m.group(1).split(":")[-1], c.strip()) for c in _CMD.findall(text)]

    def rows(self, unit_id: str) -> Iterator[Row]:
        for p in sorted((self.dir / "pages" / unit_id).glob("*.md")):
            text = p.read_text(encoding="utf-8")
            cmds = self.commands(text)
            up: dict[str, Any] = {"commit_sha": self.pin, "commit_date": self.commit_date.isoformat(), "platform": unit_id,
                                  "commands": cmds}
            if self.drop_destructive and any(_DESTRUCTIVE.search(c) for c in cmds):
                up["blocked_reason"] = "destructive_command"
            row = Row(row_id=f"{self.name}:{unit_id}/{p.stem}", source=self.name, config=unit_id, lang="markdown",
                      path=f"pages/{unit_id}/{p.name}", repo="tldr-pages/tldr", text=text, upstream=up,
                      licence_meta={"license_type": "attribution", "detected_licenses": ["CC-BY-4.0"]},
                      utf8_bytes_meta=len(text.encode("utf-8")))
            row.tags.add("shell_doc")
            yield row
