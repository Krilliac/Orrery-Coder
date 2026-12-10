"""Official documentation repositories at pinned commits of LOCAL checkouts (no cloning, no network, no execution).

``input_dir`` is a directory holding one checkout per configured repo, in ``<input_dir>/<slug>`` (the CLI's ``--input``;
``checkouts_env`` in the source JSON names an environment variable used when no directory is passed). Per repo the source
JSON (``adapter.repos``) lists ``slug``, ``repo_url``, ``pin`` (40-hex commit, or the placeholder ``TODO-PIN`` until a human
pins it: a placeholder refuses the run), ``include`` / ``exclude`` globs (relative to the checkout), ``licence`` (SPDX) and
the ``lang`` rows carry.

Refusals (exit 2 ``PinError``/``SpecError``, exit 3 ``SourceBlocked``): placeholder or non-40-hex pin, HEAD different from the
pin, a dirty tree, a missing checkout or licence file, a declared licence that is not permissive/attribution (share-alike
CC-BY-SA, GPL, non-commercial ... are blocked), and a run ``revision`` different from ``docs_manifest_revision`` (the
sha1 of every ``slug=pin`` line, so the one 40-hex source revision names all pins).

Date evidence: committer date of the pinned commit (``GitCommitDateProvider``); the source's date policy decides.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from ..dates import GitCommitDateProvider, git_commit_date
from ..framework import Row
from ..licence import LicencePolicy, SourceBlocked
from ..spec import SpecError
from .tldr_pages import PinError, _git

PIN_PLACEHOLDER = "TODO-PIN"
_HEX40 = frozenset("0123456789abcdef")
_ADMITTED = frozenset({"permissive", "attribution"})
_LICENCE_FILES = ("LICENSE", "LICENCE", "COPYING", "UNLICENSE")
_REQUIRED = ("slug", "repo_url", "pin", "include", "licence", "lang")
MAX_DOC_BYTES = 1_000_000


def _is_hex40(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 40 and set(s) <= _HEX40


def parse_repos(adapter_cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    repos = adapter_cfg.get("repos")
    if not isinstance(repos, list) or not repos:
        raise SpecError("docs source: adapter.repos must be a non-empty list")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in repos:
        if not isinstance(r, Mapping):
            raise SpecError("docs source: every adapter.repos entry must be an object")
        missing = [k for k in _REQUIRED if k not in r]
        if missing:
            raise SpecError(f"docs source: repo entry {r.get('slug')!r} lacks {missing}")
        slug = r["slug"]
        if not isinstance(slug, str) or not slug or Path(slug).name != slug or slug in seen:
            raise SpecError(f"docs source: bad or duplicate slug {slug!r}")
        if not isinstance(r["include"], list) or not r["include"] or not all(isinstance(g, str) for g in r["include"]):
            raise SpecError(f"docs source: {slug}: include must be a non-empty list of globs")
        for g in list(r["include"]) + list(r.get("exclude", [])):
            if g.startswith(("/", "\\")) or ".." in Path(g).parts:
                raise SpecError(f"docs source: {slug}: glob {g!r} must be relative and stay inside the checkout")
        seen.add(slug)
        out.append(dict(r))
    return out


def docs_manifest_revision(repos: list[dict[str, Any]]) -> str:
    """sha1 over sorted ``slug=pin`` lines: the 40-hex ``revision`` of the docs source. Needs real pins."""
    bad = [r["slug"] for r in repos if not _is_hex40(r["pin"])]
    if bad:
        raise PinError(f"pin is not a 40-hex commit (placeholder {PIN_PLACEHOLDER!r}?) for {bad}")
    return hashlib.sha1("".join(f"{r['slug']}={r['pin']}\n" for r in sorted(repos, key=lambda r: r["slug"])).encode()).hexdigest()


def check_repo_licence(slug: str, licence: str, policy: Optional[LicencePolicy] = None) -> str:
    """Class of a repo's declared SPDX expression. Anything but permissive/attribution is refused (``SourceBlocked``);
    share-alike (CC-BY-SA), GPL-family and non-commercial ids are never admitted for this source."""
    cls, _ids = (policy or LicencePolicy()).classify_expression(licence)
    if cls not in _ADMITTED:
        raise SourceBlocked(f"docs repo {slug}: licence {licence!r} is {cls}; only permissive/attribution licences are admitted")
    return cls


class DocsReposAdapter:
    name = "official_docs"
    path_blocklist: tuple[tuple[str, str], ...] = ()

    def __init__(self, input_dir: Optional[Path], *, name: Optional[str] = None, config: Optional[Mapping[str, Any]] = None,
                 revision: Optional[str] = None):
        if name:
            self.name = name
        cfg = dict(config or {})
        self.repos = parse_repos(cfg)
        root = input_dir
        if root is None and isinstance(cfg.get("checkouts_env"), str):
            env = os.environ.get(cfg["checkouts_env"])
            root = Path(env) if env else None
        if root is None:
            raise SpecError("docs source: no checkout directory (pass --input or set the checkouts_env variable)")
        self.dir = Path(root)
        policy = LicencePolicy()
        self.classes = {r["slug"]: check_repo_licence(r["slug"], str(r["licence"]), policy) for r in self.repos}
        manifest = docs_manifest_revision(self.repos)  # PinError on a placeholder pin
        if revision is not None and revision != manifest:
            raise PinError(f"run revision {revision} is not the docs manifest revision {manifest} of the configured pins")
        self.commit_dates: dict[str, Any] = {}
        for r in self.repos:
            self._verify_checkout(r)

    def _verify_checkout(self, r: Mapping[str, Any]) -> None:
        slug, pin = r["slug"], r["pin"]
        d = self.dir / slug
        if not d.is_dir():
            raise PinError(f"{slug}: no checkout at {d}")
        try:
            head = _git(d, "rev-parse", "HEAD").strip()
            dirty = _git(d, "status", "--porcelain").strip()
        except (subprocess.SubprocessError, OSError) as exc:
            raise PinError(f"{slug}: {d} is not a usable git checkout: {exc}") from None
        if head != pin:
            raise PinError(f"{slug}: HEAD {head} is not the pinned commit {pin}")
        if dirty:
            raise PinError(f"{slug}: working tree is dirty")
        if not any(p.is_file() and p.name.upper().startswith(_LICENCE_FILES) for p in d.iterdir()):
            raise PinError(f"{slug}: no LICENSE/COPYING file at the checkout root (the declared licence cannot be checked)")
        try:
            self.commit_dates[slug] = git_commit_date(d, pin)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            raise PinError(f"{slug}: cannot read the commit date of {pin}: {exc}") from None

    def units(self) -> list[str]:
        return sorted(r["slug"] for r in self.repos)

    def date_providers(self) -> list[Any]:
        return [GitCommitDateProvider()]

    def fetcher(self) -> None:
        return None

    def _files(self, r: Mapping[str, Any]) -> list[Path]:
        base = self.dir / r["slug"]
        root = base.resolve()
        picked: dict[str, Path] = {}
        for g in r["include"]:
            for p in base.glob(g):
                if p.is_file() and p.resolve().is_relative_to(root):  # a symlink must not lead out of the checkout
                    picked[p.relative_to(base).as_posix()] = p
        for g in r.get("exclude", []):
            for p in base.glob(g):
                picked.pop(p.relative_to(base).as_posix(), None)
        return [picked[k] for k in sorted(picked) if ".git/" not in f"{k}/" and not k.startswith(".git/")]

    def rows(self, unit_id: str) -> Iterator[Row]:
        r = next(x for x in self.repos if x["slug"] == unit_id)
        base = self.dir / unit_id
        slug = unit_id
        repo_name = "/".join(str(r["repo_url"]).rstrip("/").split("/")[-2:])
        for p in self._files(r):
            rel = p.relative_to(base).as_posix()
            up: dict[str, Any] = {"commit_sha": r["pin"], "commit_date": self.commit_dates[slug].isoformat(), "docs_repo": slug}
            raw = p.read_bytes()
            text: Optional[str] = None
            if len(raw) > MAX_DOC_BYTES:
                up["blocked_reason"] = "doc_too_large"
            else:
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    up["blocked_reason"] = "doc_decode_error"
            row = Row(row_id=f"{self.name}:{slug}/{rel}", source=self.name, config=slug, lang=str(r["lang"]), path=rel,
                      repo=repo_name, text=text, upstream=up,
                      licence_meta={"license_type": self.classes[slug], "detected_licenses": [str(r["licence"])]},
                      utf8_bytes_meta=len(raw) if text is not None else None)
            row.tags.add("official_docs")
            yield row
