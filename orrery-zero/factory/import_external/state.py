"""Resumable per-input-unit commit for Phase A, reusing the fetcher's lock and atomic-JSON helpers.

Protocol (same idea as ``fetch_multilang_corpus.State.commit``): a unit's output lines are appended to the staging
files and fsynced; only then is ``state.json`` replaced atomically (the commit point) with the new committed sizes,
counters and the unit id. On start, anything beyond the committed sizes is truncated, so a crash mid-commit leaves
no duplicate rows.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable, Optional

from . import reuse


class GateOutDirLock(reuse.OutDirLock):
    NAME = ".gate.lock"


class StateError(RuntimeError):
    pass


STAGE_FILES = ("survivors.jsonl", "rejects.jsonl", "signatures.u32")
# 2: journal rows carry seq and the replay fields the sharded merge needs; a version 1 journal is not resumable
JOURNAL_VERSION = 2


class UnitJournal:
    def __init__(self, out_dir: Path, identity: dict[str, Any]):
        self.dir = Path(out_dir)
        self.stage = self.dir / "stage"
        self.stage.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "state.json"
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.data.get("version") != JOURNAL_VERSION:
                raise StateError(f"state.json is journal format {self.data.get('version')}, this code writes {JOURNAL_VERSION}: "
                                 "use a new output directory")
            if self.data.get("identity") != identity:
                raise StateError("state.json identity differs (source, revision, gate config or seed changed): "
                                 "use a new output directory")
        else:
            self.data = {"version": JOURNAL_VERSION, "identity": identity, "units": [], "sizes": {n: 0 for n in STAGE_FILES},
                         "counters": None, "rows_seen": 0, "kept_sigs": 0, "extra": {}, "phase_a_done": False}
        self._recover()

    def _recover(self) -> None:
        for name, size in self.data["sizes"].items():
            p = reuse.checked_path(self.stage / name, for_write=True)
            actual = p.stat().st_size if p.exists() else 0
            if actual < size:
                raise StateError(f"{p} is {actual} bytes but state commits {size}: corrupted output")
            if actual > size:
                os.truncate(p, size)
            elif not p.exists():
                p.touch()

    @property
    def done_units(self) -> set[str]:
        return set(self.data["units"])

    def commit(self, unit_id: str, *, survivors: list[str], rejects: list[str], signatures: bytes,
               counters: dict[str, Any], rows_seen: int, kept_sigs: int, extra: Optional[dict[str, Any]] = None) -> None:
        payload = {"survivors.jsonl": ("".join(s + "\n" for s in survivors)).encode("utf-8"),
                   "rejects.jsonl": ("".join(s + "\n" for s in rejects)).encode("utf-8"),
                   "signatures.u32": signatures}
        for name, blob in payload.items():
            p = reuse.checked_path(self.stage / name, for_write=True)
            with open(p, "ab") as fh:
                if fh.tell() != self.data["sizes"][name]:
                    raise StateError(f"{name} changed size between commits")
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
                self.data["sizes"][name] = fh.tell()
        self.data["units"].append(unit_id)
        self.data["counters"] = counters
        self.data["rows_seen"] = rows_seen
        self.data["kept_sigs"] = kept_sigs
        if extra:
            self.data["extra"].update(extra)
        reuse.atomic_write_json(self.path, self.data)  # commit point

    def finish_phase_a(self) -> None:
        self.data["phase_a_done"] = True
        reuse.atomic_write_json(self.path, self.data)

    def iter_jsonl(self, name: str) -> Iterable[dict[str, Any]]:
        """Committed records of ``name``, one line at a time (memory is one line, not the stage file)."""
        remaining = int(self.data["sizes"][name])
        with open(self.stage / name, "rb") as fh:
            while remaining > 0:
                line = fh.readline(remaining)
                if not line:
                    return
                remaining -= len(line)
                if line.strip():
                    yield json.loads(line)

    def discard(self) -> None:
        """Remove the journal after a successful publication, so a later run into the same output directory (for
        example a full run after a sample run) starts clean instead of failing the identity check."""
        shutil.rmtree(self.stage, ignore_errors=True)
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
