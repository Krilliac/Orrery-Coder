"""Disk-backed exact-duplicate index with bounded RAM, for a streaming ingest that restarts.

Digest: 20 bytes (full SHA-1, the same value ``fetch_multilang_corpus.dedup_digest`` / ``dedup.k1`` / ``dedup.k2``
produce), so v5 lookups are bit-for-bit comparable with the v4 ``dedup_sha1.bin`` flat file. 16 bytes would save 20 %
disk but could not import v4 digests without a second hash space, so 20 was chosen.

Layout under ``root``::

    manifest.json              atomic (tmp + fsync + os.replace); the only authority on what is committed
    shards/NNN/run_XXXXXXXX.bin   sorted unique raw 20-byte digests (no header); first byte picks the shard:
                                  shard = first_byte * n_shards // 256

Contract (single writer process, single thread; the writer holds an exclusive lock file ``root/LOCK`` for its whole
lifetime, so a second writer process refuses to open instead of deleting the first one's in-flight files):

* ``check_and_add(d)`` returns True when ``d`` was seen (in a committed run or in the in-memory buffer), else records
  it in the buffer and returns False. Nothing is on disk until ``flush()``.
* ``flush(meta=None)`` is THE commit point. It writes one sorted run per dirty shard, fsyncs them, then atomically
  replaces the manifest, which also stores ``meta``, a JSON object the caller uses for its own resume position, so the
  digests and the position commit together (on POSIX the shard and root directories, and the parent of any directory
  it creates, are fsynced too). A crash before the manifest replace loses exactly the unflushed buffer; every digest
  of an earlier ``flush`` survives. Orphan run files from a crash are deleted on the next writer open.
* ``flush`` raises only BEFORE its commit point (the ``os.replace`` of the manifest), and then leaves the buffer and the
  in-memory state unchanged (it builds a new manifest copy). The moment that replace succeeds the new manifest is
  adopted in memory, so memory and disk never disagree. After it nothing raises: a failing directory fsync of the root
  is recorded (``dir_sync_pending``) and retried by the next commit and by ``close``; superseded runs are deleted best
  effort; a failed compaction is deferred (``deferred_compaction_error``) and retried before the next commit, which
  raises if it fails again. ``bulk_import_flat`` chunks behave the same way. Each such event is a RuntimeWarning and is
  also appended to ``post_commit_warnings``; a warnings filter that turns it into an exception is caught there too.
* A run name is never reused while a file of that name exists on disk or is referenced by a manifest. An in-memory
  high-water mark, initialised at open to above both the manifest's ``next_run`` and the highest run number of any
  file on disk (orphans included), advances with every name handed out, also when the write or commit that wanted it
  then fails. A retry therefore never overwrites a file an older manifest, a crash leftover or a reader might still
  refer to. (A name whose file was deleted and which no manifest records can come back after a reopen; nothing
  can still refer to it then.)
* Superseded runs and power loss: while ``dir_sync_pending`` is True (the directory fsync after a manifest replace
  failed) the merge victims are NOT unlinked: the last durable manifest may still be the older one, which refers to
  them. They are kept in ``_sync_deferred`` and unlinked only after a later directory fsync of the root succeeded
  (next commit or ``close``). Caveat (fsyncgate): on Linux a later successful fsync after an EIO does not prove that
  the earlier metadata reached disk, because the kernel may have dropped the error and the dirty state. The deferral
  narrows the window but cannot close it. A victim still deferred when the process ends is removed by the next
  writer open's orphan sweep. That sweep first fsyncs the root directory, so the manifest it reads is the durable
  one and it deletes only files no durable manifest references; if that fsync fails the sweep is skipped for this
  open (the orphans stay, a warning goes to ``post_commit_warnings``) and a later open removes them.
* Free-disk floor: every flush, import chunk and merge first checks that the volume keeps ``min_free_bytes`` (default
  20 GiB) free after writing its estimated output, and raises ``DiskFloorError`` before writing anything otherwise.
* Resume: reopen, read ``committed_meta``, re-feed documents from that position. Re-fed documents whose digests were
  in the lost buffer are reported unseen (correct). Recording the position anywhere other than ``meta`` leaves a window
  in which documents committed by ``flush`` are re-fed and wrongly reported as duplicates.
* The buffer never auto-flushes (an implicit commit would desynchronise the caller's position). ``needs_flush`` turns
  True at ``max_buffer_digests``; the caller flushes at a document boundary. RAM stays bounded only if it does.
* Compaction runs after ``flush`` (and via ``compact``): when a shard has more than ``max_runs`` runs, the smallest
  runs of similar size are merged until it has at most ``max_runs`` again (``pick_merge_victims``, which states the
  write-amplification bound; simulated figures in ``AMPLIFICATION``). A merge streams value ranges of the 16-bit
  digest prefix, holding at most ``merge_ram_bytes`` of digests (+ sort temporaries, about 3x) at a time. Old runs
  are deleted only after the new manifest is committed.

Concurrent ``read_only=True`` opens (any number of processes, alongside the writer). A reader takes no lock, does no
cleanup and cannot write.

* Reader: at open it reads the manifest and maps every run of that version (retrying with the newer manifest if a
  writer removed a run in between). From then on it answers from that snapshot: it never sees later commits (reopen
  to refresh) and a writer's merges, compactions and orphan sweeps cannot make it fail or answer differently. Its
  maps keep superseded runs alive: on POSIX their space returns when it closes; on Windows the files stay on disk.
* Writer, while a reader is open: before a commit point, ``os.replace`` of the manifest can hit a reader that is
  reading the manifest at that instant (Windows sharing violation); it is retried for 1 s, and if it still fails the
  call raises with buffer and state unchanged. After a commit point nothing a reader does can make it raise. On
  Windows a superseded run that a reader maps cannot be deleted: the writer leaves it, retries after later commits
  and at ``close``, and the next writer open deletes it once no reader maps it. Disk use is then temporarily higher
  by those files (the free-disk floor counts them, as it measures the volume).

Cost, measured by ``test_ram_and_disk_cost`` (1.06 M digests: 1 M bulk-imported from a flat file + 60 k streamed,
``max_buffer_digests=20_000``, ``merge_ram_bytes=2 MiB``, tracemalloc): peak traced Python/numpy heap 9.2 MiB
(asserted < 24 MiB), independent of the number of digests; disk 20.0 bytes per digest = 19.1 MiB per million documents
(+ a transient copy of the runs being merged, at most one shard's worth). Per-digest heap while buffered is about 100
bytes (Python ``set`` of ``bytes``), so a default 500 k buffer is about 50 MB. Run files are memory mapped: their pages
are OS cache, not process heap. Projection: 200 M documents = about 3.8 GiB of runs. Scale caveat: the ceiling holds
because merges stream by 16-bit prefix range; a single prefix range larger than the merge budget is processed whole.
Every run stays memory-mapped (cache sized n_shards * (max_runs + 1)); a map holds no CRT file descriptor.
Throughput is dominated by file operations (fsync per run per flush); flush rarely (hundreds of thousands of digests).
"""
from __future__ import annotations

import copy
import json
import mmap
import os
import re
import shutil
import time
import warnings
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Iterator, Optional, Union

import numpy as np

try:  # platform-specific file locking: msvcrt on Windows, fcntl elsewhere
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]
    import fcntl  # type: ignore[import-not-found]

DIGEST_LEN = 20
_MANIFEST = "manifest.json"
_PREFIX_KEYS: Optional[np.ndarray] = None
DEFAULT_MIN_FREE_BYTES = 20 * 2 ** 30  # design item 6: refuse to write below this much free space on the index volume
_SNAPSHOT_ATTEMPTS = 20                # read_only open: re-read the manifest when a writer removed a run meanwhile
_WIN_RETRY_S = 1.0                     # Windows: how long a manifest replace/read waits out a transient sharing lock
_RETRY_SHARING = os.name == "nt"       # only Windows has transient sharing violations (tests switch it on elsewhere)
_LOCK_WAIT_S = 1.0                     # writer open: how long to wait for a lock a just-killed writer still holds
_RUN_RE = re.compile(r"^run_([0-9a-f]+)\.bin")  # a run file or its .tmp; group 1 is the run number (hex)
_POST_COMMIT_LOG = 64                  # post_commit_warnings holds at most this many entries

AMPLIFICATION = """
Simulated by ``pick_merge_victims`` on equal-size flushes (rewrites = entries rewritten by merges / entries; the
first write is not counted; ``test_compaction_write_amplification_*`` asserts rewrites <= log2(n) on real indexes).
  max_runs 8:  n = 150: 2.8   500: 3.9   1500: 5.1   5000: 6.3   10000: 6.9    (log2 n: 7.2, 9.0, 10.6, 12.3, 13.3)
  max_runs 16: n = 150: 2.2   500: 3.4   1500: 3.7   5000: 4.9   10000: 5.4
  max_runs 4:  n = 150: 4.4   500: 6.4   1500: 10.5  5000: 22.6  10000: 43.3   (too few runs for long ingests)
One LSH partition with 20k-document commits (16 entries of 12 B per document), max_runs 8: 3 M documents 3.8x total
written / final size (2 GiB written), 10 M 4.9x (9 GiB), 30 M 6.1x (33 GiB; biggest single merge 4.6 GiB, peak run
disk 1.7x the final run size during it). Cycle 2 (merge down to max_runs // 2) wrote 3.8x / 11.7x / 38.2x.
"""


def _prefix_keys() -> np.ndarray:
    """The 65536 smallest digests of each 16-bit prefix, as S20 (cached; 1.3 MB)."""
    global _PREFIX_KEYS
    if _PREFIX_KEYS is None:
        j = np.arange(65536, dtype=np.uint32)
        keys = np.zeros((65536, DIGEST_LEN), dtype=np.uint8)
        keys[:, 0] = (j >> 8).astype(np.uint8)
        keys[:, 1] = (j & 0xFF).astype(np.uint8)
        _PREFIX_KEYS = keys.view(f"S{DIGEST_LEN}").reshape(-1)
    return _PREFIX_KEYS


class DedupIndexError(RuntimeError):
    pass


class DiskFloorError(DedupIndexError):
    """A flush, commit, merge or compaction was refused because it would leave less than ``min_free_bytes`` free."""


class DirLock:
    """Exclusive lock on ``<dir>/LOCK`` held until ``release``. When the holder process dies the OS frees the lock
    shortly afterwards, not necessarily at once (Windows releases it when it tears the process down), so a held lock
    is retried for up to ``_LOCK_WAIT_S`` (1 s) before ``DedupIndexError`` is raised. Owned by the opening thread."""

    def __init__(self, directory: Path):
        path = directory / "LOCK"
        path.touch()
        self._fh = open(path, "r+b")
        deadline = time.monotonic() + _LOCK_WAIT_S
        try:
            if msvcrt is not None and os.fstat(self._fh.fileno()).st_size == 0:
                self._fh.write(b"\0")
                self._fh.flush()
            while True:
                try:
                    if msvcrt is not None:
                        self._fh.seek(0)
                        msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except OSError as e:
                    if time.monotonic() > deadline:
                        raise DedupIndexError(f"{directory.name}: opened by another writer (lock held for more "
                                              f"than {_LOCK_WAIT_S:g} s)") from e
                    time.sleep(0.02)
        except BaseException:
            self._fh.close()
            raise

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if msvcrt is not None:
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None  # type: ignore[assignment]


def fsync_dir(directory: Path) -> None:
    """Make renames inside ``directory`` durable (POSIX; Windows has no directory fsync and NTFS journals renames)."""
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_file(path: Path, data: Union[bytes, np.ndarray], sync: bool = True) -> None:
    with open(path, "wb") as fh:
        if isinstance(data, np.ndarray):
            data.tofile(fh)
        else:
            fh.write(data)
        if sync:
            fh.flush()
            os.fsync(fh.fileno())


def make_dirs(path: Path, sync: bool) -> None:
    """``mkdir -p``; with ``sync`` on POSIX the parent of every directory created here is fsynced so the new entry
    survives power loss (``fsync_dir`` is a no-op on Windows)."""
    missing = []
    p = path
    while not p.is_dir() and p.parent != p:
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        d.mkdir(exist_ok=True)
        if sync:
            fsync_dir(d.parent)


def _still_locked(e: PermissionError, path: Path, what: str) -> PermissionError:
    return PermissionError(e.errno, f"{what} of {path} failed: the file was still locked by another process after "
                           f"{_WIN_RETRY_S:g} s of retries (Windows sharing violation): {e.strerror}", str(path))


def replace_manifest(src: Path, dst: Path) -> None:
    """``os.replace`` of a manifest. On Windows a reader that is reading ``dst`` at that instant makes the replace fail
    with a sharing violation for microseconds, so a PermissionError is retried for up to ``_WIN_RETRY_S``; if it
    persists, a PermissionError saying so is raised (nothing was replaced)."""
    deadline = time.monotonic() + _WIN_RETRY_S
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            if not _RETRY_SHARING:
                raise
            if time.monotonic() > deadline:
                raise _still_locked(e, dst, "manifest replace") from e
            time.sleep(0.01)


def read_manifest(path: Path) -> dict[str, Any]:
    """Parse a manifest, waiting out the same transient Windows sharing violation as ``replace_manifest``."""
    deadline = time.monotonic() + _WIN_RETRY_S
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError as e:
            if not _RETRY_SHARING:
                raise
            if time.monotonic() > deadline:
                raise _still_locked(e, path, "manifest read") from e
            time.sleep(0.01)


class PostCommitLog(deque):
    """``post_commit_warnings``: the most recent messages, at most ``_POST_COMMIT_LOG`` entries in all. When older
    messages are evicted their number is kept in ``suppressed`` and a final entry "suppressed N further warnings"
    is maintained as the LAST entry, so the note itself is never evicted and the loss is never silent.

    Deque API: ``append`` is the only way in. ``extend``, ``extendleft``, ``appendleft``, ``insert`` and ``+=`` raise
    ``TypeError`` (they would bypass the cap and the note); ``maxlen`` reports the cap. ``copy``, ``copy.copy``,
    ``copy.deepcopy`` and pickling keep ``suppressed`` and the entries (the note is one of them)."""

    def __init__(self) -> None:
        super().__init__()
        self.suppressed = 0

    @property
    def maxlen(self) -> int:  # type: ignore[override]
        return _POST_COMMIT_LOG

    def append(self, message: str) -> None:
        if self.suppressed:
            self.pop()  # the note; re-added below with the new count
        deque.append(self, message)
        limit = _POST_COMMIT_LOG if not self.suppressed else _POST_COMMIT_LOG - 1
        if len(self) > limit:
            while len(self) > _POST_COMMIT_LOG - 1:
                self.popleft()
                self.suppressed += 1
        if self.suppressed:
            deque.append(self, f"(suppressed {self.suppressed} further warnings; only the most recent are kept)")

    @staticmethod
    def _refuse(name: str) -> TypeError:
        return TypeError(f"PostCommitLog.{name} is not supported: it would bypass the cap and the 'suppressed' note; "
                         "use append")

    def extend(self, iterable: Any) -> None:
        raise self._refuse("extend")

    def extendleft(self, iterable: Any) -> None:
        raise self._refuse("extendleft")

    def appendleft(self, message: Any) -> None:
        raise self._refuse("appendleft")

    def insert(self, index: int, message: Any) -> None:
        raise self._refuse("insert")

    def __iadd__(self, other: Any) -> "PostCommitLog":
        raise self._refuse("+=")

    def _clone(self) -> "PostCommitLog":
        c = PostCommitLog()
        for m in deque.__iter__(self):
            deque.append(c, m)
        c.suppressed = self.suppressed
        return c

    def copy(self) -> "PostCommitLog":
        return self._clone()

    def __copy__(self) -> "PostCommitLog":
        return self._clone()

    def __deepcopy__(self, memo: Any) -> "PostCommitLog":
        return self._clone()  # entries are str: immutable

    def __reduce__(self) -> Any:
        return (_rebuild_post_commit_log, (list(deque.__iter__(self)), self.suppressed))


def _rebuild_post_commit_log(entries: list[str], suppressed: int) -> PostCommitLog:
    log = PostCommitLog()
    for m in entries:
        deque.append(log, m)
    log.suppressed = suppressed
    return log


def warn_post_commit(log: "deque[str]", message: str, stacklevel: int) -> None:
    """Report a problem that happened AFTER a commit point. Never raises: the message is appended to ``log`` and
    issued as a RuntimeWarning; if a warnings filter turns the warning into an exception (``simplefilter("error")``)
    that exception is swallowed and noted in ``log``, because raising here would read as "not committed"."""
    log.append(message)
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=stacklevel + 1)
    except Exception as e:  # noqa: BLE001 - a warnings filter or showwarning hook raised; the commit stands
        log.append(f"(the warning above was raised as {type(e).__name__} by a warnings filter and suppressed)")


def ensure_free_disk(directory: Path, need_bytes: int, floor_bytes: int, what: str) -> None:
    """Raise ``DiskFloorError`` unless writing ``need_bytes`` more under ``directory`` leaves ``floor_bytes`` free."""
    free = shutil.disk_usage(directory).free
    if free - need_bytes < floor_bytes:
        raise DiskFloorError(
            f"{what} refused: it writes about {need_bytes / 2 ** 20:.1f} MiB under {directory}, which has "
            f"{free / 2 ** 30:.2f} GiB free; the floor is {floor_bytes / 2 ** 30:.2f} GiB (min_free_bytes). "
            f"Free disk space or lower min_free_bytes, then retry (nothing was written).")


def unlink_or_defer(path: Path, pending: list[Path]) -> None:
    """Delete ``path``; if the OS refuses (Windows: another process, typically a read_only open, still maps it),
    leave the file and remember it in ``pending`` for a later retry. Never raises."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        if path not in pending:
            pending.append(path)


def release_deferred(deferred: list[Path], pending: list[Path]) -> None:
    """A directory fsync succeeded: delete the victims kept back while it was failing (those the OS refuses to
    delete move to ``pending``). Never raises."""
    for p in deferred:
        unlink_or_defer(p, pending)
    deferred.clear()


def retry_pending(pending: list[Path]) -> None:
    """Retry the deferred deletions in place; files still held stay listed. Never raises."""
    still: list[Path] = []
    for p in pending:
        unlink_or_defer(p, still)
    pending[:] = still


def pick_merge_victims(runs: list[dict[str, Any]], max_runs: int) -> list[dict[str, Any]]:
    """Size-tiered choice of the runs to merge once a shard holds more than ``max_runs`` (callers guarantee at least
    3 runs): the smallest runs, extended while the next run is at most twice the size of everything chosen so far,
    and at least enough of them to bring the count back to ``max_runs`` (never fewer than 2). A large run is rewritten
    only when the smaller runs beside it add up to half its size, or when the run budget leaves no other choice.

    Bound, for n equal-size flushes and K = ``max_runs``: every entry is rewritten about w times, where w is the
    smallest integer with C(K + w, K) >= n. That is the order of the minimum for ANY policy that never keeps more than
    K runs, and it grows like K * n ** (1 / K) / e for very large n, not like log n. For K = 8 it stays below
    log2(n) rewrites per entry up to n = 10 ** 4 flushes; see ``AMPLIFICATION`` for simulated figures. The tests
    assert rewrites <= N * log2(n). (Cycle 2 merged down to ``max_runs // 2`` runs every time; then the smallest
    large run absorbed every flush: O(n) rewrites per entry, O(N ** 2) total.)"""
    order = sorted(runs, key=lambda r: r["count"])
    k, acc = 2, order[0]["count"] + order[1]["count"]
    while k < len(order) and order[k]["count"] <= 2 * acc:
        acc += order[k]["count"]
        k += 1
    return order[:max(k, len(order) - max_runs + 1)]


class _Run:
    """Read-only memory map of one sorted run. The file object is closed right after mapping (the map keeps its own
    handle), so a run costs no CRT file descriptor. ``close`` is explicit so Windows can delete the file; a close that
    finds live array views (BufferError) lets the map die with the last view instead of raising."""

    opened = 0  # number of maps created in this process (tests assert it does not grow with lookups)

    def __init__(self, path: Path, count: int):
        size = path.stat().st_size
        if size != count * DIGEST_LEN or count <= 0:
            raise DedupIndexError(f"{path.name}: size {size} does not match committed count {count}")
        with open(path, "rb") as fh:
            self._mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        _Run.opened += 1
        self.arr: Optional[np.ndarray] = np.frombuffer(self._mm, dtype=f"S{DIGEST_LEN}")

    def contains(self, key: np.ndarray) -> bool:
        """``key`` is a 1-element S20 array. Compared as arrays: numpy scalars strip trailing NULs, so a scalar
        ``==`` would miss digests that end in 0x00 (1 in 256)."""
        arr = self.arr
        i = int(np.searchsorted(arr, key)[0])
        return i < arr.shape[0] and bool((arr[i:i + 1] == key)[0])

    def close(self) -> None:
        self.arr = None
        try:
            self._mm.close()
        except BufferError:
            pass


class ExactDedupIndex:
    def __init__(self, root: Union[str, Path], n_shards: int = 256, *, max_buffer_digests: int = 500_000,
                 max_runs: int = 8, merge_ram_bytes: int = 256 * 1024 * 1024, fsync: bool = True,
                 read_only: bool = False, min_free_bytes: int = DEFAULT_MIN_FREE_BYTES):
        if not 1 <= n_shards <= 256:
            raise ValueError("n_shards must be in 1..256")
        if max_runs < 2 or max_buffer_digests < 1 or merge_ram_bytes < DIGEST_LEN * 1024 or min_free_bytes < 0:
            raise ValueError("max_runs >= 2, max_buffer_digests >= 1, merge_ram_bytes >= 20 KiB, "
                             "min_free_bytes >= 0 required")
        self.root = Path(root)
        self.max_buffer_digests = max_buffer_digests
        self.max_runs = max_runs
        self.fsync = fsync  # False only for tests: run files and manifest are then not durable against power loss
        self.merge_ram_bytes = merge_ram_bytes
        self.read_only = read_only
        self.min_free_bytes = min_free_bytes
        # Every run of every shard stays mapped: steady state is n_shards * max_runs, plus one transient run per shard.
        self._open_limit = n_shards * (max_runs + 1) + 16
        self._lock: Optional[DirLock] = None
        self._pending_delete: list[Path] = []  # superseded runs the OS would not delete yet (Windows reader maps them)
        self._sync_deferred: list[Path] = []   # superseded runs kept until a directory fsync succeeds (see module doc)
        # A compaction that failed after its flush had committed; retried (and raised) before the next commit.
        self.deferred_compaction_error: Optional[Exception] = None
        # True while the directory fsync after the last manifest replace failed (POSIX); retried by the next commit
        # and by close. The commit itself stood: the manifest on disk was already the new one.
        self.dir_sync_pending = False
        # Recent post-commit problems (also issued as RuntimeWarnings); see ``warn_post_commit``.
        self.post_commit_warnings = PostCommitLog()
        self._next_run = 0  # run-name high-water mark (writer only); never decreases, see ``_new_run_name``
        self._open: "OrderedDict[tuple[int, str], _Run]" = OrderedDict()
        self.n_shards = n_shards
        mp = self.root / _MANIFEST
        if read_only:
            if not mp.is_file():
                raise DedupIndexError("read_only open of a missing index")
        else:
            make_dirs(self.root, fsync)
            self._lock = DirLock(self.root)
        try:
            self._buf: list[set[bytes]] = [set() for _ in range(n_shards)]
            self._buffered = 0
            if read_only:
                self._open_snapshot(mp)
            else:
                if mp.is_file():
                    self._m: dict[str, Any] = self._checked(read_manifest(mp))
                else:
                    self._m = {"version": 1, "digest_len": DIGEST_LEN, "n_shards": n_shards, "next_run": 0,
                               "runs": {}, "imports": {}, "meta": None, "count": 0}
                self._next_run = max(int(self._m["next_run"]), self._remove_orphans(self._sync_before_sweep()))
                if not mp.is_file():
                    self._commit(self._m)
        except BaseException:
            self.close()
            raise

    def _checked(self, m: dict[str, Any]) -> dict[str, Any]:
        if m.get("version") != 1 or m.get("digest_len") != DIGEST_LEN:
            raise DedupIndexError("unsupported manifest")
        if m["n_shards"] != self.n_shards:
            raise DedupIndexError(f"index was created with n_shards={m['n_shards']}, not {self.n_shards}")
        return m

    def _open_snapshot(self, mp: Path) -> None:
        """read_only: map every run of one manifest version, so later writer merges cannot pull files from under the
        reader. A run that vanished between reading the manifest and mapping it (a writer merged meanwhile) means a
        newer manifest exists: start over with it."""
        for _attempt in range(_SNAPSHOT_ATTEMPTS):
            m = self._checked(read_manifest(mp))
            n_runs = sum(len(rs) for rs in m["runs"].values())
            self._open_limit = max(self._open_limit, n_runs + 16)  # never evict: an evicted run may be gone on disk
            try:
                for s, rs in m["runs"].items():
                    for r in rs:
                        self._run(int(s), r["name"], r["count"])
            except (FileNotFoundError, PermissionError):
                for r in self._open.values():
                    r.close()
                self._open.clear()
                time.sleep(0.01)
                continue
            self._m = m
            return
        raise DedupIndexError(f"read_only open: no consistent snapshot after {_SNAPSHOT_ATTEMPTS} attempts "
                              "(a writer kept replacing runs)")

    # ------------------------------------------------------------------ housekeeping
    def _writable(self) -> None:
        if self.read_only:
            raise DedupIndexError("index opened read_only")

    def _shard_dir(self, s: int) -> Path:
        return self.root / "shards" / f"{s:03d}"

    def _shard_of(self, digest: bytes) -> int:
        return digest[0] * self.n_shards // 256

    def _sync_before_sweep(self) -> bool:
        """Open-time gate of the orphan sweep: fsync the root so the manifest just read is the durable one (a failed
        fsync in an earlier session may have left an older manifest durable, still listing files the sweep would
        delete). Returns False, after a warning, when the fsync failed: the sweep is then skipped. Never raises."""
        if not self.fsync:
            return True
        try:
            fsync_dir(self.root)
        except Exception as e:  # noqa: BLE001 - recorded; the sweep is skipped, the open goes on
            warn_post_commit(self.post_commit_warnings,
                             f"{self.root}: directory fsync at open failed; the orphan sweep is skipped (the files "
                             f"stay until a later open): {e!r}", stacklevel=3)
            return False
        return True

    def _remove_orphans(self, delete: bool = True) -> int:
        """Delete files no manifest entry refers to (leftovers of a crash, or superseded runs a reader still mapped
        when they were replaced). Only the lock holder may call this. A file the OS refuses to delete (Windows: a
        read_only open still maps it) is left and retried after later commits and at ``close``. Returns one more
        than the highest run number of any run file seen (kept, deleted or left), 0 if none, so the run-name
        high-water mark starts above every file that exists or existed at open. With ``delete=False`` it only scans."""
        sd = self.root / "shards"
        top = 0
        if not sd.is_dir():
            return top
        for d in sd.iterdir():
            if not d.is_dir():
                continue
            keep = {r["name"] for r in self._m["runs"].get(str(int(d.name)), [])} if d.name.isdigit() else set()
            for f in d.iterdir():
                m = _RUN_RE.match(f.name)
                if m:
                    top = max(top, int(m.group(1), 16) + 1)
                if delete and f.name not in keep:
                    unlink_or_defer(f, self._pending_delete)
        return top

    def _commit(self, new: dict[str, Any]) -> None:
        """Write ``new`` as the manifest and adopt it. Raises only before ``os.replace`` of the manifest succeeded,
        and then ``self._m`` is unchanged. Once the replace succeeded the manifest on disk IS ``new``, so it is
        adopted at once and nothing after it raises (a failing directory fsync is recorded and retried later).
        ``new["next_run"]`` is raised to the high-water mark first, so the disk records every name handed out."""
        new["next_run"] = max(int(new["next_run"]), self._next_run)
        tmp = self.root / (_MANIFEST + ".tmp")
        write_file(tmp, json.dumps(new, sort_keys=True).encode("utf-8"), self.fsync)
        replace_manifest(tmp, self.root / _MANIFEST)  # the commit point
        self._m = new
        self._sync_root_after_commit()

    def _sync_root_after_commit(self) -> None:
        """Directory fsync of the root after a committed manifest replace (POSIX durability of the rename). Never
        raises: a failure sets ``dir_sync_pending`` and warns; the next commit's fsync (which covers this rename too)
        or ``close`` retries it."""
        if not self.fsync:
            return
        try:
            fsync_dir(self.root)
        except Exception as e:  # noqa: BLE001 - post-commit: recorded and retried, never raised
            self.dir_sync_pending = True
            warn_post_commit(self.post_commit_warnings,
                             f"{self.root}: directory fsync after a committed manifest replace failed; the commit "
                             f"stands, the fsync is retried by the next commit and by close: {e!r}", stacklevel=4)
        else:
            self.dir_sync_pending = False
            release_deferred(self._sync_deferred, self._pending_delete)

    def _need_free(self, n_digests: int, what: str) -> None:
        ensure_free_disk(self.root, n_digests * DIGEST_LEN, self.min_free_bytes, what)

    def _compact_after_commit(self) -> None:
        """Post-commit housekeeping of a commit call (``flush``, an import chunk). Never raises: the caller's commit
        already happened, and an exception would read as "not committed". A failed compaction is stored in
        ``deferred_compaction_error`` (and warned about) and retried before the next commit, which raises if it
        fails again, so a shard never holds more than ``max_runs + 1`` runs."""
        retry_pending(self._pending_delete)
        try:
            self._compact_due()
        except Exception as e:  # noqa: BLE001 - recorded, warned, and re-raised by the next commit call
            self.deferred_compaction_error = e
            warn_post_commit(self.post_commit_warnings,
                             f"{self.root}: compaction after a successful commit failed and is deferred: {e!r}",
                             stacklevel=3)
        else:
            self.deferred_compaction_error = None

    def _retry_deferred_compaction(self) -> None:
        """Before a commit point: finish a compaction an earlier commit call had to defer (raises if it fails)."""
        if self.deferred_compaction_error is not None:
            self._compact_due()
            self.deferred_compaction_error = None

    def _run(self, shard: int, name: str, count: int) -> _Run:
        key = (shard, name)
        r = self._open.get(key)
        if r is not None:
            self._open.move_to_end(key)
            return r
        r = _Run(self._shard_dir(shard) / name, count)
        self._open[key] = r
        while len(self._open) > self._open_limit:
            self._open.popitem(last=False)[1].close()
        return r

    def _drop_run_handle(self, shard: int, name: str) -> None:
        r = self._open.pop((shard, name), None)
        if r is not None:
            r.close()

    def close(self) -> None:
        for r in getattr(self, "_open", {}).values():
            r.close()
        if hasattr(self, "_open"):
            self._open.clear()
        if self.dir_sync_pending and self._lock is not None:
            self._sync_root_after_commit()  # on success this releases the deferred victims into _pending_delete
        retry_pending(self._pending_delete)  # own maps are closed now; files a reader maps stay for the next writer
        if self._lock is not None:
            self._lock.release()
            self._lock = None

    def __enter__(self) -> "ExactDedupIndex":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ queries
    @property
    def committed_meta(self) -> Any:
        return self._m["meta"]

    @property
    def needs_flush(self) -> bool:
        return self._buffered >= self.max_buffer_digests

    @property
    def buffered(self) -> int:
        return self._buffered

    @property
    def committed_count(self) -> int:
        return int(self._m["count"])

    def __len__(self) -> int:
        return self.committed_count + self._buffered

    def run_counts(self) -> list[int]:
        return [len(self._m["runs"].get(str(s), [])) for s in range(self.n_shards)]

    def _in_runs(self, shard: int, digest: bytes) -> bool:
        runs = self._m["runs"].get(str(shard))
        if not runs:
            return False
        key = np.frombuffer(digest, dtype=f"S{DIGEST_LEN}")
        for r in runs:
            if self._run(shard, r["name"], r["count"]).contains(key):
                return True
        return False

    @staticmethod
    def _check_digest(digest: bytes) -> None:
        if not isinstance(digest, (bytes, bytearray)) or len(digest) != DIGEST_LEN:
            raise ValueError(f"digest must be {DIGEST_LEN} bytes")

    def contains(self, digest: bytes) -> bool:
        self._check_digest(digest)
        digest = bytes(digest)
        s = self._shard_of(digest)
        return digest in self._buf[s] or self._in_runs(s, digest)

    def check_and_add(self, digest: bytes) -> bool:
        """True when ``digest`` was already present (committed or buffered); otherwise buffer it and return False."""
        self._writable()
        self._check_digest(digest)
        digest = bytes(digest)
        s = self._shard_of(digest)
        if digest in self._buf[s] or self._in_runs(s, digest):
            return True
        self._buf[s].add(digest)
        self._buffered += 1
        return False

    # ------------------------------------------------------------------ commit
    def _new_run_name(self, m: dict[str, Any]) -> str:
        """Hand out the next run name from the high-water mark (never from ``m``, which may be an older manifest
        copy): the mark advances now, whether or not the write and commit that use the name then succeed."""
        n = self._next_run
        self._next_run = n + 1
        m["next_run"] = max(int(m["next_run"]), n + 1)
        return f"run_{n:08x}.bin"

    def _write_run(self, m: dict[str, Any], shard: int, arr: np.ndarray) -> dict[str, Any]:
        d = self._shard_dir(shard)
        make_dirs(d, self.fsync)
        name = self._new_run_name(m)
        tmp = d / (name + ".tmp")
        write_file(tmp, np.ascontiguousarray(arr), self.fsync)
        os.replace(tmp, d / name)
        if self.fsync:
            fsync_dir(d)
        return {"name": name, "count": int(arr.shape[0])}

    def flush(self, meta: Any = None) -> int:
        """Commit the buffer (and ``meta``, replacing the previous meta when not None). Returns digests committed.
        Raises only before the commit point (buffer and state then unchanged); see ``_compact_after_commit``."""
        self._writable()
        self._retry_deferred_compaction()
        self._need_free(self._buffered, "flush")
        new = copy.deepcopy(self._m)
        n = 0
        for s in range(self.n_shards):
            b = self._buf[s]
            if not b:
                continue
            arr = np.array(sorted(b), dtype=f"S{DIGEST_LEN}")
            arr = arr[self._new_mask(s, arr)]  # a bulk import may have added buffered digests: keep runs disjoint
            if arr.shape[0]:
                new["runs"].setdefault(str(s), []).append(self._write_run(new, s, arr))
                new["count"] += int(arr.shape[0])
                n += int(arr.shape[0])
        if meta is not None:
            new["meta"] = meta
        self._commit(new)  # commit point
        self._buf = [set() for _ in range(self.n_shards)]
        self._buffered = 0
        self._compact_after_commit()
        return n

    # ------------------------------------------------------------------ compaction
    def _compact_due(self) -> None:
        for s in range(self.n_shards):
            runs = self._m["runs"].get(str(s), [])
            if len(runs) > self.max_runs:
                self._merge(s, pick_merge_victims(runs, self.max_runs))

    def compact(self, shards: Optional[list[int]] = None) -> None:
        """Merge every run of the given shards (default all) into one."""
        self._writable()
        for s in (range(self.n_shards) if shards is None else shards):
            runs = self._m["runs"].get(str(s), [])
            if len(runs) > 1:
                self._merge(s, list(runs))
        retry_pending(self._pending_delete)

    def _merge(self, shard: int, victims: list[dict[str, Any]]) -> None:
        """Streaming k-way merge of ``victims`` by 16-bit prefix ranges; bounded by ``merge_ram_bytes``.
        The victims are opened privately (not through the LRU), so cache eviction cannot close them mid-merge.
        Raises only before its commit point; afterwards the superseded runs are deleted best effort."""
        self._need_free(sum(r["count"] for r in victims), f"merge of {len(victims)} runs in shard {shard}")
        d = self._shard_dir(shard)
        runs = [_Run(d / r["name"], r["count"]) for r in victims]
        new = copy.deepcopy(self._m)
        name = self._new_run_name(new)
        tmp = d / (name + ".tmp")
        total = 0
        try:
            arrs = [r.arr for r in runs]
            keyarr = _prefix_keys()
            bounds = [np.append(np.searchsorted(a, keyarr).astype(np.int64), a.shape[0]) for a in arrs]
            sizes = sum(bd[1:] - bd[:-1] for bd in bounds)
            cum = np.concatenate(([0], np.cumsum(sizes)))  # cum[j] = digests in ranges < j
            budget = max(1, self.merge_ram_bytes // (DIGEST_LEN * 3))
            with open(tmp, "wb") as out:
                lo = 0
                while lo < 65536:
                    hi = max(lo + 1, int(np.searchsorted(cum, cum[lo] + budget, side="right")) - 1)
                    hi = min(hi, 65536)
                    if cum[hi] > cum[lo]:
                        parts = [x[bd[lo]:bd[hi]] for x, bd in zip(arrs, bounds) if bd[hi] > bd[lo]]
                        merged = np.unique(np.concatenate(parts))
                        del parts
                        merged.tofile(out)
                        total += int(merged.shape[0])
                    lo = hi
                if self.fsync:
                    out.flush()
                    os.fsync(out.fileno())
            del arrs
        finally:
            for r in runs:
                r.close()
        os.replace(tmp, d / name)
        if self.fsync:
            fsync_dir(d)
        gone = {r["name"] for r in victims}
        before = sum(r["count"] for r in victims)
        new["runs"][str(shard)] = [r for r in new["runs"][str(shard)] if r["name"] not in gone] + \
            [{"name": name, "count": total}]
        new["count"] += total - before
        self._commit(new)  # commit point; a failure here leaves the old manifest and runs, the new file is an orphan
        for r in victims:
            self._drop_run_handle(shard, r["name"])
            if self.dir_sync_pending:
                self._sync_deferred.append(d / r["name"])  # the durable manifest may still list it (F136)
            else:
                unlink_or_defer(d / r["name"], self._pending_delete)

    # ------------------------------------------------------------------ bulk import of a v4 flat file
    def _new_mask(self, shard: int, keys: np.ndarray) -> np.ndarray:
        """Boolean mask of ``keys`` (sorted unique S20) that are in no committed run of ``shard``. The unflushed
        buffer is deliberately not consulted: a digest only in the buffer is lost by a crash, so a chunk must still
        commit it (``flush`` then drops the buffered copy that became redundant)."""
        mask = np.ones(keys.shape[0], dtype=bool)
        for r in self._m["runs"].get(str(shard), []):
            a = self._run(shard, r["name"], r["count"]).arr
            idx = np.searchsorted(a, keys)
            idx[idx >= a.shape[0]] = 0
            mask &= a[idx] != keys
        return mask

    def bulk_import_flat(self, path: Union[str, Path], *, chunk_digests: Optional[int] = None,
                         committed_bytes: Optional[int] = None) -> dict[str, int]:
        """Stream a flat file of concatenated 20-byte digests (v4 ``dedup_sha1.bin``) into the index.

        Reads ``chunk_digests`` (default ``merge_ram_bytes // 60``) at a time, never the whole file. Each chunk is
        committed with the manifest, and progress is stored under the resolved path + size + mtime, so an
        interrupted import resumes where it stopped. Does not touch the caller's buffer or ``meta``. Returns
        read/added/skipped counts for this call.
        """
        self._writable()
        p = Path(path)
        st = p.stat()
        size = st.st_size if committed_bytes is None else committed_bytes
        if size % DIGEST_LEN or size > st.st_size:
            raise DedupIndexError(f"{p.name}: committed size {size} is not a multiple of {DIGEST_LEN} within the file")
        chunk = chunk_digests or max(1, self.merge_ram_bytes // (DIGEST_LEN * 3))
        key = f"{p.resolve()}:{size}:{st.st_mtime_ns}"
        done = int(self._m["imports"].get(key, 0))
        read = added = 0
        with open(p, "rb") as fh:
            fh.seek(done)
            while done < size:
                self._retry_deferred_compaction()
                raw = fh.read(min(chunk * DIGEST_LEN, size - done))
                if not raw:
                    raise DedupIndexError(f"{p.name}: file shrank while importing")
                self._need_free(len(raw) // DIGEST_LEN, "bulk import chunk")
                arr = np.unique(np.frombuffer(raw, dtype=f"S{DIGEST_LEN}"))
                first = arr.view(np.uint8).reshape(-1, DIGEST_LEN)[:, 0].astype(np.int64)
                sid = first * self.n_shards // 256
                edges = np.searchsorted(sid, np.arange(self.n_shards + 1))
                new = copy.deepcopy(self._m)
                chunk_added = 0
                for s in range(self.n_shards):
                    part = arr[edges[s]:edges[s + 1]]
                    if part.shape[0] == 0:
                        continue
                    fresh = part[self._new_mask(s, part)]
                    if fresh.shape[0]:
                        new["runs"].setdefault(str(s), []).append(self._write_run(new, s, fresh))
                        new["count"] += int(fresh.shape[0])
                        chunk_added += int(fresh.shape[0])
                new["imports"][key] = done + len(raw)
                self._commit(new)  # commit point of this chunk
                done += len(raw)
                read += len(raw) // DIGEST_LEN
                added += chunk_added
                self._compact_after_commit()
        return {"read": read, "added": added, "skipped": read - added}

    def iter_committed(self, chunk: int = 65536) -> Iterator[bytes]:
        """Every digest committed at the time of THIS CALL (unordered across shards); for audits.

        Snapshot semantics: the call maps every run of the current manifest privately (outside the run cache) before
        it returns, and the iterator reads only those maps. Flushes, merges and compactions may run while it is
        consumed: they do not change what it yields and cannot make it fail (on POSIX a superseded run stays readable
        through the map; on Windows the writer cannot delete a mapped run and defers the deletion, as for a
        read_only open). The maps are closed when the iterator is exhausted or closed (``close()``, or garbage
        collection of an iterator that was never started). Digests are copied out ``chunk`` at a time, so no view into
        a map is held across a yield. Consume it on the thread that owns the index, like every other call."""
        snap: list[_Run] = []
        try:
            for s in range(self.n_shards):
                for r in self._m["runs"].get(str(s), []):
                    snap.append(_Run(self._shard_dir(s) / r["name"], r["count"]))
        except BaseException:
            for run in snap:
                run.close()
            raise
        return self._iter_snapshot(snap, chunk)

    @staticmethod
    def _iter_snapshot(snap: list[_Run], chunk: int) -> Iterator[bytes]:
        try:
            for run in snap:
                for off in range(0, run.arr.shape[0], chunk):
                    part = np.array(run.arr[off:off + chunk])
                    for x in part:
                        yield bytes(x).ljust(DIGEST_LEN, b"\0")
        finally:
            for run in snap:
                run.close()
