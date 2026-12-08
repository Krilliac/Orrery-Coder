"""Family-balanced text sample for training the v5 tokenizer ``tok32k_mix_v3`` (lane V5-E).

Families and sources
--------------------
Every v5 family except ``llm_filtered`` (off by default): ``code`` comes from the existing ml_v4 split
(``<split>/train/<lang>.jsonl`` for training, ``<split>/heldout/<lang>.jsonl`` for evaluation), sampled per language with
``train_multilang_tokenizer.sample_language`` (the sampler tok32k_ml_v2 was trained with: alpha 0.3 over language
sizes, a per-language floor, documents ``{path}\\n{code}`` up to 200,000 code bytes). Every other family streams its
registered sources (``v5/sources/*.json``) at their pinned revisions through ``stream_source.iter_documents``, one
file per call, and runs each document through the gate chain the v5 build uses for prose: ``ProseLicenceGate``
(licence_v5 policy) -> ``ProseHygieneGate`` -> ``ProseEnglishGate`` (prose_quality config). Only KEEP verdicts enter
the sample; drops and quarantines are counted by ``gate:reason``. The gated text (home paths redacted, C4-cleaned
where the profile says so) is what is written. Code rows are not re-gated: they are v4-admitted and carry the
aggregate label ``permissive``, which the v5 licence policy classes as unknown; the manifest records that.

Every sampled prose family has its own prose profile, ``open_licensed`` included, and is gated by it. A family
without a prose profile (none today; a custom ``prose_config`` can omit one) is quarantined ``unknown_family`` by the
gate, exactly as the real chain would do, unless ``--profile-alias FAMILY=PROFILE`` maps it to a profile; the alias is recorded in the
manifest and in the parameter fingerprint. Aliasing a family that has its own profile is refused. A source's
registry ``max_docs`` caps the documents read from it over the whole sample (the source is then marked capped).

Size and balance
----------------
Family shares are ``w ** alpha`` normalised (alpha 0.5) with a floor per family (default 4%): families below the floor
are fixed at it and the rest is re-normalised until no family is below (``compute_family_shares``). Default weights:
code 0.30, the remaining 0.70 split evenly over the English families (the repo has no family-mix weight config;
``family_mix.py`` takes weights per run). Train target per family = total * share. Each family also gets an eval
slice (default 20 MiB) that is disjoint from its training sample: code eval comes from the split's held-out files;
prose documents are routed train/eval by ``blake2b(seed|family|doc_id)`` against the eval fraction of the source's
targets. Exact dedup (16-byte blake2b of the written text) runs over the whole sample, train and eval, all families,
so no text appears twice anywhere. Within a family the sources run in name order; each source's target is the
family's remaining target divided by the sources still to run, so an exhausted source passes its share on. After all
families ran, the shortfall of families that could not fill their target goes to the families that did, in
proportion to their shares (one round; ``--no-redistribute`` turns it off).

Output (``--out-dir``)
----------------------
``train/<family>.jsonl`` and ``eval/<family>.jsonl``: one JSON object per line,
``{"id", "source", "url", "licence", "text"}``; UTF-8; the text is the exact document (JSONL keeps document
boundaries and CR/LF bytes exact, which a plain-text join could not). ``url`` and ``licence`` are the attribution
the licence gate checked (the upstream url, or null when the source has none, and the per-document licence string);
code rows carry ``url`` null and the split row's licence label. ``sample_manifest.json`` (schema
``orrery-v5-tok-sample-v1``): parameters, shares, per family the targets, bytes/chars/docs per split, file sha256s,
source revisions and files read, gate counts, licence counts (raw string and licence_v5 class) and the gate config
sha256. It has no timestamps, so the same inputs give the same manifest.
``sample_run.json`` holds wall time and peak RSS. ``state.json`` is the resume point, ``scratch/`` the transient
download directory (one source file at a time, deleted after use by the adapter).

Resume and memory
-----------------
Progress is committed (files flushed and fsynced, then ``state.json`` replaced atomically) every ``--commit-mb`` MB of
written text, every 5,000 processed documents, at every source-file end and at every code language. A restart
truncates the family files to the committed offsets, rebuilds the dedup set from the committed text and skips the
documents of the current source file that were already processed (the adapter re-reads a file in the same order),
so an interrupted run produces the same files as an uninterrupted one. A state written with other parameters is
refused. Every commit also checks the free space on the drive of ``--out-dir`` against ``--min-out-free-gb``
(default 20 GB) after saving the state, and stops with exit 4 below it.

Failures: an error from the sampler's own writes (sample files, state, manifest, run file) and a local-disk error
while a source is read (disk full, quota, read-only, or an error naming the scratch directory) stop the run
(``LocalWriteError``, exit 6); they are never recorded against a source. A source error is terminal (gated, schema,
spec, disabled: recorded, not retried) or transient (network / Hub): recorded with a count, and retried on the next
run of the same ``--out-dir`` while the count is at most ``--max-source-retries`` (default 3). A retryable failure
stops the round at that source (later sources and families wait), and the retry resumes after the last processed
document, so a recovered sample has the same files as an uninterrupted run; its manifest differs only in the
source's ``recovered_failures`` list. The redistribution waits until no retryable failure is left, and the sample
is only marked done when none is, so a rerun retries.
Memory: the dedup set (about 90 bytes per sampled document, ~70 MB at 3 GB of 4 KB documents), one code
language's sampled documents (bounded by that language's budget, ~40 MB at the default size), the adapter's
row-group / line buffers; never the sample.

Ownership / thread affinity: one ``Sampler`` per output directory (an OS lock on ``<out-dir>/.fetch.lock`` enforces
it), used from one thread. Downloaded data is parsed as parquet/JSON only, never executed.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

_FACTORY = Path(__file__).resolve().parent.parent
_REPO = _FACTORY.parent.parent
for _p in (str(_FACTORY), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fetch_multilang_corpus as _fm  # noqa: E402
from corpus_paths import checked_path  # noqa: E402
from import_external.framework import GateChain, Row, RunContext, Verdict  # noqa: E402
from orrery.artifact_paths import portable_path  # noqa: E402
from v5 import stream_source as ss  # noqa: E402
from v5.licence_v5 import LicencePolicyV5  # noqa: E402
from v5.prose_gates import ProseEnglishGate, ProseHygieneGate, ProseLicenceGate, v5_config_sha256  # noqa: E402
from v5.prose_quality import ProseConfig  # noqa: E402

SCHEMA = "orrery-v5-tok-sample-v1"
STATE_SCHEMA = "orrery-v5-tok-sample-state-v1"
MANIFEST_NAME = "sample_manifest.json"
RUN_NAME = "sample_run.json"
STATE_NAME = "state.json"
SPLITS = ("train", "eval")
CODE_FAMILY = "code"
FAMILIES_V3 = ("code", "web_rule", "open_licensed", "qa", "wiki", "books_pd", "textbooks", "papers")
OFF_FAMILIES = ("llm_filtered",)
DEFAULT_TOTAL_BYTES = 3_000_000_000
DEFAULT_ALPHA = 0.5
DEFAULT_FLOOR = 0.04
DEFAULT_EVAL_BYTES = 20 * 1024 ** 2
DEFAULT_CODE_WEIGHT = 0.30
DEFAULT_SEED = 20261207
DEFAULT_COMMIT_BYTES = 32 * 1024 ** 2
COMMIT_DOCS = 5_000
DIGEST_BYTES = 16
SHORT_TOLERANCE = 0.99
DEFAULT_MIN_OUT_FREE_BYTES = 20 * 1024 ** 3
DEFAULT_MAX_SOURCE_RETRIES = 3
WEIGHTS_SOURCE_DEFAULT = ("built-in default: code 0.30, the other 0.70 split evenly over the English families "
                          "(no family-mix weight config exists in the repo)")

Lister = Callable[[ss.SourceSpec], ss.Listing]
Fetcher = Callable[[ss.SourceSpec, str, Path], Path]
SizesFn = Callable[[ss.SourceSpec, list[str]], Mapping[str, Optional[int]]]


class SampleError(RuntimeError):
    """The sample cannot be built or resumed as asked (bad parameters, state mismatch, damaged files)."""


class LocalWriteError(RuntimeError):
    """An OS error from the sampler's own writes (sample files, state, scratch housekeeping).

    Deliberately not an ``OSError``: the per-source handlers record OSErrors as source failures, and a local write
    failure is not one; it stops the run."""


@contextlib.contextmanager
def _local_io(what: str) -> Any:
    try:
        yield
    except OSError as exc:
        raise LocalWriteError(f"{what}: {type(exc).__name__}: {exc}") from exc


# disk full / quota / read-only: local whatever the operation (errno; Windows ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL)
_LOCAL_DISK_ERRNOS = frozenset(e for e in (errno.ENOSPC, getattr(errno, "EDQUOT", None), errno.EROFS)
                               if e is not None)
_LOCAL_DISK_WINERRORS = frozenset((39, 112))


def _local_disk_error(exc: OSError, scratch_dir: Path) -> bool:
    """True for an OSError from the local disk rather than the network or the Hub while a source was read: a full,
    over-quota or read-only disk, or an error that names the scratch directory or a path inside it (a download that
    could not be written or opened there). Connection and timeout errors are never local."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return False
    if exc.errno in _LOCAL_DISK_ERRNOS or getattr(exc, "winerror", None) in _LOCAL_DISK_WINERRORS:
        return True
    try:
        root = Path(scratch_dir).resolve()
    except OSError:
        return False
    for name in (exc.filename, exc.filename2):
        if isinstance(name, (str, os.PathLike)) and name:
            try:
                p = Path(name).resolve()
            except OSError:
                continue
            if p == root or p.is_relative_to(root):
                return True
    return False


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------------------------
# shares
# --------------------------------------------------------------------------------------------------------------
def default_family_weights(families: Sequence[str] = FAMILIES_V3) -> dict[str, float]:
    """Code 0.30 and the remaining 0.70 split evenly over the other families (all of them when code is absent)."""
    fams = list(dict.fromkeys(families))
    if not fams:
        raise SampleError("no families")
    others = [f for f in fams if f != CODE_FAMILY]
    if CODE_FAMILY not in fams:
        return {f: 1.0 / len(fams) for f in fams}
    if not others:
        return {CODE_FAMILY: 1.0}
    rest = (1.0 - DEFAULT_CODE_WEIGHT) / len(others)
    return {f: (DEFAULT_CODE_WEIGHT if f == CODE_FAMILY else rest) for f in fams}


def compute_family_shares(weights: Mapping[str, float], alpha: float = DEFAULT_ALPHA,
                          floor: float = DEFAULT_FLOOR) -> dict[str, float]:
    """Shares proportional to ``w ** alpha``, each at least ``floor``; they sum to 1.

    Water-filling: every family whose tempered share falls below the floor is fixed at the floor and the remaining
    mass is spread over the others in proportion to ``w ** alpha``; repeated until no free family is below the floor.
    Raises ``SampleError`` for an empty mapping, a weight that is not a positive finite number, ``alpha <= 0``, a
    negative floor, or ``floor * families > 1``.
    """
    if not weights:
        raise SampleError("no family weights")
    for fam, w in weights.items():
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
            raise SampleError(f"family {fam!r}: weight must be a positive finite number, got {w!r}")
    if not (isinstance(alpha, (int, float)) and math.isfinite(alpha) and alpha > 0):
        raise SampleError(f"alpha must be a positive finite number, got {alpha!r}")
    if not (isinstance(floor, (int, float)) and math.isfinite(floor) and floor >= 0):
        raise SampleError(f"floor must be a non-negative number, got {floor!r}")
    n = len(weights)
    if floor * n > 1.0 + 1e-12:
        raise SampleError(f"floor {floor} x {n} families exceeds 1")
    tempered = {f: float(w) ** float(alpha) for f, w in weights.items()}
    fixed: set[str] = set()
    while True:
        free = [f for f in tempered if f not in fixed]
        if not free:
            return {f: 1.0 / n for f in tempered}
        mass = 1.0 - floor * len(fixed)
        total = sum(tempered[f] for f in free)
        shares = {f: (floor if f in fixed else mass * tempered[f] / total) for f in tempered}
        low = [f for f in free if shares[f] < floor]
        if not low:
            return shares
        fixed.update(low)


def plan_targets(shares: Mapping[str, float], total_bytes: int, eval_bytes: int) -> dict[str, dict[str, int]]:
    if total_bytes <= 0 or eval_bytes <= 0:
        raise SampleError("total and eval bytes must be positive")
    return {f: {"train": int(round(total_bytes * s)), "eval": int(eval_bytes)} for f, s in shares.items()}


def parse_weights(text: str) -> dict[str, float]:
    """``code=0.3,wiki=0.1`` -> mapping (validated by ``compute_family_shares``)."""
    out: dict[str, float] = {}
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        name, sep, value = part.partition("=")
        if not sep:
            raise SampleError(f"weight {part!r} is not FAMILY=WEIGHT")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise SampleError(f"weight {part!r} is not a number") from None
    return out


def parse_aliases(items: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        fam, sep, prof = item.partition("=")
        if not sep or not fam or not prof:
            raise SampleError(f"--profile-alias {item!r} is not FAMILY=PROFILE")
        out[fam.strip()] = prof.strip()
    return out


# --------------------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------------------
def text_digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=DIGEST_BYTES).digest()


def route_unit(seed: int, family: str, doc_id: str) -> float:
    """Deterministic number in [0, 1) for a document (train/eval routing)."""
    h = hashlib.blake2b(f"{seed}|{family}|{doc_id}".encode("utf-8", "surrogatepass"), digest_size=8).digest()
    return int.from_bytes(h, "big") / float(1 << 64)


def glob_literal(name: str) -> str:
    """A glob matching exactly ``name`` (``*``, ``?`` and ``[`` bracketed, as ``stream_cli --smallest`` does)."""
    return "".join(f"[{c}]" if c in "*?[" else c for c in name)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_sample_texts(path: Path) -> Any:
    """Texts of one sample file, in file order (one JSON object per line)."""
    with open(path, "rb") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)["text"]


def _encodable(text: str) -> Optional[bytes]:
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates: not UTF-8 text
        return None


def _bump(d: dict[str, int], key: str, n: int = 1) -> None:
    d[key] = int(d.get(key, 0)) + n


def _family_stats() -> dict[str, Any]:
    return {f"{s}_{k}": 0 for s in SPLITS for k in ("bytes", "chars", "docs")}


def _source_state() -> dict[str, Any]:
    return {**_family_stats(), "files_done": [], "file": None, "file_docs_seen": 0, "exhausted": False,
            "capped": False, "failed": None, "failure_kind": None, "failures": 0, "failure_history": [],
            "rows_in": 0, "dropped": {},
            "quarantined": {}, "duplicate": 0, "unencodable": 0, "licence_counts": {}, "licence_class_counts": {},
            "adapter": {}}


def manifest_file(sample_dir: Path, family: str, split: str, info: Mapping[str, Any]) -> Path:
    """The path of one family file listed in a manifest, after checking it is exactly ``<split>/<family>.jsonl``.

    Raises ``SampleError`` for an unknown family or split, or any other recorded path (absolute, ``..``, another
    name): a manifest is data, and its paths are never joined unchecked."""
    want = f"{split}/{family}.jsonl"
    if family not in FAMILIES_V3 or split not in SPLITS or info.get("path") != want:
        raise SampleError(f"manifest lists {info.get('path')!r} for {family}/{split}; expected {want!r}")
    return Path(sample_dir) / split / f"{family}.jsonl"


# --------------------------------------------------------------------------------------------------------------
# per-family output files
# --------------------------------------------------------------------------------------------------------------
class FamilyFiles:
    """Append handles for one family's train and eval JSONL, truncated to the committed offsets on open.

    Owned by the sampler thread; ``close`` releases both handles. Raises ``SampleError`` when a file is shorter than
    its committed offset (it was damaged or replaced outside the sampler)."""

    def __init__(self, out_dir: Path, family: str, offsets: Mapping[str, int]):
        self.paths = {s: out_dir / s / f"{family}.jsonl" for s in SPLITS}
        self.fh: dict[str, Any] = {}
        try:
            for split, path in self.paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                checked_path(path, for_write=True)
                want = int(offsets.get(split, 0))
                if path.exists():
                    if path.stat().st_size < want:
                        raise SampleError(f"{path} is shorter than its committed offset {want}")
                    fh = open(path, "r+b")
                else:
                    if want:
                        raise SampleError(f"{path} is missing but the state has {want} committed bytes")
                    fh = open(path, "w+b")
                fh.truncate(want)
                fh.seek(want)
                self.fh[split] = fh
        except BaseException:
            self.close()
            raise

    def write(self, split: str, data: bytes) -> None:
        self.fh[split].write(data)

    def offsets(self) -> dict[str, int]:
        return {s: int(fh.tell()) for s, fh in self.fh.items()}

    def sync(self) -> None:
        for fh in self.fh.values():
            fh.flush()
            os.fsync(fh.fileno())

    def close(self) -> None:
        for fh in self.fh.values():
            fh.close()
        self.fh = {}


# --------------------------------------------------------------------------------------------------------------
# sampler
# --------------------------------------------------------------------------------------------------------------
class Sampler:
    """Builds (or resumes) one sample directory. See the module docstring for the contract.

    ``lister`` / ``fetcher`` / ``sizes_fn`` are injectable for offline tests (defaults: the Hub through
    ``stream_source``). ``crash_after_docs`` is a test hook: raise after that many written documents in this call.
    """

    def __init__(self, out_dir: Path, *, families: Sequence[str] = FAMILIES_V3,
                 weights: Optional[Mapping[str, float]] = None, weights_source: str = WEIGHTS_SOURCE_DEFAULT,
                 total_bytes: int = DEFAULT_TOTAL_BYTES, alpha: float = DEFAULT_ALPHA, floor: float = DEFAULT_FLOOR,
                 eval_bytes: int = DEFAULT_EVAL_BYTES, seed: int = DEFAULT_SEED,
                 code_split_dir: Optional[Path] = None, sources_dir: Optional[Path] = None,
                 profile_aliases: Optional[Mapping[str, str]] = None, file_order: str = "name",
                 redistribute: bool = True, commit_bytes: int = DEFAULT_COMMIT_BYTES,
                 min_free_bytes: int = ss.DEFAULT_MIN_FREE_BYTES, scratch_dir: Optional[Path] = None,
                 min_out_free_bytes: int = DEFAULT_MIN_OUT_FREE_BYTES,
                 max_source_retries: int = DEFAULT_MAX_SOURCE_RETRIES,
                 lister: Optional[Lister] = None, fetcher: Optional[Fetcher] = None,
                 sizes_fn: Optional[SizesFn] = None, prose_config: Optional[ProseConfig] = None,
                 licence_policy: Optional[LicencePolicyV5] = None, base_gate_sha256: Optional[str] = None,
                 crash_after_docs: Optional[int] = None,
                 row_filter: Optional[Callable[[dict[str, Any]], bool]] = None,
                 row_filter_id: Optional[str] = None):
        self.out_dir = Path(out_dir)
        if (row_filter is None) != (row_filter_id is None):
            raise SampleError("row_filter and row_filter_id (its identity/version, kept in the resume state) "
                              "must be given together")
        self.row_filter, self.row_filter_id = row_filter, row_filter_id
        self.families = list(dict.fromkeys(families))
        bad = [f for f in self.families if f not in FAMILIES_V3]
        if bad:
            raise SampleError(f"unknown or disabled families {bad}; v3 families are {FAMILIES_V3}")
        self.weights = dict(weights) if weights is not None else default_family_weights(self.families)
        if sorted(self.weights) != sorted(self.families):
            raise SampleError(f"weights {sorted(self.weights)} must name exactly the families {sorted(self.families)}")
        self.weights_source = weights_source
        self.alpha, self.floor, self.seed = float(alpha), float(floor), int(seed)
        self.total_bytes, self.eval_bytes = int(total_bytes), int(eval_bytes)
        self.shares = compute_family_shares(self.weights, self.alpha, self.floor)
        self.base_targets = plan_targets(self.shares, self.total_bytes, self.eval_bytes)
        if file_order not in ("name", "size"):
            raise SampleError("file_order must be 'name' or 'size'")
        self.file_order = file_order
        self.redistribute = bool(redistribute)
        self.commit_bytes = max(1, int(commit_bytes))
        self.min_free_bytes = int(min_free_bytes)
        self.min_out_free_bytes = int(min_out_free_bytes)
        if int(max_source_retries) < 0:
            raise SampleError("max_source_retries must be >= 0")
        self.max_source_retries = int(max_source_retries)
        self.scratch_dir = Path(scratch_dir) if scratch_dir is not None else self.out_dir / "scratch"
        self.lister: Lister = lister or ss.hub_lister
        self.fetcher = fetcher
        self.sizes_fn = sizes_fn
        self.crash_after_docs = crash_after_docs
        self.code_split_dir = Path(code_split_dir) if code_split_dir is not None else None
        if CODE_FAMILY in self.families and self.code_split_dir is None:
            raise SampleError("the code family needs code_split_dir (the ml_v4 split)")
        self.registry = ss.load_registry(sources_dir)
        self.prose_cfg = prose_config or ProseConfig.load()
        self.policy = licence_policy or LicencePolicyV5.load()
        if base_gate_sha256 is None:
            from import_external.pipeline import GateConfig
            base_gate_sha256 = GateConfig.load().sha256()
        self.base_gate_sha256 = base_gate_sha256
        self.gate_sha256 = v5_config_sha256(self.base_gate_sha256, self.prose_cfg, self.policy)
        self.aliases = dict(profile_aliases or {})
        for fam, prof in self.aliases.items():
            if fam not in self.families or fam == CODE_FAMILY:
                raise SampleError(f"--profile-alias names {fam!r}, which is not a sampled prose family")
            if fam in self.prose_cfg.families():
                raise SampleError(f"--profile-alias {fam}={prof}: {fam!r} has its own prose profile; only a family "
                                  "without one may be aliased")
            if prof not in self.prose_cfg.families():
                raise SampleError(f"--profile-alias target {prof!r} is not a prose profile "
                                  f"({sorted(self.prose_cfg.families())})")
        self.chain = GateChain([ProseLicenceGate(self.policy), ProseHygieneGate(self.prose_cfg),
                                ProseEnglishGate(self.prose_cfg)])
        self.ctx = RunContext()
        self.state_path = self.out_dir / STATE_NAME
        self.state: dict[str, Any] = {}
        self.seen: set[bytes] = set()
        self._files: dict[str, FamilyFiles] = {}
        self._uncommitted_bytes = 0
        self._uncommitted_docs = 0
        self._written_this_call = 0
        self._listings: dict[str, ss.Listing] = {}

    # ---------------------------------------------------------------- parameters / state
    def family_sources(self, family: str) -> list[ss.SourceSpec]:
        return sorted((s for s in self.registry.values() if s.family == family), key=lambda s: s.name)

    def params(self) -> dict[str, Any]:
        code_id: Optional[dict[str, Any]] = None
        if CODE_FAMILY in self.families:
            code_id = self._code_identity()
        code_sampler: Optional[dict[str, Any]] = None
        if code_id:
            code_sampler = {"alpha": self._tmt().DEFAULT_ALPHA, "min_lang_frac": self._code_min_lang_frac(),
                            "max_doc_bytes": self._tmt().DEFAULT_MAX_DOC_BYTES}
            if self.row_filter_id is not None:  # absent without a filter, so states written before it stay valid
                code_sampler["row_filter"] = self.row_filter_id
        return {
            "families": self.families, "weights": {f: self.weights[f] for f in sorted(self.weights)},
            "weights_source": self.weights_source, "alpha": self.alpha, "floor": self.floor,
            "total_bytes": self.total_bytes, "eval_bytes_per_family": self.eval_bytes, "seed": self.seed,
            "file_order": self.file_order, "redistribute": self.redistribute,
            "profile_aliases": {k: self.aliases[k] for k in sorted(self.aliases)},
            "gate_config_sha256": self.gate_sha256,
            "sources": {f: [{"name": s.name, "dataset_id": s.dataset_id, "revision": s.revision,
                             "enabled": s.enabled, "max_docs": s.max_docs} for s in self.family_sources(f)]
                        for f in self.families if f != CODE_FAMILY},
            "code_split": code_id,
            "code_sampler": code_sampler,
        }

    @staticmethod
    def _tmt() -> Any:
        import train_multilang_tokenizer as tmt
        return tmt

    def _code_min_lang_frac(self) -> float:
        tmt = self._tmt()
        return tmt.DEFAULT_MIN_LANG_BYTES / tmt.DEFAULT_SAMPLE_BYTES  # tok32k_ml_v2: 4 MB floor at a 300 MB sample

    def _code_identity(self) -> dict[str, Any]:
        tmt = self._tmt()
        assert self.code_split_dir is not None
        gen_dir, manifest = tmt._split_snapshot(self.code_split_dir)
        top = self.code_split_dir / "split_manifest.json"
        return {"dir": portable_path(self.code_split_dir, self.out_dir), "generation_dir": gen_dir.name,
                "split_manifest_sha256": file_sha256(top) if top.is_file() else None,
                "languages": tmt.discover_languages(self.code_split_dir)}

    def _load_or_init_state(self) -> None:
        params = self.params()
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            if st.get("schema") != STATE_SCHEMA:
                raise SampleError(f"{self.state_path} is not a tok-sample state file")
            if st.get("params") != json.loads(json.dumps(params)):
                raise SampleError(f"{self.state_path} was written with other parameters; use a fresh --out-dir "
                                  "(or the original parameters)")
            self.state = st
            return
        self.state = {"schema": STATE_SCHEMA, "params": params, "round": 1,
                      "targets": {f: dict(self.base_targets[f]) for f in self.families},
                      "families": {f: {"offsets": {s: 0 for s in SPLITS}, **_family_stats(),
                                       "sources": {}, "code": {"train": {}, "eval": {}}} for f in self.families},
                      "redistribution": None, "complete": False}
        _fm.atomic_write_json(self.state_path, self.state)

    def _rebuild_seen(self) -> None:
        """Dedup set from the committed text of every family file (the files are truncated to those offsets)."""
        self.seen = set()
        for fam in self.families:
            for split in SPLITS:
                path = self.out_dir / split / f"{fam}.jsonl"
                want = int(self.state["families"][fam]["offsets"][split])
                if not path.exists() or want == 0:
                    continue
                with open(path, "rb") as fh:
                    read = 0
                    for line in fh:
                        read += len(line)
                        if read > want:
                            break
                        if line.strip():
                            self.seen.add(text_digest(json.loads(line)["text"]))

    def _files_for(self, family: str) -> FamilyFiles:
        if family not in self._files:
            with _local_io(f"opening the {family} sample files"):
                self._files[family] = FamilyFiles(self.out_dir, family, self.state["families"][family]["offsets"])
        return self._files[family]

    def check_out_free(self) -> None:
        """``DiskLowError`` when the drive of ``out_dir`` has less free space than ``min_out_free_bytes``."""
        with _local_io(f"checking free space on {self.out_dir}"):
            ss.check_free_space([self.out_dir], self.min_out_free_bytes)

    def commit(self) -> None:
        """Make everything written so far durable (fsync, then the state), then check the out_dir floor.

        The check comes after the save so that stopping on it loses nothing: a resume continues from here."""
        with _local_io(f"committing {self.out_dir}"):
            for fam, files in self._files.items():
                files.sync()
                self.state["families"][fam]["offsets"] = files.offsets()
            _fm.atomic_write_json(self.state_path, self.state)
        self._uncommitted_bytes = 0
        self._uncommitted_docs = 0
        self.check_out_free()

    def _maybe_commit(self) -> None:
        if self._uncommitted_bytes >= self.commit_bytes or self._uncommitted_docs >= COMMIT_DOCS:
            self.commit()

    def _close_files(self) -> None:
        for files in self._files.values():
            files.close()
        self._files = {}

    # ---------------------------------------------------------------- writing
    def _write(self, family: str, split: str, record: dict[str, Any], data: bytes, digest: bytes,
               *acc: dict[str, Any]) -> None:
        """Append one record; ``data`` is the UTF-8 of ``record["text"]`` and ``digest`` its ``text_digest``."""
        line = json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
        files = self._files_for(family)
        with _local_io(f"writing {split}/{family}.jsonl"):
            files.write(split, line)
        n_chars = len(record["text"])
        for d in (self.state["families"][family], *acc):
            _bump(d, f"{split}_bytes", len(data))
            _bump(d, f"{split}_chars", n_chars)
            _bump(d, f"{split}_docs")
        self.seen.add(digest)
        self._uncommitted_bytes += len(data)
        self._written_this_call += 1
        if self.crash_after_docs is not None and self._written_this_call >= self.crash_after_docs:
            raise RuntimeError(f"test crash after {self._written_this_call} written documents")

    # ---------------------------------------------------------------- prose families
    def _gate(self, doc: Mapping[str, Any], gate_family: str, sst: dict[str, Any]) -> Optional[tuple[str, str]]:
        up: dict[str, Any] = {"v5_family": gate_family, "content_kind": "text", "doc_id": doc["doc_id"],
                              "source_id": doc["source_id"]}
        if doc.get("url"):
            up["url"] = doc["url"]
        row = Row(row_id=str(doc["doc_id"]), source=str(doc["source_id"]), text=doc["text"], upstream=up,
                  licence_meta={"license": doc["licence"]})
        out = self.chain.run(row, self.ctx)
        if out.verdict is Verdict.DROP:
            _bump(sst["dropped"], f"{out.gate}:{out.reason}")
            return None
        if out.verdict is Verdict.QUARANTINE:
            _bump(sst["quarantined"], f"{out.gate}:{out.reason}")
            return None
        cls = row.licence_meta.get("licence_class")
        cls_name = "+".join(cls) if isinstance(cls, list) else str(cls)
        return str(row.text), cls_name

    def _source_targets(self, family: str, sources: list[ss.SourceSpec], idx: int) -> tuple[int, int]:
        fst = self.state["families"][family]
        tgt = self.state["targets"][family]
        prior = [fst["sources"].get(s.name, {}) for s in sources[:idx]]
        left = len(sources) - idx
        t = max(0, tgt["train"] - sum(int(p.get("train_bytes", 0)) for p in prior)) // left
        e = max(0, tgt["eval"] - sum(int(p.get("eval_bytes", 0)) for p in prior)) // left
        return t, e

    @staticmethod
    def _source_done(sst: Mapping[str, Any], t: int, e: int) -> bool:
        return bool(sst["exhausted"] or sst["failed"]) or (sst["train_bytes"] >= t and sst["eval_bytes"] >= e)

    def _listing(self, spec: ss.SourceSpec) -> ss.Listing:
        if spec.name not in self._listings:
            self._listings[spec.name] = self.lister(spec)
        return self._listings[spec.name]

    def _ordered_files(self, spec: ss.SourceSpec) -> list[str]:
        listing = self._listing(spec)
        files = ss.plan_files(spec, lambda _s: listing)
        if self.file_order == "size":
            sizes = (self.sizes_fn or _hub_sizes)(spec, files)
            big = float("inf")
            files = sorted(files, key=lambda f: (sizes.get(f) if sizes.get(f) is not None else big, f))
        return files

    @staticmethod
    def _cap_reached(spec: ss.SourceSpec, sst: dict[str, Any]) -> bool:
        """The registry ``max_docs`` caps the documents read from a source over the whole sample (``rows_in``);
        reaching it marks the source capped and exhausted (its family's remaining target passes on)."""
        if spec.max_docs is None or int(sst["rows_in"]) < spec.max_docs:
            return False
        sst["capped"] = sst["exhausted"] = True
        return True

    def _sample_source(self, family: str, spec: ss.SourceSpec, t: int, e: int) -> None:
        fst = self.state["families"][family]
        sst = fst["sources"].setdefault(spec.name, _source_state())
        if self._source_done(sst, t, e) or self._cap_reached(spec, sst):
            return
        p_eval = e / (t + e) if (t + e) > 0 else 0.0
        gate_family = self.aliases.get(family, family)
        files = self._ordered_files(spec)
        with _local_io(f"creating {self.scratch_dir}"):
            self.scratch_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            if fname in sst["files_done"]:
                continue
            if self._source_done(sst, t, e) or self._cap_reached(spec, sst):
                break
            # one file per call and no per-call cap: the spec's max_docs is enforced here, over the whole sample
            one = ss.parse_spec({**spec.to_dict(), "file_globs": [glob_literal(fname)], "exclude_globs": [],
                                 "max_files": 1, "max_docs": None})
            adapter_state = self.scratch_dir / f"{spec.name}.adapter-state.json"
            if adapter_state.exists():
                with _local_io(f"removing {adapter_state}"):
                    checked_path(adapter_state).unlink()  # each call re-reads its file from row 0; skipping is ours
            skip = int(sst["file_docs_seen"]) if sst["file"] == fname else 0
            sst["file"], sst["file_docs_seen"] = fname, skip
            finished = {"done": False}
            stats: dict[str, Any] = {}

            def on_end(_name: str, _n: int, _f: dict[str, bool] = finished) -> None:
                _f["done"] = True

            listing = self._listing(spec)
            gen = ss.iter_documents(one, self.scratch_dir, adapter_state, fetcher=self.fetcher,
                                    lister=lambda _s: listing, min_free_bytes=self.min_free_bytes,
                                    on_file_end=on_end, stats=stats)
            with contextlib.closing(gen):
                for i, doc in enumerate(gen):
                    if i < skip:
                        continue
                    if self._cap_reached(spec, sst):
                        break
                    sst["rows_in"] += 1
                    self._uncommitted_docs += 1
                    self._take(family, gate_family, doc, sst, t, e, p_eval)
                    sst["file_docs_seen"] = i + 1
                    if self._source_done(sst, t, e):
                        break
                    self._maybe_commit()
            if finished["done"]:
                sst["files_done"].append(fname)
                sst["file"], sst["file_docs_seen"] = None, 0
                for k in ("skipped_rows", "oversize_lines", "bad_lines", "unknown_licence"):
                    _bump(sst["adapter"], k, int(stats.get(k, 0)))
            self.commit()
        if not self._source_done(sst, t, e) and all(f in sst["files_done"] for f in files):
            sst["exhausted"] = True
            self.commit()

    def _take(self, family: str, gate_family: str, doc: Mapping[str, Any], sst: dict[str, Any], t: int, e: int,
              p_eval: float) -> None:
        gated = self._gate(doc, gate_family, sst)
        if gated is None:
            return
        text, cls = gated
        data = _encodable(text)
        if data is None:
            sst["unencodable"] += 1
            return
        digest = text_digest(text)
        if digest in self.seen:
            sst["duplicate"] += 1
            return
        t_full, e_full = sst["train_bytes"] >= t, sst["eval_bytes"] >= e
        want_eval = route_unit(self.seed, family, str(doc["doc_id"])) < p_eval
        split = "eval" if (want_eval and not e_full) or t_full else "train"
        licence = str(doc["licence"])
        _bump(sst["licence_counts"], licence)
        _bump(sst["licence_class_counts"], cls)
        # url + licence: the attribution the licence gate checked (CC-BY / CC-BY-SA / GFDL prose needs it kept)
        record = {"id": doc["doc_id"], "source": doc["source_id"], "url": doc.get("url") or None,
                  "licence": licence, "text": text}
        self._write(family, split, record, data, digest, sst)

    def _sample_prose_family(self, family: str) -> bool:
        """Run the family's sources in name order. Returns True when a retryable (transient) failure stopped it.

        The round stops at that source: running the later sources first would give them targets computed without
        the failed source's share and change the order of the written documents. Stopping keeps the document
        sequence of an uninterrupted run, so the rerun that retries the source writes the same bytes."""
        fst = self.state["families"][family]
        for spec in self.family_sources(family):
            if not spec.enabled:  # recorded, never sampled, and takes no share of the family target
                sst = fst["sources"].setdefault(spec.name, _source_state())
                sst["failed"] = f"disabled: {spec.disabled_reason or 'no reason recorded'}"
                sst["skipped"] = True
        sources = [s for s in self.family_sources(family) if s.enabled]
        for idx, spec in enumerate(sources):
            sst = fst["sources"].setdefault(spec.name, _source_state())
            if sst["failed"]:
                if self._retryable(sst):
                    return True
                continue  # final (terminal, or out of retries): the later sources take over its share
            t, e = self._source_targets(family, sources, idx)
            try:
                self._sample_source(family, spec, t, e)
            except (ss.GatedError, ss.SchemaError, ss.SourceDisabledError, ss.SpecError) as exc:
                self._record_failure(family, spec, exc, transient=False)
            except (ss.DiskLowError, LocalWriteError):
                raise  # local conditions, not the source's: stop the run
            except Exception as exc:  # network / Hub errors are recorded per source; anything else is a bug
                from fetch_multilang_corpus import _status_code
                if isinstance(exc, OSError) and _local_disk_error(exc, self.scratch_dir):
                    raise LocalWriteError(f"scratch {self.scratch_dir}: {type(exc).__name__}: {exc}") from exc
                if isinstance(exc, OSError) or _status_code(exc) is not None:
                    self._record_failure(family, spec, exc, transient=True)
                else:
                    raise
            log(f"[sample] {family}/{spec.name}: train {sst['train_bytes']:,} B ({sst['train_docs']:,} docs), "
                f"eval {sst['eval_bytes']:,} B; rows {sst['rows_in']:,}, exhausted={sst['exhausted']}, "
                f"failed={sst['failed']}")
            if sst["failed"] and self._retryable(sst):
                log(f"[sample] stopping the round at {family}/{spec.name}; rerun to retry it")
                return True
        return False

    def _record_failure(self, family: str, spec: ss.SourceSpec, exc: BaseException, *, transient: bool) -> None:
        """Record a source failure and commit. A transient failure keeps the current file and its processed-document
        count: the commit makes them match the written files, so a retry resumes after the last processed document
        exactly as a crash resume does."""
        sst = self.state["families"][family]["sources"][spec.name]
        sst["failed"] = f"{type(exc).__name__}: {exc}"[:500]
        sst["failure_kind"] = "transient" if transient else "terminal"
        sst["failures"] = int(sst.get("failures", 0)) + 1
        sst.setdefault("failure_history", []).append(sst["failed"])
        if not transient:
            sst["file"], sst["file_docs_seen"] = None, 0
        log(f"[sample] SOURCE FAILED ({sst['failure_kind']}, {sst['failures']}x) {family}/{spec.name}: "
            f"{sst['failed']}")
        self.commit()

    def _retryable(self, sst: Mapping[str, Any]) -> bool:
        return bool(sst.get("failed")) and sst.get("failure_kind") == "transient" and not sst.get("skipped") \
            and int(sst.get("failures", 0)) <= self.max_source_retries

    def _retryable_sources(self) -> list[str]:
        return [f"{fam}/{name}" for fam in self.families if fam != CODE_FAMILY
                for name, sst in sorted(self.state["families"][fam]["sources"].items()) if self._retryable(sst)]

    def _reset_retryable(self) -> None:
        """At the start of a run: clear the transient failures still under the retry limit, so they run again."""
        for fam in self.families:
            if fam == CODE_FAMILY:
                continue
            for name, sst in sorted(self.state["families"][fam]["sources"].items()):
                if self._retryable(sst):
                    log(f"[sample] retrying {fam}/{name} (failed {sst['failures']}x: {sst['failed']})")
                    sst["failed"] = None

    # ---------------------------------------------------------------- code family
    def _sample_code(self) -> None:
        tmt = self._tmt()
        assert self.code_split_dir is not None
        gen_dir, _ = tmt._split_snapshot(self.code_split_dir)
        langs = tmt.discover_languages(self.code_split_dir)
        fst = self.state["families"][CODE_FAMILY]
        tgt = self.state["targets"][CODE_FAMILY]
        frac = self._code_min_lang_frac()
        train_sizes = tmt.train_language_bytes(gen_dir, langs)
        eval_sizes = {lang: (gen_dir / "heldout" / f"{lang}.jsonl").stat().st_size for lang in langs}
        plans = {
            "train": tmt.plan_language_budgets(train_sizes, tgt["train"], tmt.DEFAULT_ALPHA, int(tgt["train"] * frac)),
            "eval": tmt.plan_language_budgets(eval_sizes, tgt["eval"], tmt.DEFAULT_ALPHA, int(tgt["eval"] * frac)),
        }
        for split, sub, sizes in (("train", "train", train_sizes), ("eval", "heldout", eval_sizes)):
            for lang in langs:
                budget = int(plans[split][lang])
                lst = fst["code"][split].setdefault(lang, {**_family_stats(), "budget_done": 0, "duplicate": 0,
                                                           "licence_counts": {}, "source_counts": {},
                                                           "underfilled": False})
                if lst["budget_done"] >= budget:
                    continue
                rows: list[dict[str, Any]] = []
                if self.row_filter is not None and hasattr(self.row_filter, "reset_pending"):
                    self.row_filter.reset_pending()
                docs, st = tmt.sample_language(gen_dir / sub / f"{lang}.jsonl", budget, sizes[lang],
                                               seed=self.seed, lang=lang, salt=f"tok_mix_v3:{split}",
                                               max_doc_bytes=tmt.DEFAULT_MAX_DOC_BYTES,
                                               row_filter=self.row_filter,
                                               on_accept=lambda r, _rows=rows: _rows.append(
                                                   {"license": r.get("license"), "source": r.get("source")}))
                if self.row_filter is not None:
                    lst["rejected_filtered"] = int(st.get("rejected_filtered", 0))
                    if hasattr(self.row_filter, "drain_pending_reasons"):
                        lst["filtered_reasons"] = dict(self.row_filter.drain_pending_reasons())
                for doc, meta in zip(docs, rows):
                    if lst[f"{split}_bytes"] >= budget:
                        break
                    data = _encodable(doc)
                    if data is None:
                        continue
                    digest = text_digest(doc)
                    if digest in self.seen:
                        lst["duplicate"] += 1
                        continue
                    licence = str(meta["license"])
                    _bump(lst["licence_counts"], licence)
                    _bump(lst["source_counts"], str(meta["source"]))
                    self._write(CODE_FAMILY, split, {"id": None, "source": f"split_ml_v4:{lang}", "url": None,
                                                     "licence": licence, "text": doc}, data, digest, lst)
                del docs, rows
                lst["budget_done"] = budget
                lst["underfilled"] = bool(st["underfilled"])
                self.commit()
                log(f"[sample] code/{split}/{lang}: {lst[f'{split}_bytes']:,} B of {budget:,} "
                    f"({lst[f'{split}_docs']:,} docs)")

    # ---------------------------------------------------------------- driver
    def _run_round(self) -> None:
        """One pass over the families in order; stops at the first retryable source failure (see
        ``_sample_prose_family``), so the later families also wait: the dedup set spans families, and running them
        before the retried source would change which copy of a cross-family duplicate is kept."""
        for fam in self.families:
            if fam == CODE_FAMILY:
                self._sample_code()
            elif self._sample_prose_family(fam):
                return

    def _plan_redistribution(self) -> Optional[dict[str, Any]]:
        fams = self.state["families"]
        targets = self.state["targets"]
        # 1% tolerance: code language budgets count code bytes, the sample counts {path}\n{code} bytes, and dedup
        # can leave a family a few documents short; neither makes it unable to take more.
        short = {f: targets[f]["train"] - fams[f]["train_bytes"] for f in self.families
                 if fams[f]["train_bytes"] < SHORT_TOLERANCE * targets[f]["train"]}
        takers = [f for f in self.families if f not in short]
        if not short or not takers:
            return None
        gap = sum(short.values())
        mass = sum(self.shares[f] for f in takers)
        add = {f: int(round(gap * self.shares[f] / mass)) for f in takers}
        return {"shortfall_bytes": {f: int(v) for f, v in short.items()}, "added_bytes": add}

    def run(self) -> dict[str, Any]:
        t0 = time.time()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with ss.OutDirLock(self.out_dir):
            self._load_or_init_state()
            if self.state.get("complete") and (self.out_dir / MANIFEST_NAME).is_file():
                log(f"[sample] {self.out_dir} is already complete")
                return json.loads((self.out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
            self.check_out_free()  # refuse to start below the floor
            self._rebuild_seen()
            self._reset_retryable()
            try:
                for fam in self.families:  # truncate every family file to its committed offset (drops a crash tail)
                    self._files_for(fam)
                self._run_round()
                # a source that may still recover on a rerun is not a shortfall yet: redistribute only once none is
                # left, so a recovered source never pushes the total past the redistributed target
                if self.redistribute and self.state["round"] == 1 and not self._retryable_sources():
                    plan = self._plan_redistribution()
                    self.state["round"] = 2
                    self.state["redistribution"] = plan
                    if plan:
                        for f, add in plan["added_bytes"].items():
                            self.state["targets"][f]["train"] += add
                        log(f"[sample] redistributing {sum(plan['shortfall_bytes'].values()):,} B: {plan['added_bytes']}")
                    self.commit()
                if self.state["round"] == 2 and self.state["redistribution"]:
                    self._run_round()
                self.commit()
            finally:
                self._close_files()
            manifest = self._manifest()
            with _local_io(f"writing {self.out_dir / MANIFEST_NAME}"):
                _fm.atomic_write_json(self.out_dir / MANIFEST_NAME, manifest)
            # done unless a transient source failure can still be retried by running again
            self.state["complete"] = not manifest["retryable_source_failures"]
            with _local_io(f"writing {self.state_path}"):
                _fm.atomic_write_json(self.state_path, self.state)
            run_info = {"wall_seconds": round(time.time() - t0, 1), "peak_rss_bytes": _peak_rss(),
                        "manifest_sha256": file_sha256(self.out_dir / MANIFEST_NAME)}
            with _local_io(f"writing {self.out_dir / RUN_NAME}"):
                _fm.atomic_write_json(self.out_dir / RUN_NAME, run_info)
            return manifest

    def _manifest(self) -> dict[str, Any]:
        fams_out: dict[str, Any] = {}
        failures: list[str] = []
        for fam in self.families:
            fst = self.state["families"][fam]
            tgt = self.state["targets"][fam]
            files = {}
            for split in SPLITS:
                p = self.out_dir / split / f"{fam}.jsonl"
                files[split] = {"path": f"{split}/{fam}.jsonl", "bytes": p.stat().st_size if p.exists() else 0,
                                "sha256": file_sha256(p) if p.exists() else None}
            entry: dict[str, Any] = {
                "share": self.shares[fam], "train_target_bytes": tgt["train"], "eval_target_bytes": tgt["eval"],
                **{k: fst[k] for k in _family_stats()}, "files": files,
                "train_underfilled": fst["train_bytes"] < 0.97 * tgt["train"],
                "eval_underfilled": fst["eval_bytes"] < 0.97 * tgt["eval"],
            }
            if fam == CODE_FAMILY:
                lic: Counter[str] = Counter()
                for split in SPLITS:
                    for v in fst["code"][split].values():
                        lic.update(v["licence_counts"])
                code_info: dict[str, Any] = {
                    "gate": "inherited: split_ml_v4 admission (v4 gates); documents are not re-gated",
                    "licence_policy": "v5 policy not applied: rows carry the v4 aggregate label 'permissive', which "
                                      "licence_v5 classes as unknown",
                    "gate_config_sha256": None, "split": self.state["params"]["code_split"],
                    "languages": fst["code"], "licence_counts": dict(sorted(lic.items())),
                }
                if self.row_filter_id is not None:
                    f_dropped = 0
                    f_reasons: Counter[str] = Counter()
                    for split in SPLITS:
                        for v in fst["code"][split].values():
                            f_dropped += int(v.get("rejected_filtered", 0))
                            f_reasons.update(v.get("filtered_reasons", {}))
                    code_info.update({
                        "gate": f"inherited: split_ml_v4 admission + row_filter ({self.row_filter_id})",
                        "row_filter": self.row_filter_id,
                        "filtered_dropped": f_dropped,
                        "filtered_reasons": dict(sorted(f_reasons.items())),
                    })
                entry.update(code_info)
            else:
                lic, cls, dropped, quar = Counter(), Counter(), Counter(), Counter()
                srcs = []
                for spec in self.family_sources(fam):
                    sst = fst["sources"].get(spec.name)
                    if sst is None:
                        continue
                    lic.update(sst["licence_counts"])
                    cls.update(sst["licence_class_counts"])
                    dropped.update(sst["dropped"])
                    quar.update(sst["quarantined"])
                    if sst["failed"] and not sst.get("skipped"):
                        failures.append(f"{fam}/{spec.name}: {sst['failed']}")
                    srcs.append({"name": spec.name, "dataset_id": spec.dataset_id, "revision": spec.revision,
                                 "licence": spec.licence, "licence_field": spec.licence_field,
                                 "files_read": list(sst["files_done"]) + ([sst["file"]] if sst["file"] else []),
                                 "max_docs": spec.max_docs, "capped": bool(sst.get("capped")),
                                 # status as of now; a recovered source's history is kept apart, so apart from
                                 # recovered_failures its entry equals that of an uninterrupted run
                                 "failure_kind": sst.get("failure_kind") if sst["failed"] else None,
                                 "failures": int(sst.get("failures", 0)) if sst["failed"] else 0,
                                 "recovered_failures": [] if sst["failed"] else list(sst.get("failure_history", [])),
                                 **{k: sst[k] for k in ("exhausted", "failed", "rows_in", "duplicate",
                                                        "unencodable", "dropped", "quarantined", "adapter",
                                                        "licence_counts", "licence_class_counts")},
                                 **{k: sst[k] for k in _family_stats()}})
                entry.update({
                    "gate": "ProseLicenceGate -> ProseHygieneGate -> ProseEnglishGate (KEEP only)",
                    "gate_profile": self.aliases.get(fam, fam),
                    "gate_profile_alias": fam in self.aliases,
                    "gate_config_sha256": self.gate_sha256, "sources": srcs,
                    "licence_counts": dict(sorted(lic.items())), "licence_class_counts": dict(sorted(cls.items())),
                    "dropped": dict(sorted(dropped.items())), "quarantined": dict(sorted(quar.items())),
                })
            fams_out[fam] = entry
        tot = {f"{s}_{k}": sum(fams_out[f][f"{s}_{k}"] for f in self.families) for s in SPLITS
               for k in ("bytes", "chars", "docs")}
        return {
            "schema": SCHEMA, "params": self.state["params"], "shares": self.shares,
            "base_targets": self.base_targets, "targets": self.state["targets"],
            "redistribution": self.state["redistribution"], "off_families": list(OFF_FAMILIES),
            "gate_config": {"v5_gate_config_sha256": self.gate_sha256, "base_gate_sha256": self.base_gate_sha256,
                            "prose_quality_sha256": self.prose_cfg.sha256(),
                            "licence_policy_sha256": self.policy.sha256()},
            "families": fams_out, "totals": tot, "source_failures": failures,
            "retryable_source_failures": self._retryable_sources(), "complete": not failures,
            "format": "JSONL, one {\"id\", \"source\", \"url\", \"licence\", \"text\"} object per line; text is the "
                      "exact document; url (null when the source has none) and licence (the per-document licence "
                      "string the licence gate checked; code: the split row's label) are kept for attribution",
            "dedup": "exact, blake2b-128 of the written UTF-8 text, over train and eval of every family",
        }


def _hub_sizes(spec: ss.SourceSpec, files: list[str]) -> Mapping[str, Optional[int]]:
    from v5 import stream_cli
    return stream_cli._sizes(spec, files)


def _peak_rss() -> int:
    from audit_v4_corpus_gates import peak_rss_bytes
    return peak_rss_bytes()


def load_manifest(sample_dir: Path) -> tuple[dict[str, Any], str]:
    """(manifest, sha256 of its bytes)."""
    path = Path(sample_dir) / MANIFEST_NAME
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("schema") != SCHEMA:
        raise SampleError(f"{path} is not a {SCHEMA} manifest")
    return manifest, hashlib.sha256(raw).hexdigest()


def verify_sample_files(sample_dir: Path, manifest: Mapping[str, Any], splits: Sequence[str] = SPLITS) -> None:
    """Raise ``SampleError`` unless every listed file exists with the recorded size and sha256."""
    for fam, entry in manifest["families"].items():
        for split in splits:
            info = entry["files"][split]
            p = manifest_file(sample_dir, fam, split, info)
            if info["sha256"] is None:
                if p.exists() and p.stat().st_size:
                    raise SampleError(f"{p} exists but the manifest records no file")
                continue
            if not p.is_file() or p.stat().st_size != info["bytes"] or file_sha256(p) != info["sha256"]:
                raise SampleError(f"{p} does not match the manifest (size/sha256)")


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def _data_root_default(name: str) -> Optional[Path]:
    root = os.environ.get("ORRERY_DATA_ROOT")
    return Path(root) / name if root else None


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the family-balanced tok32k_mix_v3 training sample (resumable).")
    p.add_argument("--out-dir", type=Path, required=True, help="sample directory (created; resumed when it exists)")
    p.add_argument("--code-split-dir", type=Path, default=_data_root_default("split_ml_v4"),
                   help="ml_v4 split (default: $ORRERY_DATA_ROOT/split_ml_v4)")
    p.add_argument("--families", default=",".join(FAMILIES_V3), help="comma list (default: all v3 families)")
    p.add_argument("--weights", default="", help="FAMILY=W,... (default: code 0.30, rest split evenly)")
    p.add_argument("--total-bytes", type=int, default=DEFAULT_TOTAL_BYTES)
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    p.add_argument("--eval-bytes", type=int, default=DEFAULT_EVAL_BYTES, help="held-out slice per family")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--profile-alias", action="append", default=[],
                   help="FAMILY=PROFILE: gate a family that has no prose profile with another family's profile")
    p.add_argument("--file-order", choices=("name", "size"), default="name",
                   help="order of a source's files: name (default) or size (smallest first; for small samples)")
    p.add_argument("--no-redistribute", action="store_true")
    p.add_argument("--sources-dir", type=Path, default=None, help="source registry (default: v5/sources)")
    p.add_argument("--scratch-dir", type=Path, default=None, help="download scratch (default: <out-dir>/scratch). A broad scratch dir (for "
                        "example a drive root) makes OSErrors on that drive count as local (exit 6) instead of "
                        "retrying")
    p.add_argument("--min-free-gb", type=float, default=ss.DEFAULT_MIN_FREE_BYTES / 1024 ** 3,
                   help="free-space floor for the download scratch drive")
    p.add_argument("--min-out-free-gb", type=float, default=DEFAULT_MIN_OUT_FREE_BYTES / 1024 ** 3,
                   help="free-space floor on the --out-dir drive, checked at every commit (default 20)")
    p.add_argument("--max-source-retries", type=int, default=DEFAULT_MAX_SOURCE_RETRIES,
                   help="reruns that retry a source after a transient (network / Hub) failure (default 3)")
    p.add_argument("--commit-mb", type=float, default=DEFAULT_COMMIT_BYTES / 1024 ** 2)
    p.add_argument("--code-licence-filter", action="store_true",
                   help="filter split_ml_v4 code rows through v5.code_licence_filter.CodeLicenceFilter (drops GPL/restricted text)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = _parse_args(argv)
    families = [f.strip() for f in a.families.split(",") if f.strip()]
    try:
        if a.weights:
            weights, source = parse_weights(a.weights), "--weights"
        else:
            weights, source = default_family_weights(families), WEIGHTS_SOURCE_DEFAULT
        row_filter, row_filter_id = None, None
        if a.code_licence_filter:
            from v5.code_licence_filter import CodeLicenceFilter
            flt = CodeLicenceFilter()
            row_filter, row_filter_id = flt, flt.filter_id
        sampler = Sampler(a.out_dir, families=families, weights=weights, weights_source=source,
                          total_bytes=a.total_bytes, alpha=a.alpha, floor=a.floor, eval_bytes=a.eval_bytes,
                          seed=a.seed, code_split_dir=a.code_split_dir, sources_dir=a.sources_dir,
                          profile_aliases=parse_aliases(a.profile_alias), file_order=a.file_order,
                          redistribute=not a.no_redistribute, commit_bytes=int(a.commit_mb * 1024 ** 2),
                          min_free_bytes=int(a.min_free_gb * 1024 ** 3), scratch_dir=a.scratch_dir,
                          min_out_free_bytes=int(a.min_out_free_gb * 1024 ** 3),
                          max_source_retries=a.max_source_retries,
                          row_filter=row_filter, row_filter_id=row_filter_id)
        manifest = sampler.run()
    except (SampleError, ss.SpecError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ss.DiskLowError as exc:
        print(f"disk: {exc}", file=sys.stderr)
        return 4
    except ss.LockError as exc:
        print(f"lock: {exc}", file=sys.stderr)
        return 5
    except (LocalWriteError, OSError) as exc:
        print(f"local io error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 6
    summary = {f: {k: e[k] for k in ("share", "train_target_bytes", "train_bytes", "train_docs", "eval_bytes",
                                     "eval_docs", "train_underfilled", "eval_underfilled")}
               for f, e in manifest["families"].items()}
    print(json.dumps({"totals": manifest["totals"], "families": summary,
                      "source_failures": manifest["source_failures"],
                      "retryable_source_failures": manifest["retryable_source_failures"]}, indent=2))
    return 0 if manifest["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
