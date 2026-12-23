"""Eval registry + freeze (fail closed) and the decontamination gate.

The gate composes the existing ``OrreryZeroDecontaminator`` (15-grams, strict AST families, blocked function
names, test I/O signatures) with: a 13-gram index over every language, a token-AST hash for non-Python code,
English exact/8-gram tiers, MultiPL-E prompt-shell regexes, problem title/id lists, and shell skeletons (tldr).
Building a suite with ``parsers`` fails closed with ``DeconAstTierError`` (exit 8) if any mapped non-Python language
present in the freeze yields zero hashes, if a covered parser lacks ``function_ast_hashes()``, or if the required
token-AST tier is empty. Behavioural decontamination (running eval tests) is sandbox execution and belongs to stage 2.

Schema of the public-set exports (``evalsets/<set>/problems.jsonl``, one JSON object per line; written by a separate
preparation step from the official sources). Every key is optional except where a tier needs it; unknown keys are still
walked for their strings (13-gram index), so a richer export only adds coverage:

* id tier:     ``question_id`` / ``frontend_question_id`` (LeetCode numbers; an int or a digit string). Other ids
               (``task_id``, ``id``, ``problem_id``) are NOT matched by number: MBPP, APPS and similar sets number
               their problems 1..N, and ordinary prose such as "there is no 2nd argument" would then drop files.
* title tier:  ``title``, ``problem_title``, ``question_title``, ``title_slug``, ``slug``, ``titleSlug`` (CJK titles too).
* shell tier:  ``bash``, ``command``, ``cmd``, ``cm`` (nl2bash), ``shell``, ``ground_truth``, ``gold``,
               ``canonical_solution_sh`` (skeletons for the shell sets; filtered by ``skeleton_is_specific``: at least
               3 tokens with at least 2 content tokens besides ``sudo``, ``ARG`` and pipeline operators, and not in
               ``GENERIC_SHELL_SKELETONS``).
* canary seeds (see ``canary.decon_canaries``): ``humaneval``: ``prompt`` (a ``def`` line) + ``canonical_solution`` (or
               ``solution``), optional ``entry_point``; ``mbpp``: ``text`` or ``prompt`` of at least 20 words;
               ``multipl_e``: a C# ``prompt`` (``class Problem`` with the ``using`` block), optional.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional

from . import reuse
from .framework import Gate, GateResult, Row, RunContext
from .parsing import _TREE_SITTER_MODULES, ParserUnavailable


class EvalFreezeError(Exception):
    """Eval registry/freeze problem; maps to exit code 8."""


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# Public benchmark sets named by the design (section 4.7) that must be registered next to the repo's own required
# eval files. Each is a normalised local export (one JSON object per line) produced by a separate preparation step
# from the official sources; the layout under the ``evalsets`` root is this package's convention, not upstream's.
PUBLIC_EVAL_SETS: tuple[str, ...] = (
    "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "multipl_e", "apps", "codecontests", "livecodebench", "ds1000",
    "cruxeval", "bfcl", "tau2", "mcp_universe", "nl2sh_alfa", "intercode", "nl2bash", "shio")
PUBLIC_EVAL_ROOT = "evalsets"
# English (natural-language) eval sets, registered with ``lang`` "english": no tree-sitter grammar exists for that lang, so
# there is no token-AST tier. Besides the 13-gram tier (which cannot see items shorter than 13 words) they get the
# english_exact / english_8gram tiers (see "English tier" below). Exported by export_public_evals.
ENGLISH_EVAL_SETS: tuple[str, ...] = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada", "boolq")


def _norm_slash(p: Any) -> str:
    return str(p).replace("\\", "/")


# The manifest of the export that was frozen (committed next to the registry). ``freeze_evals`` / ``verify_freeze`` check every
# ``evalsets`` file against it, and it against the ``manifest.json`` the exporter wrote next to the files, so a hand-edited,
# truncated or re-exported (``--force``) file fails unless this manifest was updated in the same change.
PUBLIC_MANIFEST_PATH = Path(__file__).resolve().parent / "config" / "public_eval_manifest.json"
PUBLIC_MANIFEST_SCHEMA = "orrery-public-evals-v1"
ROOT_MANIFEST_NAME = "manifest.json"


def optional_eval_keys() -> frozenset[str]:
    """The only evals a registry may mark ``"required": false``: the sets the exporter lists in ``SKIPPED`` (no official
    source). Code-side on purpose: a registry edit alone must not drop a required set from the freeze."""
    from . import export_public_evals
    return frozenset(f"{PUBLIC_EVAL_ROOT}:{name}/problems.jsonl" for name in export_public_evals.SKIPPED)


def _load_manifest_file(path: Path, what: str) -> dict[str, Any]:
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvalFreezeError(f"{what} {path} is unreadable: {exc}") from exc
    if not isinstance(m, dict) or m.get("schema") != PUBLIC_MANIFEST_SCHEMA or not isinstance(m.get("sets"), dict):
        raise EvalFreezeError(f"{what} {path} is not an {PUBLIC_MANIFEST_SCHEMA} manifest")
    return m


def _check_public_manifest(items: Iterable[tuple[dict[str, Any], Path]], public_manifest: Optional[Path] = None) -> None:
    """``items``: (freeze entry with ``sha256``, resolved file) for every entry under the ``evalsets`` root. Each file's
    sha256 must equal the committed manifest's, and the committed manifest's entry must equal the root's ``manifest.json``."""
    items = [(e, p) for e, p in items if e.get("root") == PUBLIC_EVAL_ROOT]
    if not items:
        return
    mpath = Path(public_manifest) if public_manifest is not None else PUBLIC_MANIFEST_PATH
    committed = _load_manifest_file(mpath, "committed public eval manifest")
    roots: dict[Path, dict[str, Any]] = {}
    for e, p in items:
        name = _norm_slash(e["path"]).split("/")[0]
        ce = committed["sets"].get(name)
        if not isinstance(ce, dict):
            raise EvalFreezeError(f"eval {e['id']}: set {name!r} is not in the committed public manifest {mpath}")
        if ce.get("path") != _norm_slash(e["path"]):
            raise EvalFreezeError(f"eval {e['id']}: the committed manifest records path {ce.get('path')!r}")
        if ce.get("sha256") != e["sha256"]:
            raise EvalFreezeError(f"eval {e['id']}: file sha256 {e['sha256']} differs from the committed manifest's "
                                  f"{ce.get('sha256')}: update config/{mpath.name} in the same change as a deliberate re-export")
        root_dir = Path(p).parent.parent
        if root_dir not in roots:
            roots[root_dir] = _load_manifest_file(root_dir / ROOT_MANIFEST_NAME, "export root manifest")
        if roots[root_dir]["sets"].get(name) != ce:
            raise EvalFreezeError(f"eval {e['id']}: the export root's {ROOT_MANIFEST_NAME} entry for {name!r} differs from the "
                                  f"committed manifest {mpath}")


def check_public_eval_file(entry_id: str, *, registry_path: Path, root_dir: Optional[Path] = None,
                           public_manifest: Optional[Path] = None) -> tuple[Path, str]:
    """Resolve and freeze-check ONE registered public eval file; returns ``(path, sha256)``.

    The entry must be registered under the ``evalsets`` root: any other root fails (``_check_public_manifest`` skips such
    entries silently, so it cannot vouch for them). ``root_dir`` overrides the root's environment variable. The file's
    sha256 must equal the committed public manifest's, and that entry must equal the export root's ``manifest.json``.
    """
    try:
        reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvalFreezeError(f"eval registry {registry_path} is unreadable: {exc}") from exc
    entries = reg.get("entries") if isinstance(reg, dict) else None
    entry = next((e for e in entries or [] if isinstance(e, dict) and e.get("id") == entry_id), None)
    if entry is None:
        raise EvalFreezeError(f"eval {entry_id} is not in the registry {registry_path}")
    if entry.get("root") != PUBLIC_EVAL_ROOT:
        raise EvalFreezeError(f"eval {entry_id}: root {entry.get('root')!r} is not the public eval root {PUBLIC_EVAL_ROOT!r}")
    rel = Path(str(entry.get("path", "")))
    if not str(entry.get("path", "")) or rel.is_absolute() or ".." in rel.parts:
        raise EvalFreezeError(f"eval {entry_id}: path {entry.get('path')!r} is not relative to the {PUBLIC_EVAL_ROOT} root")
    path = Path(root_dir) / rel if root_dir is not None else _resolve(entry, Path(registry_path), reg)
    if not path.is_file():
        raise EvalFreezeError(f"eval {entry_id}: {path} is missing")
    digest = _sha256_file(path)
    _check_public_manifest([({**entry, "sha256": digest}, path)], public_manifest)
    return path, digest


def required_eval_keys() -> frozenset[str]:
    """Every eval the gate must cover: ``root:relpath`` keys for ``default_required_eval_files()`` plus the public sets.

    The repo roots are taken from the same module that defines the 37 files, so the list cannot drift from it.
    """
    from orrery import wasi_factory as wf
    repo = _norm_slash(wf.REPO_ROOT).rstrip("/") + "/"
    scratch = _norm_slash(wf.SCRATCH_EVAL_DIR.parent).rstrip("/") + "/"
    keys: set[str] = set()
    for p in wf.default_required_eval_files():
        s = _norm_slash(p)
        if s.startswith(repo):
            keys.add("repo:" + s[len(repo):])
        elif s.startswith(scratch):
            keys.add("scratch:" + s[len(scratch):])
        else:
            raise EvalFreezeError(f"required eval file {p} is under no known root; update decon.required_eval_keys")
    keys.update(f"{PUBLIC_EVAL_ROOT}:{name}/problems.jsonl" for name in PUBLIC_EVAL_SETS + ENGLISH_EVAL_SETS)
    return frozenset(keys)


# Registry kind of an eval group that is generated by code, not read from a file (tool_bench, the tooluse held-out
# tasks). The registered file is the generator's source: ``freeze-evals`` hashes it so a change to the generator is
# detected, but it is NOT an eval file: it is never handed to the base decontaminator (which would parse it as JSON);
# the group's records come from ``_generated_values``.
GENERATED_KIND = "generated"
TOOLUSE_PER_FAMILY = 20  # the same default as v5.decon_report --tooluse-per-family; >= eval_tooluse's and the README's (tested)


TOOLUSE_DRIVER_SUFFIX = ":orrery-zero/tooluse/eval_tooluse.py"
TOOLUSE_TASKS_SUFFIX = ":orrery-zero/tooluse/tasks.py"
TOOL_BENCH_SUFFIX = ":orrery/tool_bench.py"


def _same_source(module: Any, frozen: Path, what: str) -> None:
    """The generator that runs must be the file the registry froze: same bytes (the module is imported through sys.path,
    the frozen file through the registry root; the two may be different checkouts)."""
    loaded = Path(module.__file__)
    if _sha256_file(loaded) != _sha256_file(frozen):
        raise EvalFreezeError(f"generated eval group {what}: the imported generator {loaded} differs from the frozen "
                              f"registry file {frozen}")


def _entry_path(paths: dict[str, Path], suffix: str) -> Optional[Path]:
    return next((p for k, p in paths.items() if k.endswith(suffix)), None)


def _generated_values(entry_id: str, paths: Optional[dict[str, Path]] = None) -> list[Any]:
    """The records of a generated eval group, as plain JSON-like values (fail closed when the generator is unusable).
    ``paths`` maps every generated entry id to its resolved registry file; the imported generator modules must be
    byte-identical to them.  The tooluse driver entry (``eval_tooluse.py``, which holds HELDOUT_SEED0 and
    ``heldout_tasks``) is frozen with the generator but yields no records of its own."""
    paths = paths or {}
    try:
        for p in (str(reuse.REPO_ROOT), str(reuse.REPO_ROOT / "orrery-zero")):
            if p not in sys.path:
                sys.path.insert(0, p)
        if entry_id.endswith(TOOL_BENCH_SUFFIX):
            from orrery import tool_bench
            if entry_id in paths:
                _same_source(tool_bench, paths[entry_id], entry_id)
            return [{"id": t.id, "prompt": t.prompt, "files": dict(t.sandbox_files), "public_tests": list(t.public_tests),
                     "hidden_tests": list(t._hidden_tests), "edits": [list(e) for e in t._edits]} for t in tool_bench.tasks()]
        if entry_id.endswith(TOOLUSE_DRIVER_SUFFIX):
            return []
        if entry_id.endswith(TOOLUSE_TASKS_SUFFIX):
            from tooluse import eval_tooluse as E
            from tooluse import tasks as T
            if entry_id in paths:
                _same_source(T, paths[entry_id], entry_id)
            driver = _entry_path(paths, TOOLUSE_DRIVER_SUFFIX)
            if paths and driver is None:
                raise EvalFreezeError("the tooluse held-out group must also freeze eval_tooluse.py (HELDOUT_SEED0, heldout_tasks)")
            if driver is not None:
                _same_source(E, driver, "eval_tooluse.py")
            tasks = E.heldout_tasks(TOOLUSE_PER_FAMILY)
            seen = {t.family for t in tasks}
            empty = [f for f in T.HELDOUT_FAMILIES if f not in seen]
            if empty:  # heldout_tasks skips a family this host cannot run (no git); a silent gap is an unprotected eval
                raise EvalFreezeError(f"tooluse held-out families produced no tasks: {empty}")
            return [{"id": f"{t.family}-{t.seed}", "prompt": t.prompt, "files": dict(t.files),
                     "steps": {k: list(v) for k, v in t.steps.items()}} for t in tasks]
    except EvalFreezeError:
        raise
    except Exception as exc:
        raise EvalFreezeError(f"generated eval group {entry_id} cannot be produced ({type(exc).__name__}: {exc})") from exc
    raise EvalFreezeError(f"no generator is known for the generated eval entry {entry_id}")


def _entry_key(e: dict[str, Any]) -> str:
    root = e.get("root")
    return f"{root}:{_norm_slash(e['path'])}" if root else f"_:{_norm_slash(e['path'])}"


def _check_coverage(entries: list[dict[str, Any]], unavailable: Iterable[str] = ()) -> None:
    """Every required eval must be an entry of the freeze, or be named in ``unavailable`` (a registry entry with
    ``"required": false`` and a non-empty ``"unavailable"`` reason whose file does not exist)."""
    keys = {_entry_key(e) for e in entries}
    keys.update(unavailable)
    missing = sorted(required_eval_keys() - keys)
    if missing:
        raise EvalFreezeError(f"eval registry does not cover {len(missing)} required evals, first: {missing[:5]}")


def _roots_table(reg: dict[str, Any]) -> dict[str, Any]:
    return reg.get("roots") or {}


def _resolve(entry: dict[str, Any], registry_path: Path, reg: dict[str, Any]) -> Path:
    """Entry path -> file. ``root`` names a root from the registry (env var, optional ``repo`` fallback); without a
    root the legacy rule applies (absolute, else ``env_root`` env var, else next to the registry)."""
    p = Path(entry["path"])
    if p.is_absolute():
        return p
    root_name = entry.get("root")
    if root_name:
        spec = _roots_table(reg).get(root_name)
        if spec is None:
            raise EvalFreezeError(f"eval {entry.get('id')}: root {root_name!r} is not defined in the registry")
        env = os.environ.get(spec.get("env") or "")
        if env:
            return Path(env) / p
        if spec.get("fallback") == "repo":
            return reuse.REPO_ROOT / p
        if spec.get("fallback") == "work":  # the shared work-folder resolver (ORRERY_WORK_ROOT, then the publish-orrery parent)
            from orrery.artifact_paths import resolve_work_root
            return resolve_work_root(reuse.REPO_ROOT) / p
        raise EvalFreezeError(f"eval {entry.get('id')}: set the environment variable {spec.get('env')} for root {root_name!r}")
    root = os.environ.get(reg.get("env_root") or "")
    return (Path(root) if root else registry_path.parent) / p


def freeze_evals(registry_path: Path, out_path: Optional[Path] = None, *, public_manifest: Optional[Path] = None,
                 stand_ins: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """Hash every registered eval file. A missing file, an empty registry, a duplicate id, or a registry that does not
    cover every required eval (``required_eval_keys``) fails closed, as does a file under the ``evalsets`` root that differs
    from the committed public manifest (``_check_public_manifest``).

    ``stand_ins`` maps an eval id (or its registry path) to the reason a stand-in file was frozen instead of the canonical
    one. The freeze then carries ``stand_in: {id: reason}`` (part of ``eval_freeze_sha256``, so it cannot be removed by hand
    without failing ``verify_freeze``) and ``run`` / ``shards`` / ``tokens`` / ``repo-docs`` refuse it unless
    ``--accept-stand-in-freeze`` is given."""
    registry_path = Path(registry_path)
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = reg.get("entries") or []
    if not entries:
        raise EvalFreezeError("eval registry has no entries: refusing to freeze an empty eval set")
    out: list[dict[str, Any]] = []
    out_paths: list[Path] = []
    unavailable: dict[str, str] = {}
    seen: set[str] = set()
    optional = optional_eval_keys()
    for e in entries:
        eid = e["id"]
        if eid in seen:
            raise EvalFreezeError(f"duplicate eval id {eid}")
        seen.add(eid)
        p = _resolve(e, registry_path, reg)
        if not p.is_file():
            if e.get("required") is False:
                if _entry_key(e) not in optional:
                    raise EvalFreezeError(f"eval {eid} is marked required:false but {_entry_key(e)} is not an optional eval "
                                          f"(code-side allowlist: export_public_evals.SKIPPED); a registry edit alone cannot drop it")
                reason = e.get("unavailable")
                if not isinstance(reason, str) or not reason.strip():
                    raise EvalFreezeError(f"eval {eid} is marked required:false but has no 'unavailable' reason")
                unavailable[_entry_key(e)] = reason
                continue
            raise EvalFreezeError(f"required eval file missing: {eid} -> {p}")
        out.append({"id": eid, "path": e["path"], "root": e.get("root"), "kind": e.get("kind", "jsonl"), "lang": e.get("lang"),
                    "sha256": _sha256_file(p)})
        out_paths.append(p)
    _check_public_manifest(zip(out, out_paths), public_manifest)
    stand: dict[str, str] = {}
    for key, reason in (stand_ins or {}).items():
        if not isinstance(reason, str) or not reason.strip():
            raise EvalFreezeError(f"stand-in {key!r} needs a reason")
        hit = [x for x in out if x["id"] == key or x["path"] == key]
        if len(hit) != 1:
            raise EvalFreezeError(f"stand-in {key!r} names no frozen eval (match an eval id or its registry path)")
        hit[0]["stand_in"] = True
        hit[0]["stand_in_reason"] = reason
        stand[hit[0]["id"]] = reason
    out.sort(key=lambda x: x["id"])
    _check_coverage(out, unavailable)
    freeze = {"schema": "orrery-eval-freeze-v1", "env_root": reg.get("env_root"), "roots": _roots_table(reg), "entries": out,
              "eval_freeze_sha256": _freeze_digest(out, unavailable, stand)}
    if stand:
        freeze["stand_in"] = dict(sorted(stand.items()))
    if unavailable:  # visible in the freeze: a missing eval is a recorded decision, never a silent gap
        freeze["unavailable"] = dict(sorted(unavailable.items()))
    if out_path is not None:
        reuse.atomic_write_json(Path(out_path), freeze)
    return freeze


def _freeze_digest(entries: list[dict[str, Any]], unavailable: Optional[dict[str, str]] = None,
                   stand_in: Optional[Mapping[str, str]] = None) -> str:
    """Digest of the frozen files; the unavailable list and the stand-in list are part of it only when non-empty (digests
    of freezes without them are unchanged)."""
    payload: list[Any] = [(x["id"], x["path"], x["sha256"]) for x in entries]
    if unavailable:
        payload.append(("unavailable", sorted(unavailable.items())))
    if stand_in:
        payload.append(("stand_in", sorted(stand_in.items())))
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def _check_registry_parity(freeze: dict[str, Any], registry_path: Path) -> None:
    """A freeze must say the same about every eval as the registry it is verified against: ``lang`` selects the token-AST
    parser and the PowerShell grammar requirement, ``kind`` decides whether a file is read or generated, so a registry edit
    made after the freeze (or a freeze edited by hand) must not pass silently. Checked here, not folded into
    ``_freeze_digest``, so freezes written before this check keep their digest."""
    reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    by_id = {e["id"]: e for e in reg.get("entries") or []}
    for key, reason in (freeze.get("unavailable") or {}).items():
        r = next((x for x in by_id.values() if _entry_key(x) == key), None)
        if r is None or r.get("required") is not False or r.get("unavailable") != reason:
            raise EvalFreezeError(f"frozen unavailable eval {key} is not a required:false registry entry with the same reason")
        if key not in optional_eval_keys():
            raise EvalFreezeError(f"frozen unavailable eval {key} is not an optional eval (code-side allowlist: "
                                  f"export_public_evals.SKIPPED)")
    for e in freeze["entries"]:
        r = by_id.get(e["id"])
        if r is None:
            raise EvalFreezeError(f"frozen eval {e['id']} is not in the registry {registry_path}")
        for key, default in (("lang", None), ("kind", "jsonl")):
            if e.get(key, default) != r.get(key, default):
                raise EvalFreezeError(f"frozen eval {e['id']}: {key} {e.get(key, default)!r} in the freeze but "
                                      f"{r.get(key, default)!r} in the registry; re-run freeze-evals")


def verify_freeze(freeze: dict[str, Any], registry_path: Path, *, public_manifest: Optional[Path] = None) -> None:
    """Fail closed when any frozen file is missing or changed since the freeze, coverage is incomplete, or an ``evalsets``
    file disagrees with the committed public manifest (and that with the export root's manifest)."""
    unavailable = freeze.get("unavailable") or {}
    _check_coverage(freeze["entries"], unavailable)
    _check_registry_parity(freeze, Path(registry_path))
    resolved: list[Path] = []
    for e in freeze["entries"]:
        p = _resolve(e, Path(registry_path), freeze)
        if not p.is_file():
            raise EvalFreezeError(f"frozen eval file missing: {e['id']} -> {p}")
        if _sha256_file(p) != e["sha256"]:
            raise EvalFreezeError(f"frozen eval file changed: {e['id']}")
        resolved.append(p)
    _check_public_manifest(zip(freeze["entries"], resolved), public_manifest)
    if _freeze_digest(freeze["entries"], unavailable, freeze.get("stand_in") or None) != freeze["eval_freeze_sha256"]:
        raise EvalFreezeError("eval_freeze_sha256 does not match its entries")


def _iter_json_values(p: Path) -> Iterator[Any]:
    text = p.read_text(encoding="utf-8", errors="replace")
    stripped = text.lstrip()
    if p.suffix == ".jsonl" or (stripped[:1] == "{" and "\n{" in stripped):
        bad: list[int] = []
        for no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if line:
                try:
                    val = json.loads(line)
                except ValueError:
                    bad.append(no)
                    continue
                yield val
        if bad:  # an unparsed record is an unprotected eval problem: fail closed once every good line has been read
            raise EvalFreezeError(f"{p}: {len(bad)} malformed JSONL line(s) (first at line {bad[0]}): an eval record that "
                                  f"cannot be read cannot be decontaminated against")
    else:
        try:
            val = json.loads(text)
        except ValueError as exc:  # raw text of a corrupt eval file would hash as one prose string and protect nothing
            raise EvalFreezeError(f"{p}: not valid JSON ({exc}): an eval file that cannot be read cannot be decontaminated "
                                  f"against") from exc
        yield val


def _walk_strings(v: Any, key: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(v, str):
        yield key, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from _walk_strings(x, str(k))
    elif isinstance(v, list):
        for x in v:
            yield from _walk_strings(x, key)


_WORDS = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_NUMBERED_KEYS = {"question_id", "frontend_question_id"}   # real public problem numbers (LeetCode); see the module doc
_WORD_TOK = re.compile(r"[^\W_]+", re.UNICODE)
_CJK_RUN = re.compile(r"[㐀-鿿豈-﫿]{3,}")
_TITLE_KEYS = {"title", "problem_title", "question_title", "title_slug", "slug", "titleslug"}
_SHELL_KEYS = {"bash", "command", "cmd", "cm", "shell", "ground_truth", "gold", "canonical_solution_sh"}


def ngram_hashes(text: str, n: int = 13) -> set[int]:
    w = [x.casefold() for x in _WORDS.findall(text)]
    if len(w) < n:
        return set()
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")
            for i in range(len(w) - n + 1)}


# --------------------------------------------------------------------------- English tier
# The 13-gram tier cannot see an eval item shorter than 13 words (most ARC, PIQA, WinoGrande and BoolQ questions).  This
# tier works on normalised words (casefolded ``\w+`` tokens: lower case, punctuation and whitespace runs gone):
#   english_exact:  a whole item string (a question, a context, a context plus its gold answer, a sentence with the gold
#                   option filled in) occurs as a contiguous word span of the document.  Indexed only when the item has at
#                   least ENGLISH_MIN_WORDS words of which ENGLISH_MIN_CONTENT_EXACT are not stopwords.
#   english_8gram:  an 8-word window of a question/context/passage field of an item occurs in the document.  Indexed only
#                   when the window holds at least ENGLISH_MIN_CONTENT_NGRAM non-stopwords (no stopword-only matches).
ENGLISH_NGRAM = 8
ENGLISH_MIN_WORDS = 5
ENGLISH_MIN_CONTENT_EXACT = 3
ENGLISH_MIN_CONTENT_NGRAM = 5
_ENGLISH_STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been being am it its this that these those "
    "he she they we you i me him her them us my your his their our not no nor so than then too very can could should would "
    "will shall may might must do does did done have has had having into over under about up down out off again further "
    "once here there when where why how all any both each few more most other some such only own same who whom whose which "
    "what while because until against between through during before after above below".split())
_ENGLISH_QUESTION_KEYS = ("question", "goal", "sentence", "ctx", "text", "passage", "query", "context")


def english_words(text: str) -> list[str]:
    return [w.casefold() for w in _WORDS.findall(text)]


def _english_content(ws: Iterable[str]) -> int:
    return sum(1 for w in ws if w not in _ENGLISH_STOPWORDS)


def _english_hash(ws: Iterable[str]) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(ws).encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


# Stoplist of known-generic phrases for the 8-gram index (index time only: an item is still matched whole by english_exact).
# These are strings that web and code text repeats everywhere regardless of any eval (pangrams, filler text, stock sentences,
# counting sequences, boilerplate encyclopedia openers): an 8-word window of one of them in a training document is not
# evidence of contamination, but it was indexed because an eval item happens to contain it.  Found with v5.english_decon_probe
# (its ``top_matches``); extend the list only with phrases that are generic on their own, never with eval-specific text.
ENGLISH_GENERIC_PHRASES: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "lorem ipsum dolor sit amet consectetur adipiscing elit sed do",
    "10 9 8 7 6 5 4 3 2 1",
    "a k q j 10 9 8 7 6 5 4 3 2",
    "alice s adventures in wonderland by lewis carroll",
    "united kingdom of great britain and northern ireland",
    "an independent agency of the united states government",
    "the university of north carolina at chapel hill",
    "before you get started it s a good idea to",
    "the sentence the quick brown fox jumps over the lazy dog",
    "the iso 3166 1 alpha 2 country code",
)


def _windows8(ws: list[str]) -> Iterator[list[str]]:
    for i in range(len(ws) - ENGLISH_NGRAM + 1):
        yield ws[i:i + ENGLISH_NGRAM]


ENGLISH_GENERIC_8GRAMS: frozenset[int] = frozenset(
    _english_hash(w) for phrase in ENGLISH_GENERIC_PHRASES for w in _windows8(english_words(phrase)))


def english_item_strings(rec: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(exact strings, question-like strings) of one eval record: the question/context/sentence fields themselves, and the
    context joined with its gold answer for the HellaSwag, ARC, PIQA and WinoGrande layouts."""
    def text(k: str) -> Optional[str]:
        v = rec.get(k)
        return v if isinstance(v, str) and v.strip() else None

    quest = [v for v in (text(k) for k in _ENGLISH_QUESTION_KEYS) if v]
    exact = list(quest)
    try:
        label = rec.get("label")
        label_i = int(label) if isinstance(label, (int, str)) and not isinstance(label, bool) and str(label).lstrip("-").isdigit() else None
        if text("ctx") and isinstance(rec.get("endings"), list) and label_i is not None:
            exact.append(text("ctx") + " " + str(rec["endings"][label_i]))
        ch = rec.get("choices")
        if text("question") and isinstance(ch, dict) and text("answerKey"):
            exact.append(text("question") + " " + str(ch["text"][list(ch["label"]).index(rec["answerKey"])]))
        if text("goal") and label_i in (0, 1) and text(f"sol{(label_i or 0) + 1}"):
            exact.append(text("goal") + " " + text(f"sol{label_i + 1}"))
        if text("sentence") and text("option1") and text("option2") and str(rec.get("answer")) in ("1", "2"):
            exact.append(text("sentence").replace("_", text("option" + str(rec["answer"]))))
    except (ValueError, IndexError, KeyError, TypeError):
        pass  # a record in another layout still contributes its question-like fields
    return exact, quest


# Shell skeleton tier specificity. A skeleton such as ``sudo ARG``, ``ls ARG`` or ``rm -rf ARG`` is the shape of countless
# ordinary commands, so indexing it drops legitimate tldr pages (measured on tldr-pages main, 7672 non-destructive pages:
# 12.58% dropped with the nl2bash ``cm`` skeletons indexed unfiltered, 3.39% without ``cm``).  Only a skeleton of at least
# SHELL_SKELETON_MIN_TOKENS tokens with at least SHELL_SKELETON_MIN_CONTENT tokens besides ``sudo``, ``ARG`` and the pipeline
# operators (so the command name plus an option or a second command) that is not in GENERIC_SHELL_SKELETONS is indexed.
SHELL_SKELETON_MIN_TOKENS = 3
SHELL_SKELETON_MIN_CONTENT = 2
_SKELETON_NON_CONTENT = frozenset({"|", "&&", "||", ";", "ARG", "-"})
GENERIC_SHELL_SKELETONS: frozenset[str] = frozenset((
    "rm -rf ARG", "rm -r ARG", "rm -f ARG", "ls -l ARG", "ls -la ARG", "ls -al ARG", "ls -lh ARG", "ls -a ARG", "ls -lah ARG",
    "cp -r ARG ARG", "mkdir -p ARG", "chmod +x ARG", "chmod -R ARG ARG", "chown -R ARG ARG", "tar -xzf ARG", "tar -xvf ARG",
    "tar -czf ARG ARG", "tar -cvf ARG ARG", "tar -xf ARG", "sed -i ARG", "sed -n ARG", "sed -e ARG", "head -n ARG",
    "tail -n ARG", "tail -f ARG", "echo -e ARG", "echo -n ARG", "find ARG -name ARG", "find ARG -type ARG", "grep -r ARG ARG",
    "grep -i ARG ARG", "grep -v ARG ARG", "grep -n ARG ARG", "du -sh ARG", "du -h ARG", "ping -c ARG", "sort -n ARG",
    "sort -r ARG", "kill -9 ARG", "ssh -p ARG", "scp -r ARG ARG", "set -o ARG", "cat -n ARG", "wc -l ARG", "df -h ARG",
    "ps -ef | ARG", "ps aux | ARG", "ps -aux | ARG", "echo ARG | ARG", "cat ARG | ARG", "ls ARG | ARG", "ls | ARG",
    "history | ARG", "ps ARG | ARG", "sudo ARG"))


def skeleton_is_specific(sk: str) -> bool:
    """True when ``sk`` is distinctive enough to be indexed for the shell skeleton tier (see the note above)."""
    toks = sk.split()
    if len(toks) < SHELL_SKELETON_MIN_TOKENS or sk in GENERIC_SHELL_SKELETONS:
        return False
    if toks[0] == "sudo":
        toks = toks[1:]
    return sum(1 for t in toks if t not in _SKELETON_NON_CONTENT) >= SHELL_SKELETON_MIN_CONTENT


def shell_skeleton(cmd: str) -> str:
    """Command name plus flags, arguments abstracted: ``tar -xzf a.tgz -C /x`` -> ``tar -xzf ARG -C ARG``."""
    toks = cmd.strip().split()
    out: list[str] = []
    for t in toks[:24]:
        if t.startswith("-") or not out:
            out.append(t)
        elif t in ("|", "&&", "||", ";"):
            out.append(t)
        else:
            if out[-1] != "ARG":
                out.append("ARG")
    return " ".join(out)


# MultiPL-E prompt shells. UNVERIFIED: identified from memory in the audit; confirm against nuprl/MultiPL-E and
# record the confirmation in the eval freeze before relying on them.
_CS_USINGS = ("System", "System.Numerics", "System.Diagnostics", "System.Collections.Generic", "System.Linq",
              "System.Text", "System.Security.Cryptography")
_CPP_DOC = re.compile(r"(?m)^[ \t]{0,8}//[ \t]{0,4}>>>[ \t]{0,4}[A-Za-z_]\w{0,60}\(")
_BASH_DOC = re.compile(r"(?m)^[ \t]{0,8}#[ \t]{0,4}>>>[ \t]{0,4}\$\([ \t]{0,4}[A-Za-z_]\w{0,60}")


def multipl_e_shell(text: str, lang: Optional[str]) -> Optional[str]:
    if lang == "csharp" or "class Problem" in text:
        n = sum(1 for u in _CS_USINGS if re.search(r"(?m)^[ \t]*using[ \t]+" + re.escape(u) + r"[ \t]*;", text))
        if n >= 6 and re.search(r"\bclass[ \t]+Problem\b", text):
            return "csharp"
    if lang in ("cpp", None) and len(_CPP_DOC.findall(text)) >= 2:
        return "cpp"
    if lang in ("shell", None) and len(_BASH_DOC.findall(text)) >= 1:
        return "bash"
    return None


class DeconAstTierError(EvalFreezeError):
    """The token-AST decontamination tier cannot work (no hashes, or a parser that cannot hash): the run is refused
    instead of letting a silently inert tier read as protection (exit 8 like any other freeze problem)."""


# Languages the token-AST tier is meant to hash: every language with a tree-sitter grammar mapping, except Python (the base
# decontaminator's AST check covers it). JSON (strict ``JsonParser``), markdown and other data formats are not covered.
AST_TIER_LANGS: frozenset[str] = frozenset(_TREE_SITTER_MODULES) - {"python"}


def token_ast_hashes(lang: str, text: str, parsers: Any, min_tokens: int = 30,
                     covered: Iterable[str] = ()) -> set[int]:
    """Hashes of function bodies (identifiers -> ID, comments dropped, >= ``min_tokens`` tokens).

    Python is covered by the base decontaminator's AST check, so it yields nothing here. A language with no parser at all
    yields nothing (the suite refuses to build when that leaves the tier empty). A parser without the public
    ``function_ast_hashes`` method yields nothing for a language the tier does not cover (``JsonParser`` for ``json``), and
    raises ``DeconAstTierError`` for a covered one: one in ``AST_TIER_LANGS`` or in ``covered`` (the languages a suite
    actually hashed), where an inert parser would silently disable the tier.
    """
    if lang == "python":
        return set()
    parser = parsers.get(lang) if parsers is not None else None
    if parser is None:
        return set()
    fn = getattr(parser, "function_ast_hashes", None)
    if fn is None:
        if lang not in AST_TIER_LANGS and lang not in covered:
            return set()
        raise DeconAstTierError(f"the {lang} parser ({getattr(parser, 'name', type(parser).__name__)}) has no "
                                f"function_ast_hashes(): the token-AST decontamination tier cannot use it")
    return set(fn(text, min_tokens))


_LANG_ALIASES = {"js": "javascript", "node": "javascript", "ts": "typescript", "cs": "csharp", "c#": "csharp",
                 "c++": "cpp", "rs": "rust", "rb": "ruby", "sh": "shell", "bash": "shell", "py": "python",
                 "kt": "kotlin", "golang": "go", "ps1": "powershell", "pwsh": "powershell",
                 "go_test.go": "go"}  # MultiPL-E names its Go config go_test.go
_REC_LANG_KEYS = ("language", "lang", "programming_language")


def _record_lang(val: Any, entry_lang: Optional[str]) -> Optional[str]:
    """The language of one eval record (MultiPL-E mixes languages inside one file); the registry entry's ``lang`` is the
    fallback."""
    if isinstance(val, dict):
        for k in _REC_LANG_KEYS:
            v = val.get(k)
            if isinstance(v, str) and v.strip():
                c = v.strip().casefold()
                return _LANG_ALIASES.get(c, c)
    if isinstance(entry_lang, str) and entry_lang.strip():
        c = entry_lang.strip().casefold()
        return _LANG_ALIASES.get(c, c)
    return None


# CodeContests ``solutions.language`` codes (deepmind/code_contests ``Language`` enum: UNKNOWN 0, PYTHON 1 (Python 2), CPP 2,
# PYTHON3 3, JAVA 4; checked against the export: code 2 solutions open with ``#include``, code 4 with ``import java``).
CODECONTESTS_LANGS: dict[int, str] = {1: "python", 2: "cpp", 3: "python", 4: "java"}
_SOLUTION_GROUP_KEYS = ("solutions", "incorrect_solutions")
_SOLUTION_CANON_KEYS = ("canonical", "canonical_solution", "solution")


def _extra_code_strings(val: Any, rec_lang: Optional[str]) -> Iterator[tuple[str, str]]:
    """(lang, code) strings the per-string walk cannot hash correctly:

    * CodeContests keeps every solution of a problem in parallel lists (``solutions: {language: [2, 4, ...], solution:
      [...]}``) and has no top-level language key: each solution is typed by its own ``language`` code.
    * Completion-style suites (the PowerShell and bash suites, MultiPL-E style) split a function across ``prompt`` (its head)
      and ``canonical`` (its body), the closing token being the first ``stop_tokens`` entry; neither string alone is a
      parseable function above the token floor, so the whole function is rebuilt as ``prompt + canonical + stop token``.
    """
    if not isinstance(val, dict):
        return
    for gk in _SOLUTION_GROUP_KEYS:
        grp = val.get(gk)
        if isinstance(grp, dict) and isinstance(grp.get("language"), list) and isinstance(grp.get("solution"), list):
            for code, sol in zip(grp["language"], grp["solution"]):
                lang = CODECONTESTS_LANGS.get(code) if isinstance(code, int) and not isinstance(code, bool) else None
                if lang and isinstance(sol, str) and sol.strip():
                    yield lang, sol
    prompt = val.get("prompt")
    if rec_lang and isinstance(prompt, str):
        stops = val.get("stop_tokens")
        stop = stops[0] if isinstance(stops, list) and stops and isinstance(stops[0], str) and stops[0].strip() else "\n}"
        body = next((val[k] for k in _SOLUTION_CANON_KEYS if isinstance(val.get(k), str) and val[k].strip()), None)
        tests = val.get("tests") if isinstance(val.get("tests"), str) else ""
        if body is not None:  # a suite with a reference body: the function alone (its test harness is shared boilerplate)
            yield rec_lang, prompt + body + stop + "\n"
        elif tests.strip():  # MultiPL-E: no body is published, so the stub is closed and followed by its own tests
            closing = "" if tests.lstrip().startswith(stop.strip()) else stop
            yield rec_lang, prompt + closing + "\n" + tests


_AST_CANDIDATE_CAP = 64   # canary-seed candidates kept (the first few per language are enough; CodeContests has ~60k solutions)
TOKEN_AST_MIN_TOKENS = 30  # the default ``min_tokens`` of token_ast_hashes (function bodies shorter than this are not hashed)

PWSH_INSTALL_HINT = "uv pip install --python <venv python> --no-deps tree-sitter-pwsh==0.38.1"


def _entry_has_powershell(entry: dict[str, Any]) -> bool:
    """A registry entry whose records are PowerShell: ``lang`` powershell (or an alias), or the powershell suite file."""
    lang = entry.get("lang")
    if isinstance(lang, str) and _LANG_ALIASES.get(lang.strip().casefold(), lang.strip().casefold()) == "powershell":
        return True
    return _norm_slash(entry.get("path", "")).rsplit("/", 1)[-1] == "powershell_suite.jsonl"


def _require_powershell_grammar(parsers: Any) -> None:
    """The eval freeze holds PowerShell records: without the tree-sitter-pwsh parser they would drop out of the token-AST
    tier unnoticed, so the tier refuses to build."""
    parser = parsers.get("powershell") if parsers is not None else None
    if parser is None or getattr(parser, "function_ast_hashes", None) is None:
        raise ParserUnavailable(
            "the eval freeze contains PowerShell records (lang powershell / powershell_suite.jsonl) but no tree-sitter "
            "PowerShell grammar is loaded, so they would silently drop out of the token-AST decontamination tier. "
            f"Install it: {PWSH_INSTALL_HINT}")


_EXERCISE_REPO = re.compile(r"(?:eval|bench|leetcode|exercise|exercism|solutions?|swe-?bench|humaneval|mbpp|"
                            r"codeforces|agent|kata|interview|algorithms?)", re.I)


_HE_DEF = re.compile(r"(?m)^def[ \t]+(\w+)[ \t]*\([^\n]*:[ \t]*$")


def _renamed_ast_seed(lang: str, text: str, hashes: set[int], parsers: Any) -> Optional[dict[str, Any]]:
    """An eval string with every identifier renamed, kept only when it still hashes into ``hashes`` (self-checking)."""
    parser = parsers.get(lang)
    rename = getattr(parser, "rename_identifiers", None)
    if rename is None:
        return None
    renamed = rename(text, "canary_renamed_")
    if renamed == text or hashes.isdisjoint(token_ast_hashes(lang, renamed, parsers)):
        return None
    return {"lang": lang, "text": renamed}


def _set_name(entry: dict[str, Any]) -> Optional[str]:
    """``humaneval`` for the entry ``evalsets:humaneval/problems.jsonl``; None for the repo/scratch eval files."""
    if entry.get("root") != "evalsets":
        return None
    return _norm_slash(entry["path"]).split("/")[0]


def _synthetic_cs_shell() -> str:
    """The MultiPL-E C# prompt shell as ``multipl_e_shell`` describes it (UNVERIFIED, see above): the ``using`` block
    and ``class Problem``. Used so the shell regex itself is exercised even when the export has no C# record."""
    usings = "".join(f"using {u};\n" for u in _CS_USINGS)
    return usings + "class Problem {\n    public static long Solve(long n) {\n        return n * 2;\n    }\n}\n"


def _collect_canary_seed(seeds: dict[str, Any], set_name: str, val: dict[str, Any]) -> None:
    """Keeps the first usable record of each kind (see the module doc for the export schema)."""
    if set_name == "humaneval" and "humaneval" not in seeds:
        prompt, sol = val.get("prompt"), val.get("canonical_solution") or val.get("solution")
        if isinstance(prompt, str) and isinstance(sol, str) and len(sol.split()) >= 12:
            defs = _HE_DEF.findall(prompt)
            entry = val.get("entry_point") if isinstance(val.get("entry_point"), str) else (defs[-1] if defs else None)
            if entry and entry in defs:
                sig = next(m.group(0) for m in _HE_DEF.finditer(prompt) if m.group(1) == entry)
                seeds["humaneval"] = {"entry_point": entry, "signature": sig, "solution": sol}
    elif set_name == "mbpp" and "mbpp" not in seeds:
        text = val.get("text") or val.get("prompt")
        if isinstance(text, str) and len(text.split()) >= 20:
            seeds["mbpp"] = {"prompt": text}
    elif set_name == "multipl_e" and "multipl_e_csharp" not in seeds:
        prompt = val.get("prompt")
        if isinstance(prompt, str) and "class Problem" in prompt and multipl_e_shell(prompt, "csharp") == "csharp":
            seeds["multipl_e_csharp"] = {"text": prompt}


class TitleIndex:
    """Problem titles matched without testing every title against every file.

    A Latin title is normalised to its words (``[^\\W_]+``, casefolded, joined by one space) and indexed by its first two
    words (one word for a one-word title); a CJK run of three or more characters is indexed by its first three. A file is
    normalised the same way once, its word pairs / CJK trigrams are intersected with the index (set operations), and only
    the titles whose anchor occurs are verified as a whole-word substring. Cost is linear in the file, not in the number
    of titles times the file length."""

    def __init__(self, titles: Iterable[str] = ()):
        self.latin: dict[tuple[str, ...], list[str]] = {}
        self.cjk: dict[str, list[str]] = {}
        self.size = 0
        for t in titles:
            self.add(t)

    def add(self, title: str) -> None:
        low = title.casefold()
        runs = _CJK_RUN.findall(low)
        for run in runs:
            self.cjk.setdefault(run[:3], []).append(run)
            self.size += 1
        rest = _CJK_RUN.sub(" ", low)
        words = _WORD_TOK.findall(rest)
        if words and len(" ".join(words)) >= 6:
            self.latin.setdefault(tuple(words[:2]), []).append(" ".join(words))
            self.size += 1

    def __len__(self) -> int:
        return self.size

    def search(self, text_low: str) -> Optional[str]:
        """The first indexed title found in the casefolded ``text_low``, else None."""
        if not self.size:
            return None
        if self.cjk:
            runs = _CJK_RUN.findall(text_low)
            for run in runs:
                for i in range(len(run) - 2):
                    for cand in self.cjk.get(run[i:i + 3], ()):
                        if cand in run[i:]:
                            return cand
        if self.latin:
            words = _WORD_TOK.findall(_CJK_RUN.sub(" ", text_low))
            if words:
                joined = " " + " ".join(words) + " "
                keys = set(zip(words, words[1:]))
                keys.update((w,) for w in set(words))
                for k in keys & self.latin.keys():
                    for cand in self.latin[k]:
                        if " " + cand + " " in joined:
                            return cand
        return None


def _index_english_record(rec: dict[str, Any], exact: dict[tuple[str, ...], list[tuple[str, ...]]], ngrams8: set[int],
                          seeds: Optional[dict[str, Any]] = None) -> None:
    """Adds one English eval record to the exact-span index and the 8-gram set (thresholds: see the English tier note)."""
    items, questions = english_item_strings(rec)
    for t in items:
        ws = tuple(english_words(t))
        if len(ws) >= ENGLISH_MIN_WORDS and _english_content(ws) >= ENGLISH_MIN_CONTENT_EXACT:
            lst = exact.setdefault(ws[:ENGLISH_MIN_WORDS], [])
            if ws not in lst:
                lst.append(ws)
            # canary seed: an item shorter than 13 words, so only this tier can stop a document holding it
            if seeds is not None and "english_exact" not in seeds and len(ws) < 13:
                seeds["english_exact"] = {"text": " ".join(ws)}
    for t in questions:
        ws = english_words(t)
        for i in range(len(ws) - ENGLISH_NGRAM + 1):
            win = ws[i:i + ENGLISH_NGRAM]
            if _english_content(win) >= ENGLISH_MIN_CONTENT_NGRAM and _english_hash(win) not in ENGLISH_GENERIC_8GRAMS:
                ngrams8.add(_english_hash(win))
                if seeds is not None and "english_8gram" not in seeds and len(ws) >= 10:
                    seeds["english_8gram"] = {"text": " ".join(win)}


class DeconSuite:
    """Everything the gate checks against, built once from a freeze (or from explicit parts in tests).

    ``canary_seeds`` holds one usable record per canary kind taken from the frozen eval sets, and ``canary_required`` is
    True for a suite built from a freeze: such a suite must be able to supply them (``canary.decon_canaries``)."""

    # A number on its own is not a problem id. A site name before it is enough ("LeetCode 2", "lc-2"). "problem" and
    # "question" need punctuation around the number ("question_1", "problem #2", "Problem 2: two sum"); a bare "problem
    # 2 of the sheet" is prose. "no" is too common a word: it only counts before an id of at least three digits
    # ("no. 724"), never for "there is no 2nd argument" or "no 2".
    _STRONG = r"(?:leetcode|lintcode|lc)[ _#:\-.]{0,3}0*(?:@IDS@)(?![A-Za-z0-9])"
    _PUNCT = (r"(?:problem|question)(?:[ ]{0,2}[#_\-:.][ ]{0,2}0*(?:@IDS@)(?![A-Za-z0-9])"
              r"|[ ]{1,2}0*(?:@IDS@)(?=[ ]{0,1}[:.)\-](?:[ ]|$)))")
    _WEAK = r"no[ _#:\-.]{0,3}0*(?:@IDS@)(?![A-Za-z0-9])"

    def __init__(self, *, base: Any = None, ngrams13: Optional[set[int]] = None, token_ast: Optional[set[int]] = None,
                 titles: Optional[set[str]] = None, numeric_ids: Optional[set[str]] = None,
                 skeletons: Optional[set[str]] = None, freeze_sha256: Optional[str] = None,
                 problem_id_strings: Optional[set[str]] = None, canary_seeds: Optional[dict[str, Any]] = None,
                 canary_required: bool = False, token_ast_required: bool = False,
                 token_ast_langs: Optional[set[str]] = None, token_ast_counts: Optional[dict[str, int]] = None,
                 english_exact: Optional[dict[tuple[str, ...], list[tuple[str, ...]]]] = None,
                 english_ngrams8: Optional[set[int]] = None):
        self.base = base
        self.token_ast_required = token_ast_required
        self.token_ast_langs = frozenset(token_ast_langs or ())  # languages whose eval records yielded AST hashes
        self.token_ast_counts = dict(token_ast_counts or {})     # language -> distinct function-body hashes it contributed
        self.ngrams13 = ngrams13 or set()
        self.token_ast = token_ast or set()
        self.titles = titles or set()
        self.title_index = TitleIndex(self.titles)
        self.id_strings = problem_id_strings or set()
        self.numeric_ids = numeric_ids or set()
        self.skeletons = skeletons or set()
        self.english_exact = english_exact or {}   # first 5 words -> every indexed item string starting with them
        self.english_ngrams8 = english_ngrams8 or set()
        self.freeze_sha256 = freeze_sha256
        self.canary_seeds = canary_seeds or {}
        self.canary_required = canary_required
        self._num_rx = None
        if self.numeric_ids:
            alt = lambda ids: "|".join(sorted(map(re.escape, ids), key=lambda x: (-len(x), x)))  # noqa: E731
            ids3 = [i for i in self.numeric_ids if len(i) >= 3]
            parts = [self._STRONG.replace("@IDS@", alt(self.numeric_ids)), self._PUNCT.replace("@IDS@", alt(self.numeric_ids))]
            if ids3:
                parts.append(self._WEAK.replace("@IDS@", alt(ids3)))
            self._num_rx = re.compile(r"(?i)\b(?:" + "|".join(parts) + ")")

    @classmethod
    def from_freeze(cls, freeze: dict[str, Any], registry_path: Path, *, parsers: Any = None,
                    with_base: bool = True, require_token_ast: Optional[bool] = None) -> "DeconSuite":
        """Builds the suite from a verified freeze. ``parsers`` enables the token-AST tier; with parsers given (the default
        for ``require_token_ast``) a suite whose AST hash set comes out empty is refused with ``DeconAstTierError``, because
        an inert tier is indistinguishable from a passing one. Passing ``parsers=None`` builds without the tier."""
        if require_token_ast is None:
            require_token_ast = parsers is not None
        verify_freeze(freeze, registry_path)
        files = [(_resolve(e, Path(registry_path), freeze), e) for e in freeze["entries"] if e.get("kind") != GENERATED_KIND]
        generated = [e for e in freeze["entries"] if e.get("kind") == GENERATED_KIND]
        gen_paths = {e["id"]: _resolve(e, Path(registry_path), freeze) for e in generated}
        base = None
        if with_base:
            from orrery.wasi_factory import OrreryZeroDecontaminator
            base = OrreryZeroDecontaminator(required_eval_files=[p for p, _ in files])
        ng: set[int] = set()
        tast: set[int] = set()
        titles: set[str] = set()
        id_strings: set[str] = set()
        nums: set[str] = set()
        skel: set[str] = set()
        seeds: dict[str, Any] = {}
        eng_exact: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
        eng8: set[int] = set()
        ast_langs: set[str] = set()  # languages that yielded hashes: a parser for them that cannot hash must raise
        ast_by_lang: dict[str, set[int]] = {}
        ast_present: set[str] = set()  # token-AST languages the freeze holds records of (each must yield hashes)
        # (lang, text, hashes) of every eval string that hashed; renamed only after the loop, and only until one passes
        ast_candidates: list[tuple[str, str, set[int]]] = []
        def _sources() -> Iterator[tuple[dict[str, Any], Iterable[Any]]]:
            for p, e in files:
                yield e, _iter_json_values(p)
            for e in generated:  # covered here; the base covers tool_bench itself through _ingest_tool_bench
                yield e, _generated_values(e["id"], gen_paths)

        def _add_ast(lang: str, text: str) -> None:
            if lang in AST_TIER_LANGS:
                ast_present.add(lang)
            hs = token_ast_hashes(lang, text, parsers)
            if hs:
                tast.update(hs)
                ast_langs.add(lang)
                ast_by_lang.setdefault(lang, set()).update(hs)
                if len(ast_candidates) < _AST_CANDIDATE_CAP or lang not in {c[0] for c in ast_candidates}:
                    ast_candidates.append((lang, text, hs))

        for e, vals in _sources():
            ps_entry = parsers is not None and _entry_has_powershell(e)
            if ps_entry:
                _require_powershell_grammar(parsers)
            for val in vals:
                rec_lang = _record_lang(val, e.get("lang"))
                if rec_lang in AST_TIER_LANGS and parsers is not None:
                    ast_present.add(rec_lang)
                if rec_lang == "powershell" and parsers is not None and not ps_entry:
                    ps_entry = True
                    _require_powershell_grammar(parsers)
                for key, s in _walk_strings(val):
                    ng |= ngram_hashes(s)
                    lk = key.lower()
                    if lk in _NUMBERED_KEYS and s.isdigit():
                        nums.add(str(int(s)))
                    if lk in _TITLE_KEYS and (len(s) >= 6 or len(_CJK.findall(s)) >= 3):
                        titles.add(s.casefold())
                    if lk in _SHELL_KEYS and s.strip():
                        sk = shell_skeleton(s)
                        if skeleton_is_specific(sk):
                            skel.add(sk)
                    if rec_lang and parsers is not None and len(s) > 80:
                        _add_ast(rec_lang, s)
                if parsers is not None:
                    for x_lang, x_text in _extra_code_strings(val, rec_lang):
                        if x_lang != "python":
                            _add_ast(x_lang, x_text)
                if isinstance(val, dict) and rec_lang == "english":
                    _index_english_record(val, eng_exact, eng8, seeds)
                if isinstance(val, dict):
                    for k in _NUMBERED_KEYS:
                        v = val.get(k)
                        if isinstance(v, int) and not isinstance(v, bool):
                            nums.add(str(v))
                    set_name = _set_name(e)
                    if set_name:
                        _collect_canary_seed(seeds, set_name, val)
        for c_lang, c_text, c_hashes in ast_candidates:
            # the seed must reach the token-AST tier: DeconSuite.check tries the base and 13-gram tiers first, so a renamed
            # text that either of them already catches would pass with an inert AST tier. Checked against the complete
            # 13-gram set (hence after the loop); renaming stops at the first candidate that passes.
            ren = _renamed_ast_seed(c_lang, c_text, c_hashes, parsers)
            if ren is None or not ng.isdisjoint(ngram_hashes(ren["text"])):
                continue
            if base is not None and base.check_document(ren["text"]):
                continue
            seeds["token_ast"] = ren
            break
        ast_candidates.clear()
        if require_token_ast:
            silent = sorted(l for l in ast_present if not ast_by_lang.get(l))
            if silent:  # a language with a grammar mapping and records in the freeze that yields nothing is an inert tier
                pkgs = ", ".join(_TREE_SITTER_MODULES[l][0].replace("_", "-") for l in silent)
                raise DeconAstTierError(
                    f"the eval freeze holds {silent} records but the token-AST tier produced no hashes for them (grammar "
                    f"missing or not loaded: install {pkgs}; or no function body reached the {TOKEN_AST_MIN_TOKENS}-token "
                    f"floor). Refusing to run with a silently inert language.")
        if require_token_ast and not tast:
            raise DeconAstTierError(
                "the token-AST decontamination tier has no hashes: no non-Python eval record yielded a function body "
                "(missing 'lang' on the registry entry/record, no tree-sitter grammar installed, or bodies shorter than the "
                "token floor). Refusing to run with an inert tier.")
        seeds.setdefault("multipl_e_csharp_synthetic", {"text": _synthetic_cs_shell()})
        return cls(base=base, ngrams13=ng, token_ast=tast, titles=titles, numeric_ids=nums, skeletons=skel,
                   freeze_sha256=freeze["eval_freeze_sha256"], problem_id_strings=id_strings,
                   canary_seeds=seeds, canary_required=True, token_ast_required=bool(require_token_ast),
                   token_ast_langs=ast_langs, token_ast_counts={l: len(h) for l, h in sorted(ast_by_lang.items())},
                   english_exact=eng_exact, english_ngrams8=eng8)

    def _english_check(self, text: str) -> Optional[str]:
        ws = english_words(text)
        if self.english_exact and len(ws) >= ENGLISH_MIN_WORDS:
            for i in range(len(ws) - ENGLISH_MIN_WORDS + 1):
                cands = self.english_exact.get(tuple(ws[i:i + ENGLISH_MIN_WORDS]))
                if cands:
                    for c in cands:
                        if tuple(ws[i:i + len(c)]) == c:
                            return "english_exact"
        if self.english_ngrams8 and len(ws) >= ENGLISH_NGRAM:
            for i in range(len(ws) - ENGLISH_NGRAM + 1):
                if _english_hash(ws[i:i + ENGLISH_NGRAM]) in self.english_ngrams8:
                    return "english_8gram"
        return None

    def check(self, row: Row, parsers: Any = None) -> Optional[str]:
        text = row.text or ""
        if self.base is not None:
            r = self.base.check_document(text)
            if r:
                return str(r)
        if self.ngrams13 and not self.ngrams13.isdisjoint(ngram_hashes(text)):
            return "13gram"
        if self.english_exact or self.english_ngrams8:
            hit = self._english_check(text)
            if hit:
                return hit
        if self.token_ast and row.lang and row.lang != "python":
            if not self.token_ast.isdisjoint(token_ast_hashes(row.lang, text, parsers, covered=self.token_ast_langs)):
                return "token_ast"
        shell = multipl_e_shell(text, row.lang)
        if shell:
            return "multipl_e_shell"
        low = text.casefold() + "\n" + (row.path or "").casefold()
        if self.title_index.search(low) is not None:
            return "problem_id"
        if self._num_rx is not None and self._num_rx.search(low):
            return "problem_id"
        if self.skeletons and "shell_doc" in row.tags:
            for c in row.upstream.get("commands", []):
                sk = shell_skeleton(c)
                if len(sk.split()) >= 2 and sk in self.skeletons:
                    return "shell_skeleton"
        return None


class DeconGate(Gate):
    """Gate 17."""
    id = "decon"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        suite: Optional[DeconSuite] = ctx.decon
        if row.text is None:
            return self.skip("no_text")
        if suite is None:
            raise RuntimeError("decon gate configured without an eval freeze: refusing to run (fail closed)")
        if suite.token_ast_required and not suite.token_ast:
            raise DeconAstTierError("the token-AST decontamination tier is required but empty: refusing to run (fail closed)")
        r = suite.check(row, ctx.parsers)
        if r:
            row.upstream["decon_repo_like"] = bool(_EXERCISE_REPO.search((row.repo or "") + "/" + (row.path or "")))
            return self.drop(f"decon:{r}")
        return self.keep()
