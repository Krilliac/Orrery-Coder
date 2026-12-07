"""v5 training-data NOTICE compiler (lane L, O01-08).

Reads the published v5 family generations (``manifest.json`` plus the ``*.doc_meta.parquet`` sidecars written by
``shard_writer``) and the source registry (``v5/sources``) and writes ONE deterministic ``NOTICE.md`` that lists every
source of every family: dataset id and pinned revision, licence id(s) and licence URL, the attribution text the licence
requires (CC-BY*, CC-BY-SA*, GFDL, ODC-By, permissive notices), and document / token / byte counts.

Why: share-alike TEXT (CC-BY-SA, GFDL) is admitted into the v5 training data on the condition that it is credited. The
weights do not take on share-alike, but every release must carry this notice (``push_to_hf`` refuses to upload a model
release without a LICENSE and a non-empty NOTICE.md / ATTRIBUTION.md).

Fail closed.  Nothing is skipped silently.  Every problem found is collected and ONE ``AttributionError`` naming all of
them is raised; no file is written then.  Problems:
  * a document with no source id, or a source id that has no entry in the manifest's ``sources``;
  * a document whose family differs from the manifest's, or whose licence differs from its source's fixed licence;
  * a document whose licence is not admitted by ``licence_v5`` (decision other than ``allow``: unknown / empty,
    copyleft, NC/ND), classified as ``code`` for the code family and as ``text`` for every other family;
  * an admitted licence that requires attribution but has no attribution text (manifest source, registry spec or
    overrides file) or no licence URL (inside the licence string, on a fixed-licence source, derivable from a CC / GFDL
    / ODC-By / SPDX id, or in the overrides file), or a document of such a licence that carries no ``url``;
  * a registry entry that disagrees with the manifest on dataset id or revision;
  * a doc_meta sidecar that is missing or does not match its manifest sha256 / row count, a manifest of another
    schema, and generations that disagree about a source.

Input.  ``--manifests`` takes any number of paths; each is a generation directory (has ``manifest.json``), a family
directory (has ``CURRENT.json``, whose current generation is read) or a directory holding family directories.

Counts.  ``documents`` is the doc_meta row count; ``tokens`` is the sum of ``token_length`` (framing ids included);
``token bytes`` is tokens * 2 (the shards are uint16).  The original text size is not recorded in doc_meta, so no text
byte count exists to report.

Determinism.  Families follow ``shard_writer.FAMILIES`` order, sources and licences are sorted, paths are never printed
and there is no timestamp unless ``generated_for`` (a release label) is passed.  Identical input gives byte-identical
output (LF, ASCII).

``--overrides FILE`` (JSON, optional): ``{"licence_urls": {"<licence string>": "<url>"}, "attribution_text":
{"<source name>": "<text>"}}`` for values the registry does not carry yet.  Overrides win over manifest and registry.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from . import shard_writer as sw
from .licence_v5 import LicencePolicyV5
from .stream_source import SpecError, default_sources_dir, load_registry

NOTICE_SCHEMA = "orrery-v5-notice-v1"
NOTICE_NAME = "NOTICE.md"
MAX_EXAMPLES = 3
BATCH_ROWS = 65536
_URL = re.compile(r"https?://[^\s<>\"']+")
_CC_ID = re.compile(r"cc-by(-sa)?-(1\.0|2\.0|2\.5|3\.0|4\.0)\Z")
_GFDL_ID = re.compile(r"gfdl-(1\.[123])(?:-(?:no-)?invariants)?(?:-(?:only|or-later))?\Z")
_SPDX_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*\Z")
_CC_URL_ID = re.compile(r"creativecommons\.org/(licenses|publicdomain)/([a-z0-9-]+)/(\d\.\d)", re.I)
_CLASS_LABEL = {"public_domain": "public domain", "attribution": "attribution required",
                "permissive": "permissive, notice kept", "share_alike_text": "share-alike text, attribution required"}


class AttributionError(ValueError):
    """One or more documents or sources cannot be attributed; the message names every problem."""


class _Problems:
    """Collects problems keyed by their text so a million bad documents give one line with a count and examples."""

    def __init__(self) -> None:
        self._items: dict[str, list[Any]] = {}

    def add(self, text: str, example: Optional[str] = None, count: int = 1) -> None:
        item = self._items.setdefault(text, [0, []])
        item[0] += count
        if example is not None and len(item[1]) < MAX_EXAMPLES and example not in item[1]:
            item[1].append(example)

    def __bool__(self) -> bool:
        return bool(self._items)

    def lines(self) -> list[str]:
        out = []
        for text in sorted(self._items):
            n, examples = self._items[text]
            tail = f" (first ids: {', '.join(examples)})" if examples else ""
            out.append(f"{text}: {n} document(s){tail}" if n > 1 or examples else text)
        return out


def _ascii(s: str) -> str:
    """The notice is ASCII: anything else is written as a ``\\uXXXX`` escape (upstream credit text may hold accents)."""
    return s.encode("ascii", "backslashreplace").decode("ascii")


def _one_line(s: str) -> str:
    return _ascii(" ".join(str(s).split()))


# --------------------------------------------------------------------------------------------------------------
# locating and reading generations
# --------------------------------------------------------------------------------------------------------------
def find_generations(paths: Iterable[Path | str]) -> list[Path]:
    """Generation directories named by ``paths`` (generation, family dir with CURRENT.json, or a folder of those)."""
    found: dict[str, Path] = {}
    for raw in paths:
        p = Path(raw)
        if not p.is_dir():
            raise AttributionError(f"{p} is not a directory")
        if (p / "manifest.json").is_file():
            gens = [p]
        elif (p / sw.POINTER_NAME).is_file():
            gens = [sw.current_generation(p)]
        else:
            gens = []
            for child in sorted(c for c in p.iterdir() if c.is_dir()):
                if (child / sw.POINTER_NAME).is_file():
                    gens.append(sw.current_generation(child))
                elif (child / "manifest.json").is_file():
                    gens.append(child)
        if not gens:
            raise AttributionError(f"{p} holds no v5 generation (no manifest.json, CURRENT.json or family directory)")
        for g in gens:
            found[str(g.resolve())] = g
    return [found[k] for k in sorted(found)]


class _Source:
    """One (family, source name) after merging the manifest entry, the registry spec and the overrides."""

    def __init__(self, family: str, entry: Mapping[str, Any]) -> None:
        self.family = family
        self.name: str = entry["name"]
        self.dataset_id: str = entry["dataset_id"]
        self.revision: str = entry["revision"]
        self.fixed_licence: Optional[str] = entry.get("licence")
        self.licence_url: str = entry.get("licence_url") or ""
        self.attribution: str = (entry.get("attribution_text") or "").strip()
        self.page_url: str = "" if self.fixed_licence is not None else self.licence_url
        # licence string -> [documents, tokens]
        self.licences: dict[str, list[int]] = {}


def _batch_groups(table: Any) -> Any:
    import pyarrow as pa
    import pyarrow.compute as pc

    url = table["url"]
    has_url = pc.fill_null(pc.greater(pc.utf8_length(url), 0), False)
    t = pa.table({"source": table["source"], "licence": table["licence"], "family": table["family"],
                  "has_url": has_url, "token_length": table["token_length"]})
    return t.group_by(["source", "licence", "family", "has_url"]).aggregate(
        [("token_length", "sum"), ("token_length", "count")])


def _read_generation(gen: Path, policy: LicencePolicyV5, problems: _Problems,
                     sources: dict[tuple[str, str], _Source], gens_seen: dict[str, dict[str, str]]) -> None:
    import pyarrow.parquet as pq

    try:
        manifest = json.loads((gen / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problems.add(f"{gen.name}: manifest.json unreadable ({exc})")
        return
    if manifest.get("schema") != sw.SCHEMA:
        problems.add(f"{gen.name}: manifest schema {manifest.get('schema')!r} is not {sw.SCHEMA!r}")
        return
    family = manifest.get("family")
    if family not in sw.FAMILIES:
        problems.add(f"{gen.name}: manifest family {family!r} is not one of {sw.FAMILIES}")
        return
    kind = "code" if family == sw.CODE_FAMILY else "text"
    entries: dict[str, Mapping[str, Any]] = {}
    for entry in manifest.get("sources") or []:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]:
            entries[entry["name"]] = entry
            for key in ("dataset_id", "revision"):
                if not isinstance(entry.get(key), str) or not entry[key]:
                    problems.add(f"{family}/{gen.name}: source {entry['name']!r} has no {key}")
    if not entries:
        problems.add(f"{family}/{gen.name}: the manifest lists no sources")
        return
    gens_seen.setdefault(family, {})[gen.name] = sw._file_sha256(gen / "manifest.json")
    for name in sorted(entries):
        entry = entries[name]
        if not (isinstance(entry.get("dataset_id"), str) and isinstance(entry.get("revision"), str)):
            continue
        key = (family, name)
        prev = sources.get(key)
        if prev is None:
            sources[key] = _Source(family, entry)
        elif (prev.dataset_id, prev.revision) != (entry["dataset_id"], entry["revision"]):
            problems.add(f"{family}: source {name!r} is {prev.dataset_id}@{prev.revision} in one generation and "
                         f"{entry['dataset_id']}@{entry['revision']} in {gen.name}")
    infos = [manifest["shards"]["val"], *manifest["shards"]["train_shards"]]
    for info in infos:
        try:
            path = sw._check_doc_meta(gen, info)
        except (sw.ShardWriterError, KeyError, OSError, ValueError) as exc:
            problems.add(f"{family}/{gen.name}: doc_meta of {info.get('filename')} cannot be trusted ({exc})")
            continue
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=["source", "id", "url", "licence", "family",
                                                                      "token_length"]):
            _fold_batch(batch, family, kind, gen, entries, sources, policy, problems)


def _fold_batch(batch: Any, family: str, kind: str, gen: Path, entries: Mapping[str, Mapping[str, Any]],
                sources: dict[tuple[str, str], _Source], policy: LicencePolicyV5, problems: _Problems) -> None:
    import pyarrow as pa

    table = pa.Table.from_batches([batch])
    groups = _batch_groups(table).to_pylist()
    ids: Optional[list[Any]] = None

    def examples(pred: Any) -> list[str]:
        nonlocal ids
        if ids is None:
            ids = table["id"].to_pylist()
            cols = {k: table[k].to_pylist() for k in ("source", "licence", "family", "url")}
            ids = [(ids[i], cols["source"][i], cols["licence"][i], cols["family"][i], cols["url"][i])
                   for i in range(len(ids))]
        return [str(r[0]) for r in ids if pred(r)][:MAX_EXAMPLES]

    for g in groups:
        src, lic, fam, has_url = g["source"], g["licence"], g["family"], bool(g["has_url"])
        n, toks = int(g["token_length_count"]), int(g["token_length_sum"] or 0)
        where = f"{family}/{gen.name}"
        if not isinstance(src, str) or not src.strip():
            for ex in examples(lambda r, s=src: r[1] == s) or [None]:
                problems.add(f"{where}: documents have no source id", ex, 0)
            problems.add(f"{where}: documents have no source id", None, n)
            continue
        if fam != family:
            for ex in examples(lambda r, s=src, f=fam: r[1] == s and r[3] == f) or [None]:
                problems.add(f"{where}: source {src!r} documents carry family {fam!r}, not {family!r}", ex, 0)
            problems.add(f"{where}: source {src!r} documents carry family {fam!r}, not {family!r}", None, n)
            continue
        entry = entries.get(src)
        if entry is None:
            msg = f"{where}: source id {src!r} has no entry in the manifest sources"
            for ex in examples(lambda r, s=src: r[1] == s):
                problems.add(msg, ex, 0)
            problems.add(msg, None, n)
            continue
        fixed = entry.get("licence")
        if fixed is not None and lic != fixed:
            msg = f"{where}: source {src!r} has fixed licence {fixed!r} but documents carry {lic!r}"
            for ex in examples(lambda r, s=src, l=lic: r[1] == s and r[2] == l):
                problems.add(msg, ex, 0)
            problems.add(msg, None, n)
            continue
        decision = policy.decide(lic if isinstance(lic, str) else None, kind)
        if decision.decision != "allow":
            msg = (f"{where}: source {src!r} licence {lic!r} is not admitted (class {decision.cls}, "
                   f"decision {decision.decision}, as {kind})")
            for ex in examples(lambda r, s=src, l=lic: r[1] == s and r[2] == l):
                problems.add(msg, ex, 0)
            problems.add(msg, None, n)
            continue
        if decision.attribution_required and not has_url:
            msg = f"{where}: source {src!r} licence {lic!r} requires attribution but documents carry no url"
            for ex in examples(lambda r, s=src, l=lic: r[1] == s and r[2] == l and not r[4]):
                problems.add(msg, ex, 0)
            problems.add(msg, None, n)
            continue
        acc = sources[(family, src)].licences.setdefault(lic, [0, 0])
        acc[0] += n
        acc[1] += toks


# --------------------------------------------------------------------------------------------------------------
# licence ids and URLs
# --------------------------------------------------------------------------------------------------------------
def licence_id(raw: str, elected: str) -> str:
    """A short licence id for display: from a CC URL inside the string, else from the elected term, else the string."""
    m = _CC_URL_ID.search(raw)
    if m:
        kind, code, ver = m.group(1).lower(), m.group(2).lower(), m.group(3)
        if kind == "publicdomain":
            return "CC0-1.0" if code == "zero" else "CC-PDM-1.0"
        return f"CC-{code.upper()}-{ver}"
    e = elected.strip()
    if _CC_ID.match(e):
        return e.upper()
    m2 = _GFDL_ID.match(e)
    if m2:
        return "GFDL-" + e[len("gfdl-"):]
    if e in ("cc0-1.0", "odc-by-1.0"):
        return {"cc0-1.0": "CC0-1.0", "odc-by-1.0": "ODC-By-1.0"}[e]
    return _one_line(raw)


def derive_licence_url(raw: str, elected: str, cls: str) -> str:
    """A licence URL for ``raw``: one inside the string, else derived from a CC / GFDL / ODC-By / SPDX id; '' if none."""
    m = _URL.search(raw)
    if m:
        return m.group(0).rstrip(".,;)")
    e = elected.strip()
    mc = _CC_ID.match(e)
    if mc:
        return f"https://creativecommons.org/licenses/{'by-sa' if mc.group(1) else 'by'}/{mc.group(2)}/"
    mg = _GFDL_ID.match(e)
    if mg:
        return f"https://www.gnu.org/licenses/old-licenses/fdl-{mg.group(1)}.html"
    if e == "odc-by-1.0":
        return "https://opendatacommons.org/licenses/by/1-0/"
    if e == "cc0-1.0":
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    if cls == "permissive" and _SPDX_TERM.match(raw.strip()):
        return f"https://spdx.org/licenses/{raw.strip()}.html"
    return ""


# --------------------------------------------------------------------------------------------------------------
# compile
# --------------------------------------------------------------------------------------------------------------
def _load_overrides(path: Optional[Path | str]) -> tuple[dict[str, str], dict[str, str]]:
    if path is None:
        return {}, {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    extra = set(data) - {"licence_urls", "attribution_text"} if isinstance(data, dict) else {"<not an object>"}
    if extra:
        raise AttributionError(f"overrides file has unknown keys {sorted(extra)}")
    out = []
    for key in ("licence_urls", "attribution_text"):
        m = data.get(key, {})
        if not isinstance(m, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in m.items()):
            raise AttributionError(f"overrides {key!r} must map strings to strings")
        out.append(dict(m))
    return out[0], out[1]


def _merge_registry(sources: Mapping[tuple[str, str], _Source], sources_dir: Optional[Path | str],
                    attribution_over: Mapping[str, str], problems: _Problems) -> None:
    registry: dict[str, Any] = {}
    directory = Path(sources_dir) if sources_dir is not None else default_sources_dir()
    if directory.is_dir():
        try:
            registry = load_registry(directory)
        except (SpecError, ValueError, OSError) as exc:
            problems.add(f"source registry {directory.name} cannot be read ({exc})")
    for (family, name), src in sources.items():
        spec = registry.get(name)
        if spec is not None:
            if spec.dataset_id != src.dataset_id or spec.revision != src.revision:
                problems.add(f"{family}: source {name!r} is {src.dataset_id}@{src.revision} in the manifest but "
                             f"{spec.dataset_id}@{spec.revision} in the registry")
            if not src.attribution and spec.attribution_text.strip():
                src.attribution = spec.attribution_text.strip()
            if not src.licence_url and spec.licence_url:
                src.licence_url = spec.licence_url
            if not src.page_url and spec.licence is None and spec.licence_url:
                src.page_url = spec.licence_url
        if name in attribution_over and attribution_over[name].strip():
            src.attribution = attribution_over[name].strip()


def compile_attribution(manifest_paths: Sequence[Path | str], *, sources_dir: Optional[Path | str] = None,
                        overrides: Optional[Path | str] = None, policy: Optional[LicencePolicyV5] = None,
                        generated_for: Optional[str] = None) -> str:
    """The NOTICE.md text for the given generations. Raises ``AttributionError`` listing every problem (fail closed)."""
    policy = policy or LicencePolicyV5.load()
    licence_urls, attribution_over = _load_overrides(overrides)
    problems = _Problems()
    sources: dict[tuple[str, str], _Source] = {}
    gens_seen: dict[str, dict[str, str]] = {}
    for gen in find_generations(manifest_paths):
        _read_generation(gen, policy, problems, sources, gens_seen)
    _merge_registry(sources, sources_dir, attribution_over, problems)

    # Per-licence obligations, resolved once per (source, licence string).
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key in sorted(sources, key=lambda k: (sw.FAMILIES.index(k[0]), k[1])):
        src = sources[key]
        for lic in sorted(src.licences):
            d = policy.decide(lic, "code" if src.family == sw.CODE_FAMILY else "text")
            url = licence_urls.get(lic) or derive_licence_url(lic, d.elected, d.cls)
            if not url and src.fixed_licence is not None and src.fixed_licence == lic:
                url = src.licence_url
            needs = d.attribution_required
            where = f"{src.family}: source {src.name!r} licence {lic!r}"
            if needs and not src.attribution:
                problems.add(f"{where} requires attribution but no attribution text is available (manifest source, "
                             f"registry spec or overrides)")
            if needs and not url:
                problems.add(f"{where} requires attribution but no licence URL is available")
            docs, toks = src.licences[lic]
            rows.setdefault(key, []).append({"raw": lic, "id": licence_id(lic, d.elected), "cls": d.cls, "url": url,
                                             "needs": needs, "obl": d.obligations, "docs": docs, "tokens": toks})
    if not sources:
        problems.add("no sources found in the given manifests")
    if problems:
        lines = problems.lines()
        raise AttributionError(f"cannot compile {NOTICE_NAME}: {len(lines)} problem(s)\n  - " + "\n  - ".join(lines))
    return _render(sources, rows, gens_seen, generated_for)


def _render(sources: Mapping[tuple[str, str], _Source], rows: Mapping[tuple[str, str], list[dict[str, Any]]],
            gens_seen: Mapping[str, Mapping[str, str]], generated_for: Optional[str]) -> str:
    total_docs = sum(r["docs"] for rs in rows.values() for r in rs)
    total_tokens = sum(r["tokens"] for rs in rows.values() for r in rs)
    families = [f for f in sw.FAMILIES if any(k[0] == f for k in sources)]
    out: list[str] = ["# NOTICE: training-data attribution", ""]
    out += [f"Schema: {NOTICE_SCHEMA}"]
    if generated_for:
        out += [f"Release: {_one_line(generated_for)}"]
    out += [f"Families: {len(families)}; sources: {len(sources)}; documents: {total_docs:,}; tokens: {total_tokens:,} "
            f"(token bytes: {total_tokens * 2:,})", ""]
    out += ["The model was trained on the data below. Credit is given as each licence requires. Text under a "
            "share-alike licence (CC-BY-SA, GFDL) is credited here; the model weights are released under the licence "
            "in the LICENSE file and are not offered under that share-alike licence. The source datasets and the "
            "original text stay under their own licences.", "",
            "Counts: documents are the rows of the shard doc_meta sidecars; tokens are the summed token lengths "
            "(framing ids included); token bytes are tokens x 2 (uint16 shards). The size of the original text is not "
            "recorded.", "",
            "Per-document source URLs and ids are recorded in the doc_meta sidecars of the generations listed under "
            "each family (identified by manifest sha256).", ""]
    for family in families:
        fdocs = sum(r["docs"] for k, rs in rows.items() if k[0] == family for r in rs)
        out += [f"## Family: {family}", "", f"Documents: {fdocs:,}"]
        for name, sha in sorted(gens_seen.get(family, {}).items()):
            out += [f"Generation: {name} (manifest sha256 {sha})"]
        out += [""]
        for key in sorted((k for k in sources if k[0] == family), key=lambda k: k[1]):
            src = sources[key]
            rs = rows.get(key, [])
            out += [f"### {src.name}", "",
                    f"- Dataset: {_one_line(src.dataset_id)}",
                    f"- Revision: {src.revision}"]
            if src.page_url:
                out += [f"- Source page: {_one_line(src.page_url)}"]
            out += [f"- Documents: {sum(r['docs'] for r in rs):,}",
                    f"- Tokens: {sum(r['tokens'] for r in rs):,} (token bytes: {sum(r['tokens'] for r in rs) * 2:,})",
                    "- Licences:"]
            for r in rs:
                url = f"; {_one_line(r['url'])}" if r["url"] else ""
                out += [f"  - {r['id']} ({_CLASS_LABEL.get(r['cls'], r['cls'])}){url}: {r['docs']:,} documents, "
                        f"{r['tokens']:,} tokens"]
            blocks = [r for r in rs if r["needs"]]
            if blocks:
                out += ["", "Required attribution:", "", f"> {_one_line(src.attribution)}"]
                for r in blocks:
                    if "share_alike_text" in r["obl"]:
                        out += [">", f"> Share-alike text: {r['id']} ({_one_line(r['url'])}). Credit, licence link and "
                                "a statement of changes are given here; the text was filtered, deduplicated and "
                                "tokenised for training. Redistributing this text or adaptations of it keeps this "
                                "licence."]
                    else:
                        out += [">", f"> Licence: {r['id']} ({_one_line(r['url'])}). Credit and licence link are "
                                "given here; the text was filtered, deduplicated and tokenised for training."]
            out += [""]
    return "\n".join(out).rstrip("\n") + "\n"


def write_attribution(manifest_paths: Sequence[Path | str], out_dir: Path | str, **kwargs: Any) -> Path:
    """Compile and write ``<out_dir>/NOTICE.md`` (LF). Nothing is written when a problem is found."""
    text = compile_attribution(manifest_paths, **kwargs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / NOTICE_NAME
    with open(target, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    return target


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compile the v5 training-data NOTICE.md from family shard manifests.")
    ap.add_argument("--manifests", nargs="+", required=True, type=Path,
                    help="generation dirs, family dirs (CURRENT.json) or folders of family dirs")
    ap.add_argument("--out", required=True, type=Path, help="directory that receives NOTICE.md")
    ap.add_argument("--sources", type=Path, default=None, help="source registry directory (default: v5/sources)")
    ap.add_argument("--overrides", type=Path, default=None, help="JSON with licence_urls / attribution_text")
    ap.add_argument("--release", default=None, help="optional release label printed in the header")
    args = ap.parse_args(argv)
    try:
        target = write_attribution(args.manifests, args.out, sources_dir=args.sources, overrides=args.overrides,
                                   generated_for=args.release)
    except AttributionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
