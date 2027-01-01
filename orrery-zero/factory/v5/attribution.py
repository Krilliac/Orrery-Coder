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
  * an admitted licence that requires attribution but has no visible attribution text (manifest source, registry spec
    or overrides file; zero-width, BOM, Hangul-filler or blank-Braille-only text counts as none), or a term of it that
    requires attribution but has no licence URL, or a document of such a licence that carries no ``url``;
  * a licence policy decision whose per-term structure (``LicenceDecision.terms``) does not match its class and
    obligations (a drift tripwire: the notice is never compiled from a decision it cannot explain);
  * a curated licence URL (overrides, registry ``attribution_licence_urls``, a fixed-licence ``licence_url``) that is
    not a plain http(s) URL with a DNS host name and no explicit port, that is not on a licence host (from every
    origin), that is a licence-host page of another licence than the term it is keyed to, or that differs from the
    term's canonical URL (unless it comes from ``licence_urls_noncanonical``); an overrides or registry key that names
    a whole multi-term licence label instead of one of its terms;
  * a registry entry that disagrees with the manifest on dataset id, revision or fixed licence, or an explicit
    ``--sources`` directory that does not exist;
  * a manifest whose shard dtype is not uint16;
  * a doc_meta sidecar that is missing or does not match its manifest sha256 / row count, a manifest of another
    schema, and generations that disagree about a source.

Input.  ``--manifests`` takes any number of paths; each is a generation directory (has ``manifest.json``), a family
directory (has ``CURRENT.json``, whose current generation is read) or a directory holding family directories.

Counts.  ``documents`` is the doc_meta row count; ``tokens`` is the sum of ``token_length`` (framing ids included);
``token bytes`` is tokens * 2 (the manifest dtype must be uint16, anything else is refused).  The original text size is not recorded in doc_meta, so no text
byte count exists to report.

Determinism.  Families follow ``shard_writer.FAMILIES`` order, sources and licences are sorted, paths are never printed
and there is no timestamp unless ``generated_for`` (a release label) is passed.  Identical input gives byte-identical
output (LF, UTF-8 without BOM, NFC; control and format characters other than the newline are removed, except a ZWNJ /
ZWJ inside a word, so contributor names with accents are kept).  The source files themselves stay ASCII.  The compiled
text is checked with ``orrery.release_notice.check_notice_structure`` (the release gate's own check) before it is
returned or written.

Licences.  What a row shows is exactly ``LicencePolicyV5.decide(label).terms``: the policy's own list of the licences
of the elected alternative, never a second parse of the raw label (an unelected OR alternative is never shown).  Each
term is shown with its class and its canonical licence URL: the CC URL it was read from, else one derived from its
exact id (CC, GFDL, ODC-By, CC0, PDM, PDDL, Unlicense, spdx.org for a permissive id).  A row of several terms is shown
as ``A AND B`` with one line per term, and the required attribution has one line per term that needs it, worded by
that term's class.  Rows of one source that resolve to the same terms (``mit`` and ``MIT``) are merged.

Curated URLs.  A term without an exact id (``CCBY``, the ``gfdl`` tag) needs a curated URL; the first hit of
overrides ``licence_urls_noncanonical``, overrides ``licence_urls``, registry ``attribution_licence_urls`` and (single
term, fixed-licence source only) the source's ``licence_url`` is used, keyed by the exact row label or the term text
for a single-term row and by the term text only for a multi-term row.  A curated URL must pass ``url_problem``.  On a
licence host (creativecommons.org, gnu.org, spdx.org, opensource.org, opendatacommons.org) it must be a licence page
this module reads that names exactly one admitted licence of the term's family (the term's own licence when it has a
canonical URL); a page the policy reads as ``unknown``, or the page of another licence (NC, share-alike, GPL, ODbL,
another spdx id), is refused.  A term with a canonical URL prints it, and a curated URL must be that page (compared with
``url_key``) unless it comes from ``licence_urls_noncanonical``.  A term without one (``CCBY``, the ``gfdl`` /
``odc-by`` tags) accepts only a page of its own family on that family's licence host and prints the clean canonical
page of the version it names, from every origin (``licence_urls_noncanonical`` included).  This holds for overrides,
the registry and the fixed-licence ``licence_url`` alike.  A cp_* ``licence_url`` is the Hugging Face dataset page,
never a licence link.

Off the licence hosts no URL is a licence link: a curated URL on any other host (a sub-domain such as
evil.creativecommons.org, a look-alike or punycode host, an archive or proxy of a licence page, a project's own
LICENSE / COPYING file) is refused from every origin, ``licence_urls_noncanonical`` included.  So
``licence_urls_noncanonical`` only admits a licence-host page that names the term's own licence but is not its
canonical URL (for a term with a canonical URL, e.g. the gnu.org ``.txt`` or ``.en.html`` page for ``GFDL-1.3`` or
``opensource.org/license/mit`` for ``MIT``), printed as spelt; a CC ``legalcode`` / ``deed`` / ``.txt`` spelling is
the canonical page itself (``url_key``) and prints the clean page, and a term without a canonical URL always prints
the clean canonical page of the version named on its family's licence host.

Tightened in cycle 7 (accepted and printed under ``licence_urls_noncanonical`` at b77dbe9 or bce847c, refused now):
every off-host URL.  At bce847c that was a licence file on the project's own host: ``.../LICENSE``, ``.../LICENCE``,
``.../COPYING`` (optional ``.txt`` / ``.md`` / ``.rst``), ``.../LICENSE-<id>`` and the REUSE ``.../LICENSES/<id>.txt``
(e.g. ``https://github.com/o/r/blob/main/LICENSE`` or ``https://gitlab.com/o/r/-/raw/main/LICENSES/MIT.txt`` for MIT),
including such a file under a directory that spells another licence (``example.com/by-sa/4.0/LICENSE`` for CC-BY-4.0,
``example.com/bsd/LICENSE`` or the Linux ``COPYING`` for MIT).  At b77dbe9 it also covered archives and proxies of
another licence's page (``web.archive.org/web/2005/http://creativecommons.org:80/licenses/by-sa/4.0/``,
``creativecommons-org.translate.goog/...``), licence-page paths on another host
(``example.com/licenses/by-sa/4.0/legalcode``), another licence's file (``.../LICENSES/GPL-3.0-or-later.txt``) and
pages that name nothing (``example.com/BYNC``, ``archive.ph/abcd``).  No enabled registry entry uses an off-host
curated licence URL (every ``attribution_licence_urls`` entry and ``fineweb_sample_100bt``'s fixed ``licence_url`` are
on licence hosts; the ``cp_*`` ``licence_url`` fields are dataset pages rather than licence links, and the disabled
placeholder ``pg19.json`` carries a Hugging Face ``licence_url`` alongside an unadmitted ``public-domain-us`` licence).

Registry.  Per source the registry supplies ``attribution_text`` (it wins over the manifest copy) and
``attribution_licence_urls`` (licence label or term text -> licence URL).

``--overrides FILE`` (JSON, optional): ``{"licence_urls": {"<label or term>": "<url>"}, "licence_urls_noncanonical":
{"<label or term>": "<url>"}, "attribution_text": {"<source name>": "<text>"}}`` for values the registry does not carry
yet.  Overrides win over manifest and registry.  Every URL value is checked with ``url_problem`` when the file is read.
A ``licence_urls_noncanonical`` URL must still be a licence-host page of the term's own licence; off-host URLs are never
accepted.

Thread affinity: none.  Module state is constants only; every function works on its own arguments.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from . import shard_writer as sw  # also puts the repository root on sys.path, for the shared orrery package below
from .licence_v5 import LicenceDecision, LicencePolicyV5, LicenceTerm, worst_class
from .stream_source import SpecError, default_sources_dir, load_registry
from orrery.release_notice import (  # noqa: E402  (format shared with the push_to_hf release gate)
    NOTICE_SCHEMA, NOTICE_SCHEMA_LINE, NOTICE_TITLE, check_notice_structure, has_visible)

NOTICE_NAME = "NOTICE.md"
MAX_EXAMPLES = 3
BATCH_ROWS = 65536
_OVERRIDE_KEYS = ("licence_urls", "licence_urls_noncanonical", "attribution_text")
_NONCANONICAL = "overrides licence_urls_noncanonical"
# A URL may hold only these characters (RFC 3986 unreserved, reserved minus quotes and parentheses, and "%").
_URL_OK = re.compile(r"[A-Za-z0-9\-._~:/?#@!$&*+,;=%]+")
# A dotted DNS name whose last label (the TLD) starts with a letter: no localhost, no IPv4/IPv6 literal.
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]")
_CC_TAIL = re.compile(r"/(?:legalcode\.txt|(?:legalcode|deed)(?:\.[a-z]{2}(?:[-_][a-z]{2,4})?)?)\Z")
# creativecommons.org (path lower-cased): a licence or public-domain tool page, an optional jurisdiction port, an
# optional legalcode/deed tail; no dot segment, no empty segment, nothing else after it.
_CC_PAGE = re.compile(r"/(?:licenses/[a-z][a-z-]*/[0-9]+\.[0-9]+(?:/[a-z]{2,8})?|publicdomain/(?:zero|mark)/1\.0)"
                      r"(?:/(?:legalcode\.txt|(?:legalcode|deed)(?:\.[a-z]{2}(?:[-_][a-z]{2,4})?)?))?/?")
# Licence pages this compiler reads, per host (path only). A curated URL on one of these hosts must be one of these
# pages, without a query or fragment, and must name the term's own licence; any other host names no licence itself.
# gnu.org: the pages that exist (case-sensitive; FDL 1.3 is at the top level, old-licenses/fdl-1.3 is a 404), as
# .html, .en.html or .txt.
_GNU_PAGE = re.compile(r"/licenses/(fdl-1\.3|gpl-3\.0|lgpl-3\.0|agpl-3\.0"
                       r"|old-licenses/(?:fdl-1\.[12]|gpl-[12]\.0|lgpl-2\.[01]))(?:\.html|\.en\.html|\.txt)")
_GNU_IDS = {"agpl": "AGPL", "lgpl": "LGPL", "gpl": "GPL", "fdl": "GFDL"}
# spdx.org: the HTML page of an id; the id must be in its exact (case-sensitive) SPDX spelling (checked by the caller).
_SPDX_PAGE = re.compile(r"/licenses/([A-Za-z0-9][A-Za-z0-9.+-]*)\.html")
_OSI_PAGE = re.compile(r"/licenses?/([a-z0-9][a-z0-9.+-]*?)(?:\.php|\.html)?/?", re.I)
_ODC_PAGE = re.compile(r"/licenses/(by|odbl|pddl)(?:/(?:1-0|1\.0|summary))?(?:/(?:index\.html)?)?/?", re.I)
_ODC_IDS = {"by": "ODC-By-1.0", "odbl": "ODbL-1.0", "pddl": "PDDL-1.0"}
_LICENCE_HOSTS = frozenset({"creativecommons.org", "gnu.org", "spdx.org", "opensource.org", "opendatacommons.org"})
# Off these hosts no URL is a licence link (every off-host shape tried in cycles 3-6 found a new leak; no enabled
# registry entry uses an off-host curated licence URL), from any origin, licence_urls_noncanonical included.
_OFF_HOST = (f"is not on a licence host ({', '.join(sorted(_LICENCE_HOSTS))}); off-host licence links are not "
             "accepted")
# Canonical licence pages of the exact ids that are neither CC licences nor GFDL nor permissive SPDX ids.
_STATIC_URLS = {"ODC-By-1.0": "https://opendatacommons.org/licenses/by/1-0/",
                "PDDL-1.0": "https://opendatacommons.org/licenses/pddl/1-0/",
                "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
                "CC-PDM-1.0": "https://creativecommons.org/publicdomain/mark/1.0/",
                "Unlicense": "https://spdx.org/licenses/Unlicense.html"}
_JOINERS = frozenset({"\u200c", "\u200d"})  # ZWNJ, ZWJ: kept between two letters/marks (Persian, Indic scripts)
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


def _clean(s: str) -> str:
    """NFC-normalise ``s`` and drop control (Cc), format (Cf, e.g. zero-width, bidi) and surrogate (Cs) characters,
    except a ZWNJ / ZWJ (U+200C / U+200D) that stands between two kept letters or marks (L*, M*): there it is part of
    the spelling (Persian "mi-khaham" is written with a ZWNJ). The notice is UTF-8 text, so accented contributor names
    are kept; no character can hide or reorder text. Note: NFC also rewrites CJK compatibility ideographs to their
    unified form (U+F900 becomes U+8C48), as every NFC normaliser does. Pure; linear in ``len(s)``."""
    base = [c for c in unicodedata.normalize("NFC", s)
            if c in _JOINERS or unicodedata.category(c) not in ("Cc", "Cf", "Cs")]

    def word(c: str) -> bool:
        return unicodedata.category(c)[0] in "LM"

    kept = [c for i, c in enumerate(base)
            if c not in _JOINERS or (0 < i < len(base) - 1 and word(base[i - 1]) and word(base[i + 1]))]
    return unicodedata.normalize("NFC", "".join(kept))


def _one_line(s: str) -> str:
    return _clean(" ".join(str(s).split())).strip()


def _visible_line(raw: Any) -> str:
    """``raw`` as one clean line when it is a string that still shows a visible character after cleaning, else ''."""
    if not isinstance(raw, str):
        return ""
    line = _one_line(raw)
    return line if has_visible(line) else ""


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
        self.attribution: str = _visible_line(entry.get("attribution_text"))  # '' when nothing visible
        self.page_url: str = "" if self.fixed_licence is not None else self.licence_url
        # exact row licence label -> licence URL, from the registry's attribution_licence_urls
        self.reg_urls: dict[str, str] = {}
        # licence string -> [documents, tokens]
        self.licences: dict[str, list[int]] = {}


def _batch_groups(table: Any) -> Any:
    import pyarrow as pa
    import pyarrow.compute as pc

    url = table["url"]
    has_url = pc.fill_null(pc.greater(pc.utf8_length(pc.utf8_trim_whitespace(url)), 0), False)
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
    if manifest.get("dtype") != "uint16":
        problems.add(f"{family}/{gen.name}: manifest dtype {manifest.get('dtype')!r} is not 'uint16' (token bytes "
                     f"are counted at 2 bytes per token)")
        return
    kind = "code" if family == sw.CODE_FAMILY else "text"
    entries: dict[str, Mapping[str, Any]] = {}
    for entry in manifest.get("sources") or []:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"]:
            entries[entry["name"]] = entry
            for key in ("dataset_id", "revision"):
                if not isinstance(entry.get(key), str) or not has_visible(entry[key]):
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
# licence ids and URLs (from the policy's terms only)
# --------------------------------------------------------------------------------------------------------------
def display_id(t: LicenceTerm) -> str:
    """The id shown for a term: its exact id, else its text with whitespace folded, plus `` WITH <exception>``."""
    base = t.licence_id or " ".join(t.text.split())
    return f"{base} WITH {t.exception}" if t.exception else base


def _gfdl_url(version: str) -> str:
    # 1.1 and 1.2 live under old-licenses; the 1.3 page is at the top level (old-licenses/fdl-1.3.html is a 404).
    if version == "1.3":
        return "https://www.gnu.org/licenses/fdl-1.3.html"
    return f"https://www.gnu.org/licenses/old-licenses/fdl-{version}.html"


def canonical_url(t: LicenceTerm) -> str:
    """The canonical licence URL of a term, or '' when the term states no exact id: the CC URL it was read from; else
    from its id: the CC licence page, the GNU FDL page of its version, a fixed page (ODC-By, PDDL, CC0, PDM,
    Unlicense) or the spdx.org page of a permissive id (the id is in the policy's own case). Pure."""
    if t.url:
        return t.url
    i = t.licence_id
    if not i:
        return ""
    if t.family in ("cc-by", "cc-by-sa"):
        return f"https://creativecommons.org/licenses/{t.family[len('cc-'):]}/{i.rsplit('-', 1)[1]}/"
    if t.family == "gfdl":
        return _gfdl_url(i[len("GFDL-"):len("GFDL-") + 3])
    if i in _STATIC_URLS:
        return _STATIC_URLS[i]
    if t.cls == "permissive":
        return f"https://spdx.org/licenses/{i}.html"
    return ""


def url_problem(u: Any) -> Optional[str]:
    """Why ``u`` is not a usable licence link, or None. It must be a string of URL-safe ASCII characters only (no
    whitespace, quotes or invisible characters), parse, use http or https, carry no user info or explicit port, and
    name a dotted DNS host whose top-level label starts with a letter (no localhost, no IP literal). Pure."""
    if not isinstance(u, str) or not u:
        return "is empty"
    if not _URL_OK.fullmatch(u):
        return "holds whitespace, a non-ASCII or an unsafe character"
    try:
        p = urllib.parse.urlsplit(u)
        host = p.hostname or ""
        port = p.port  # raises ValueError for a malformed port
    except ValueError:
        return "is not a URL"
    if p.scheme not in ("http", "https"):
        return "is not an http(s) URL"
    if p.username is not None or p.password is not None or not _HOST.fullmatch(host.lower()):
        return "has no plain host name"
    if port is not None or ":" in p.netloc:
        return "carries an explicit port"
    return None


def url_key(u: str) -> tuple[str, str, str, str]:
    """Comparison key of a licence URL: host lower case without ``www.``, path without a trailing ``/``, query and
    fragment kept, scheme ignored (no explicit port; call only on a URL that passed ``url_problem``). On
    creativecommons.org a ``/legalcode`` or ``/deed[.xx]`` tail is dropped and ``_`` reads as ``-`` (the classifier's
    own reading of a CC URL)."""
    p = urllib.parse.urlsplit(u)
    host = (p.hostname or "").lower()
    host = host[len("www."):] if host.startswith("www.") else host
    path = p.path.rstrip("/")
    if host == "creativecommons.org":
        path = _CC_TAIL.sub("", path.lower()).rstrip("/").replace("_", "-")
    return host, path, p.query, p.fragment


def _page_label(u: str) -> Optional[str]:
    """The licence label a URL's page names, for a URL on a licence host (``_LICENCE_HOSTS``): the URL itself on
    creativecommons.org when its path is a CC page (``_CC_PAGE``; classified by the policy; a ``/legalcode.txt`` tail
    reads as ``/legalcode``), else the id the
    page path names ("GFDL-1.3", "GPL-3.0", "MIT", "ODbL-1.0"). '' for a page on a licence host that is none of the
    pages read here, or that carries a query or fragment; None for any other host. Call only on a URL that passed
    ``url_problem``. Pure."""
    p = urllib.parse.urlsplit(u)
    host = url_key(u)[0]
    if host not in _LICENCE_HOSTS:
        return None
    if "?" in u or "#" in u:
        return ""
    path = p.path
    if host == "creativecommons.org":
        if not _CC_PAGE.fullmatch(path.lower()):
            return ""
        return u[:-len(".txt")] if path.lower().endswith("/legalcode.txt") else u
    if host == "gnu.org":
        m = _GNU_PAGE.fullmatch(path)
        if not m:
            return ""
        name, ver = m.group(1).rsplit("/", 1)[-1].rsplit("-", 1)
        return f"{_GNU_IDS[name]}-{ver}"
    if host == "opendatacommons.org":
        m = _ODC_PAGE.fullmatch(path)
        return _ODC_IDS[m.group(1).lower()] if m else ""
    m = (_SPDX_PAGE if host == "spdx.org" else _OSI_PAGE).fullmatch(path)
    return m.group(1) if m else ""


def _page_names_term(u: str, t: LicenceTerm, kind: str,
                     policy: LicencePolicyV5) -> tuple[Optional[LicenceTerm], str]:
    """For a URL on a licence host: (the licence its page names, '') when that is exactly one admitted licence with an
    exact id, of ``t``'s family, and (when ``t`` has a canonical URL) the same licence; else (None, what it names)."""
    label = _page_label(u) or ""
    d = policy.decide(label, kind) if label else None
    cand = d.terms[0] if d is not None and d.decision == "allow" and len(d.terms) == 1 else None
    derived = canonical_url(t)
    if (cand is not None and cand.licence_id and cand.family == t.family
            and (not derived or url_key(canonical_url(cand)) == url_key(derived))
            and (url_key(u)[0] != "spdx.org" or label == cand.licence_id)):  # spdx ids are case-sensitive
        return cand, ""
    what = (" AND ".join(f"{display_id(x)} ({x.cls})" for x in d.terms) if d is not None and d.terms
            else "no licence this compiler reads")
    if cand is not None and url_key(u)[0] == "spdx.org" and label != cand.licence_id:
        what = f"{label!r}, not the exact SPDX id {cand.licence_id!r}"
    return None, what


def _check_curated(curated: str, origin: str, t: LicenceTerm, kind: str,
                   policy: LicencePolicyV5) -> tuple[str, Optional[str]]:
    """(URL to print, problem) for a curated licence URL keyed to term ``t``. Fail closed:

    * it must pass ``url_problem``;
    * on a licence host the page must be one this module reads, without a query or fragment, and must name exactly
      one admitted licence with an exact id (an spdx id in its exact case), of the term's family, and (when the term
      has a canonical URL) the same licence: a page whose policy reading is ``unknown`` (``legalcode.zz``, version 9.9,
      an unread path) never passes, and neither does the page of another licence (NC or share-alike CC, GPL, ODbL, the
      spdx page of another id);
    * a URL on any other host (``_LICENCE_HOSTS``; a sub-domain such as evil.creativecommons.org, a look-alike, an
      archive, a proxy or a project's LICENSE file included) is refused from every origin, licence_urls_noncanonical
      included: off-host licence links are never accepted;
    * a term with a canonical URL prints it; a curated URL that is not the canonical page (``url_key``) is a problem,
      unless it comes from ``licence_urls_noncanonical``: then it is a non-canonical licence-host page of the same
      licence (the gnu.org .txt / .en.html page, an opensource.org page) and is printed as spelt; a CC legalcode /
      deed / .txt spelling is the canonical page itself and prints it;
    * a term without a canonical URL (``CCBY``, the ``gfdl`` / ``odc-by`` tags) accepts only a page of its family on
      that family's licence host and prints the clean canonical page of the version the page names, from every origin
      (``licence_urls_noncanonical`` included).
    """
    bad = url_problem(curated)
    if bad is not None:
        return "", f"{origin} URL {curated!r} for term {t.text!r} {bad}"
    if _page_label(curated) is None:  # off the licence hosts: never a licence link, from any origin
        return "", f"{origin} URL {curated!r} {_OFF_HOST}"
    named, what = _page_names_term(curated, t, kind, policy)  # a licence host: the page must name this term's licence
    if named is None:
        return "", f"{origin} URL {curated!r} names {what}, not {display_id(t)}"
    derived = canonical_url(t)
    if derived:
        if url_key(curated) == url_key(derived):
            return derived, None
        if origin == _NONCANONICAL:
            return curated, None
        return "", f"{origin} URL {curated!r} for {display_id(t)} differs from the canonical {derived!r}"
    named_canon = canonical_url(named)
    if not named_canon:
        return "", f"{origin} URL {curated!r} names {display_id(named)}, which has no canonical page"
    want_host = url_key(named_canon)[0]
    if url_key(curated)[0] != want_host:
        return "", (f"{origin} URL {curated!r} is on {url_key(curated)[0]}, not the {display_id(t)} family's "
                    f"licence host ({want_host})")
    return named_canon, None


def _drift(d: LicenceDecision, allow_classes: frozenset[str]) -> str:
    """'' when the decision's terms explain it (non-empty; their classes are exactly the obligations, all allowed, and
    the worst of them is the decision's class); else the reason. Guards the notice against a policy change that
    breaks the term structure: such a row is an error, never shown from a guess."""
    classes = {t.cls for t in d.terms}
    if (d.terms and classes == set(d.obligations) and classes <= allow_classes
            and worst_class(classes) == d.cls):
        return ""
    shown = [f"{display_id(t)} ({t.cls})" for t in d.terms]
    return (f"licence policy terms {shown} do not match its decision (class {d.cls}, obligations "
            f"{list(d.obligations)}); the notice cannot be compiled from it")


def _resolve_terms(lic: str, d: LicenceDecision, src: "_Source", kind: str, policy: LicencePolicyV5,
                   over: Mapping[str, str], over_noncanon: Mapping[str, str], where: str,
                   problems: "_Problems") -> list[dict[str, Any]]:
    """One ``{id, cls, url, needs}`` per term of ``d.terms`` (see "Curated URLs" in the module docstring). Problems are
    added, never raised. Pure apart from ``problems``; the returned dicts are new and owned by the caller."""
    terms = d.terms
    single = len(terms) == 1
    maps = ((over_noncanon, _NONCANONICAL), (over, "overrides licence_urls"),
            (src.reg_urls, "registry attribution_licence_urls"))
    if not single and lic not in {t.text for t in terms}:
        for m, name in maps:
            if lic in m:
                problems.add(f"{where}: {name} key {lic!r} names a licence of {len(terms)} terms; key each term "
                             f"instead: {[t.text for t in terms]}")
    out: list[dict[str, Any]] = []
    for t in terms:
        curated = origin = ""
        keys = (lic, t.text) if single else (t.text,)
        for m, name in maps:
            hit = next((k for k in keys if k in m), None)
            if hit is not None:
                curated, origin = m[hit], name
                break
        if not origin and single and src.fixed_licence is not None and src.fixed_licence == lic and src.licence_url:
            curated, origin = src.licence_url, "source licence_url"
        url = canonical_url(t)
        if origin:
            url, problem = _check_curated(curated, origin, t, kind, policy)
            if problem is not None:
                problems.add(f"{where}: {problem}")
        needs = bool(policy.raw["classes"][t.cls]["attribution_required"])
        if needs and not url:
            problems.add(f"{where} requires attribution but has no licence URL for term {t.text!r} (add overrides "
                         f"licence_urls[{json.dumps(t.text)}])")
        out.append({"id": display_id(t), "cls": t.cls, "url": url, "needs": needs})
    return out


# --------------------------------------------------------------------------------------------------------------
# compile
# --------------------------------------------------------------------------------------------------------------
def _load_overrides(path: Optional[Path | str]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """(licence_urls, licence_urls_noncanonical, attribution_text) of an overrides file; empty maps without one. Every
    URL value of both URL maps must pass ``url_problem`` (``AttributionError`` naming each bad value otherwise)."""
    if path is None:
        return {}, {}, {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    extra = set(data) - set(_OVERRIDE_KEYS) if isinstance(data, dict) else {"<not an object>"}
    if extra:
        raise AttributionError(f"overrides file has unknown keys {sorted(extra)}")
    out: dict[str, dict[str, str]] = {}
    for key in _OVERRIDE_KEYS:
        m = data.get(key, {})
        if not isinstance(m, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in m.items()):
            raise AttributionError(f"overrides {key!r} must map strings to strings")
        out[key] = dict(m)
    bad = [f"overrides {key}[{k!r}] URL {v!r} {why}" for key in _OVERRIDE_KEYS[:2]
           for k, v in sorted(out[key].items()) if (why := url_problem(v)) is not None]
    if bad:
        raise AttributionError("overrides file has unusable licence URLs:\n  - " + "\n  - ".join(bad))
    return out["licence_urls"], out["licence_urls_noncanonical"], out["attribution_text"]


def _registry_url_maps(directory: Path, problems: _Problems) -> dict[str, dict[str, str]]:
    """source name -> ``attribution_licence_urls`` (exact licence label -> http(s) URL) of every registry file."""
    out: dict[str, dict[str, str]] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # load_registry reports an unreadable file
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            continue
        urls = data.get("attribution_licence_urls", {})
        if not isinstance(urls, dict) or not all(
                isinstance(k, str) and url_problem(v) is None
                for k, v in urls.items()):
            problems.add(f"registry {path.name}: attribution_licence_urls must map licence labels to http(s) URLs")
            continue
        out[data["name"]] = dict(urls)
    return out


def _merge_registry(sources: Mapping[tuple[str, str], _Source], sources_dir: Optional[Path | str],
                    attribution_over: Mapping[str, str], problems: _Problems) -> None:
    registry: dict[str, Any] = {}
    url_maps: dict[str, dict[str, str]] = {}
    directory = Path(sources_dir) if sources_dir is not None else default_sources_dir()
    if directory.is_dir():
        try:
            registry = load_registry(directory)
            url_maps = _registry_url_maps(directory, problems)
        except (SpecError, ValueError, OSError) as exc:
            problems.add(f"source registry {directory.name} cannot be read ({exc})")
    elif sources_dir is not None:
        problems.add(f"source registry directory {directory.name!r} does not exist")
    for (family, name), src in sources.items():
        spec = registry.get(name)
        if spec is not None:
            if (spec.dataset_id, spec.revision, spec.licence) != (src.dataset_id, src.revision, src.fixed_licence):
                problems.add(f"{family}: source {name!r} is {src.dataset_id}@{src.revision} (licence "
                             f"{src.fixed_licence!r}) in the manifest but {spec.dataset_id}@{spec.revision} (licence "
                             f"{spec.licence!r}) in the registry")
            reg_text = _visible_line(spec.attribution_text)
            if reg_text:
                src.attribution = reg_text
            # licence_url is a licence link only for a fixed-licence source; on a cp_* entry it is the dataset page
            if spec.licence is not None and spec.licence_url and not src.licence_url:
                src.licence_url = spec.licence_url
            if not src.page_url and spec.licence is None and spec.licence_url:
                src.page_url = spec.licence_url
            src.reg_urls = dict(url_maps.get(name, {}))
        if name in attribution_over:
            over_text = _visible_line(attribution_over[name])
            if over_text:
                src.attribution = over_text
            else:  # an override that shows nothing is a mistake in the file, never silently skipped
                problems.add(f"{family}: overrides attribution_text for source {name!r} shows no visible text")


def compile_attribution(manifest_paths: Sequence[Path | str], *, sources_dir: Optional[Path | str] = None,
                        overrides: Optional[Path | str] = None, policy: Optional[LicencePolicyV5] = None,
                        generated_for: Optional[str] = None) -> str:
    """The NOTICE.md text for the given generations. Raises ``AttributionError`` listing every problem (fail closed)."""
    policy = policy or LicencePolicyV5.load()
    licence_urls, noncanonical_urls, attribution_over = _load_overrides(overrides)
    problems = _Problems()
    sources: dict[tuple[str, str], _Source] = {}
    gens_seen: dict[str, dict[str, str]] = {}
    for gen in find_generations(manifest_paths):
        _read_generation(gen, policy, problems, sources, gens_seen)
    _merge_registry(sources, sources_dir, attribution_over, problems)

    # Per-licence terms, resolved once per (source, licence string); rows that resolve to the same terms are merged.
    allow_classes = frozenset(c for c, e in policy.raw["classes"].items() if e["decision"] == "allow")
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key in sorted(sources, key=lambda k: (sw.FAMILIES.index(k[0]), k[1])):
        src = sources[key]
        kind = "code" if src.family == sw.CODE_FAMILY else "text"
        merged: dict[tuple[tuple[str, str, str], ...], dict[str, Any]] = {}
        for lic in sorted(src.licences):
            d = policy.decide(lic, kind)
            where = f"{src.family}: source {src.name!r} licence {lic!r}"
            drift = _drift(d, allow_classes)
            if drift:
                problems.add(f"{where}: {drift}")
                continue
            terms = _resolve_terms(lic, d, src, kind, policy, licence_urls, noncanonical_urls, where, problems)
            if any(t["needs"] for t in terms) and not has_visible(src.attribution):
                problems.add(f"{where} requires attribution but no attribution text is available (manifest source, "
                             f"registry spec or overrides)")
            docs, toks = src.licences[lic]
            same = tuple((t["id"], t["cls"], t["url"]) for t in terms)
            row = merged.get(same)
            if row is None:
                merged[same] = {"terms": terms, "docs": docs, "tokens": toks}
            else:
                row["docs"] += docs
                row["tokens"] += toks
        rows[key] = list(merged.values())
    if not sources:
        problems.add("no sources found in the given manifests")
    if problems:
        lines = problems.lines()
        raise AttributionError(f"cannot compile {NOTICE_NAME}: {len(lines)} problem(s)\n  - " + "\n  - ".join(lines))
    return _self_checked(_render(sources, rows, gens_seen, generated_for))


def _self_checked(text: str) -> str:
    """``text`` when it passes the release gate's structure check, else ``AttributionError`` naming every finding."""
    findings = check_notice_structure(text)
    if findings:
        raise AttributionError(f"cannot compile {NOTICE_NAME}: the compiled text fails the notice structure check\n  - "
                               + "\n  - ".join(findings))
    return text


def _render(sources: Mapping[tuple[str, str], _Source], rows: Mapping[tuple[str, str], list[dict[str, Any]]],
            gens_seen: Mapping[str, Mapping[str, str]], generated_for: Optional[str]) -> str:
    total_docs = sum(r["docs"] for rs in rows.values() for r in rs)
    total_tokens = sum(r["tokens"] for rs in rows.values() for r in rs)
    families = [f for f in sw.FAMILIES if any(k[0] == f for k in sources)]
    out: list[str] = [NOTICE_TITLE, "", NOTICE_SCHEMA_LINE]
    if generated_for:
        out += [f"Release: {_one_line(generated_for)}"]
    out += [f"Families: {len(families)}; sources: {len(sources)}; documents: {total_docs:,}; tokens: {total_tokens:,} "
            f"(token bytes: {total_tokens * 2:,})", ""]
    out += ["The model was trained on the data below. Credit is given as each licence requires. Text under a "
            "share-alike licence (CC-BY-SA, GFDL) is credited here; the model weights are released under the MIT "
            "License in the LICENSE file and are not offered under that share-alike licence. The source datasets and the "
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
            out += [f"Generation: {_one_line(name)} (manifest sha256 {_one_line(sha)})"]
        out += [""]
        for key in sorted((k for k in sources if k[0] == family), key=lambda k: k[1]):
            src = sources[key]
            rs = rows.get(key, [])
            out += [f"### {_one_line(src.name)}", "",
                    f"- Dataset: {_one_line(src.dataset_id)}",
                    f"- Revision: {_one_line(src.revision)}"]
            if src.page_url:
                out += [f"- Source page: {_one_line(src.page_url)}"]
            out += [f"- Documents: {sum(r['docs'] for r in rs):,}",
                    f"- Tokens: {sum(r['tokens'] for r in rs):,} (token bytes: {sum(r['tokens'] for r in rs) * 2:,})",
                    "- Licences:"]
            for r in rs:
                counts = f"{r['docs']:,} documents, {r['tokens']:,} tokens"
                if len(r["terms"]) == 1:
                    out += [f"  - {_term_line(r['terms'][0])}: {counts}"]
                else:
                    out += [f"  - {' AND '.join(_one_line(t['id']) for t in r['terms'])}: {counts}"]
                    out += [f"    - {_term_line(t)}" for t in r["terms"]]
            if not rs:
                out += ["  - no documents"]
            needed: list[tuple[str, str, str]] = []  # (id, class, url) of every term needing credit, first-seen order
            for r in rs:
                for t in r["terms"]:
                    if t["needs"] and (t["id"], t["cls"], t["url"]) not in needed:
                        needed.append((t["id"], t["cls"], t["url"]))
            if needed:
                out += ["", "Required attribution:", "", f"> {_one_line(src.attribution)}"]
                for tid, cls, url in needed:
                    if cls == "share_alike_text":
                        out += [">", f"> Share-alike text: {_one_line(tid)} ({_one_line(url)}). Credit, licence link "
                                "and a statement of changes are given here; the text was filtered, deduplicated and "
                                "tokenised for training. Redistributing this text or adaptations of it keeps this "
                                "licence."]
                    else:
                        out += [">", f"> Licence: {_one_line(tid)} ({_one_line(url)}). Credit and licence link are "
                                "given here; the text was filtered, deduplicated and tokenised for training."]
            out += [""]
    return "\n".join(out).rstrip("\n") + "\n"


def _term_line(t: Mapping[str, Any]) -> str:
    """``<id> (<class label>)`` plus ``; <url>`` when the term has a licence URL."""
    url = f"; {_one_line(t['url'])}" if t["url"] else ""
    return f"{_one_line(t['id'])} ({_CLASS_LABEL.get(t['cls'], t['cls'])}){url}"


def write_attribution(manifest_paths: Sequence[Path | str], out_dir: Path | str, **kwargs: Any) -> Path:
    """Compile and write ``<out_dir>/NOTICE.md`` (LF, UTF-8, no BOM). Nothing is written when a problem is found."""
    text = _self_checked(compile_attribution(manifest_paths, **kwargs))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / NOTICE_NAME
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return target


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compile the v5 training-data NOTICE.md from family shard manifests.")
    ap.add_argument("--manifests", nargs="+", required=True, type=Path,
                    help="generation dirs, family dirs (CURRENT.json) or folders of family dirs")
    ap.add_argument("--out", required=True, type=Path, help="directory that receives NOTICE.md")
    ap.add_argument("--sources", type=Path, default=None, help="source registry directory (default: v5/sources)")
    ap.add_argument("--overrides", type=Path, default=None,
                    help="JSON with licence_urls / licence_urls_noncanonical / attribution_text; every licence URL "
                         "must be on a licence host (off-host links are never accepted); licence_urls_noncanonical "
                         "only admits a non-canonical licence-host page of the term's own licence")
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
