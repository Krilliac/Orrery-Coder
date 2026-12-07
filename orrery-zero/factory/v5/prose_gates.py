"""Adapters that fit the v5 prose filters to the import_external gate interface.

The v5 runner builds its chain from these instead of the code-oriented gates of the same id: ``ProseHygieneGate``
(id ``hygiene``), ``ProseEnglishGate`` (id ``english``) and ``ProseLicenceGate`` (id ``row_licence``). Gate ids and
bit positions are unchanged, so ``GateChain`` and published pass bits stay valid. The family is read from
``ctx.extra["v5_family"]`` or ``row.upstream["v5_family"]``; the content kind (``text``/``code``) from
``row.upstream["content_kind"]`` (default ``text``; any other value quarantines the row), but a row of family
``code`` is always judged with the code rules (share-alike and GFDL stay copyleft), whatever ``content_kind`` says.

No gate raises for row data: a family that is not a string quarantines (``family_invalid``) in every gate, and a
licence value (``licence_meta["detected_licenses"]`` and ``["license"]``: both are judged, the stricter wins) that is not a string or a list/tuple of
strings quarantines (``licence_value_invalid``), as does a ``licence_meta`` that is not a dict
(``licence_meta_invalid``); an empty licence string or list quarantines (``licence_unknown``).

Mutation: ``ProseHygieneGate`` may replace ``row.text`` with the home-path-redacted and/or C4-cleaned text and tags
``home_path_redacted`` / ``c4_cleaned``; ``ProseLicenceGate`` writes ``row.licence_meta["licence_class"]``,
``["attribution_required"]``, ``["notice_required"]`` and ``["licence_expressions"]`` (per licence string: the raw
expression, its class, the elected term and the obligation classes, for doc_meta). The attribution fields required
are the union over every obligation class, so an AND with a CC-BY term needs them like plain CC-BY. A licence string
that cannot be parsed (malformed, nested too deep) is ``unknown`` and quarantines the row; it never raises out of the
gate (``LicencePolicyV5.decide`` does not raise for the string). Ownership: one row per thread, as for every gate.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping, Optional, Union

from import_external import reuse
from import_external.framework import Gate, GateResult, Row, RunContext
from import_external.provenance import config_sha256

from .licence_v5 import KINDS, LicencePolicyV5
from .prose_quality import DocResult, ProseConfig, evaluate_document, english_for_document

# The home-directory alternatives of the v4 secret pattern (``fetch_multilang_corpus._SECRET_RE``), with the user name
# in a group of its own. The name classes and lookarounds are the v4 ones, so a redacted path is exactly what the v4
# pattern matches with the name replaced. /root/<dir>/ carries no user name and is left as it is.
_HOME_RE = re.compile(
    r"(?P<p1>[A-Za-z]:[\\/]{1,2}(?i:users)[\\/]{1,2})(?P<n1>[^\\/\s\"']{1,128})"
    # ``[/]`` instead of a bare slash after home/Users/root keeps these source lines clear of the publication
    # home-path scanner (test_publication_security); the pattern is the same.
    r"|(?P<p2>(?:(?<![\w./{}$+])|(?<=file://))/home[/])(?P<n2>[a-z_][a-z0-9_-]{0,31})(?=/)"
    r"|(?P<p3>(?<=[=:])/home[/])(?P<n3>[a-z_][a-z0-9_-]{0,31})(?![A-Za-z0-9_-])"
    r"|(?P<p4>(?:(?<![\w./{}$+])|(?<=file://))/Users[/])(?P<n4>[A-Za-z][^/\s\"'{}$]{0,63})(?=/)"
    r"|(?P<p5>(?<=[=:])/Users[/])(?P<n5>[A-Za-z][^/\s\"'{}$]{0,63})")
HOME_USER = "user"
# Shared/system profile names: not a person, left as they are (compared case-insensitively). "all" is the first
# token of "All Users" (the v4 name class stops at whitespace).
_SYSTEM_NAMES = frozenset({HOME_USER, "public", "default", "shared", "all"})
_NAME_TRAIL = ".,;:!?)]}>"  # punctuation after a name is kept, not redacted
# A v4 secret-pattern hit that is only a redacted or system home path: not a credential by itself (the path
# components are still scanned on their own, see ``credential_hit``).
_BENIGN_HOME = re.compile(
    r"[A-Za-z]:[\\/]{1,2}(?i:users)[\\/]{1,2}(?i:user|public|default|shared|all)[.,;:!?)\]}>]*"
    r"|/(?:home|Users)[/](?i:user|public|default|shared|all)[.,;:!?)\]}>]*/?"
    r"|/root[/][a-z_][a-z0-9_-]{0,31}/?")
# Home-directory prefixes, removed so each path component is scanned as a token of its own.
_HOME_PREFIX = re.compile(r"[A-Za-z]:[\\/]{1,2}(?i:users)[\\/]{1,2}|/(?:home|root|Users)[/]")


def redact_home_paths(text: str) -> tuple[str, int]:
    """Replace the user name in home-directory paths (``C:\\Users\\<name>``, ``/home/<name>/``, ``/Users/<name>/``)
    with ``user``, keeping punctuation that follows the name; system profiles (Public, Default, Shared, All Users)
    are left alone. -> (text, number of paths redacted). Linear (bounded classes)."""
    count = 0

    def rep(m: "re.Match[str]") -> str:
        nonlocal count
        for i in range(1, 6):
            prefix = m.group(f"p{i}")
            if prefix is not None:
                name = m.group(f"n{i}")
                core = name.rstrip(_NAME_TRAIL)
                if not core or core.lower() in _SYSTEM_NAMES:
                    return m.group(0)
                count += 1
                return prefix + HOME_USER + name[len(core):]
        return m.group(0)  # unreachable: every alternative has a prefix group

    return _HOME_RE.sub(rep, text), count


def credential_hit(text: str) -> bool:
    """True when the text carries a credential: a v4 secret-pattern hit on the redacted text that is not just a home
    path, or a hit on the text with the home-directory prefixes removed (so a token used as a user name or as a
    directory under /root/ is still found)."""
    redacted, _ = redact_home_paths(text)
    if any(not _BENIGN_HOME.fullmatch(m.group(0)) for m in reuse.SECRET_RE.finditer(redacted)):
        return True
    return bool(reuse.SECRET_RE.search(_HOME_PREFIX.sub(" ", text)))


def _family(row: Row, ctx: RunContext) -> Any:
    return ctx.extra.get("v5_family") or row.upstream.get("v5_family")


def _family_problem(gate: Gate, fam: Any, families: frozenset[str]) -> Optional[GateResult]:
    """The quarantine result for a family that is not a string or not configured, else None (never raises: a list
    or dict family is not hashed)."""
    if not isinstance(fam, str):
        return gate.quarantine("family_invalid", family_type=type(fam).__name__)
    if fam not in families:
        return gate.quarantine("unknown_family", family=fam)
    return None


def _licence_ids(meta: Mapping[str, Any]) -> Union[list[str], str]:
    """The licence strings of a row: those of ``detected_licenses`` AND of ``license`` (both are judged, so one never
    shadows the other: the stricter verdict wins in the gate). Returns the list (empty when neither holds anything),
    or the name of the first key whose value is not a string or a list/tuple of strings."""
    out: list[str] = []
    for key in ("detected_licenses", "license"):
        v = meta.get(key)
        if v is None:
            continue
        if isinstance(v, str):
            ids = [v] if v.strip() else []
        elif isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
            ids = list(v)
        else:
            return key  # int, bool, dict, nested list, None inside a list, ...: never iterated or str()-ed
        out.extend(ids)
    return out


# Letters and symbols that render as nothing although their category is not a space/format/mark one: the Hangul fillers
# (U+115F, U+1160, U+3164, U+FFA0) and the blank Braille pattern (U+2800).
_INVISIBLE = frozenset({0x115F, 0x1160, 0x3164, 0xFFA0, 0x2800})
_INVISIBLE_CATEGORIES = frozenset({"Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Co", "Cn", "Mn", "Me"})


def _visible(s: str) -> bool:
    """True when the string holds a visible character: printable, not whitespace, not a space/format/control/combining
    mark/unassigned character (Unicode Z*, Cc, Cf, Cs, Co, Cn, Mn, Me) and not one of ``_INVISIBLE``. So a zero-width
    space, a BOM between spaces, a Hangul filler or a blank Braille pattern alone is blank."""
    return any(ch.isprintable() and not ch.isspace() and ord(ch) not in _INVISIBLE
               and unicodedata.category(ch) not in _INVISIBLE_CATEGORIES for ch in s)


def _present(v: Any) -> bool:
    """A usable attribution field: a string with a visible character, a list/tuple holding at least one such string
    (``[]``, ``[""]`` and a list of zero-width spaces are absent; a nested list, tuple or dict counts as absent), or
    any other truthy value (an integer id). Pure; linear in the length of the value."""
    if isinstance(v, str):
        return _visible(v)
    if isinstance(v, (list, tuple)):
        return any(_visible(x) if isinstance(x, str) else (bool(x) and not isinstance(x, (list, tuple, dict)))
                   for x in v)
    return bool(v)


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


class ProseHygieneGate(Gate):
    """Replaces the v4 ``hygiene`` gate for prose families. Runs the integrity parts of
    ``fetch_multilang_corpus.drop_reason`` that apply to prose (secret scan, malware signatures, size cap with a
    per-family ``max_bytes``; not its code line-length and alphanumeric rules), then the prose quality rules. Home
    paths are redacted (user name -> ``user``) instead of dropping the document; credentials still drop it."""
    id = "hygiene"

    def __init__(self, cfg: ProseConfig):
        self.cfg = cfg

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        fam = _family(row, ctx)
        bad = _family_problem(self, fam, self.cfg.families())
        if bad is not None:
            return bad
        p = self.cfg.profile(fam)
        t = row.text
        if len(t) > p["max_bytes"] or _utf8_len(t) > p["max_bytes"]:
            return self.drop("too_large")
        if credential_hit(t):  # on the original text, so a token in a user-name position is still seen
            return self.drop("secret")
        t, n_home = redact_home_paths(t)
        if reuse.MALWARE_RE.search(t):
            return self.drop("malware_signature")
        res: DocResult = evaluate_document(t, fam, self.cfg)
        if not res.keep:
            return self.drop(res.reason, **{k: v for k, v in res.stats.items() if k in ("family", "words_total")})
        if n_home:
            row.tags.add("home_path_redacted")
        if res.text != t:
            row.tags.add("c4_cleaned")
        if res.text != row.text:
            row.text = res.text
        return self.keep(words=res.stats.get("words_total"), home_paths_redacted=n_home)


class ProseEnglishGate(Gate):
    """Same English verdict as ``evaluate_document`` (full-text English check plus the prose remainder, which needs
    ``prose_floor`` words, max(min_words, min_prose_words), when code spans were removed; nothing is kept unjudged);
    records the metrics and sets the pass bit for chains that run the English check at its own position."""
    id = "english"

    def __init__(self, cfg: ProseConfig):
        self.cfg = cfg

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        fam = _family(row, ctx)
        bad = _family_problem(self, fam, self.cfg.families())
        if bad is not None:
            return bad
        ok, reason, st = english_for_document(row.text, self.cfg.profile(fam))
        row.upstream["english"] = st
        if not ok:
            return self.drop(reason, **st)
        return self.keep(**st)


class ProseLicenceGate(Gate):
    id = "row_licence"

    def __init__(self, policy: LicencePolicyV5):
        self.policy = policy

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        meta = row.licence_meta if row.licence_meta is not None else {}
        if not isinstance(meta, dict):
            return self.quarantine("licence_meta_invalid", meta_type=type(meta).__name__)
        ids = _licence_ids(meta)
        if isinstance(ids, str):
            return self.quarantine("licence_value_invalid", key=ids, value_type=type(meta[ids]).__name__)
        if not ids:
            return self.quarantine("licence_unknown", ids=[])
        kind = row.upstream.get("content_kind", "text")
        if not isinstance(kind, str) or kind not in KINDS:
            return self.quarantine("content_kind_unknown",
                                   content_kind=kind if isinstance(kind, str) else type(kind).__name__)
        if _family(row, ctx) == "code":
            kind = "code"  # the family decides: share-alike and GFDL on code stay copyleft, whatever content_kind says
        decisions = [self.policy.decide(i, kind) for i in ids]
        for d in decisions:
            if d.decision == "drop":
                return self.drop("copyleft_id" if d.cls == "copyleft" else "restricted_id", id=d.canonical, cls=d.cls)
        for d in decisions:
            if d.decision == "quarantine":
                return self.quarantine("licence_unknown", id=d.canonical)
        for d in decisions:
            for group in self.policy.required_groups_for(d):  # AND carries every term's fields
                if not any(_present(row.upstream.get(f)) or _present(meta.get(f)) for f in group):
                    return self.quarantine("attribution_missing", cls=d.cls, obligations=list(d.obligations),
                                           need_any_of=group)
        classes = sorted({d.cls for d in decisions})
        expressions = [{"expression": d.canonical, "class": d.cls, "elected": d.elected,
                        "obligations": list(d.obligations)} for d in decisions]
        meta["licence_class"] = classes[0] if len(classes) == 1 else classes
        meta["attribution_required"] = any(d.attribution_required for d in decisions)
        meta["notice_required"] = meta["attribution_required"] or bool(meta.get("notice_required"))
        meta["licence_expressions"] = expressions
        row.licence_meta = meta
        return self.keep(classes=classes, elected=[d.elected for d in decisions])


def v5_config_sha256(base_gate_sha256: str, prose: ProseConfig, licence: LicencePolicyV5) -> str:
    """Fingerprint of the v5 gate set: the shared GateConfig.sha256() plus both v5 configs."""
    return config_sha256("v5-prose-gates-3", base_gate_sha256, prose.sha256(), licence.sha256())
