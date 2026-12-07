"""General PII redaction for the v5 prose families (O02-08, Design Decision 5).

``ProseHygieneGate`` redacts home paths and drops credentials, but nothing in v5 redacted e-mail addresses, phone
numbers or IP addresses before this module; ``FamilyShardWriter`` never calls ``redact_pii``.  ``ProsePiiGate`` does it
in one pass over ``row.text``:

  1. home-directory user names -> ``user`` (``prose_gates.redact_home_paths``, the same pattern hygiene uses);
  2. secrets and keys (``reuse.SECRET_RE``, the v4 credential patterns) -> ``<SECRET>``, except a hit that is only a
     redacted or system home path;
  3. e-mail addresses and public IPv4 / IPv6 addresses -> ``<EMAIL>`` / ``<IP_ADDRESS>`` (``reuse.redact_pii``; the
     v4 rules apply: loopback, 10/8, 172.16/12, 192.168/16 and ``v1.2.3.4`` version strings are kept);
  4. phone numbers -> ``<PHONE>``: an international ``+`` number (7 to 15 digits) or a North American
     ``(415) 555-0132`` / ``415-555-0132`` / ``415.555.0132`` / ``415 555 0132`` number.  Other digit runs (dates,
     ISBNs, versions, ids) are not phones.  A prose table of ``ddd ddd dddd`` figures does match: that is the accepted
     false-positive cost, because the family text is prose and a missed phone number is the worse error.

Where the V5-G driver must insert it: AFTER ``ProseHygieneGate`` (which has dropped credentials, redacted home paths
and run the quality rules, so this gate sees the cleaned text) and BEFORE the shard writer (and before tokenisation, so
no raw address ever reaches a token shard or a doc_meta row).  ``ProseHygieneGate`` never needs to run again after it.

Why it is not in ``prose_gates`` / ``GateChain``: ``GateChain`` only accepts ids in ``import_external.GATE_IDS``, which
has no ``pii`` bit, and appending one is a change to ``import_external/__init__.py`` that belongs with the driver.  Until
then the driver calls ``ProsePiiGate().check(row, ctx)`` as an explicit step after ``GateChain.run`` returns KEEP.

Per-document counts: ``row.upstream["pii"]`` = ``{"email", "phone", "ip", "secret", "home_path", "total"}`` (also on a
clean row, with zeros), the tag ``pii_redacted`` when ``total`` > 0.  The driver copies ``total`` (``doc_meta_total``)
into the record it gives ``FamilyShardWriter.add_document`` as ``pii_redactions``; the writer stores it in the
``pii_redactions`` doc_meta column.  0 means "the gate ran and redacted nothing"; a record without the field is stored as
-1, "the gate never ran", so an audit can tell an unredacted document from a clean one.

The gate mutates ``row.text`` and never drops or quarantines.  All patterns are linear (bounded classes and
quantifiers).  Ownership: one row per thread, like every gate; the module holds no state.
"""
from __future__ import annotations

import re
from typing import Any

from import_external import reuse
from import_external.framework import Gate, GateResult, Row, RunContext

from .prose_gates import _BENIGN_HOME, redact_home_paths

SECRET_TOKEN = "<SECRET>"
PHONE_TOKEN = "<PHONE>"
KINDS = ("email", "phone", "ip", "secret", "home_path")

# International: "+" then a country code and 2 to 5 separated groups, or an unseparated "+" number.
_PHONE_INTL = re.compile(
    r"(?<![\w+.\-])(?:\+\d{1,3}(?:[ .\-]\(?\d{1,4}\)?){2,5}|\+\d{7,15})(?![\w\-]|\.\d)")
# North American: (ddd) ddd-dddd, ddd-ddd-dddd, ddd.ddd.dddd, ddd ddd dddd.
_PHONE_NANP = re.compile(
    r"(?<![\w.+\-])(?:\(\d{3}\)[ .\-]?|\d{3}[ .\-])\d{3}[ .\-]\d{4}(?![\w\-]|\.\d)")


def _phone_sub(pattern: "re.Pattern[str]", text: str) -> tuple[str, int]:
    count = 0

    def rep(m: "re.Match[str]") -> str:
        nonlocal count
        digits = sum(c.isdigit() for c in m.group(0))
        if 7 <= digits <= 15:
            count += 1
            return PHONE_TOKEN
        return m.group(0)

    return pattern.sub(rep, text), count


def redact_prose_pii(text: str) -> tuple[str, dict[str, int]]:
    """-> (redacted text, counts per kind).  The same object comes back when nothing was redacted."""
    counts = dict.fromkeys(KINDS, 0)
    out, counts["home_path"] = redact_home_paths(text)
    n_secret = 0

    def secret(m: "re.Match[str]") -> str:
        nonlocal n_secret
        if _BENIGN_HOME.fullmatch(m.group(0)):
            return m.group(0)
        n_secret += 1
        return SECRET_TOKEN

    out = reuse.SECRET_RE.sub(secret, out)
    counts["secret"] = n_secret
    out, counts["email"], counts["ip"] = reuse.redact_pii(out)
    out, n1 = _phone_sub(_PHONE_INTL, out)
    out, n2 = _phone_sub(_PHONE_NANP, out)
    counts["phone"] = n1 + n2
    return (out if sum(counts.values()) else text), counts


class ProsePiiGate(Gate):
    """Explicit post-hygiene redaction step (see the module docstring for where it goes).  ``id`` is ``pii``, which is
    not a ``GATE_IDS`` entry, so this class cannot be put in a ``GateChain`` yet."""
    id = "pii"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        out, counts = redact_prose_pii(row.text)
        total = sum(counts.values())
        row.upstream["pii"] = {**counts, "total": total}
        if total:
            row.text = out
            row.tags.add("pii_redacted")
        return self.keep(**counts, total=total)

    @staticmethod
    def doc_meta_total(row: Row) -> int:
        """The per-document redaction count the driver stores as ``pii_redactions`` in doc_meta (-1 when the gate has
        not run on the row: never 0, which means "ran, found nothing")."""
        pii: Any = row.upstream.get("pii")
        return int(pii["total"]) if isinstance(pii, dict) and "total" in pii else -1
