"""ProsePiiGate (O02-08): emails, phone numbers, IP addresses, secrets and home paths are redacted, counted per document."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from import_external.framework import Row, RunContext  # noqa: E402
from v5 import pii_gate  # noqa: E402
from v5.pii_gate import ProsePiiGate, redact_prose_pii  # noqa: E402

GATE = ProsePiiGate()


def _home(name: str, tail: str = "") -> str:
    """Home-path vectors are assembled from pieces so this file embeds no literal home path (test_publication_security)."""
    return "/".join(("", "home", name)) + tail


def _win_home(name: str) -> str:
    return "\\".join(("C:", "Users", name, "Documents"))


def _row(text):
    return Row(row_id="r1", source="toy", text=text)


def test_email_redacted_and_counted():
    out, n = redact_prose_pii("Write to ann.k+x@mail.co.uk or bob@example.com today.")
    assert "@" not in out and out.count("<EMAIL>") == 2
    assert n == {"email": 2, "phone": 0, "ip": 0, "secret": 0, "home_path": 0}


def test_package_pins_and_matmul_are_not_emails():
    text = "pip install lodash@4.17.21 and compute self.a@self.b.T here"
    assert redact_prose_pii(text)[0] == text


def test_phone_numbers_redacted():
    out, n = redact_prose_pii("Call (415) 555-0132, 415-555-0133, 415.555.0134 or +44 20 7946 0958 now.")
    assert out.count("<PHONE>") == 4 and n["phone"] == 4
    assert "555" not in out and "7946" not in out


def test_numbers_that_are_not_phones_are_kept():
    text = "In 1999-12-31 version 3.4.5 pi is 3.14159265 and the ISBN 978-3-16-148410-0 cost 1234567 or 12 345 dollars."
    out, n = redact_prose_pii(text)
    assert out == text and n["phone"] == 0


def test_ip_addresses_redacted_private_ranges_kept():
    out, n = redact_prose_pii("Server 8.8.4.4 and 2001:4860:4860::8888 but not 192.168.1.1 or 127.0.0.1 or v1.2.3.4.")
    assert out.count("<IP_ADDRESS>") == 2 and n["ip"] == 2
    assert "192.168.1.1" in out and "127.0.0.1" in out


def test_secrets_redacted():
    key = "AKIA" + "ABCDEFGHIJKLMNOP"
    tok = "gh" + "p_" + "A" * 36
    text = f"aws key {key} and token {tok} and Bearer abcdefghijklmnopqrstuvwxyz0123 ok"
    out, n = redact_prose_pii(text)
    assert key not in out and tok not in out and "abcdefghijklmnopqrstuvwxyz0123" not in out
    assert n["secret"] == 3 and out.count("<SECRET>") == 3


def test_home_paths_redacted_and_counted():
    out, n = redact_prose_pii("see " + _win_home("alice") + " and " + _home("bob", "/src") + " for files")
    assert "alice" not in out and "bob" not in out and n["home_path"] == 2
    assert n["secret"] == 0  # the redacted home path is not then counted as a secret


def test_clean_text_is_untouched_and_object_identical():
    text = "A plain sentence about gardens and rivers, nothing personal."
    out, n = redact_prose_pii(text)
    assert out is text and sum(n.values()) == 0


def test_gate_mutates_row_and_records_counts_for_doc_meta():
    row = _row("Mail ann@example.org from 8.8.8.8, tel +1 415 555 0100, path " + _home("carol", "/x/") + ".")
    res = GATE.check(row, RunContext(spec=None, seed=0))
    assert res.verdict == 0
    assert "<EMAIL>" in row.text and "<IP_ADDRESS>" in row.text and "<PHONE>" in row.text and "carol" not in row.text
    assert row.upstream["pii"] == {"email": 1, "phone": 1, "ip": 1, "secret": 0, "home_path": 1, "total": 4}
    assert "pii_redacted" in row.tags
    assert GATE.doc_meta_total(row) == 4


def test_gate_on_clean_row_records_zero_and_no_tag():
    row = _row("Nothing to see here.")
    GATE.check(row, RunContext(spec=None, seed=0))
    assert row.text == "Nothing to see here." and row.upstream["pii"]["total"] == 0 and "pii_redacted" not in row.tags


def test_gate_without_text_is_skipped():
    res = GATE.check(_row(None), RunContext(spec=None, seed=0))
    assert res.evaluated is False


def test_idempotent():
    once, _ = redact_prose_pii("ann@example.org 8.8.8.8 +1 415 555 0100 " + _home("carol", "/x/"))
    twice, n = redact_prose_pii(once)
    assert twice == once and sum(n.values()) == 0


def test_linear_on_hostile_input():
    t0 = time.perf_counter()
    redact_prose_pii(("1" * 500 + " ") * 400 + "@" * 100000 + ("a." * 50000) + (":" * 50000))
    assert time.perf_counter() - t0 < 5.0


def test_module_docstring_says_where_the_driver_inserts_it():
    doc = pii_gate.__doc__ or ""
    assert "after" in doc and "ProseHygieneGate" in doc and "shard writer" in doc


def test_doc_meta_total_is_minus_one_when_the_gate_never_ran():
    assert GATE.doc_meta_total(_row("x")) == -1
    GATE.check(_row("clean"), RunContext(spec=None, seed=0))
    row = _row("clean text")
    GATE.check(row, RunContext(spec=None, seed=0))
    assert GATE.doc_meta_total(row) == 0
