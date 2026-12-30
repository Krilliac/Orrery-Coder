"""Offline E23 candidate packing with financial privacy screening.

Source terms and reviewed path prefixes follow the supplied Wave-3 recipe.
The screening rules identify common sensitive literals and marked records.
Upstream file review remains necessary for unmarked private financial data.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
if __name__ == "__main__":
    sys.dont_write_bytecode = True

if __package__:
    from .build_e22_arch_design_packs import Source, run_cli
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from build_e22_arch_design_packs import Source, run_cli


SOURCES = {
    "apache/fineract": Source(
        "Apache-2.0",
        ("fineract-provider/src/main/", "docs/"),
        ("financial-systems", "accounting"),
    ),
    "ledger/ledger": Source(
        "BSD-3-Clause", ("src/", "doc/"), ("accounting", "ledger"),
    ),
    "oss-review-toolkit/ort": Source(
        "Apache-2.0",
        ("docs/", "model/src/main/", "evaluator/src/main/", "reporter/src/main/"),
        ("software-licensing", "license-compliance"),
    ),
    "QuantEcon/QuantEcon.py": Source(
        "MIT", ("quantecon/", "docs/"), ("economics", "numerical-methods"),
        excluded=("test", "tests"),
    ),
}

# Literal values are required so schema names and general documentation pass.
# Repetition bounds keep scans linear in the supplied document length.
_ACCOUNT = re.compile(
    r"\b(?:bank[ _-]?)?(?:account(?:[ _-]?(?:number|no\.?|id))?|routing[ _-]?(?:number|no)|"
    r"(?:credit[ _-]?)?card[ _-]?number|iban)"
    r"[\"']?[ \t]{0,8}[=:#][ \t]{0,8}[\"']?"
    r"(?=[A-Za-z0-9 -]{0,33}[0-9])[A-Za-z0-9][A-Za-z0-9 -]{3,33}",
    re.IGNORECASE,
)
_CUSTOMER_RECORD = re.compile(
    r"\b(?:customer|client|transaction)[ _-]?(?:id|name|number)"
    r"[\"']?[ \t]{0,8}[=:][ \t]{0,8}"
    r"(?:[\"'][^\"'\r\n]{1,128}[\"']|[A-Za-z]{0,12}[0-9]{1,24}\b)",
    re.IGNORECASE,
)
_PRIVATE_RECORD = re.compile(
    r"\b(?:private|confidential|non[ -]?public)[ _-]{1,3}"
    r"(?:(?:customer|client|personal)[ _-]{1,3})?"
    r"(?:financial[ _-]{1,3})?"
    r"(?:records?|transactions?|bank[ _-]statements?)\b",
    re.IGNORECASE,
)
_AGREEMENT = re.compile(
    r"\b(?:proprietary|confidential|non[ -]?disclosure)[ _-]{1,3}"
    r"(?:(?:software|licen[cs]e)[ _-]{1,3})?agreements?\b"
    r"|\b(?:licen[cs]e|licensing)[ _-]agreement[ \t]{0,8}"
    r"[\[(][ \t]{0,8}(?:proprietary|confidential)\b",
    re.IGNORECASE,
)
_IBAN = re.compile(
    r"(?<![A-Z0-9])[A-Z]{2}[0-9]{2}"
    r"(?:[A-Z0-9]{11,30}|(?: [A-Z0-9]{4}){2,7}(?: [A-Z0-9]{1,4})?)"
    r"(?![A-Z0-9])",
    re.IGNORECASE | re.ASCII,
)
_CARD = re.compile(r"(?<![A-Za-z0-9])[0-9](?:[ -]?[0-9]){12,18}(?![A-Za-z0-9])")


def _valid_iban(candidate: str) -> bool:
    """Check a bounded candidate with constant memory and no country lookup."""
    compact = candidate.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    remainder = 0
    for character in compact[4:] + compact[:4]:
        number = ord(character) - 55 if character.isalpha() else int(character)
        remainder = (remainder * (100 if number >= 10 else 10) + number) % 97
    return remainder == 1


def _contains_iban(value: str) -> bool:
    for match in _IBAN.finditer(value):
        # Adjacent prose can look like more four-character groups. Check
        # each plausible group boundary within this bounded match.
        candidate = match.group()
        while len(candidate) >= 15:
            if _valid_iban(candidate):
                return True
            candidate = candidate.rpartition(" ")[0]
    return False


def _valid_card(candidate: str) -> bool:
    """Check one bounded digit sequence, including formatted card literals."""
    digits = [int(character) for character in candidate if character.isdigit()]
    if not 13 <= len(digits) <= 19 or len(set(digits)) < 2:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _contains_card(value: str) -> bool:
    for match in _CARD.finditer(value):
        # A trailing number such as a year can be absorbed by the candidate.
        candidate = match.group().replace("-", " ")
        while len(candidate) >= 13:
            if _valid_card(candidate):
                return True
            candidate = candidate.rpartition(" ")[0]
    return False


def business_rejection(value: str) -> str | None:
    """Return a fixed rejection reason without retaining or exposing the text.

    The caller supplies one normalized string at a time. Scans allocate only
    bounded candidate buffers and can be used independently by each CPU thread.
    """
    if _ACCOUNT.search(value):
        return "financial_identifier"
    if _contains_iban(value):
        return "financial_identifier"
    if _contains_card(value):
        return "financial_identifier"
    if _CUSTOMER_RECORD.search(value) or _PRIVATE_RECORD.search(value):
        return "private_financial_record"
    if _AGREEMENT.search(value):
        return "proprietary_agreement"
    return None


def main(argv: list[str] | None = None) -> int:
    return run_cli("E23", SOURCES, business_rejection, argv)


if __name__ == "__main__":
    raise SystemExit(main())
