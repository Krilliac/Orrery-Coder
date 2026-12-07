"""Read-only access to existing factory helpers (never edited here).

``fetch_multilang_corpus`` is stdlib-only and imported eagerly. ``build_multilang_shards`` pulls numpy and the
orrery data pipeline, so it is imported on first use.
"""
from __future__ import annotations

import sys
from pathlib import Path

FACTORY_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FACTORY_DIR.parent.parent

for _p in (str(FACTORY_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fetch_multilang_corpus as fm  # noqa: E402

CANONICAL_LANGS = fm.CANONICAL_LANGS
dedup_digest = fm.dedup_digest
redact_pii = fm.redact_pii
drop_reason = fm.drop_reason
MAX_FILE_BYTES = fm.MAX_FILE_BYTES
OutDirLock = fm.OutDirLock
atomic_write_json = fm.atomic_write_json
checked_path = fm.checked_path
SECRET_RE = fm._SECRET_RE  # credential / home-path patterns used by ``drop_reason``
MALWARE_RE = fm._MALWARE_RE  # webshell / malware markers used by ``drop_reason``


def build_multilang_shards():
    import build_multilang_shards as bms
    return bms


def build_pretrain_corpus():
    import build_pretrain_corpus as bpc
    return bpc
