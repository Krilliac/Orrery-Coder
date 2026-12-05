"""Repository-wide test isolation."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_hf_state(tmp_path_factory, monkeypatch):
    """Point the HF Jobs spend ledger and work root at a temp location so no test touches the real ones."""
    base = tmp_path_factory.mktemp("hf-state")
    monkeypatch.setenv("ORRERY_HF_SPEND_LEDGER", str(base / "spend-ledger.json"))
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(base / "work"))
