import sys
from pathlib import Path

FACTORY = Path(__file__).resolve().parents[2]
REPO = FACTORY.parents[1]
for p in (str(FACTORY), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)


import pytest  # noqa: E402


@pytest.fixture
def partial_eval_coverage(monkeypatch):
    """Lets a test freeze a tiny registry: the production coverage requirement is replaced by an empty one."""
    from import_external import decon
    monkeypatch.setattr(decon, "required_eval_keys", lambda: frozenset())
