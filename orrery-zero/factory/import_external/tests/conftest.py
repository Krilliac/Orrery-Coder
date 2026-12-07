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


@pytest.fixture(autouse=True)
def _synthetic_evalsets_skip_public_manifest(request, monkeypatch):
    """Tests freeze synthetic ``evalsets`` roots that no committed manifest describes, so the public-manifest cross-check
    (``decon._check_public_manifest``) is a no-op for them.  A test of that check requests ``real_public_manifest``."""
    if "real_public_manifest" in request.fixturenames:
        return
    from import_external import decon
    monkeypatch.setattr(decon, "_check_public_manifest", lambda items, public_manifest=None: None)


@pytest.fixture
def real_public_manifest():
    """Marker fixture: keeps ``decon._check_public_manifest`` active for the requesting test."""
    return True
