"""Entry point; safe under ``python -I`` (inserts the factory directory itself, like the factory tests)."""
import sys
from pathlib import Path

_FACTORY = str(Path(__file__).resolve().parent.parent)
if _FACTORY not in sys.path:
    sys.path.insert(0, _FACTORY)

from import_external.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
