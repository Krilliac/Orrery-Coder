import sys
from pathlib import Path

FACTORY = Path(__file__).resolve().parents[2]
REPO = FACTORY.parents[1]
for p in (str(FACTORY), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)
