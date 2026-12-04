"""Test helper: the lane fragments (``rungs_lane_*.json``) are merged into rungs.json by the lane integration.

The merged rung equals its fragment rung except for the two integration fields: ``compare_to`` is ``Q0L`` and
``run.heldout_lang_dir`` is set (every lane rung and its baseline are scored per language, see the rungs.json notes).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

LANG_DIR = "orrery-zero/pretrain_shards_ml_v2"
BASELINE = "Q0L"


def merged_doc(rungs_path: Path, fragment_path: Path, lane: str) -> dict[str, Any]:
    """rungs.json (already containing the lane's rungs), after checking each is its fragment rung + the integration fields."""
    frag = json.loads(Path(fragment_path).read_text(encoding="utf-8"))
    assert frag["schema"] == "orrery-ladder-rung-fragment-v1" and frag["lane"] == lane
    doc = json.loads(Path(rungs_path).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in doc["rungs"]}
    for fr in frag["rungs"]:
        assert fr["id"] in by_id, f"{fr['id']} was not merged into rungs.json"
        got = copy.deepcopy(by_id[fr["id"]])
        assert got.pop("compare_to") == BASELINE, fr["id"]
        assert got["run"].pop("heldout_lang_dir") == LANG_DIR, fr["id"]
        assert got == fr, f"{fr['id']} differs from its lane fragment beyond the integration fields"
    return doc
