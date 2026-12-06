"""Every release writer must ship the siblings that modeling_orrery.py imports statically."""
from __future__ import annotations

import re
from pathlib import Path

from orrery import release_hygiene
from orrery.release_hygiene import REMOTE_CODE_FILES, copy_remote_code


def test_remote_code_bundle_covers_static_relative_imports(tmp_path):
    modeling = Path(release_hygiene.__file__).with_name("modeling_orrery.py").read_text(encoding="utf8")
    imported = set(re.findall(r"^\s*from \.(\w+) import", modeling, flags=re.M))
    assert {"delta_core", "fused_deltanet", "v3_core", "configuration_orrery"} <= imported
    copy_remote_code(tmp_path)
    shipped = {p.name for p in tmp_path.iterdir()}
    assert shipped == set(REMOTE_CODE_FILES)
    assert {name + ".py" for name in imported} <= shipped
