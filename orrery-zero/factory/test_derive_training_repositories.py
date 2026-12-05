"""Legacy repository derivation must validate a split before opening its data."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import derive_training_repositories as derive


@pytest.mark.parametrize("lang", ["nested/lang", r"nested\lang", "..", "", "C:lang"])
def test_invalid_split_language_rejected_before_file_access(tmp_path, monkeypatch, lang):
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    # Place a valid name first. Validation must finish before any train file is read.
    split = json.dumps({"languages": {"python": {}, lang: {}}}).encode()
    (split_dir / "split_manifest.json").write_bytes(split)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "split_manifest_sha256": hashlib.sha256(split).hexdigest(),
    }), encoding="utf-8")
    monkeypatch.setattr(derive, "verify_manifest", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="invalid language in manifest"):
        derive.derive_training_repositories(tmp_path, split_dir=split_dir, tokenizer_dir=tmp_path)
    assert not (tmp_path / "training_repositories.json").exists()
