"""Checks for code-only extraction and group identity in continuation data."""
from __future__ import annotations

import json
import base64
from collections import Counter
import hashlib
from importlib.metadata import PackagePath
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from orrery.prepare_coding_data import SOURCE_REPO, SOURCE_REVISION
from orrery.prepare_code_corpus import corpus_config, library_records, source_is_ordinary_python, split_sft_records


def test_config_identifies_distinct_corpus_recipes():
    assert corpus_config([]) == "code-blocks-and-sympy-v1"
    assert corpus_config(["torch"]) == "code-blocks-and-libraries-v2"
    assert corpus_config(["torch"], "explicit-v3") == "explicit-v3"
    with pytest.raises(ValueError):
        corpus_config([], " ")


def test_code_extraction_preserves_indentation_comments_and_group(tmp_path):
    code = 'def double(n):\n    """Return twice n."""\n    # Keep the indentation.\n    return n * 2'
    source = tmp_path / "train.jsonl"
    fence = chr(96) * 3
    row = {"id": "source/1", "group_id": "group-a", "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION},
           "response": f"Explanation outside code.\n{fence}python\n{code}\n{fence}\nMore prose."}
    source.write_text(json.dumps(row) + "\n", encoding="utf8")
    result, = list(split_sft_records(source, "train"))
    assert result["text"] == code + "\n"
    assert result["group"] == "group-a"
    assert result["split"] == "train"


def test_unexpected_source_identity_is_rejected(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"response": "a", "source": {}}) + "\n", encoding="utf8")
    with pytest.raises(ValueError, match="source identity"):
        list(split_sft_records(path, "train"))


def test_source_screening_retains_math_and_excludes_external_io():
    assert source_is_ordinary_python("import math\ndef root(x):\n    return math.sqrt(x)\n", set())[0]
    assert source_is_ordinary_python("import socket\ndef x():\n    return 1\n", set()) == (False, "io_import")
    assert source_is_ordinary_python("def x():\n    return open('data')\n", set()) == (False, "dynamic_or_io_call")


def test_library_record_hashes_and_license_are_checked(tmp_path, monkeypatch):
    root = tmp_path / "installed"
    root.mkdir()
    files = []
    for name, text, valid in [
        ("einops/layers.py", "def identity(x):\n    return x\n", True),
        ("einops/mutated.py", "def identity(x):\n    return x + 1\n", False),
        ("einops/tests/test_a.py", "def test_a():\n    assert True\n", True),
    ]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf8")
        item = PackagePath(name)
        raw = target.read_bytes() if valid else b"other contents"
        value = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        item.hash = SimpleNamespace(mode="sha256", value=value)
        files.append(item)
    license_file = PackagePath("einops-0.8.2.dist-info/licenses/LICENSE")
    target = root / str(license_file)
    target.parent.mkdir(parents=True)
    target.write_text("MIT license notice", encoding="utf8")
    files.append(license_file)
    fake = SimpleNamespace(
        files=files, version="0.8.2", metadata={"License-Expression": "MIT"},
        locate_file=lambda file: root / str(file),
    )
    monkeypatch.setattr("orrery.prepare_code_corpus.importlib.metadata.distribution", lambda name: fake)
    output = tmp_path / "out"
    output.mkdir()
    filters, metadata = Counter(), []
    result = list(library_records("einops", output, 1337, filters, metadata))
    assert [row["id"] for row in result] == ["einops/einops/layers.py"]
    assert filters["einops:RECORD_hash_mismatch"] == 1
    assert metadata[0]["license_expression"] == "MIT"
    assert (output / metadata[0]["license_notices"][0]).read_text(encoding="utf8") == "MIT license notice"
