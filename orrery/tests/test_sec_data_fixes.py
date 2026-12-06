"""Regressions for the sec-data findings (H3, H6, H8, H10, M2, M4, L1, L2, L3).

Each test fails on the code before the fix: gates must be bound to what they gate and fail closed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery import hf_pro_stream, push_to_hf  # noqa: E402
from orrery.tests.test_hf_pro_stream import (  # noqa: E402
    _make_factory_fixture,
    _write_minimal_model_release,
    _write_valid_gguf,
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ H3: proof bound to the published files


def _publish(data_dir, proof, manifest):
    return hf_pro_stream.publish_factory_dataset_to_hf(
        data_dir, "user/ds", proof_path=proof, manifest_path=manifest, dry_run=True
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_h3_bound_dataset_is_accepted(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    assert "train.jsonl" in _publish(data_dir, proof, manifest)["files"]


def test_h3_payload_changed_after_proof_is_refused(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    (data_dir / "train.jsonl").write_text('{"id": "swapped", "response": "unaudited"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not bound to the decontamination proof"):
        _publish(data_dir, proof, manifest)


def test_h3_extra_payload_file_not_in_proof_is_refused(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    (data_dir / "extra.jsonl").write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="extra.jsonl: not listed"):
        _publish(data_dir, proof, manifest)


def test_h3_proof_entry_without_sha256_is_refused(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    obj = json.loads(proof.read_text(encoding="utf-8"))
    del obj["files"]["train.jsonl"]["sha256"]
    proof.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="no valid sha256"):
        _publish(data_dir, proof, manifest)


def test_h3_proof_listing_a_file_that_is_not_published_is_refused(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    obj = json.loads(proof.read_text(encoding="utf-8"))
    obj["files"]["gone.jsonl"] = {"rows": 1, "sha256": "0" * 64, "blocked_hits": 0}
    proof.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="no such file is being published"):
        _publish(data_dir, proof, manifest)


def test_h3_proof_without_files_section_is_refused(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    obj = json.loads(proof.read_text(encoding="utf-8"))
    del obj["files"]
    proof.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="no per-file"):
        _publish(data_dir, proof, manifest)


def test_h3_row_count_mismatch_is_refused(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    obj = json.loads(proof.read_text(encoding="utf-8"))
    obj["files"]["train.jsonl"]["rows"] = 99
    proof.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="differ from the proof"):
        _publish(data_dir, proof, manifest)


def test_h3_receipts_file_may_be_bound_through_the_manifest(tmp_path):
    data_dir, proof, manifest = _make_factory_fixture(tmp_path)
    receipts = data_dir / "workspace_summary_receipts.jsonl"
    receipts.write_text('{"id": "r"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="workspace_summary_receipts.jsonl: not listed"):
        _publish(data_dir, proof, manifest)
    obj = json.loads(manifest.read_text(encoding="utf-8"))
    obj["files"] = {"workspace_summary_receipts.jsonl": {"sha256": _sha(receipts)}}
    manifest.write_text(json.dumps(obj), encoding="utf-8")
    assert "workspace_summary_receipts.jsonl" in _publish(data_dir, proof, manifest)["files"]


# ------------------------------------------------------------------ H6: burst recorded before the call


@pytest.fixture(scope="module")
def harvest():
    return _load("_sec_data_zerogpu_harvest", ROOT / "orrery-zero" / "hf_cloud" / "zerogpu_daily_harvest.py")


def _score_args(tmp_path, ledger, day):
    return dict(
        space_id="u/space",
        model_repo_id="u/model",
        mode="score",
        items=[{"id": "a", "text": "def f(): return 1"}],
        out_dir=tmp_path / "out",
        ledger_path=ledger,
        batch_size=1,
        burst_seconds=60.0,
        utc_date=day,
    )


@pytest.mark.parametrize("failure", ["timeout", "not_json"])
def test_h6_failed_burst_still_counts_against_the_daily_ledger(harvest, tmp_path, failure):
    ledger = tmp_path / "state" / "ledger.json"
    day = "2026-12-03"

    def caller(endpoint, args):
        if failure == "timeout":
            raise TimeoutError("504 gateway timeout after the GPU ran")
        return "<html>502</html>"

    with pytest.raises(RuntimeError, match="burst failed"):
        harvest.harvest_zerogpu_daily(**_score_args(tmp_path, ledger, day), space_client=caller)
    assert harvest.get_daily_usage_seconds(ledger, utc_date=day) == pytest.approx(60.0)


def test_h6_ledger_save_is_atomic(harvest, tmp_path, monkeypatch):
    ledger = tmp_path / "state" / "ledger.json"
    harvest.record_burst_usage(10.0, ledger_path=ledger, utc_date="2026-12-03")
    before = ledger.read_text(encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk gone")

    monkeypatch.setattr(harvest.os, "replace", boom)
    with pytest.raises(OSError):
        harvest.record_burst_usage(20.0, ledger_path=ledger, utc_date="2026-12-03")
    assert ledger.read_text(encoding="utf-8") == before
    assert [p.name for p in ledger.parent.iterdir()] == ["ledger.json"]


# ------------------------------------------------------------------ H8: benchmark filter gaps


@pytest.fixture(scope="module")
def decon():
    from orrery.wasi_factory import OrreryZeroDecontaminator

    return OrreryZeroDecontaminator()


class _Blocked:
    """Temporarily add values to one of the decontaminator's sets."""

    def __init__(self, target, attr, *values):
        self.bucket, self.values = getattr(target, attr), values

    def __enter__(self):
        self.added = [v for v in self.values if v not in self.bucket]
        self.bucket.update(self.values)

    def __exit__(self, *exc):
        self.bucket.difference_update(self.added)


def test_h8_camel_case_entry_point_is_blocked(decon):
    name = "ZzqBenchEntryPointFoo"
    with _Blocked(decon, "blocked_entry_points", name):
        assert decon.is_blocked_entry_point(name.lower())
        assert decon.check_coding_item(entry_point=name.lower()) == f"blocked_entry_point:{name.lower()}"
    assert not decon.is_blocked_entry_point(name)


def test_h8_clean_identifier_uses_case_folded_entry_points(decon):
    corpus = _load("_sec_data_orrery_zero_corpus", ROOT / "orrery-zero" / "factory" / "build_orrery_zero_corpus.py")
    name = "ZzqBenchEntryPointBar"
    with _Blocked(decon, "blocked_entry_points", name):
        assert corpus._is_clean_identifier(name, decon) is False
    assert corpus._is_clean_identifier(name, decon) is True


def test_h8_supplied_text_hash_does_not_replace_the_real_one(decon):
    text = "def zzq_unique_function_for_hash_test(a, b):\n    return (a * 31 + b) % 977\n"
    real = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    with _Blocked(decon, "blocked_code_hashes", real):
        assert decon.check_document({"text": text, "text_sha256": "0" * 64}) == "blocked_code_sha"
        assert decon.check_document({"text": text}) == "blocked_code_sha"


def test_h8_indented_and_async_functions_are_name_blocked(decon):
    name = "zzqBlockedMethodName"
    method = f"class Solution:\n    def {name}(self, n):\n        return n + 1\n"
    coro = f"async def {name}(n):\n    return n + 1\n"
    with _Blocked(decon, "_fn_set", name), _Blocked(decon, "_fn_fold", name.casefold()):
        assert decon.check_document({"text": method}) == f"blocked_fn:{name}"
        assert decon.check_document({"text": coro}) == f"blocked_fn:{name}"
        assert decon.check_coding_item(code=coro) == f"blocked_fn:{name}"
        assert decon.check_coding_item(code=method.replace(name, name.lower())) == f"blocked_fn:{name.lower()}"


@pytest.mark.parametrize("key", ["rows", "tasks", "results", "items"])
def test_h8_json_audit_reads_every_row_container(decon, tmp_path, key):
    name = "ZzqBenchEntryPointBaz"
    path = tmp_path / "data.json"
    path.write_text(json.dumps({key: [{"id": "leak", "entry_point": name, "prompt": "x"}]}), encoding="utf-8")
    with _Blocked(decon, "blocked_entry_points", name):
        with pytest.raises(ValueError, match="blocked_hits=1"):
            decon.verify_zero_leakage([path])


def test_h8_json_audit_with_no_rows_is_not_clean(decon, tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"entries": [{"id": "x"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="no row"):
        decon.verify_zero_leakage([path])


# ------------------------------------------------------------------ H10: fences


FENCE = chr(96) * 3


def _coding_row(response):
    return {
        "id": 1,
        "sha1": "a" * 40,
        "instruction": "Write a Python function that returns the input number doubled.",
        "response": response,
    }


GOOD = f"{FENCE}python\ndef twice(number):\n    return number * 2\n{FENCE}"


@pytest.mark.parametrize("tag", ["bash", "sh", "powershell"])
def test_h10_unscreened_fence_rejects_the_response(tag):
    from orrery.prepare_coding_data import inspect_example

    response = f"Doubles a number, then cleans up.\n{GOOD}\n{FENCE}{tag}\nrm -rf /tmp/x\n{FENCE}"
    example, reason = inspect_example(_coding_row(response), set())
    assert example is None and reason == "unscreened_fence"


def test_h10_python3_fence_is_screened_not_ignored():
    from orrery.prepare_coding_data import inspect_example

    response = (
        f"Doubles a number.\n{GOOD}\n{FENCE}python3\nimport subprocess\nsubprocess.Popen(['x'])\n{FENCE}"
    )
    example, reason = inspect_example(_coding_row(response), set())
    assert example is None and reason == "external_or_io_import"


def test_h10_unclosed_fence_rejects_the_response():
    from orrery.prepare_coding_data import inspect_example

    example, reason = inspect_example(_coding_row(f"Doubles a number.\n{GOOD}\n{FENCE}python\nos.system('x')\n"), set())
    assert example is None and reason == "unscreened_fence"


def test_h10_inert_text_fence_is_still_accepted():
    from orrery.prepare_coding_data import inspect_example

    example, reason = inspect_example(_coding_row(f"Doubles a number.\n{GOOD}\nOutput:\n{FENCE}text\n4\n{FENCE}"), set())
    assert reason == "accepted"


def test_h10_benchmark_ngrams_reads_reference_and_tests(tmp_path):
    from orrery.prepare_coding_data import benchmark_ngrams

    ref = " ".join(f"refword{i}" for i in range(20))
    tst = " ".join(f"testword{i}" for i in range(20))
    path = tmp_path / "bench.jsonl"
    path.write_text(json.dumps({"reference": ref, "tests": [tst]}) + "\n", encoding="utf-8")
    grams = benchmark_ngrams([path])
    assert tuple(f"refword{i}" for i in range(15)) in grams
    assert tuple(f"testword{i}" for i in range(15)) in grams


def test_h10_multilang_unlabeled_fence_is_rejected():
    from orrery.prepare_multilang_instructions import screen_row

    row = {
        "lang": "python", "raw_index": 1, "index": 1, "seed": "seed_function_1",
        "problem": "Write a function that doubles each integer in an input array and returns the resulting array.",
        "solution": f"{FENCE}python\ndef twice(x):\n    return x * 2\n{FENCE}\nThen run it:\n{FENCE}\nexecSync('x')\n{FENCE}",
    }
    result, reason = screen_row(row, set())
    assert result is None and reason == "unlabeled_block"


# ------------------------------------------------------------------ M2: unreadable JSON is not clean


def test_m2_unreadable_json_is_a_problem(tmp_path, monkeypatch):
    from orrery import release_hygiene

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    real = Path.read_bytes

    def locked(self):
        if self.name == "config.json":
            raise PermissionError("locked")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", locked)
    problems = release_hygiene.audit_release_json(tmp_path)
    assert any("config.json" in p and "unreadable" in p for p in problems)


def test_m2_unparseable_json_naming_auto_map_is_a_problem(tmp_path):
    from orrery import release_hygiene

    (tmp_path / "config.json").write_text('{"auto_map": {"AutoModel": "evil--x.Y"', encoding="utf-8")
    assert release_hygiene.audit_release_json(tmp_path)
    (tmp_path / "config.json").write_text("not json at all", encoding="utf-8")
    assert release_hygiene.audit_release_json(tmp_path) == []


# ------------------------------------------------------------------ M4: GGUF tied to the release config


def test_m4_gguf_from_a_different_model_is_refused(tmp_path):
    rel = _write_minimal_model_release(tmp_path / "rel")
    good = _write_valid_gguf(tmp_path / "good.gguf")
    assert push_to_hf.verify_gguf_artifact(good, rel / "config.json")["tensor_count"] == 1
    for kwargs, what in (
        ({"embedding_length": 4096}, "embedding_length"),
        ({"block_count": 32}, "block_count"),
        ({"vocab_size": 151936}, "vocab_size"),
    ):
        other = _write_valid_gguf(tmp_path / f"other_{what}.gguf", **kwargs)
        with pytest.raises(ValueError, match=what):
            push_to_hf.verify_gguf_artifact(other, rel / "config.json")


def test_m4_gguf_without_dimensions_cannot_be_tied_and_is_refused(tmp_path):
    rel = _write_minimal_model_release(tmp_path / "rel")

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 1))
    buf += pack_str("general.architecture") + struct.pack("<I", 8) + pack_str("qwen3")
    buf += pack_str("blk.0.w") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<IQ", 0, 0)
    buf += b"\x00" * 48
    bare = tmp_path / "bare.gguf"
    bare.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="embedding_length"):
        push_to_hf.verify_gguf_artifact(bare, rel / "config.json")


def test_m4_push_refuses_a_foreign_gguf(tmp_path):
    rel = _write_minimal_model_release(tmp_path / "rel")
    other = _write_valid_gguf(tmp_path / "other.gguf", embedding_length=4096)
    with pytest.raises(ValueError, match="different model"):
        push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", "--include-gguf", str(other), "--dry-run"])


# ------------------------------------------------------------------ L1: strict sparse delta


def _template():
    import torch

    return {"w": torch.zeros(4096), "b": torch.zeros(8), "step": torch.zeros(2, dtype=torch.int64)}


def _blob(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def test_l1_valid_delta_roundtrips_and_ignores_int_buffers():
    from orrery.sparseloco import unpack_sparse_delta

    blob = _blob(
        w__idx=np.array([1, 5], dtype=np.int32), w__q=np.array([2, -3], dtype=np.int8),
        w__scale=np.array([0.5], dtype=np.float32), b__dense=np.ones(8, dtype=np.float16),
    )
    out = unpack_sparse_delta(blob, _template())
    assert set(out) == {"w", "b"} and float(out["w"][5]) == pytest.approx(-1.5)


def test_l1_empty_or_partial_delta_is_refused():
    from orrery.sparseloco import unpack_sparse_delta

    with pytest.raises(ValueError, match="missing"):
        unpack_sparse_delta(_blob(), _template())
    with pytest.raises(ValueError, match="missing"):
        unpack_sparse_delta(_blob(b__dense=np.ones(8, dtype=np.float16)), _template())


def test_l1_unknown_key_and_out_of_range_index_are_refused():
    from orrery.sparseloco import unpack_sparse_delta

    full = dict(
        w__dense=np.zeros(4096, dtype=np.float16), b__dense=np.zeros(8, dtype=np.float16),
    )
    with pytest.raises(ValueError, match="outside the template"):
        unpack_sparse_delta(_blob(**full, rogue__dense=np.zeros(3, dtype=np.float16)), _template())
    for bad in (-1, 4096):
        sparse = dict(
            w__idx=np.array([bad], dtype=np.int32), w__q=np.array([1], dtype=np.int8),
            w__scale=np.array([1.0], dtype=np.float32), b__dense=np.zeros(8, dtype=np.float16),
        )
        with pytest.raises(ValueError, match="index outside"):
            unpack_sparse_delta(_blob(**sparse), _template())


def test_l1_coordinator_does_not_bump_version_on_an_empty_delta():
    import torch
    from orrery.sparseloco import SparseLoCoCoordinator

    coord = SparseLoCoCoordinator(torch.nn.Linear(2, 2))
    with pytest.raises(ValueError):
        coord.apply_worker_delta("w", 0, 5, _blob())
    assert coord.version == 0 and coord.total_inner_steps == 0


# ------------------------------------------------------------------ L2: shared dedup normalization


def test_l2_agent_mix_keys_ignore_case_and_schema():
    from orrery.prepare_agent_mix import first, history_key

    a = {"prompt": "Fix   the Bug"}
    b = {"messages": [{"role": "user", "content": "fix the bug"}]}
    assert first(a) == first(b)
    assert history_key(a) == history_key(b)


def test_l2_posttrain_prompt_key_ignores_case():
    from orrery.posttrain_code import _prompt_key

    assert _prompt_key("Fix  The Bug") == _prompt_key("fix the bug")


# ------------------------------------------------------------------ L3: partial ablation is not [MEASURED]


def _render_ablation(ablation):
    mod = _load("_sec_data_render_phase1", ROOT / "orrery-zero" / "scripts" / "render_phase1_results.py")
    lines = mod._render_kernels_section(None, ablation)
    return "\n".join(line for line in lines if "50-Step v3 Ablation" in line)


def test_l3_partial_ablation_is_labelled_partial():
    done = _render_ablation({"arms": {}, "device": "d", "seed": 1})
    assert done and "[MEASURED]" in done and "PARTIAL" not in done
    for flags in ({"partial": True}, {"completed": False}):
        text = _render_ablation({"arms": {}, "device": "d", "seed": 1, **flags})
        assert "[MEASURED]" not in text and "PARTIAL" in text
