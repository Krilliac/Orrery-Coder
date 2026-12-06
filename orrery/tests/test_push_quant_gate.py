"""C13-B: push_to_hf refuses a quantized GGUF without a matching, PASS, sha256-bound quant gate receipt."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from orrery import push_to_hf
from orrery.tests.test_hf_pro_stream import _write_minimal_model_release

Q8_0, F32, BF16 = 8, 0, 30


def _gguf(path: Path, *, weight_type: int, salt: bytes = b"") -> Path:
    """Minimal GGUF v3 tied to the minimal release config: one 2-D weight of ``weight_type`` plus a 1-D F32 norm."""

    def s(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 4))
    buf += s("general.architecture") + struct.pack("<I", 8) + s("qwen3")
    for key, value in (("qwen3.embedding_length", 8), ("qwen3.block_count", 1), ("qwen3.vocab_size", 16)):
        buf += s(key) + struct.pack("<II", 4, value)
    buf += s("blk.0.attn_q.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 32, 8) + struct.pack("<IQ", weight_type, 0)
    buf += s("output_norm.weight") + struct.pack("<I", 1) + struct.pack("<Q", 8) + struct.pack("<IQ", F32, 64)
    while len(buf) % 32:
        buf.append(0)
    buf += b"\x00" * 16 + salt
    path.write_bytes(bytes(buf))
    return path


def _receipt(path: Path, gguf: Path, *, verdict="PASS", status="complete", dry_run=False, sha=None) -> Path:
    path.write_text(json.dumps({
        "schema": push_to_hf.QUANT_GATE_SCHEMA, "status": status, "dry_run": dry_run, "void_reasons": [],
        "quants": {"Q8_0": {"gguf_sha256": sha or push_to_hf.sha256_file(gguf), "verdict": verdict, "reasons": []}},
    }), encoding="utf-8")
    return path


def test_verify_reports_quantized_only_for_2d_non_float_tensors(tmp_path):
    assert push_to_hf.verify_gguf_artifact(_gguf(tmp_path / "q.gguf", weight_type=Q8_0))["quantized"] is True
    assert push_to_hf.verify_gguf_artifact(_gguf(tmp_path / "f.gguf", weight_type=F32))["quantized"] is False
    assert push_to_hf.verify_gguf_artifact(_gguf(tmp_path / "b.gguf", weight_type=BF16))["quantized"] is False


def test_unquantized_gguf_needs_no_receipt(tmp_path):
    g = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    assert push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), None) == {"required": False}


def test_quantized_gguf_without_receipt_is_refused(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    with pytest.raises(ValueError, match="no quant gate receipt"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), None)


def test_pass_receipt_beside_the_file_is_accepted_and_hash_bound(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    _receipt(tmp_path / "quant_gate.json", g)
    out = push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), None)
    assert out["required"] is True and out["verdict"] == "PASS" and out["sha256"] == push_to_hf.sha256_file(g)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"verdict": "REFUSE"}, "verdict 'REFUSE'"),
        ({"status": "void"}, "not complete"),
        ({"dry_run": True}, "dry-run"),
        ({"sha": "0" * 64}, "stale or belongs to another"),
    ],
)
def test_bad_receipts_are_refused(tmp_path, kwargs, match):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    r = _receipt(tmp_path / "r.json", g, **kwargs)
    with pytest.raises(ValueError, match=match):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), r)


def test_receipt_goes_stale_when_the_file_changes(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    r = _receipt(tmp_path / "r.json", g)
    _gguf(g, weight_type=Q8_0, salt=b"edited")
    with pytest.raises(ValueError, match="stale"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), r)


def test_wrong_schema_and_garbage_receipts_are_refused(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    (tmp_path / "r.json").write_text(json.dumps({"schema": "other", "status": "complete"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a orrery-quant-gate-v1"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), tmp_path / "r.json")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), tmp_path / "bad.json")


def test_main_dry_run_refuses_then_accepts_a_quantized_gguf(tmp_path, monkeypatch):
    import huggingface_hub

    rel = _write_minimal_model_release(tmp_path / "rel")
    g = _gguf(tmp_path / "model-q8_0.gguf", weight_type=Q8_0)
    argv = ["--dir", str(rel), "--repo-id", "u/m", "--include-gguf", str(g)]
    with pytest.raises(ValueError, match="no quant gate receipt"):
        push_to_hf.main(argv + ["--dry-run"])
    _receipt(tmp_path / "quant_gate.json", g, verdict="REFUSE")
    with pytest.raises(ValueError, match="verdict 'REFUSE'"):
        push_to_hf.main(argv + ["--dry-run"])
    _receipt(tmp_path / "quant_gate.json", g)
    push_to_hf.main(argv + ["--dry-run"])  # PASS receipt: verification succeeds, nothing uploaded

    seen: dict = {}

    class FakeApi:
        def create_repo(self, **kw):
            pass

        def create_commit(self, repo_id, operations, **kw):
            seen["names"] = [op.path_in_repo for op in operations]
            return "ok"

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    push_to_hf.main(argv)
    assert "model-q8_0.gguf" in seen["names"]
    # an explicit --quant-gate elsewhere works too
    (tmp_path / "quant_gate.json").unlink()
    receipt = _receipt(tmp_path / "elsewhere.json", g)
    push_to_hf.main(argv + ["--quant-gate", str(receipt), "--dry-run"])


def test_sibling_pass_entry_does_not_cover_a_refused_file(tmp_path):
    """A receipt whose Q8_0 PASSes but whose entry for THIS file's hash REFUSEs must refuse this file."""
    g = _gguf(tmp_path / "q4.gguf", weight_type=Q8_0, salt=b"q4")
    r = tmp_path / "r.json"
    r.write_text(json.dumps({
        "schema": push_to_hf.QUANT_GATE_SCHEMA, "status": "complete", "dry_run": False, "void_reasons": [],
        "quants": {
            "Q8_0": {"gguf_sha256": "a" * 64, "verdict": "PASS", "reasons": []},
            "Q4_K_M": {"gguf_sha256": push_to_hf.sha256_file(g), "verdict": "REFUSE", "reasons": ["arith"]},
        },
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="verdict 'REFUSE'"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), r)


@pytest.mark.parametrize("quants", [None, [], "x", {"Q8_0": "PASS"}, {}])
def test_malformed_quants_section_is_refused_not_crashed(tmp_path, quants):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    r = tmp_path / "r.json"
    r.write_text(json.dumps({"schema": push_to_hf.QUANT_GATE_SCHEMA, "status": "complete", "dry_run": False,
                             "quants": quants}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not cover"):
        push_to_hf.check_quant_gate(g, push_to_hf.verify_gguf_artifact(g), r)


@pytest.mark.parametrize("ggml_type,expected", [(1, False), (24, False), (12, True), (2, True), (16, True)])
def test_ggml_type_classification(tmp_path, ggml_type, expected):
    g = _gguf(tmp_path / f"t{ggml_type}.gguf", weight_type=ggml_type)
    assert push_to_hf.verify_gguf_artifact(g)["quantized"] is expected
