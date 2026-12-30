"""CPU-only regression checks using synthetic GGUF v3 bytes.

Format authority: llama-cpp-upstream/gguf-py/gguf/gguf_writer.py:218-274
(header, metadata and tensor directory), constants.py:11-12,7898-7923
(version, alignment and file enums), and ggml/include/ggml.h (tensor enums).
These tests do not establish native-reader compatibility or real-model parity.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.gguf import quantize_and_verify_moe_gguf as runner
from tools.gguf import streaming_moe_gguf_quantizer as quantizer


def _jsonl(path: Path, records: list[object]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def _pair(ref=(2.0, 0.0), cand=None, target=0):
    return {"reference_logits": list(ref), "candidate_logits": list(ref if cand is None else cand),
            "target_id": target}


def _string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _tiny_gguf(path: Path, experts=8, source_type=0, *, malformed_shape=False,
               nonfinite=False) -> Path:
    # The source consists of one 256-wide expert matrix for each expert.
    kv = [("general.architecture", 8, "glm4moe"), ("general.file_type", 4, 32 if source_type == 30 else 0),
          ("glm4moe.block_count", 4, 1), ("glm4moe.expert_count", 4, experts),
          ("glm4moe.expert_used_count", 4, 2)]
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 1, len(kv)))
    for key, tag, value in kv:
        header.extend(_string(key) + struct.pack("<I", tag))
        header.extend(_string(value) if tag == 8 else struct.pack("<I", value))
    dims = (256, 1, experts + 1 if malformed_shape else experts)
    header.extend(_string("blk.0.ffn_gate_exps.weight") + struct.pack("<I3QIQ", 3, *dims, source_type, 0))
    header.extend(bytes((-len(header)) % 32))
    if source_type == 0:
        raw = b"".join(struct.pack("<f", float("nan") if nonfinite and i == 0 else (i % 17 - 8) / 8)
                       for i in range(256 * dims[2]))
    else:
        # Finite exact BF16 1.0, from IEEE binary32 0x3f800000 truncated to upper 16 bits.
        raw = struct.pack("<H", 0x3F80) * (256 * dims[2])
    path.write_bytes(header + raw)
    return path


def _inspect_synthetic(path: Path):
    # Reader intentionally does not call the implementation's header helpers.
    source = io.BytesIO(path.read_bytes())
    magic, version, count, kv_count = struct.unpack("<4sIQQ", source.read(24))
    assert (magic, version, count) == (b"GGUF", 3, 1)
    def string():
        length, = struct.unpack("<Q", source.read(8))
        return source.read(length).decode("utf-8")
    metadata = {}
    for _ in range(kv_count):
        key = string()
        tag, = struct.unpack("<I", source.read(4))
        assert tag in (4, 8)
        metadata[key] = string() if tag == 8 else struct.unpack("<I", source.read(4))[0]
    name = string()
    rank, = struct.unpack("<I", source.read(4))
    dims = struct.unpack(f"<{rank}Q", source.read(8 * rank))
    kind, offset = struct.unpack("<IQ", source.read(12))
    data_start = (source.tell() + 31) // 32 * 32
    return metadata, name, dims, kind, offset, path.read_bytes()[data_start:]


def _args(tmp_path: Path, **overrides):
    values = dict(output_dir=tmp_path, execute=False, models=[8, 16], tiers=list(runner.TIERS),
                  source_8=None, source_16=None, parity_dir=None, runtime_dir=None,
                  single_ram_gib=16.0, dual_ram_gib=32.0, max_kl=0.02,
                  min_top1=0.98, max_ppl_increase=0.02, min_tokens=128)
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.mark.parametrize("experts", [8, 16])
@pytest.mark.parametrize("tier,per_expert", [("BF16", 1.29), ("Q8_0", .68), ("Q6_K", .53),
                                             ("Q5_K_M", .45), ("Q4_K_M", .37)])
def test_roadmap_fit_rows(experts, tier, per_expert):
    row = runner.fit_row(experts, tier, None)
    assert row["roadmap_expert_gib"] == pytest.approx(experts * per_expert, abs=.001)
    assert row["roadmap_expert_fit_single"] is (experts * per_expert <= 12)
    assert row["roadmap_expert_fit_dual"] is True
    assert row["single_file_fit"] == row["dual_ram_fit"] == "PENDING"


@pytest.mark.parametrize("size,single,dual", [(12 * runner.GIB, "PASS", "PASS"),
    (12 * runner.GIB + 1, "FAIL", "PASS"), (26 * runner.GIB, "FAIL", "PASS"),
    (26 * runner.GIB + 1, "FAIL", "FAIL")])
def test_file_fit_boundary_bytes(size, single, dual):
    row = runner.fit_row(8, "Q8_0", size)
    assert (row["single_file_fit"], row["dual_file_fit"]) == (single, dual)


def test_host_reserve_can_fail_even_when_gpu_weight_budget_passes():
    row = runner.fit_row(8, "Q4_K_M", 12 * runner.GIB, ram_single_gib=13.99)
    assert row["single_file_fit"] == "PASS"
    assert row["single_ram_fit"] == "FAIL"


def test_default_matrix_is_complete_but_does_not_claim_release(tmp_path):
    report = runner.build_matrix(_args(tmp_path))
    assert len(report["matrix"]) == 10
    assert {(r["experts"], r["tier"]) for r in report["matrix"]} == {
        (n, tier) for n in (8, 16) for tier in runner.TIERS}
    assert all(r["release_gate"] == "PENDING" for r in report["matrix"])
    assert list(tmp_path.iterdir()) == []


def test_identical_logits_pass_all_gates_at_minimum_token_count(tmp_path):
    path = _jsonl(tmp_path / "parity.jsonl", [_pair()] * 128)
    result = runner.parity_from_jsonl(path)
    assert result["status"] == "PASS"
    assert result["mean_kl_nats"] == pytest.approx(0, abs=1e-14)
    assert result["top1_agreement"] == 1
    assert result["relative_ppl_increase"] == pytest.approx(0)
    assert result["reference_ppl"] == pytest.approx(1 + math.exp(-2))


def test_kl_direction_and_perplexity_use_reference_distribution(tmp_path):
    # Softmax(log(.75), log(.25)) = (.75,.25); candidate = (.5,.5).
    path = _jsonl(tmp_path / "parity.jsonl", [_pair((math.log(.75), math.log(.25)), (0, 0))])
    result = runner.parity_from_jsonl(path, min_tokens=1)
    expected_kl = .75 * math.log(.75 / .5) + .25 * math.log(.25 / .5)
    assert result["mean_kl_nats"] == pytest.approx(expected_kl)
    assert result["reference_ppl"] == pytest.approx(4 / 3)
    assert result["candidate_ppl"] == pytest.approx(2)
    assert result["relative_ppl_increase"] == pytest.approx(.5)
    assert result["status"] == "FAIL"


@pytest.mark.parametrize("metric", ["kl", "top1", "ppl", "tokens"])
def test_each_parity_gate_can_independently_fail(tmp_path, metric):
    pair = _pair((2, 0), (0, 2) if metric == "top1" else (1, 0))
    path = _jsonl(tmp_path / "parity.jsonl", [pair])
    options = dict(min_tokens=1, max_kl=100.0, min_top1=0.0, max_ppl_increase=100.0)
    options.update({"kl": {"max_kl": 0}, "top1": {"min_top1": 1},
                    "ppl": {"max_ppl_increase": 0}, "tokens": {"min_tokens": 2}}[metric])
    assert runner.parity_from_jsonl(path, **options)["status"] == "FAIL"


def test_large_logit_offset_is_stable_and_ties_choose_first(tmp_path):
    path = _jsonl(tmp_path / "parity.jsonl", [_pair((1000, 1000), (0, 0))])
    result = runner.parity_from_jsonl(path, min_tokens=1)
    assert result["status"] == "PASS"
    assert result["mean_kl_nats"] == pytest.approx(0, abs=1e-12)
    assert result["reference_ppl"] == pytest.approx(2)


@pytest.mark.parametrize("record", [None, [], {}, _pair((1,), (1,)),
    _pair((1, 2), (1, 2, 3)), _pair(target=True), _pair(target=-1), _pair(target=2),
    _pair((True, 0)), _pair((float("nan"), 0)), _pair((0, float("inf")))])
def test_invalid_parity_records_fail_closed(tmp_path, record):
    path = _jsonl(tmp_path / "invalid.jsonl", [record])
    with pytest.raises(ValueError):
        runner.parity_from_jsonl(path, min_tokens=1)


def test_empty_and_changed_vocabulary_are_rejected(tmp_path):
    path = _jsonl(tmp_path / "empty.jsonl", [])
    with pytest.raises(ValueError, match="no parity records"):
        runner.parity_from_jsonl(path)
    path = _jsonl(tmp_path / "changed.jsonl", [_pair(), _pair((1, 2, 3))])
    with pytest.raises(ValueError, match="vocabulary changed"):
        runner.parity_from_jsonl(path)


def test_sha256_nist_abc_vector_and_bounded_reads(tmp_path, monkeypatch):
    # FIPS 180-4 SHA-256 standard 'abc' message digest.
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    original = Path.open
    reads = []
    class Reader:
        def __init__(self, inner): self.inner = inner
        def __enter__(self): self.inner.__enter__(); return self
        def __exit__(self, *args): return self.inner.__exit__(*args)
        def fileno(self): return self.inner.fileno()
        def read(self, count): reads.append(count); return self.inner.read(count)
    def tracked(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        return Reader(result) if self == path else result
    monkeypatch.setattr(Path, "open", tracked)
    size, digest = runner.sha256_stream(path, chunk_bytes=2)
    assert size == 3
    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert reads == [2, 2, 2]


@pytest.mark.parametrize("chunk", [0, -1, 16 * runner.MIB + 1])
def test_hash_rejects_unbounded_or_invalid_chunks(tmp_path, chunk):
    with pytest.raises(ValueError, match="chunk_bytes"):
        runner.sha256_stream(tmp_path / "unused", chunk)


def test_manifest_records_streamed_digest_and_pending_release(tmp_path):
    artifact = _tiny_gguf(tmp_path / runner.artifact_name(8, "BF16"), source_type=30)
    report = runner.build_matrix(_args(tmp_path, models=[8], tiers=["BF16"]))
    manifest = runner.write_manifest(report, tmp_path, tmp_path / "SHA256SUMS.json")
    assert manifest["upload_ready"] is False
    assert manifest["files"][0]["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert manifest["files"][0]["size_bytes"] == artifact.stat().st_size
    assert manifest["files"][0]["path"] == artifact.name
    with pytest.raises(FileExistsError):
        runner.write_manifest(report, tmp_path, tmp_path / "SHA256SUMS.json")


def test_manifest_refuses_no_artifacts_or_changed_size(tmp_path):
    report = runner.build_matrix(_args(tmp_path))
    with pytest.raises(ValueError, match="no GGUF artifacts"):
        runner.write_manifest(report, tmp_path, tmp_path / "empty.json")
    artifact = _tiny_gguf(tmp_path / runner.artifact_name(8, "BF16"), source_type=30)
    report = runner.build_matrix(_args(tmp_path, models=[8], tiers=["BF16"]))
    with artifact.open("ab") as target:
        target.write(b"changed")
    with pytest.raises(ValueError, match="size changed"):
        runner.write_manifest(report, tmp_path, tmp_path / "changed.json")


@pytest.mark.parametrize("mode,gpus,ram,expected", [
    ("single", [16], 16, "PASS"), ("single", [16.00001], 1, "FAIL"),
    ("single", [1], 16.00001, "FAIL"), ("dual", [16, 16], 32, "PASS"),
    ("dual", [17, 1], 1, "FAIL")])
def test_runtime_fit_checks_each_gpu_and_host_peak(tmp_path, mode, gpus, ram, expected):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"gpu_vram_gib": gpus, "host_ram_gib": ram}), encoding="utf-8")
    assert runner.runtime_fit(path, mode, 16 if mode == "single" else 32)["status"] == expected


@pytest.mark.parametrize("receipt", [{}, {"gpu_vram_gib": [1, 1], "host_ram_gib": 1},
    {"gpu_vram_gib": [-1], "host_ram_gib": 1}, {"gpu_vram_gib": [1], "host_ram_gib": float("nan")}])
def test_runtime_fit_rejects_invalid_receipt(tmp_path, receipt):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError):
        runner.runtime_fit(path, "single", 16)


@pytest.mark.parametrize("experts", [8, 16])
@pytest.mark.parametrize("tier,file_type,tensor_type,block_bytes,block_elements", [
    ("BF16", 32, 30, 2, 1), ("Q8_0", 7, 8, 34, 32), ("Q6_K", 18, 14, 210, 256),
    ("Q5_K_M", 17, 13, 176, 256), ("Q4_K_M", 15, 12, 144, 256)])
def test_synthetic_exports_all_tiers_and_expert_counts(tmp_path, experts, tier, file_type,
                                                      tensor_type, block_bytes, block_elements):
    source = _tiny_gguf(tmp_path / "source.gguf", experts)
    output = tmp_path / f"{tier}.gguf"
    receipt = runner.run_quantizer(source, output, tier, experts)
    metadata, name, dims, kind, offset, payload = _inspect_synthetic(output)
    assert metadata["general.file_type"] == file_type
    assert metadata["glm4moe.expert_count"] == experts
    if tier != "BF16":
        # llama-cpp-upstream/gguf-py/gguf/constants.py GGML_QUANT_VERSION=2.
        # The source fixture deliberately has no quantization version metadata.
        assert metadata["general.quantization_version"] == 2
    assert name == "blk.0.ffn_gate_exps.weight" and dims == (256, 1, experts)
    assert (kind, offset) == (tensor_type, 0)
    expected = 256 * experts // block_elements * block_bytes
    assert len(payload) == (expected + 31) // 32 * 32
    assert receipt["file_bytes"] == output.stat().st_size
    assert receipt["max_read_bytes"] <= runner.MIB
    assert receipt["mmap_attempts"] == 0 and receipt["gpu_vram_mib"] == 0


def test_bf16_source_matrix_preserves_bits(tmp_path):
    source = _tiny_gguf(tmp_path / "source.gguf", source_type=30)
    output = tmp_path / "bf16.gguf"
    runner.run_quantizer(source, output, "BF16", 8)
    assert _inspect_synthetic(output)[-1] == _inspect_synthetic(source)[-1]


def test_bf16_rounding_ties_to_even():
    # BF16 is the upper half of IEEE binary32; halfway ties choose even BF16 LSB.
    raw = struct.pack("<4I", 0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000)
    tensor = quantizer.Tensor("matrix", 4, 0, 30, 0, 0)
    assert quantizer.encode(raw, tensor).tobytes() == struct.pack("<4H", 0x3F80, 0x3F82, 0xBF80, 0xBF82)


@pytest.mark.parametrize("failure", ["shape", "nonfinite", "truncated"])
def test_bad_source_cleans_temporary_output(tmp_path, failure):
    source = _tiny_gguf(tmp_path / "source.gguf", malformed_shape=failure == "shape",
                        nonfinite=failure == "nonfinite")
    if failure == "truncated":
        source.write_bytes(source.read_bytes()[:-1])
    with pytest.raises(RuntimeError, match="quantizer failed"):
        runner.run_quantizer(source, tmp_path / "output.gguf", "Q8_0", 8)
    assert not (tmp_path / "output.gguf").exists()
    assert list(tmp_path.glob(".gguf-*.partial")) == []


def test_existing_output_is_preserved(tmp_path):
    source = _tiny_gguf(tmp_path / "source.gguf")
    output = tmp_path / "existing.gguf"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        runner.run_quantizer(source, output, "Q8_0", 8)
    assert output.read_bytes() == b"keep"


def test_mmap_audit_rejects_mapping_without_creating_one():
    with pytest.raises(RuntimeError, match="mmap is prohibited"):
        runner._audit("mmap.__new__", ())
    # A direct handler check exercises the guard without opening/mapping a file.
    before = quantizer.mmap_attempts
    try:
        with pytest.raises(RuntimeError, match="mmap is prohibited"):
            quantizer.audit("mmap.__new__", ())
        assert quantizer.mmap_attempts == before + 1
    finally:
        quantizer.mmap_attempts = before


def test_require_pass_returns_failure_for_missing_evidence(tmp_path):
    assert runner.main(["--output-dir", str(tmp_path), "--require-pass"]) == 2


def test_execute_requires_sources_before_creating_output(tmp_path):
    output = tmp_path / "new"
    assert runner.main(["--output-dir", str(output), "--execute"]) == 2
    assert not output.exists()


def test_source_expert_count_mismatch_is_rejected_before_publication(tmp_path):
    source = _tiny_gguf(tmp_path / "eight.gguf", experts=8)
    output = tmp_path / "sixteen.gguf"
    with pytest.raises(RuntimeError, match="quantizer failed"):
        runner.run_quantizer(source, output, "Q8_0", 16)
    assert not output.exists()
    assert list(tmp_path.glob(".gguf-*.partial")) == []


def _header(digest="a" * 64):
    return {"schema": "orrery-paired-logits-v1", "artifact_sha256": digest,
            "tokenizer_sha256": "b" * 64, "reference_id": "synthetic-unquantized-v1"}


@pytest.mark.parametrize("case", ["missing", "mismatch", "bad-tokenizer", "duplicate", "misplaced"])
def test_artifact_bound_parity_rejects_bad_provenance(tmp_path, case):
    header = _header()
    if case == "bad-tokenizer":
        header["tokenizer_sha256"] = "unknown"
    records = [header, _pair()]
    if case == "missing": records = [_pair()]
    if case == "duplicate": records.insert(1, header)
    if case == "misplaced": records = [_pair(), header]
    path = _jsonl(tmp_path / "bound.jsonl", records)
    with pytest.raises(ValueError):
        runner.parity_from_jsonl(path, expected_artifact_sha256=("c" if case == "mismatch" else "a") * 64,
                                 min_tokens=1)


def test_runtime_receipt_cannot_be_reused_for_different_artifact(tmp_path):
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"artifact_sha256": "a" * 64, "gpu_vram_gib": [1],
                                "host_ram_gib": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="different artifact"):
        runner.runtime_fit(path, "single", 16, expected_artifact_sha256="b" * 64)


def test_bound_evidence_can_release_one_selected_artifact(tmp_path):
    path = _tiny_gguf(tmp_path / runner.artifact_name(8, "BF16"), source_type=30)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _jsonl(tmp_path / (path.stem + ".parity.jsonl"), [_header(digest)] + [_pair()] * 128)
    (tmp_path / (path.stem + ".single.usage.json")).write_text(json.dumps({
        "artifact_sha256": digest, "gpu_vram_gib": [1], "host_ram_gib": 1}), encoding="utf-8")
    args = _args(tmp_path, models=[8], tiers=["BF16"], parity_dir=tmp_path, runtime_dir=tmp_path)
    report = runner.build_matrix(args)
    assert report["matrix"][0]["release_gate"] == "PASS"
    manifest = runner.write_manifest(report, tmp_path, tmp_path / "ready.json")
    assert manifest["upload_ready"] is True


def test_manifest_missing_selected_variant_prevents_upload_ready(tmp_path):
    path = _tiny_gguf(tmp_path / runner.artifact_name(8, "BF16"), source_type=30)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _jsonl(tmp_path / (path.stem + ".parity.jsonl"), [_header(digest)] + [_pair()] * 128)
    (tmp_path / (path.stem + ".single.usage.json")).write_text(json.dumps({
        "artifact_sha256": digest, "gpu_vram_gib": [1], "host_ram_gib": 1}), encoding="utf-8")
    report = runner.build_matrix(_args(tmp_path, models=[8], tiers=["BF16", "Q8_0"],
                                      parity_dir=tmp_path, runtime_dir=tmp_path))
    assert report["matrix"][0]["release_gate"] == "PASS"
    manifest = runner.write_manifest(report, tmp_path, tmp_path / "partial.json")
    assert len(manifest["files"]) == 1
    assert manifest["upload_ready"] is False


@pytest.mark.parametrize("mismatch", ["dtype", "experts"])
def test_existing_mislabeled_artifact_is_rejected(tmp_path, mismatch):
    _tiny_gguf(tmp_path / runner.artifact_name(8, "BF16"),
               experts=16 if mismatch == "experts" else 8,
               source_type=0 if mismatch == "dtype" else 30)
    with pytest.raises(ValueError):
        runner.build_matrix(_args(tmp_path, models=[8], tiers=["BF16"]))


def test_extreme_finite_logits_do_not_false_pass(tmp_path):
    path = _jsonl(tmp_path / "extreme.jsonl", [_pair(
        (1e308, 1e308, -1e308), (1e308, 1e308 - 1e292, -1e308))])
    try:
        result = runner.parity_from_jsonl(path, min_tokens=1)
    except ValueError:
        return  # Rejecting an unrepresentable numerical intermediate is fail-closed.
    else:
        assert result["status"] == "FAIL"


@pytest.mark.parametrize("selection", [["--models", "8", "8"], ["--tiers", "BF16", "BF16"]])
def test_duplicate_matrix_selection_is_rejected(tmp_path, selection):
    with pytest.raises(SystemExit) as raised:
        runner.main(["--output-dir", str(tmp_path), *selection])
    assert raised.value.code == 2


def test_in_process_quantize_does_not_poison_interpreter_after_return(tmp_path):
    source = _tiny_gguf(tmp_path / "inproc_src.gguf", experts=8)
    output = tmp_path / "inproc_q8.gguf"
    script = """
import json, mmap, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.gguf import streaming_moe_gguf_quantizer as q
receipt = q.quantize(Path(sys.argv[2]), Path(sys.argv[3]), "Q8_0", expected_experts=8)
assert getattr(q._thread_audit, "depth", 0) == 0
buf = mmap.mmap(-1, 64)
buf.close()
print(json.dumps({"mmap_attempts": receipt["mmap_attempts"], "file_bytes": receipt["file_bytes"]}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(_REPO_ROOT), str(source), str(output)],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout)
    assert info["mmap_attempts"] == 0
    assert output.is_file() and output.stat().st_size == info["file_bytes"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux exec retains rusage high-water")
def test_linux_resource_gate_uses_quantizer_own_high_water_not_parents(tmp_path):
    source = _tiny_gguf(tmp_path / "rss_src.gguf")
    child_output = tmp_path / "rss_child.gguf"
    parent_output = tmp_path / "rss_parent.gguf"
    script = """
import resource, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.gguf import quantize_and_verify_moe_gguf as runner
from tools.gguf import streaming_moe_gguf_quantizer as q
source, child_output, parent_output = map(Path, sys.argv[2:])
allocation = bytearray(300 * 1024 * 1024)
for i in range(0, len(allocation), 4096):
    allocation[i] = 1
assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 250 * 1024
# The standalone child must not be charged for the parent's resident memory.
receipt = runner.run_quantizer(source, child_output, "Q8_0", 8)
assert receipt["peak_rss_mib"] < 250
assert receipt["mmap_attempts"] == 0
del allocation
# Freeing the allocation does not erase this process's own high-water mark.
# The same conversion in process must still fail closed before publication.
try:
    q.quantize(source, parent_output, "Q8_0", expected_experts=8)
except RuntimeError as exc:
    assert str(exc) == "quantizer resource limit violated"
else:
    raise AssertionError("the quantizer's own high-water mark was ignored")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(_REPO_ROOT), str(source),
         str(child_output), str(parent_output)],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert child_output.is_file()
    assert not parent_output.exists()
    assert list(tmp_path.glob(".gguf-*.partial")) == []


@pytest.mark.skipif(sys.platform != "linux", reason="Linux VmHWM evidence")
@pytest.mark.parametrize("status", [b"", b"VmHWM: 0 kB\n", b"VmHWM: 12 bytes\n", b"VmHWM: nope kB\n"])
def test_linux_invalid_peak_rss_evidence_prevents_publication(tmp_path, monkeypatch, status):
    source = _tiny_gguf(tmp_path / "source.gguf")
    output = tmp_path / "output.gguf"
    original_open = Path.open

    def open_path(path, *args, **kwargs):
        if path == Path("/proc/self/status"):
            return io.BytesIO(status)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    with pytest.raises(RuntimeError, match="cannot measure Linux peak RSS"):
        quantizer.quantize(source, output, "Q8_0", expected_experts=8)
    assert not output.exists()
    assert list(tmp_path.glob(".gguf-*.partial")) == []


def _unpack_k4_scales(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = np.empty(8, dtype=np.float32)
    mn = np.empty(8, dtype=np.float32)
    for j in range(4):
        sc[j] = scales[j] & 63
        mn[j] = scales[j + 4] & 63
    for j in range(4, 8):
        sc[j] = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
        mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return sc, mn


def _reference_dequantize(raw_blocks: bytes, dst_type: int) -> np.ndarray:
    buf = np.frombuffer(raw_blocks, dtype=np.uint8)
    out: list[np.ndarray] = []
    if dst_type == quantizer.Q8:
        for block in buf.reshape(-1, 34):
            d = float(block[:2].view("<f2")[0])
            qs = block[2:].view(np.int8).astype(np.float32)
            out.append(d * qs)
    elif dst_type in (quantizer.Q4K, quantizer.Q5K):
        five = dst_type == quantizer.Q5K
        stride = 176 if five else 144
        for block in buf.reshape(-1, stride):
            d = float(block[:2].view("<f2")[0])
            dmin = float(block[2:4].view("<f2")[0])
            sc, mn = _unpack_k4_scales(block[4:16])
            qh = block[16:48] if five else None
            qs = block[48:176] if five else block[16:144]
            vals = np.empty(256, dtype=np.float32)
            for chunk in range(4):
                sl = qs[32 * chunk : 32 * (chunk + 1)]
                g0, g1 = 2 * chunk, 2 * chunk + 1
                q0 = (sl & 0xF).astype(np.uint8)
                q1 = (sl >> 4).astype(np.uint8)
                if qh is not None:
                    q0 = q0 | (((qh >> g0) & 1) << 4)
                    q1 = q1 | (((qh >> g1) & 1) << 4)
                vals[64 * chunk : 64 * chunk + 32] = d * sc[g0] * q0.astype(np.float32) - dmin * mn[g0]
                vals[64 * chunk + 32 : 64 * (chunk + 1)] = d * sc[g1] * q1.astype(np.float32) - dmin * mn[g1]
            out.append(vals)
    elif dst_type == quantizer.Q6K:
        for block in buf.reshape(-1, 210):
            ql, qh = block[:128], block[128:192]
            sc = block[192:208].view(np.int8).astype(np.float32)
            d = float(block[208:210].view("<f2")[0])
            vals = np.empty(256, dtype=np.float32)
            for half in range(2):
                ql_h = ql[64 * half : 64 * (half + 1)]
                qh_h = qh[32 * half : 32 * (half + 1)]
                sc_h = sc[8 * half : 8 * (half + 1)]
                for l in range(32):
                    is_idx = l // 16
                    q1 = int((ql_h[l] & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) - 32
                    q2 = int((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) - 32
                    q3 = int((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) - 32
                    q4 = int((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) - 32
                    base = 128 * half
                    vals[base + l] = d * sc_h[is_idx + 0] * q1
                    vals[base + l + 32] = d * sc_h[is_idx + 2] * q2
                    vals[base + l + 64] = d * sc_h[is_idx + 4] * q3
                    vals[base + l + 96] = d * sc_h[is_idx + 6] * q4
            out.append(vals)
    else:
        raise AssertionError(f"unexpected type {dst_type}")
    return np.concatenate(out)


@pytest.mark.parametrize("dst_type,min_corr,max_abs_err", [
    (quantizer.Q8, 0.9999, 0.03),
    (quantizer.Q6K, 0.999, 0.08),
    (quantizer.Q5K, 0.998, 0.14),
    (quantizer.Q4K, 0.995, 0.25),
])
def test_reference_ggml_block_dequantization_accuracy(dst_type, min_corr, max_abs_err):
    idx = np.arange(2048, dtype=np.float32)
    reference = (1.5 * np.sin(idx * 0.13) + 0.65 * np.cos(idx * 0.037)).astype("<f4")
    tensor = quantizer.Tensor("blk.0.ffn_gate_exps.weight", reference.size, quantizer.F32, dst_type, 0, 0)
    packed = quantizer.encode(reference.tobytes(), tensor)
    reconstructed = _reference_dequantize(packed.tobytes(), dst_type)
    assert reconstructed.shape == reference.shape
    corr = float(np.corrcoef(reference, reconstructed)[0, 1])
    err = float(np.max(np.abs(reference - reconstructed)))
    assert corr >= min_corr
    assert err <= max_abs_err
