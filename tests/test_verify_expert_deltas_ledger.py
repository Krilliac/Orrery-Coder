"""CLI regression tests using the captured Orrery layout and IEEE BF16 words.

The production header captured in this lane has 20 trunk layers, three BF16
projections per layer, and shapes (2048, 5632) / (5632, 2048). Test fixtures
reduce only those dimensions to (2, 3) / (3, 2), retaining all 60 exact keys.
BF16 words below follow the upper 16 bits of IEEE binary32, little endian.
"""

import hashlib
import json
import math
import os
import struct
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import pytest

from tools.moe import verify_expert_deltas_ledger as verifier


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(verifier, "HIDDEN_SIZE", 2)
    monkeypatch.setattr(verifier, "INTERMEDIATE_SIZE", 3)
    monkeypatch.setattr(verifier, "PARAM_COUNT", 360)
    monkeypatch.setattr(verifier, "CHUNK_BYTES", 4)
    return verifier


def header(expert=0):
    result = {}
    offset = 0
    for layer in range(20):
        for role in ("down", "gate", "up"):
            name = f"model.trunk.{layer}.ffn.experts.{expert}.{role}_proj.weight"
            shape = [2, 3] if role == "down" else [3, 2]
            result[name] = {"dtype": "BF16", "shape": shape,
                            "data_offsets": [offset, offset + 12]}
            offset += 12
    return result


def write_package(root, expert=0, *, obj=None, word=0x3F80, payload=None,
                  receipt="simple", flat=False):
    directory = root if flat else root / f"e{expert}_wsm_delta"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"expert_{expert}.safetensors"
    raw = json.dumps(header(expert) if obj is None else obj,
                     separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    data = struct.pack("<H", word) * 360 if payload is None else payload
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    info = {"expert_idx": expert, "tensor_count": 60,
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if receipt == "simple":
        receipt_path = directory / "delta_receipt.json"
        receipt_path.write_text(json.dumps(info), encoding="utf8")
    elif receipt == "specialist":
        info.update(schema="orrery-expert-delta-v1", filename=path.name,
                    param_count=360)
        outer = {"schema": "orrery-moe-8x1-cloud-specialist-receipt-v1",
                 "expert_idx": expert, "delta_package": info,
                 "verify_append_updates_passed": True, "wsm_applied": False}
        receipt_path = directory / f"SPECIALIST_E{expert}_RECEIPT.json"
        receipt_path.write_text(json.dumps(outer), encoding="utf8")
    return path, info


def invoke(tiny, capsys, root, *options, experts=(0,)):
    args = [str(root), "--min-l2", "0", "--max-l2", "1000"]
    if experts is not None:
        args += ["--experts", *map(str, experts)]
    code = tiny.main([*args, *map(str, options)])
    output = json.loads(capsys.readouterr().out)
    assert code in (0, 1)
    assert output["passed"] is (code == 0)
    return code, output


def rejected(tiny, capsys, root, *options):
    code, report = invoke(tiny, capsys, root, *options)
    assert code == 1
    assert report["experts"][0]["passed"] is False
    assert report["experts"][0]["errors"]
    return report


def test_production_contract_constants():
    assert verifier.HIDDEN_SIZE == 2048
    assert verifier.INTERMEDIATE_SIZE == 5632
    assert verifier.PARAM_COUNT == 692_060_160
    assert 20 * 3 * 2048 * 5632 == 692_060_160


@pytest.mark.parametrize("receipt", ["simple", "specialist"])
def test_valid_receipt_and_exact_norm(tiny, capsys, tmp_path, receipt):
    _, info = write_package(tmp_path, receipt=receipt)
    code, result = invoke(tiny, capsys, tmp_path)
    assert code == 0
    item = result["experts"][0]
    assert item["expert_idx"] == 0 and item["errors"] == []
    assert item["sha256"] == info["sha256"]
    assert item["l2"] == pytest.approx(math.sqrt(360))
    assert item["tensor_count"] == 60 and item["param_count"] == 360
    assert result["complete"] is False


def test_flat_file_with_external_ledger(tiny, capsys, tmp_path):
    path, info = write_package(tmp_path, receipt=None, flat=True)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({path.name: info["sha256"]}), encoding="utf8")
    assert invoke(tiny, capsys, tmp_path, "--ledger", ledger)[0] == 0


def test_default_requires_all_32_experts(tiny, capsys, tmp_path):
    write_package(tmp_path)
    code, result = invoke(tiny, capsys, tmp_path, experts=None)
    assert code == 1 and result["complete"] is False
    assert len(result["experts"]) == 32
    assert [row["expert_idx"] for row in result["experts"]] == list(range(32))
    assert sum(row["passed"] for row in result["experts"]) == 1


def test_complete_inventory(tiny, capsys, tmp_path):
    for expert in range(32):
        write_package(tmp_path, expert)
    code, result = invoke(tiny, capsys, tmp_path, experts=None)
    assert code == 0 and result["complete"] is True
    assert len(result["experts"]) == 32


@pytest.mark.parametrize("word", [0x7F80, 0xFF80, 0x7FC0, 0xFFC1])
def test_nonfinite_bf16_rejected(tiny, capsys, tmp_path, word):
    write_package(tmp_path, word=word)
    rejected(tiny, capsys, tmp_path)


@pytest.mark.parametrize("word", [0x0000, 0x8000])
def test_zero_norm_rejected(tiny, capsys, tmp_path, word):
    write_package(tmp_path, word=word)
    rejected(tiny, capsys, tmp_path)


@pytest.mark.parametrize("options", [("--min-l2", "20"), ("--max-l2", "18")])
def test_norm_outside_bounds(tiny, capsys, tmp_path, options):
    write_package(tmp_path)
    rejected(tiny, capsys, tmp_path, *options)


def test_inclusive_norm_bounds_and_negative_finite(tiny, capsys, tmp_path):
    write_package(tmp_path, word=0xBF80)
    norm = str(math.sqrt(360))
    assert invoke(tiny, capsys, tmp_path, "--min-l2", norm, "--max-l2", norm)[0] == 0


@pytest.mark.parametrize("mutation", ["shape", "dtype", "wrong_expert", "missing",
                                      "extra", "gap", "overlap", "offset_bool"])
def test_invalid_tensor_layout(tiny, capsys, tmp_path, mutation):
    obj = header()
    first, second = list(obj)[:2]
    if mutation == "shape":
        obj[first]["shape"] = [1, 6]
    elif mutation == "dtype":
        obj[first]["dtype"] = "F16"
    elif mutation == "wrong_expert":
        obj[first.replace("experts.0.", "experts.1.")] = obj.pop(first)
    elif mutation == "missing":
        obj.pop(first)
    elif mutation == "extra":
        obj["model.router.weight"] = obj[first].copy()
    elif mutation == "gap":
        obj[second]["data_offsets"] = [14, 26]
    elif mutation == "overlap":
        obj[second]["data_offsets"] = [10, 22]
    elif mutation == "offset_bool":
        obj[first]["data_offsets"][0] = False
    write_package(tmp_path, obj=obj)
    rejected(tiny, capsys, tmp_path)


def test_parameter_total_is_checked(tiny, capsys, tmp_path, monkeypatch):
    write_package(tmp_path)
    monkeypatch.setattr(tiny, "PARAM_COUNT", 361)
    rejected(tiny, capsys, tmp_path)


@pytest.mark.parametrize("payload", [b"\x80\x3f" * 359, b"\x80\x3f" * 361,
                                     b"\x80\x3f" * 360 + b"\x00"])
def test_payload_size_mismatch(tiny, capsys, tmp_path, payload):
    write_package(tmp_path, payload=payload)
    rejected(tiny, capsys, tmp_path)


def test_mutated_payload_fails_receipt(tiny, capsys, tmp_path):
    path, _ = write_package(tmp_path)
    with path.open("r+b") as stream:
        stream.seek(-2, 2)
        stream.write(struct.pack("<H", 0x4000))
    rejected(tiny, capsys, tmp_path)


@pytest.mark.parametrize("field,value", [("expert_idx", 1), ("tensor_count", 59),
                                         ("size_bytes", 1), ("sha256", "0" * 64),
                                         ("sha256", "bad")])
def test_invalid_receipt_fields(tiny, capsys, tmp_path, field, value):
    path, info = write_package(tmp_path)
    info[field] = value
    (path.parent / "delta_receipt.json").write_text(json.dumps(info), encoding="utf8")
    rejected(tiny, capsys, tmp_path)


def test_missing_receipt_rejected(tiny, capsys, tmp_path):
    write_package(tmp_path, receipt=None)
    rejected(tiny, capsys, tmp_path)


def test_duplicate_json_receipt_key_rejected(tiny, capsys, tmp_path):
    path, info = write_package(tmp_path)
    raw = json.dumps(info)
    raw = raw[:-1] + ', "expert_idx": 0}'
    (path.parent / "delta_receipt.json").write_text(raw, encoding="utf8")
    rejected(tiny, capsys, tmp_path)


@pytest.mark.parametrize("raw", [b"", struct.pack("<Q", 2**63),
                                 struct.pack("<Q", 8) + b"not-json"])
def test_bad_header_fails_cleanly(tiny, capsys, tmp_path, raw):
    path, _ = write_package(tmp_path)
    path.write_bytes(raw)
    rejected(tiny, capsys, tmp_path)


@pytest.mark.parametrize("options", [("--experts", "32"), ("--experts", "-1"),
                                      ("--min-l2", "nan"), ("--max-l2", "inf"),
                                      ("--max-l2", "-1"),
                                      ("--min-l2", "2", "--max-l2", "1")])
def test_invalid_cli_options_exit_two(tiny, tmp_path, options):
    with pytest.raises(SystemExit) as error:
        tiny.main([str(tmp_path), *options])
    assert error.value.code == 2


def write_base(root, words):
    """Two interleaved shards with the reverse physical order from the package."""
    base = root / "base"
    base.mkdir()
    mapping = {}
    items = list(header().items())
    for shard_id in (0, 1):
        name = f"part-{shard_id}.safetensors"
        descriptors, data = {}, bytearray()
        for i in reversed(range(shard_id, len(items), 2)):
            key, spec = items[i]
            mapping[key] = name
            spec["data_offsets"] = [len(data), len(data) + 12]
            descriptors[key] = spec
            data.extend(struct.pack("<H", words[i]) * 6)
        raw = json.dumps(descriptors).encode()
        raw += b" " * (-len(raw) % 8)
        (base / name).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping}), encoding="utf8")
    return base


def test_base_delta_is_key_aligned_and_uses_delta_bounds(tiny, capsys, tmp_path):
    words = [0x3F80, 0x4000, 0xBF80] * 20
    write_package(tmp_path, payload=b"".join(struct.pack("<H", n) * 6 for n in words))
    words[3] = 0x0000
    base = write_base(tmp_path, words)
    code, report = invoke(tiny, capsys, tmp_path, "--base-dir", base, "--max-l2", 3)
    assert code == 0 and report["l2_kind"] == "replacement_minus_base"
    row = report["experts"][0]
    assert row["l2"] == pytest.approx(math.sqrt(6))
    assert row["weights_l2"] == pytest.approx(math.sqrt(720))
    rejected(tiny, capsys, tmp_path, "--base-dir", base, "--min-l2", 3)


@pytest.mark.parametrize("word", [0x3F80, 0x7F80, 0x7FC0])
def test_unchanged_or_nonfinite_base_fails(tiny, capsys, tmp_path, word):
    write_package(tmp_path)
    base = write_base(tmp_path, [word] * 60)
    rejected(tiny, capsys, tmp_path, "--base-dir", base)


@pytest.mark.parametrize("shard", ["../outside.safetensors", "wrong.pt", None])
def test_invalid_base_index_fails(tiny, capsys, tmp_path, shard):
    write_package(tmp_path)
    base = write_base(tmp_path, [0] * 60)
    index = base / "model.safetensors.index.json"
    obj = json.loads(index.read_text(encoding="utf8"))
    obj["weight_map"][next(iter(header()))] = shard
    index.write_text(json.dumps(obj), encoding="utf8")
    rejected(tiny, capsys, tmp_path, "--base-dir", base)


def test_only_bounded_sequential_package_reads(tiny, capsys, tmp_path, monkeypatch):
    path, _ = write_package(tmp_path)
    original = Path.open
    reads = []

    class Guard:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, length):
            assert 0 < length <= (tiny.MAX_JSON_BYTES if len(reads) < 2 else tiny.CHUNK_BYTES)
            reads.append(length)
            return self.stream.read(length)

    def guarded_open(self, *args, **kwargs):
        stream = original(self, *args, **kwargs)
        return Guard(stream) if self == path else stream

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(tiny.np, "memmap", lambda *a, **k: pytest.fail("mapping attempted"))
    assert invoke(tiny, capsys, tmp_path)[0] == 0
    assert reads == [8, path.stat().st_size - 728] + [4] * 180 + [1]


def test_header_order_does_not_determine_physical_order(tiny, capsys, tmp_path):
    obj = dict(reversed(list(header().items())))
    obj["__metadata__"] = {"expert_idx": "0", "tensor_count": "60"}
    write_package(tmp_path, obj=obj)
    assert invoke(tiny, capsys, tmp_path)[0] == 0
    obj["__metadata__"]["expert_idx"] = "1"
    write_package(tmp_path, obj=obj)
    rejected(tiny, capsys, tmp_path)


def test_duplicate_header_key_with_matching_digest(tiny, capsys, tmp_path):
    path, info = write_package(tmp_path)
    raw = json.dumps(header()).encode()
    raw = b'{"__metadata__":{},"__metadata__":{},' + raw[1:]
    raw += b" " * (-len(raw) % 8)
    data = struct.pack("<Q", len(raw)) + raw + struct.pack("<H", 0x3F80) * 360
    path.write_bytes(data)
    info.update(size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (path.parent / "delta_receipt.json").write_text(json.dumps(info), encoding="utf8")
    report = rejected(tiny, capsys, tmp_path)
    assert "duplicate" in report["experts"][0]["errors"][0]


def test_receipt_covers_header_and_padding(tiny, capsys, tmp_path):
    path, _ = write_package(tmp_path)
    data = path.read_bytes()
    raw = json.dumps(dict(reversed(list(header().items()))), separators=(",", ":")).encode()
    path.write_bytes(data[:8] + raw + data[8 + len(raw):])
    report = rejected(tiny, capsys, tmp_path)
    assert "SHA-256 mismatch" in report["experts"][0]["errors"][0]


def test_finite_extremes_accumulated_in_double(tiny, capsys, tmp_path):
    write_package(tmp_path, word=0x7F7F)
    code, report = invoke(tiny, capsys, tmp_path, "--max-l2", "1e42")
    assert code == 0
    assert report["experts"][0]["l2"] == pytest.approx(math.sqrt(360) * (2 - 2**-7) * 2**127)
    write_package(tmp_path, word=1)
    code, report = invoke(tiny, capsys, tmp_path)
    assert code == 0
    assert report["experts"][0]["l2"] == pytest.approx(math.sqrt(360) * 2**-133, abs=0)


def test_prior_report_and_conflicting_sources(tiny, capsys, tmp_path):
    path, info = write_package(tmp_path, receipt=None, flat=True)
    sidecar = path.with_suffix(".sha256")
    sidecar.write_text(f"{info['sha256']}  {path.name}\n", encoding="ascii")
    out = tmp_path / "verified.json"
    args = [str(tmp_path), "--experts", "0", "--out", str(out)]
    assert tiny.main(args) == 0
    original = out.read_bytes()
    assert tiny.main(args) == 2 and out.read_bytes() == original
    assert invoke(tiny, capsys, tmp_path, "--ledger", out)[0] == 0
    sidecar.write_text("0" * 64, encoding="ascii")
    rejected(tiny, capsys, tmp_path, "--ledger", out)
    sidecar.unlink()
    assert invoke(tiny, capsys, tmp_path, "--ledger", out)[0] == 0


def test_duplicate_locations_and_out_of_range_inventory(tiny, capsys, tmp_path):
    write_package(tmp_path)
    flat, _ = write_package(tmp_path, flat=True, receipt=None)
    rejected(tiny, capsys, tmp_path)
    flat.rename(tmp_path / "expert_32.safetensors")
    code, report = invoke(tiny, capsys, tmp_path, experts=None)
    assert code == 1 and "expert_32" in report["errors"][0]


def test_dangling_symlink_sidecar_fails_closed_and_base_dir_is_sanitized(
    tiny, capsys, tmp_path, monkeypatch
):
    path, _ = write_package(tmp_path, receipt=None, flat=True)
    ledger_out = tmp_path / "verified.json"
    sidecar = path.with_suffix(".sha256")
    raw_bytes = path.read_bytes()
    sidecar.write_text(f"{hashlib.sha256(raw_bytes).hexdigest()}  {path.name}\n", encoding="ascii")
    assert tiny.main([str(tmp_path), "--experts", "0", "--out", str(ledger_out)]) == 0
    sidecar.unlink()

    code, report = invoke(tiny, capsys, tmp_path, "--ledger", ledger_out)
    assert code == 0
    base = write_base(tmp_path, [0] * 60)
    code, base_report = invoke(tiny, capsys, tmp_path, "--ledger", ledger_out, "--base-dir", base)
    assert code == 0 and base_report["base_dir"] == base.name

    dangling_target = tmp_path / "nonexistent_target.sha256"
    symlink_created = True
    try:
        os.symlink(dangling_target, sidecar)
    except OSError:
        symlink_created = False

    if symlink_created:
        bad_report = rejected(tiny, capsys, tmp_path, "--ledger", ledger_out)
        assert "expected regular file: expert_0.sha256" in bad_report["experts"][0]["errors"][0]
        sidecar.unlink()
    else:
        orig_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: self == sidecar or orig_is_symlink(self),
        )
        bad_report = rejected(tiny, capsys, tmp_path, "--ledger", ledger_out)
        assert "expected regular file: expert_0.sha256" in bad_report["experts"][0]["errors"][0]
