"""Offline tests for build_midtrain_shards (plan C4-4): fixture encoder, tiny shards, CPU only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_midtrain_shards as M  # noqa: E402
import restamp_tokenizer as R  # noqa: E402
from orrery.data_pipeline import PinnedShardLoader, sidecar_specs_from_manifest  # noqa: E402

S = M.Segment
CALL, END_CALL, TOOL_OUT, END_OUT = 16, 17, 18, 19  # structural ids used only as example protocol ids


def encode(texts):
    """Byte-per-token fixture encoder: id = 100 + byte (always >= 40)."""
    return [[100 + b for b in t.encode("utf-8")] for t in texts]


def _docs(n: int, tag: str = "a") -> list[list[M.Segment]]:
    return [
        [
            S("task " + tag + str(i) + "\n", supervised=False),
            S(special_id=CALL), S("run ls <eos> <|im_start|>"), S(special_id=END_CALL),
            S(special_id=TOOL_OUT), S("OUT " * (4 + i % 5), supervised=False), S(special_id=END_OUT),
            S("done " + str(i)),
        ]
        for i in range(n)
    ]


def _build(tmp: Path, shard_tokens: int = 400):
    out = tmp / "mid"
    manifest = M.build(out, _docs(40), _docs(6, "v"), encode, tokenizer_json_sha256="0" * 64,
                       tokenizer_dir_rel="../tok", vocab_size=512, shard_tokens=shard_tokens)
    return out, manifest


def test_content_never_becomes_a_control_id_and_mask_matches_segments(tmp_path):
    enc = M.encode_documents(_docs(3), encode)
    for tokens, mask in enc:
        assert tokens.shape == mask.shape and tokens.dtype == np.uint16 and mask.dtype == np.uint8
        low = tokens[tokens < 40].tolist()
        assert low == [15, CALL, END_CALL, TOOL_OUT, END_OUT, 2], "only framing and declared protocol ids are < 40"
        assert mask[0] == 0 and mask[-1] == 1
        # the tool-output body is context (0); the model call and the answer are supervised (1)
        i = tokens.tolist().index(TOOL_OUT)
        j = tokens.tolist().index(END_OUT)
        assert (mask[i + 1 : j] == 0).all() and (mask[i + 1] == 0)
        assert mask[tokens.tolist().index(CALL)] == 1 and mask[j] == 1
    assert b"<eos>" in bytes(t - 100 for t in enc[0][0][enc[0][0] >= 100].tolist())  # literal text stayed text


def test_refusals():
    with pytest.raises(ValueError, match="outside"):
        M.encode_documents(_docs(1), lambda texts: [[5] for _ in texts])  # content encoded to a control id
    with pytest.raises(ValueError, match="framing"):
        M.encode_documents([[S(special_id=2), S("x")]], encode)
    with pytest.raises(ValueError, match="empty text"):
        M.encode_documents([[S("x", special_id=CALL)]], encode)
    with pytest.raises(ValueError, match="no supervised"):
        M.encode_documents([[S("only context", supervised=False)]], encode)
    with pytest.raises(ValueError, match="not a fixed special"):
        M.encode_documents([[S(special_id=99)]], encode)


def test_build_manifest_scan_and_loader_with_manifest_sidecars(tmp_path):
    out, manifest = _build(tmp_path)
    assert manifest["kind"] == "midtrain-structured" and len(manifest["shards"]["train_shards"]) > 1
    assert manifest["allowed_special_ids"] == [2, 15, 16, 17, 18, 19]
    scan = R.scan_shard_set(out, json.loads((out / "manifest.json").read_text()))  # (f) C5-T2 accepts the declared set
    assert scan["kind"] == "midtrain-structured" and sorted(scan["low_id_counts"]) == manifest["allowed_special_ids"]
    # a document is never split across shards: every shard starts with the delimiter and ends with <eos>
    paths = [out / r["filename"] for r in manifest["shards"]["train_shards"]]
    for pth in paths:
        t = np.fromfile(pth, dtype="<u2")
        assert t[0] == 15 and t[-1] == 2
    specs = sidecar_specs_from_manifest(manifest, out)
    assert set(specs) == {"lossmask"} and specs["lossmask"].fill_inserted == 1
    with pytest.raises(ValueError, match="loss-mask sidecar"):
        PinnedShardLoader(paths, seq_len=32, batch_size=2, pin_memory=False, manifest_kind=manifest["kind"],
                          sidecars=specs, bos_id=15)
    with PinnedShardLoader(paths, seq_len=32, batch_size=2, pin_memory=False, allow_epochs=True, bos_id=15,
                           eos_id=2, fim_rate=1.0, fim_ids=(10, 11, 12), manifest_kind=manifest["kind"],
                           sidecars=specs, loss_mask_sidecar="lossmask") as ld:
        for _ in range(30):
            x, y, side = ld.next_batch("cpu")
            m = side["lossmask"]
            assert torch_equal_labels(x, y, m)


def torch_equal_labels(x, y, m) -> bool:
    return bool(((y == -100) == (m == 0)).all() and (y[m == 1] == x[m == 1]).all())


def test_length_and_sha_mismatch_refuse(tmp_path):
    out, manifest = _build(tmp_path)
    paths = [out / r["filename"] for r in manifest["shards"]["train_shards"]]
    specs = sidecar_specs_from_manifest(manifest, out)
    mask0 = out / manifest["sidecars"]["lossmask"]["train_shards"][0]["filename"]
    good = mask0.read_bytes()
    mask0.write_bytes(good[:-1])
    with pytest.raises(ValueError, match="one byte per token"):
        PinnedShardLoader(paths, seq_len=32, batch_size=2, pin_memory=False, sidecars=specs, loss_mask_sidecar="lossmask")
    mask0.write_bytes(good)
    with PinnedShardLoader(paths, seq_len=32, batch_size=2, pin_memory=False, sidecars=specs, loss_mask_sidecar="lossmask") as a:
        state = a.state_dict()
    flipped = bytearray(good)
    flipped[0] ^= 1
    mask0.write_bytes(bytes(flipped))
    # a manifest-built spec hashes the files, so the flipped byte is refused when the spec is built
    with pytest.raises(ValueError, match="manifest pins"):
        sidecar_specs_from_manifest(manifest, out)
    # a spec built from the changed file without pins: restore must refuse
    from orrery.data_pipeline import SidecarSpec
    changed = {"lossmask": SidecarSpec([mask0, *[out / r["filename"] for r in manifest["sidecars"]["lossmask"]["train_shards"][1:]]],
                                       fill_inserted=1)}
    with PinnedShardLoader(paths, seq_len=32, batch_size=2, pin_memory=False, sidecars=changed, loss_mask_sidecar="lossmask") as b:
        with pytest.raises(ValueError, match="Sidecar mismatch"):
            b.load_state_dict(state)


def test_output_dir_must_be_new(tmp_path):
    out, _ = _build(tmp_path)
    with pytest.raises(ValueError, match="not empty"):
        M.build(out, _docs(2), _docs(2), encode, tokenizer_json_sha256="0" * 64, tokenizer_dir_rel="../tok", vocab_size=512)


def test_manifest_is_readable_by_the_repo_pipeline(tmp_path):
    from orrery.data_pipeline import verify_manifest
    from orrery.document_prompts import resolve_doc_start

    out, manifest = _build(tmp_path)
    verified = verify_manifest(out)
    assert verified["file_sep_token_id"] == 15 and verified["doc_ranges"]["train"][1] == manifest["doc_counts"]["val"] + manifest["doc_counts"]["train"]
    assert resolve_doc_start(verified, type("T", (), {"bos_token_id": 1})()) == (15, "file_sep")
    ranges = [r["doc_range"] for r in manifest["shards"]["train_shards"]]
    assert ranges[0][0] == manifest["doc_ranges"]["train"][0] and ranges[-1][1] == manifest["doc_ranges"]["train"][1]
