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

def _val_fixture(tmp_path):
    import torch

    out = tmp_path / "masked-val"
    docs = [[S("context", supervised=False), S("answer", supervised=True)]]
    manifest = M.build(out, docs, docs, encode, tokenizer_json_sha256="0" * 64,
                       tokenizer_dir_rel="../tok", vocab_size=512)
    # Exercise the actual persisted manifest rather than a synthetic schema.
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    tokens, _ = M.encode_documents(docs, encode)[0]
    return out, manifest, [torch.tensor(tokens.astype(np.int64))[None]]

def test_factory_manifest_val_mask_and_legacy_v2(tmp_path):
    import copy
    import torch
    from orrery.train_lm import load_val_loss_masks, masked_val_contract

    out, manifest, batches = _val_fixture(tmp_path)
    assert manifest["sidecars"]["lossmask"]["dtype"] == "uint8"
    expected = torch.tensor([[False] * 8 + [True] * 7])
    explicit = load_val_loss_masks(out, manifest, "lossmask", batches)
    assert torch.equal(explicit[0], expected)
    legacy = copy.deepcopy(manifest)
    del legacy["sidecars"]["lossmask"]["dtype"]
    before = copy.deepcopy(legacy)
    implicit = load_val_loss_masks(out, legacy, "lossmask", batches)
    assert torch.equal(implicit[0], expected)
    assert legacy == before  # no in-place rewriting of historical manifests
    assert masked_val_contract(batches, explicit) == masked_val_contract(batches, implicit)


@pytest.mark.parametrize("dtype", [None, "int8", "uint16", "", 8])
def test_factory_validation_rejects_explicit_incorrect_dtype(tmp_path, dtype):
    from orrery.train_lm import load_val_loss_masks

    out, manifest, batches = _val_fixture(tmp_path)
    manifest["sidecars"]["lossmask"]["dtype"] = dtype
    with pytest.raises(ValueError, match="must be uint8"):
        load_val_loss_masks(out, manifest, "lossmask", batches)


@pytest.mark.parametrize("key,value", [
    ("format_version", 3), ("format_version", 2.0),
    ("format", "unknown"), ("kind", "pretrain"),
    ("semantics", "one byte per token"), ("fill_inserted", 0),
    ("fill_pad", 1), ("fill_pad", False),
])
def test_factory_validation_rejects_ambiguous_missing_dtype(tmp_path, key, value):
    from orrery.train_lm import load_val_loss_masks

    out, manifest, batches = _val_fixture(tmp_path)
    side = manifest["sidecars"]["lossmask"]
    del side["dtype"]
    target = side if key in side else manifest
    target[key] = value
    with pytest.raises(ValueError, match="must be uint8"):
        load_val_loss_masks(out, manifest, "lossmask", batches)


def test_legacy_missing_dtype_still_checks_full_mask_and_token_alignment(tmp_path):
    import hashlib
    from orrery.train_lm import load_val_loss_masks

    out, manifest, batches = _val_fixture(tmp_path)
    side = manifest["sidecars"]["lossmask"]
    del side["dtype"]
    mask_spec = side["val"]
    path = out / mask_spec["filename"]
    raw = path.read_bytes()
    prefix = [batches[0][:, :-1]]  # deliberately leave the final eos flag unused
    assert load_val_loss_masks(out, manifest, "lossmask", prefix)
    wrong = raw[:-1] + bytes([2])
    path.write_bytes(wrong)
    mask_spec["sha256"] = hashlib.sha256(wrong).hexdigest()
    with pytest.raises(ValueError, match="not binary"):
        load_val_loss_masks(out, manifest, "lossmask", prefix)
    path.write_bytes(raw[:-1] + bytes([0]))
    mask_spec["sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="hash or prefix mismatch"):
        load_val_loss_masks(out, manifest, "lossmask", prefix)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="byte count mismatch"):
        load_val_loss_masks(out, manifest, "lossmask", prefix)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="not aligned"):
        load_val_loss_masks(out, manifest, "lossmask", [batches[0].flip(1)])


def test_missing_val_mask_is_not_reported_as_a_redirect(tmp_path):
    from orrery.train_lm import load_val_loss_masks

    out, manifest, batches = _val_fixture(tmp_path)
    mask_path = out / manifest["sidecars"]["lossmask"]["val"]["filename"]
    mask_path.unlink()
    with pytest.raises(ValueError, match="Missing validation shard"):
        load_val_loss_masks(out, manifest, "lossmask", batches)


def test_redirected_val_mask_is_refused(tmp_path):
    from orrery.train_lm import load_val_loss_masks

    out, manifest, batches = _val_fixture(tmp_path)
    mask_path = out / manifest["sidecars"]["lossmask"]["val"]["filename"]
    outside = tmp_path / "outside.lossmask.bin"
    outside.write_bytes(mask_path.read_bytes())
    mask_path.unlink()
    mask_path.symlink_to(outside)
    with pytest.raises(ValueError, match="redirected"):
        load_val_loss_masks(out, manifest, "lossmask", batches)


def test_zero_target_prefix_fails_closed_without_extending_the_slice(tmp_path):
    import torch
    from orrery.train_lm import load_val_loss_masks

    out, manifest, batches = _val_fixture(tmp_path)
    # First 8 tokens are unsupervised context; the answer starts later in the same shard.
    prefix = [batches[0][:, :8]]
    with pytest.raises(ValueError, match="loaded validation prefix"):
        load_val_loss_masks(out, manifest, "lossmask", prefix)
    # The full shard still has eligible targets; the loader must not silently widen the slice.
    assert load_val_loss_masks(out, manifest, "lossmask", batches)


def test_fully_unsupervised_val_shard_fails_closed(tmp_path):
    import hashlib
    import torch
    from orrery.train_lm import load_val_loss_masks

    out, manifest, batches = _val_fixture(tmp_path)
    mask_spec = manifest["sidecars"]["lossmask"]["val"]
    path = out / mask_spec["filename"]
    zeros = bytes(mask_spec["num_bytes"])
    path.write_bytes(zeros)
    mask_spec["sha256"] = hashlib.sha256(zeros).hexdigest()
    with pytest.raises(ValueError, match="held-out shard"):
        load_val_loss_masks(out, manifest, "lossmask", batches)
