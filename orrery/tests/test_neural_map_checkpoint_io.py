"""Small torch.save fixtures for the Neural Cathedral's bounded checkpoint reader."""
from __future__ import annotations

import importlib.util
from contextlib import contextmanager
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor


APP = Path(__file__).resolve().parents[2] / "orrery-zero" / "ops" / "neural_map"


@pytest.fixture(scope="module")
def checkpoint_io():
    source = APP / "checkpoint_io.py"
    spec = importlib.util.spec_from_file_location("test_neural_map_checkpoint_reader", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def saved(tmp_path):
    base = torch.arange(30, dtype=torch.float32).reshape(5, 6)
    payload = {
        "step": 42,
        "model_state_dict": {
            "matrix": base,
            "tied": base,
            "transpose": base.t(),
            "offset_slice": base[1:4, 1:6:2],
            "expanded": base[1:2, :].expand(4, 6),
            "bf16": (base / 8).to(torch.bfloat16),
            "scalar": torch.tensor(0.75),
            "empty": torch.empty((0, 3), dtype=torch.float32),
            "indices": torch.arange(7, dtype=torch.int64),
        },
        "extra": {"nested": {"name": "fixture", "enabled": True}, "counts": [2, 5]},
        "optimizer": {"unused": torch.arange(4096, dtype=torch.float32)},
    }
    path = tmp_path / "fixture.pt"
    torch.save(payload, path)
    return path, payload


def test_bounded_open_loads_only_fake_metadata_and_preserves_structure(checkpoint_io, saved, monkeypatch):
    path, expected = saved
    actual_load = torch.load
    calls = []

    def load(source, *args, **kw):
        calls.append((source, kw.copy()))
        assert hasattr(source, "read"), "bounded metadata must load from an already opened file"
        assert not kw.get("mmap", False), "a full checkpoint mapping recreates Windows commit pressure"
        assert kw.get("weights_only") is True
        return actual_load(source, *args, **kw)

    monkeypatch.setattr(torch, "load", load)
    with checkpoint_io.open_state(path, bounded=True) as (state, materialize):
        assert state["step"] == expected["step"]
        assert state["extra"] == expected["extra"]
        assert len(calls) == 1
        assert all(isinstance(t, FakeTensor) for t in state["model_state_dict"].values())
        assert isinstance(state["optimizer"]["unused"], FakeTensor)
        tiny = materialize(state["model_state_dict"]["scalar"])
        assert not isinstance(tiny, FakeTensor)
        torch.testing.assert_close(tiny, expected["model_state_dict"]["scalar"], rtol=0, atol=0)
        assert isinstance(state["optimizer"]["unused"], FakeTensor), "unused optimizer values stay unallocated"


@pytest.mark.parametrize("name", [
    "matrix", "tied", "transpose", "offset_slice", "expanded", "bf16", "scalar", "empty", "indices",
])
def test_bounded_values_equal_torch_load_for_views_and_dtypes(checkpoint_io, saved, name):
    path, expected = saved
    with checkpoint_io.open_state(path, bounded=True) as (state, materialize):
        value = materialize(state["model_state_dict"][name])
        assert value.device.type == "cpu"
        assert not isinstance(value, FakeTensor)
        assert value.dtype == expected["model_state_dict"][name].dtype
        assert value.shape == expected["model_state_dict"][name].shape
        torch.testing.assert_close(value, expected["model_state_dict"][name], rtol=0, atol=0)
    torch.testing.assert_close(value, expected["model_state_dict"][name], rtol=0, atol=0)


def test_materialized_aliases_are_owned_and_do_not_write_checkpoint(checkpoint_io, saved):
    path, expected = saved
    original = path.read_bytes()
    with checkpoint_io.open_state(path, bounded=True) as (state, materialize):
        first = materialize(state["model_state_dict"]["matrix"])
        second = materialize(state["model_state_dict"]["tied"])
        assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
        first.fill_(-9)
        torch.testing.assert_close(second, expected["model_state_dict"]["tied"], rtol=0, atol=0)
    assert path.read_bytes() == original
    torch.testing.assert_close(second, expected["model_state_dict"]["tied"], rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        materialize(state["model_state_dict"]["matrix"])
    path.unlink()
    assert not path.exists(), "the context must release its checkpoint handle"


def test_exception_inside_context_releases_handle(checkpoint_io, saved):
    path, _ = saved
    with pytest.raises(LookupError, match="fixture failure"):
        with checkpoint_io.open_state(path, bounded=True):
            raise LookupError("fixture failure")
    path.unlink()
    assert not path.exists()


def test_non_tensor_materialization_refused(checkpoint_io, saved):
    path, _ = saved
    with checkpoint_io.open_state(path, bounded=True) as (_, materialize):
        with pytest.raises(TypeError):
            materialize({"shape": [1]})


def test_nested_readers_keep_independent_file_lifetimes(checkpoint_io, saved):
    path, expected = saved
    with checkpoint_io.open_state(path, bounded=True) as (outer, read_outer):
        with checkpoint_io.open_state(path, bounded=True) as (inner, read_inner):
            torch.testing.assert_close(
                read_inner(inner["model_state_dict"]["bf16"]),
                expected["model_state_dict"]["bf16"], rtol=0, atol=0,
            )
        torch.testing.assert_close(
            read_outer(outer["model_state_dict"]["matrix"]),
            expected["model_state_dict"]["matrix"], rtol=0, atol=0,
        )


def test_changed_file_size_is_refused_after_metadata_load(checkpoint_io, saved):
    path, _ = saved
    with checkpoint_io.open_state(path, bounded=True) as (state, materialize):
        with path.open("ab") as change:
            change.write(b"changed-after-metadata")
        with pytest.raises(checkpoint_io.CheckpointFormatError):
            materialize(state["model_state_dict"]["matrix"])


def test_explicit_normal_mode_keeps_existing_mmap_contract(checkpoint_io, saved, monkeypatch):
    path, expected = saved
    actual_load = torch.load
    calls = []

    def load(source, *args, **kw):
        calls.append(kw.copy())
        return actual_load(source, *args, **kw)

    monkeypatch.setattr(torch, "load", load)
    with checkpoint_io.open_state(path, bounded=False) as (state, materialize):
        assert calls and calls[0].get("mmap") is True and calls[0].get("weights_only") is True
        value = state["model_state_dict"]["matrix"]
        assert not isinstance(value, FakeTensor)
        assert materialize(value) is value
        torch.testing.assert_close(value, expected["model_state_dict"]["matrix"], rtol=0, atol=0)


def test_opposite_archive_byteorder_is_refused(checkpoint_io, saved, tmp_path):
    path, _ = saved
    changed = tmp_path / "other-endian.pt"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(changed, "w", compression=zipfile.ZIP_STORED) as dst:
        for info in src.infolist():
            content = src.read(info)
            if info.filename.endswith("/byteorder"):
                content = ("big" if sys.byteorder == "little" else "little").encode("ascii")
            dst.writestr(info.filename, content)
    with pytest.raises(checkpoint_io.CheckpointFormatError):
        with checkpoint_io.open_state(changed, bounded=True) as (state, materialize):
            materialize(state["model_state_dict"]["matrix"])


def test_bad_storage_offset_cannot_read_another_zip_member(checkpoint_io, saved):
    path, _ = saved
    with checkpoint_io.open_state(path, bounded=True) as (state, materialize):
        value = state["model_state_dict"]["matrix"]
        value.untyped_storage()._checkpoint_offset = path.stat().st_size - 1
        with pytest.raises(checkpoint_io.CheckpointFormatError):
            materialize(value)


def test_extractor_reader_materializes_values_and_releases_metadata(checkpoint_io, saved, monkeypatch):
    spec = importlib.util.spec_from_file_location("bounded_extractor_integration", APP / "extractor.py")
    extractor = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = extractor
    spec.loader.exec_module(extractor)
    path, expected = saved
    reads = []

    @contextmanager
    def bounded(path):
        with checkpoint_io.open_state(path, bounded=True) as (state, materialize):
            def tracked(tensor):
                reads.append(tuple(tensor.shape))
                return materialize(tensor)
            yield state, tracked

    monkeypatch.setattr(extractor, "open_state", bounded)
    with extractor.CheckpointReader(path) as reader:
        assert reader.meta["step"] == expected["step"]
        assert reader.keys() == set(expected["model_state_dict"])
        assert reads == []
        value = reader.get("bf16")
        torch.testing.assert_close(value, expected["model_state_dict"]["bf16"].float(), rtol=0, atol=0)
        assert reads == [tuple(expected["model_state_dict"]["bf16"].shape)]
    assert reader.meta == {}
    assert reader._ckpt is reader._msd is reader._state_ctx is reader._materialize is None
    torch.testing.assert_close(value, expected["model_state_dict"]["bf16"].float(), rtol=0, atol=0)


def test_overlay_consistency_matches_standard_checkpoint_and_reads_only_gains(checkpoint_io, tmp_path):
    spec = importlib.util.spec_from_file_location("bounded_overlay_integration", APP / "overlays.py")
    overlays = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = overlays
    spec.loader.exec_module(overlays)
    gains = {
        "model.norm.weight": torch.tensor([1.0, 1.5]),
        "model.trunk.0.attn_norm.weight": torch.tensor([0.5, 1.0]),
        "model.trunk.0.ffn_norm.weight": torch.tensor([0.25, 0.5]),
        "model.trunk.0.mixer.value_lam": torch.tensor(0.75),
    }
    state = {"model_state_dict": gains, "optimizer": {"unused": torch.arange(4096.0)}}
    path = tmp_path / "overlay.pt"
    torch.save(state, path)
    snap = {
        "global_stats": {"final_norm_mean": float(gains["model.norm.weight"].mean())},
        "layers": [{
            "layer": 0,
            "attn_norm_mean": float(gains["model.trunk.0.attn_norm.weight"].mean()),
            "ffn_norm_mean": float(gains["model.trunk.0.ffn_norm.weight"].mean()),
            "value_lam": float(gains["model.trunk.0.mixer.value_lam"]),
        }],
    }
    expected = overlays.state_consistency(state, snap)
    with checkpoint_io.open_state(path, bounded=True) as (metadata, materialize):
        reads = []

        def tracked(tensor):
            reads.append(tensor.numel())
            return materialize(tensor)

        assert overlays.state_consistency(metadata, snap, materialize=tracked) == expected
        assert reads == [2, 2, 2, 1]
        assert isinstance(metadata["optimizer"]["unused"], FakeTensor)
    assert expected == {"compared": 4, "max_abs_diff": 0.0, "consistent": True}
