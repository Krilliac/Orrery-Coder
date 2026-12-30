"""CPU-only regression tests for Orrery checkpoint & training resilience hardening (R1/R2/R4-R7)."""
from __future__ import annotations

import ast
import gc
import json
import sys
import textwrap
import traceback
import types
import weakref
import zipfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from orrery import average_checkpoints as averaging
from orrery import checkpointing
from orrery import eval_val_by_lang as eval_module
from orrery import merge_experts as merging

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fake_resume(monkeypatch, model, *, optimizer=None, loader=None, payload=None, tmp_path: Path):
    state = tmp_path / "state.bin"
    state.write_bytes(b"mock serialized state")
    monkeypatch.setattr(checkpointing, "compute_tokenizer_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "compute_file_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "_validate_manifest_tokenizer_consistency", lambda *_a: None)
    monkeypatch.setattr(checkpointing, "load_state_file", lambda *_a, **_k: payload)
    return lambda: checkpointing.load_training_state(
        state,
        model,
        optimizer=optimizer,
        loader=loader,
        tokenizer_dir=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        restore_rng=False,
        mmap=False,
    )


@pytest.mark.parametrize("missing", ["optimizer_state_dict", "loader_state_dict"])
def test_resume_preflight_rejects_missing_state_before_model_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    missing: str,
) -> None:
    model = torch.nn.Linear(2, 1)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    changed = {k: torch.zeros_like(v) for k, v in initial.items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    class Loader:
        def load_state_dict(self, _state):
            raise AssertionError("loader should not be touched")

    payload = {
        "format_version": 1,
        "step": 2,
        "tokens_seen": 4,
        "tokenizer_sha256": "same",
        "manifest_sha256": "same",
        "model_state_dict": changed,
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        "loader_state_dict": {"cursor": 2},
    }
    del payload[missing]
    load = _fake_resume(monkeypatch, model, optimizer=optimizer, loader=Loader(), payload=payload, tmp_path=tmp_path)
    with pytest.raises(ValueError, match=missing):
        load()
    for key, value in initial.items():
        assert torch.equal(model.state_dict()[key], value)


def _corrupt_zip_tensor_record(path: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("toy/data.pkl", b"pickle metadata")
        archive.writestr("toy/data/0", b"tensor bytes are here")
    raw = path.read_bytes()
    assert b"tensor bytes are here" in raw
    path.write_bytes(raw.replace(b"tensor bytes are here", b"tensor bytes are HERE", 1))


def test_full_zip_crc_detects_parseable_tensor_record_damage(tmp_path: Path) -> None:
    state = tmp_path / "toy.bin"
    _corrupt_zip_tensor_record(state)
    with zipfile.ZipFile(state) as archive:
        assert archive.read("toy/data.pkl") == b"pickle metadata"  # old shallow check passed
    assert checkpointing._state_zip_readable(state) is False


def test_load_rejects_corrupt_tensor_record_before_deserializing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = tmp_path / "toy.bin"
    _corrupt_zip_tensor_record(state)
    monkeypatch.setattr(checkpointing, "compute_tokenizer_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "compute_file_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "load_state_file", lambda *_a, **_k: pytest.fail("deserializer was called"))
    with pytest.raises(ValueError, match="CRC"):
        checkpointing.load_training_state(
            state,
            torch.nn.Linear(1, 1),
            tokenizer_dir=tmp_path,
            manifest_path=tmp_path / "manifest.json",
            mmap=False,
        )


def test_failed_checkpoint_replace_preserves_prior_state_and_cleans_temp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    destination = tmp_path / "state.bin"
    destination.write_bytes(b"old checkpoint")
    monkeypatch.setattr(checkpointing, "compute_tokenizer_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "compute_file_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "_validate_manifest_tokenizer_consistency", lambda *_a: None)
    monkeypatch.setattr(
        checkpointing.os,
        "replace",
        lambda *_a: (_ for _ in ()).throw(OSError("injected replace failure")),
    )
    with pytest.raises(OSError, match="injected replace failure"):
        checkpointing.save_training_state(
            destination,
            torch.nn.Linear(1, 1),
            None,
            1,
            2,
            None,
            tmp_path,
            tmp_path / "manifest.json",
            rng_state={},
        )
    assert destination.read_bytes() == b"old checkpoint"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.bin"]


def test_cpu_roundtrip_restores_step_tokens_and_loader_cursor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(checkpointing, "compute_tokenizer_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "compute_file_sha256", lambda _p: "same")
    monkeypatch.setattr(checkpointing, "_validate_manifest_tokenizer_consistency", lambda *_a: None)

    class Loader:
        def __init__(self, cursor: int):
            self.cursor = cursor

        def state_dict(self):
            return {"cursor": self.cursor}

        def load_state_dict(self, state):
            self.cursor = state["cursor"]

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loader = Loader(7)
    saved = {key: value.clone() for key, value in model.state_dict().items()}
    state = tmp_path / "state.bin"
    checkpointing.save_training_state(
        state,
        model,
        optimizer,
        3,
        40,
        loader,
        tmp_path,
        tmp_path / "manifest.json",
        rng_state={},
    )
    loader.cursor = 99
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    resumed = checkpointing.load_training_state(
        state,
        model,
        optimizer=optimizer,
        loader=loader,
        tokenizer_dir=tmp_path,
        manifest_path=tmp_path / "manifest.json",
        restore_rng=False,
        mmap=False,
    )
    assert (resumed["step"], resumed["tokens_seen"], loader.cursor) == (3, 40, 7)
    assert all(torch.equal(model.state_dict()[key], value) for key, value in saved.items())


def _input(root: Path, name: str, value: float) -> Path:
    directory = root / name
    directory.mkdir()
    save_file({"weight": torch.tensor([value])}, str(directory / "model.safetensors"), metadata={"format": "pt"})
    (directory / "config.json").write_text('{"model_type":"orrery"}', encoding="utf-8")
    (directory / "tokenizer.json").write_text("same", encoding="utf-8")
    return directory


def test_wsm_requires_tokens_unless_uniform_spacing_is_explicit(tmp_path: Path) -> None:
    inputs = [_input(tmp_path, "a", 1.0), _input(tmp_path, "b", 3.0)]
    out = tmp_path / "result"
    with pytest.raises(averaging.AverageError, match="WSM requires"):
        averaging.average_checkpoints(inputs, out, mode="wsm-linear")
    assert not out.exists()
    receipt = averaging.average_checkpoints(inputs, out, mode="wsm-linear", allow_uniform_spacing=True)
    assert receipt["token_source"] == "uniform_assumption"
    assert receipt["tokens"] is None
    assert json.loads((out / "average_receipt.json").read_text(encoding="utf-8")) == receipt


def test_wsm_receipt_records_effective_milestone_tokens(tmp_path: Path) -> None:
    inputs = [_input(tmp_path, "a", 1.0), _input(tmp_path, "b", 3.0)]
    for directory, token in zip(inputs, (0, 100), strict=True):
        (directory / "milestone.json").write_text(json.dumps({"committed_tokens": token}), encoding="utf-8")
    receipt = averaging.average_checkpoints(inputs, tmp_path / "result", mode="wsm-linear")
    assert receipt["tokens"] == [0.0, 100.0]
    assert receipt["token_source"] == "milestone"


def test_average_metadata_failure_never_publishes_partial_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    inputs = [_input(tmp_path, "a", 1.0), _input(tmp_path, "b", 3.0)]
    monkeypatch.setattr(
        averaging,
        "copy_remote_code",
        lambda _p: (_ for _ in ()).throw(OSError("injected metadata failure")),
    )
    out = tmp_path / "result"
    with pytest.raises(OSError, match="injected metadata failure"):
        averaging.average_checkpoints(inputs, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".orrery-average-*"))


def test_average_refuses_existing_output_without_changing_it(tmp_path: Path) -> None:
    inputs = [_input(tmp_path, "a", 1.0), _input(tmp_path, "b", 3.0)]
    out = tmp_path / "result"
    out.mkdir()
    (out / "average_receipt.json").write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        averaging.average_checkpoints(inputs, out)
    assert (out / "average_receipt.json").read_text(encoding="utf-8") == "old"


def test_merge_publish_refuses_even_empty_existing_destination(tmp_path: Path) -> None:
    pending = tmp_path / "pending"
    pending.mkdir()
    (pending / "model.safetensors").write_bytes(b"toy")
    out = tmp_path / "result"
    out.mkdir()
    with pytest.raises(FileExistsError):
        merging._publish_staged_merge(pending, out)
    assert (pending / "model.safetensors").read_bytes() == b"toy"
    assert list(out.iterdir()) == []


def test_merge_publish_rename_failure_leaves_unpublished_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pending = tmp_path / "pending"
    pending.mkdir()
    (pending / "model.safetensors").write_bytes(b"toy")
    out = tmp_path / "result"
    original_rename = Path.rename

    def fail_pending_rename(path: Path, target: Path):
        if path == pending:
            raise OSError("injected rename failure")
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_pending_rename)
    with pytest.raises(OSError, match="injected rename failure"):
        merging._publish_staged_merge(pending, out)
    assert pending.exists() and not out.exists()


def test_oom_cleanup_releases_live_frame_references_without_gpu() -> None:
    """Run train_lm's actual OOM cleanup branch with a fake CUDA interface and weak references."""
    source = (REPO_ROOT / "orrery" / "train_lm.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and "torch.OutOfMemoryError" in ast.unparse(node.test)
        and "in_sync_critical" in ast.unparse(node.test)
    ]
    assert len(branches) == 1
    branch = ast.unparse(branches[0])
    harness = (
        "def run():\n"
        "    class Marker: pass\n"
        "    class Optimizer:\n"
        "        def zero_grad(self, **kwargs): calls.append(('zero_grad', kwargs))\n"
        "    marker = Marker()\n"
        "    ref = weakref.ref(marker)\n"
        "    x = y = out = loss = sub_batch = forced = ce = ce_t = mtp_t = marker\n"
        "    pending_grads = [marker]\n"
        "    step_grads = [marker]\n"
        "    _active_clip_grads = [marker]\n"
        "    del marker\n"
        "    device = types.SimpleNamespace(type='cuda')\n"
        "    in_optimizer_step = in_sync_critical = False\n"
        "    micro_tracker = None\n"
        "    optimizer = Optimizer()\n"
        "    try:\n"
        "        raise FakeOOM('injected')\n"
        "    except BaseException as exc:\n"
        + textwrap.indent(branch, "        ")
        + "\n"
        "    return ref() is None\n"
    )

    class FakeOOM(Exception):
        pass

    calls = []
    fake_torch = types.SimpleNamespace(
        OutOfMemoryError=FakeOOM,
        cuda=types.SimpleNamespace(empty_cache=lambda: calls.append(("empty_cache", {}))),
    )
    namespace = {
        "FakeOOM": FakeOOM,
        "torch": fake_torch,
        "types": types,
        "weakref": weakref,
        "traceback": traceback,
        "gc": gc,
        "safe_print": lambda _message: None,
        "calls": calls,
    }
    exec(compile(harness, "<oom-harness>", "exec"), namespace)
    assert namespace["run"]() is True
    assert ("zero_grad", {"set_to_none": True}) in calls
    assert ("empty_cache", {}) in calls


def test_eval_average_caller_uses_absent_child_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    holder = tmp_path / "holder"
    holder.mkdir()
    monkeypatch.setattr(eval_module.tempfile, "mkdtemp", lambda **_kwargs: str(holder))
    monkeypatch.setattr(eval_module, "_remove_tree", lambda _path: None)
    fake_average_module = types.ModuleType("orrery.average_checkpoints")
    observed = []

    def fake_average(inputs, out, **kwargs):
        observed.append((inputs, Path(out), kwargs))
        assert not Path(out).exists()
        Path(out).mkdir()

    fake_average_module.average_checkpoints = fake_average
    monkeypatch.setitem(sys.modules, "orrery.average_checkpoints", fake_average_module)
    with eval_module._averaged_dir(["a", "b"], mode="wsm-linear", allow_uniform_spacing=True) as output:
        assert Path(output) == holder / "averaged"
    assert observed == [(["a", "b"], holder / "averaged", {"mode": "wsm-linear", "allow_uniform_spacing": True})]

