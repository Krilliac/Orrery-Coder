"""Offline unit tests for Orrery v3/Zero `push_to_hf.py` and `hf_pro_stream.py`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from orrery import hf_pro_stream, push_to_hf
from orrery.release_hygiene import CANONICAL_AUTO_MAP


def _write_minimal_model_release(
    rel_dir: Path,
    *,
    config: dict | None = None,
    tags: list[str] | None = None,
    extras: tuple[str, ...] = (),
) -> Path:
    rel_dir.mkdir(parents=True, exist_ok=True)
    cfg = config if config is not None else {
        "num_experts": 1,
        "trunk_layer_types": ["gqa"],
        "auto_map": dict(CANONICAL_AUTO_MAP),
    }
    if "auto_map" not in cfg:
        cfg = {**cfg, "auto_map": dict(CANONICAL_AUTO_MAP)}
    (rel_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for fname in ("configuration_orrery.py", "modeling_orrery.py", "tokenizer.json", "model.safetensors"):
        (rel_dir / fname).write_text("stub", encoding="utf-8")
    for extra in extras:
        (rel_dir / extra).write_text("stub", encoding="utf-8")
    card_tags = tags if tags is not None else ["orrery", "custom_code"]
    tag_yaml = "\n".join(f"- {t}" for t in card_tags)
    (rel_dir / "README.md").write_text(f"---\nlicense: mit\ntags:\n{tag_yaml}\n---\n# Model\n", encoding="utf-8")
    return rel_dir


def _write_valid_gguf(path: Path, *, tensor_name: str = "blk.0.attn_q.weight") -> Path:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 1, 1)  # version=3, n_tensors=1, n_kv=1
    # 1 string KV: general.architecture = "qwen3"
    buf += pack_str("general.architecture")
    buf += struct.pack("<I", 8)  # string type
    buf += pack_str("qwen3")
    # 1 tensor header: 1D F32 len 4 at offset 0
    buf += pack_str(tensor_name)
    buf += struct.pack("<I", 1)
    buf += struct.pack("<Q", 4)
    buf += struct.pack("<IQ", 0, 0)
    while len(buf) % 32 != 0:
        buf.append(0)
    buf += b"\x00" * 16
    path.write_bytes(bytes(buf))
    return path


def _write_oci_parquet(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    return path


def _make_factory_fixture(
    tmp_path: Path,
    *,
    blocked_hits: int = 0,
    separate_factory_dir: bool = False,
) -> tuple[Path, Path, Path]:
    if separate_factory_dir:
        data_dir = tmp_path / "orrery-zero" / "data"
        factory_dir = tmp_path / "orrery-zero" / "factory"
    else:
        data_dir = tmp_path / "dataset"
        factory_dir = data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    factory_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl = data_dir / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({"id": "ws-1", "messages": [{"role": "user", "content": "fix"}], "response": "ok"}) + "\n",
        encoding="utf-8",
    )
    proof_path = factory_dir / "DECONTAMINATION-PROOF-ZERO.json"
    proof_path.write_text(
        json.dumps(
            {
                "schema": "orrery-zero-decontamination-proof-v1",
                "eval_sources_checked_count": 36,
                "blocked_entry_points_count": 2600,
                "blocked_ast_hashes_count": 6900,
                "blocked_15grams_count": 33000,
                "blocked_hits": blocked_hits,
                "files": {"train.jsonl": {"rows": 1, "blocked_hits": blocked_hits}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest_path = factory_dir / "FACTORY-MANIFEST.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "orrery-zero-factory-v1",
                "total_workspaces": 2500,
                "train_rows": 15000,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return data_dir, proof_path, manifest_path


# --------------------------------------------------------------------------------------
# 1. push_to_hf allowlist, sibling checks, v3 feature tags, GGUF, and dataset mode
# --------------------------------------------------------------------------------------


def test_push_to_hf_retains_delta_v3_zero_allowlisted_files(tmp_path, monkeypatch):
    import huggingface_hub

    rel = _write_minimal_model_release(
        tmp_path / "v3_rel",
        config={
            "num_experts": 1,
            "trunk_layer_types": ["deltanet", "gqa"],
            "use_delta_head": True,
            "use_span_delta": True,
            "use_boundary_deliberation": True,
            "use_line_critic": True,
            "use_key_ridge_vault": True,
        },
        tags=[
            "orrery",
            "gated-deltanet",
            "orrery-v3",
            "span-delta",
            "boundary-deliberation",
            "line-critic",
            "key-ridge-vault",
            "custom_code",
        ],
        extras=(
            "delta_core.py",
            "v3_core.py",
            "fused_deltanet.py",
            "fused_deltanet_hip.py",
            "LICENSE",
            "episodic_vault.pt",
        ),
    )
    # Stray files that must never be uploaded
    (rel / ".env").write_text("HF_TOKEN=should_not_upload", encoding="utf-8")
    (rel / "optimizer.pt").write_bytes(b"opt")

    captured: dict = {}

    class FakeApi:
        def create_repo(self, **kw):
            captured["create_repo"] = kw

        def create_commit(self, repo_id, operations, **kw):
            captured["repo_id"] = repo_id
            captured["repo_type"] = kw.get("repo_type")
            captured["ops"] = sorted(op.path_in_repo for op in operations)
            return type("Commit", (), {"commit_url": "https://huggingface.co/u/v3/commit/1"})()

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    push_to_hf.main(["--dir", str(rel), "--repo-id", "u/orrery-v3", "--private"])

    assert captured["create_repo"]["private"] is True
    assert captured["repo_type"] == "model"
    for required_extra in (
        "delta_core.py",
        "v3_core.py",
        "fused_deltanet.py",
        "fused_deltanet_hip.py",
        "LICENSE",
        "episodic_vault.pt",
    ):
        assert required_extra in captured["ops"]
    assert ".env" not in captured["ops"]
    assert "optimizer.pt" not in captured["ops"]


def test_push_to_hf_enforces_required_pillar_siblings(tmp_path):
    # Delta pillar requires delta_core.py
    delta_rel = _write_minimal_model_release(
        tmp_path / "delta_missing",
        config={"num_experts": 1, "trunk_layer_types": ["gqa"], "use_adaptive_loop": True},
    )
    with pytest.raises(FileNotFoundError, match="delta_core.py"):
        push_to_hf.main(["--dir", str(delta_rel), "--repo-id", "u/d", "--dry-run"])

    (delta_rel / "delta_core.py").write_text("stub", encoding="utf-8")
    push_to_hf.main(["--dir", str(delta_rel), "--repo-id", "u/d", "--dry-run"])

    # v3 pillar requires both v3_core.py and delta_core.py
    v3_rel = _write_minimal_model_release(
        tmp_path / "v3_missing",
        config={"num_experts": 1, "trunk_layer_types": ["deltanet", "gqa"], "use_span_delta": True},
        tags=["orrery", "gated-deltanet", "orrery-v3", "span-delta", "custom_code"],
        extras=("delta_core.py",),
    )
    with pytest.raises(FileNotFoundError, match="v3_core.py"):
        push_to_hf.main(["--dir", str(v3_rel), "--repo-id", "u/v3", "--dry-run"])

    (v3_rel / "v3_core.py").write_text("stub", encoding="utf-8")
    (v3_rel / "delta_core.py").unlink()
    with pytest.raises(FileNotFoundError, match="delta_core.py"):
        push_to_hf.main(["--dir", str(v3_rel), "--repo-id", "u/v3", "--dry-run"])

    (v3_rel / "delta_core.py").write_text("stub", encoding="utf-8")
    # deltanet works even if optional fused_deltanet*.py are absent, and includes them when present
    push_to_hf.main(["--dir", str(v3_rel), "--repo-id", "u/v3", "--dry-run"])
    (v3_rel / "fused_deltanet.py").write_text("stub", encoding="utf-8")
    (v3_rel / "fused_deltanet_hip.py").write_text("stub", encoding="utf-8")
    files = push_to_hf.release_upload_files(v3_rel)
    assert "fused_deltanet.py" in files and "fused_deltanet_hip.py" in files


def test_card_feature_tags_v3_and_overclaim_rejection(tmp_path):
    base_cfg = {"use_engram": True, "num_experts": 5, "trunk_layer_types": ["deltanet", "gqa"]}
    assert set(push_to_hf.card_feature_tags(base_cfg, optimizer="muon", sparseloco=True)) == {
        "muon",
        "flexolmo",
        "engram",
        "gated-deltanet",
        "sparseloco",
    }

    # Delta pillars alone do not emit v3 tags
    delta_only = {"use_delta_head": True, "use_adaptive_loop": True, "trunk_layer_types": ["gqa"]}
    assert push_to_hf.card_feature_tags(delta_only, optimizer="adamw", sparseloco=False) == []

    # Explicit v3 booleans emit only their matching tags + orrery-v3
    partial_v3 = {"use_span_delta": True, "use_line_critic": True, "trunk_layer_types": ["deltanet"]}
    assert push_to_hf.card_feature_tags(partial_v3, optimizer="adamw", sparseloco=False) == [
        "gated-deltanet",
        "orrery-v3",
        "span-delta",
        "line-critic",
    ]

    rel = _write_minimal_model_release(
        tmp_path / "card_check",
        config={"use_span_delta": True, "use_line_critic": False, "trunk_layer_types": ["gqa"]},
        tags=["orrery", "orrery-v3", "span-delta", "line-critic"],
    )
    with pytest.raises(ValueError, match="line-critic"):
        push_to_hf.check_model_card(rel)

    rel_plain = _write_minimal_model_release(
        tmp_path / "card_plain",
        config={"trunk_layer_types": ["gqa"]},
        tags=["orrery", "orrery-v3"],
    )
    with pytest.raises(ValueError, match="orrery-v3"):
        push_to_hf.check_model_card(rel_plain)


def test_push_to_hf_include_gguf_verification_and_commit(tmp_path, monkeypatch):
    import huggingface_hub

    rel = _write_minimal_model_release(tmp_path / "rel_gguf")
    # Stray gguf inside release dir is NOT uploaded unless --include-gguf is passed
    stray_gguf = _write_valid_gguf(rel / "unrequested.gguf")
    ext_gguf = _write_valid_gguf(tmp_path / "orrery-zero-q8.gguf")

    bad_magic = tmp_path / "corrupt.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="Invalid GGUF magic"):
        push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", "--include-gguf", str(bad_magic), "--dry-run"])

    bad_ext = tmp_path / "not_gguf.bin"
    bad_ext.write_bytes(b"GGUF" + b"\x00" * 32)
    with pytest.raises(ValueError, match=".gguf"):
        push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", "--include-gguf", str(bad_ext), "--dry-run"])

    seen: dict = {}

    class FakeApi:
        def create_repo(self, **kw):
            pass

        def create_commit(self, repo_id, operations, **kw):
            seen["ops"] = {op.path_in_repo: str(op.path_or_fileobj) for op in operations}
            return "ok"

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", "--include-gguf", str(ext_gguf)])

    assert "orrery-zero-q8.gguf" in seen["ops"]
    assert stray_gguf.name not in seen["ops"]


def test_push_to_hf_dataset_mode_dry_run_and_validation(tmp_path):
    data_dir, proof_path, manifest_path = _make_factory_fixture(tmp_path, blocked_hits=0, separate_factory_dir=True)
    res = push_to_hf.main(
        [
            "--dir",
            str(data_dir),
            "--repo-id",
            "user/orrery-zero-data",
            "--repo-type",
            "dataset",
            "--dry-run",
        ]
    )
    assert res["dry_run"] is True
    assert res["private"] is True
    assert res["blocked_hits"] == 0
    assert "train.jsonl" in res["files"]
    assert "README.md" in res["files"]
    assert "DECONTAMINATION-PROOF-ZERO.json" in res["files"]
    assert "FACTORY-MANIFEST.json" in res["files"]

    with pytest.raises(ValueError, match="--include-gguf"):
        push_to_hf.main(
            [
                "--dir",
                str(data_dir),
                "--repo-id",
                "user/orrery-zero-data",
                "--repo-type",
                "dataset",
                "--include-gguf",
                str(_write_valid_gguf(tmp_path / "x.gguf")),
                "--dry-run",
            ]
        )


# --------------------------------------------------------------------------------------
# 2. probe_hf_pro_status
# --------------------------------------------------------------------------------------


def test_probe_hf_pro_status_unauthenticated_and_secret_redaction(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(hf_constants, "HF_TOKEN_PATH", str(tmp_path / "missing_token"))
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    status = hf_pro_stream.probe_hf_pro_status()
    assert status["authenticated"] is False
    assert status["is_pro"] is False
    assert status["token_present"] is False
    assert status["token_source"] == "none"
    assert status["account"] is None
    assert isinstance(status["hf_xet_available"], bool)
    assert status["next_steps"]
    assert "HF_TOKEN" in status["guidance"]

    # Secret token must never appear in return payload even on error
    secret = "hf_SuperSecretTokenValue12345"

    class BrokenApi:
        def __init__(self, token=None):
            pass

        def whoami(self):
            raise RuntimeError(f"401 Unauthorized for token {secret}")

    monkeypatch.setattr(huggingface_hub, "HfApi", BrokenApi)
    err_status = hf_pro_stream.probe_hf_pro_status(token=secret)
    serialized = json.dumps(err_status)
    assert secret not in serialized
    assert "[REDACTED]" in serialized
    assert err_status["authenticated"] is False
    assert err_status["token_present"] is True
    assert err_status["token_source"] == "argument"


def test_probe_hf_pro_status_pro_and_standard_accounts(monkeypatch):
    import huggingface_hub

    secret = "hf_PrivateProToken9999"

    class ProApi:
        def whoami(self):
            return {
                "type": "user",
                "name": "natew",
                "fullname": "Nathan",
                "isPro": True,
                "orgs": [{"name": "orrery-org"}],
                "auth": {"type": "access_token", "accessToken": {"role": "write"}},
            }

    pro_status = hf_pro_stream.probe_hf_pro_status(token=secret, api=ProApi())
    assert pro_status["authenticated"] is True
    assert pro_status["is_pro"] is True
    assert pro_status["account"]["name"] == "natew"
    assert pro_status["account"]["orgs"] == ["orrery-org"]
    assert secret not in json.dumps(pro_status)

    class FreeApi:
        def whoami(self):
            return {"type": "user", "name": "freeuser", "isPro": False}

    monkeypatch.setattr(huggingface_hub, "HfApi", FreeApi)
    free_status = hf_pro_stream.probe_hf_pro_status()
    assert free_status["authenticated"] is True
    assert free_status["is_pro"] is False


# --------------------------------------------------------------------------------------
# 3. stream_opencodeinstruct_shards
# --------------------------------------------------------------------------------------


def test_default_unseen_shards_exclude_consumed():
    unseen = hf_pro_stream.default_unseen_shard_indices()
    consumed = {0, 1, 10, 20, 30, 40, 49}
    assert len(unseen) == 50 - len(consumed)
    assert set(unseen).isdisjoint(consumed)
    assert unseen[0] == 2 and unseen[-1] == 48


def test_stream_opencodeinstruct_shards_local_and_provenance(tmp_path):
    shard_dir = tmp_path / "oci"
    _write_oci_parquet(
        shard_dir / "train-00000-of-00050.parquet",
        [{"id": "consumed-0", "input": "q0", "output": "def skip(): return 0"}],
    )
    _write_oci_parquet(
        shard_dir / "train-00002-of-00050.parquet",
        [
            {"id": "row-2-0", "input": "q20", "output": "def f20(): return 20", "domain": "generic"},
            {"id": "row-2-1", "input": "q21", "output": "def f21(): return 21", "domain": "generic"},
            {"id": "row-2-2", "input": "q22", "output": "def f22(): return 22", "domain": "algorithmic"},
        ],
    )
    _write_oci_parquet(
        shard_dir / "train-00003-of-00050.parquet",
        [
            {"id": "row-3-0", "input": "q30", "output": "def f30(): return 30", "domain": "generic"},
            {"id": "row-3-1", "input": "q31", "output": "def f31(): return 31", "domain": "generic"},
        ],
    )

    # Default local_dir streaming skips consumed shard 0 and streams shards 2 and 3 in small batches
    rows = list(hf_pro_stream.stream_opencodeinstruct_shards(local_dir=shard_dir, batch_size=2))
    assert [r["id"] for r in rows] == ["row-2-0", "row-2-1", "row-2-2", "row-3-0", "row-3-1"]
    assert rows[0]["upstream_repo"] == "nvidia/OpenCodeInstruct"
    assert rows[0]["revision"] == "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"
    assert rows[0]["shard"] == "train-00002-of-00050.parquet"
    assert rows[0]["row_index"] == 0
    assert rows[2]["row_index"] == 2
    assert rows[3]["shard"] == "train-00003-of-00050.parquet"
    assert rows[3]["row_index"] == 0
    assert rows[0]["license"] == "CC-BY-4.0"
    assert rows[0]["code_sha256"] == hashlib.sha256(b"def f20(): return 20").hexdigest()

    # max_rows stops early cleanly
    capped = list(hf_pro_stream.stream_opencodeinstruct_shards(local_dir=shard_dir, max_rows=2, batch_size=1))
    assert len(capped) == 2
    assert [r["id"] for r in capped] == ["row-2-0", "row-2-1"]

    # Zero max_rows yields empty without errors
    assert list(hf_pro_stream.stream_opencodeinstruct_shards(max_rows=0)) == []

    # local_paths mapping works too
    mapped = list(
        hf_pro_stream.stream_opencodeinstruct_shards(
            shard_indices=[3],
            local_paths={3: shard_dir / "train-00003-of-00050.parquet"},
            columns=["id"],
        )
    )
    assert len(mapped) == 2
    assert mapped[1]["id"] == "row-3-1"
    assert mapped[1]["code_sha256"] == hashlib.sha256(b"def f31(): return 31").hexdigest()


def test_stream_opencodeinstruct_shards_mocked_hub_download_lazy(tmp_path, monkeypatch):
    import huggingface_hub

    p2 = _write_oci_parquet(
        tmp_path / "train-00002-of-00050.parquet",
        [
            {"id": "a", "input": "qa", "output": "x = 1"},
            {"id": "b", "input": "qb", "output": "x = 2"},
            {"id": "c", "input": "qc", "output": "x = 3"},
        ],
    )
    p3 = _write_oci_parquet(
        tmp_path / "train-00003-of-00050.parquet",
        [{"id": "d", "input": "qd", "output": "x = 4"}],
    )

    downloads: list[tuple[str, str, str, str | None]] = []

    def fake_download(repo_id, filename, *, revision=None, repo_type=None, cache_dir=None, token=None, **kw):
        downloads.append((repo_id, filename, revision, repo_type))
        if filename.endswith("train-00002-of-00050.parquet"):
            return str(p2)
        if filename.endswith("train-00003-of-00050.parquet"):
            return str(p3)
        raise FileNotFoundError(filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    got = list(hf_pro_stream.stream_opencodeinstruct_shards([2, 3], max_rows=2, batch_size=2))
    assert [r["id"] for r in got] == ["a", "b"]
    assert downloads == [
        (
            "nvidia/OpenCodeInstruct",
            "data/train-00002-of-00050.parquet",
            "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d",
            "dataset",
        )
    ]

    with pytest.raises(ValueError, match="batch_size"):
        list(hf_pro_stream.stream_opencodeinstruct_shards([2], batch_size=0))
    with pytest.raises(ValueError, match="0..49"):
        list(hf_pro_stream.stream_opencodeinstruct_shards([99]))


# --------------------------------------------------------------------------------------
# 4. publish_factory_dataset_to_hf
# --------------------------------------------------------------------------------------


def test_publish_factory_dataset_rejects_missing_or_nonzero_proof(tmp_path):
    data_dir = tmp_path / "data_missing"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text('{"id":"1"}\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="DECONTAMINATION-PROOF-ZERO.json"):
        hf_pro_stream.publish_factory_dataset_to_hf(data_dir, "user/ds", dry_run=True)

    dirty_dir, _, _ = _make_factory_fixture(tmp_path / "dirty", blocked_hits=2)
    with pytest.raises(ValueError, match="blocked_hits=2"):
        hf_pro_stream.publish_factory_dataset_to_hf(dirty_dir, "user/ds", dry_run=True)

    # Even if top-level blocked_hits is 0, per-file nonzero blocked_hits must fail
    sneaky_dir, sneaky_proof, _ = _make_factory_fixture(tmp_path / "sneaky", blocked_hits=0)
    proof_obj = json.loads(sneaky_proof.read_text(encoding="utf-8"))
    proof_obj["files"]["train.jsonl"]["blocked_hits"] = 1
    sneaky_proof.write_text(json.dumps(proof_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="blocked_hits=1"):
        hf_pro_stream.publish_factory_dataset_to_hf(sneaky_dir, "user/ds", dry_run=True)

    no_manifest_dir, _, manifest_path = _make_factory_fixture(tmp_path / "noman", blocked_hits=0)
    manifest_path.unlink()
    with pytest.raises(FileNotFoundError, match="FACTORY-MANIFEST.json"):
        hf_pro_stream.publish_factory_dataset_to_hf(no_manifest_dir, "user/ds", dry_run=True)


def test_publish_factory_dataset_dry_run_and_mocked_commit(tmp_path, monkeypatch):
    import huggingface_hub

    data_dir, proof_path, manifest_path = _make_factory_fixture(tmp_path, blocked_hits=0, separate_factory_dir=True)
    # Add stray secret/checkpoint files that must be excluded
    (data_dir / ".env").write_text("HF_TOKEN=secret", encoding="utf-8")
    (data_dir / "scratch.pt").write_bytes(b"pt")

    plan = hf_pro_stream.publish_factory_dataset_to_hf(
        data_dir,
        "natew/orrery-zero-private",
        proof_path=proof_path,
        manifest_path=manifest_path,
        private=True,
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["uploaded"] is False
    assert plan["private"] is True
    assert plan["blocked_hits"] == 0
    assert sorted(plan["files"]) == [
        "DECONTAMINATION-PROOF-ZERO.json",
        "FACTORY-MANIFEST.json",
        "README.md",
        "train.jsonl",
    ]
    assert "scratch.pt" in plan["skipped_files"]
    assert "cc-by-4.0" in plan["readme"]
    assert "mit" in plan["readme"]
    assert "nvidia/OpenCodeInstruct" in plan["readme"]
    assert "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d" in plan["readme"]
    assert "blocked_hits:** `0`" in plan["readme"]

    calls: dict = {}

    class FakeApi:
        def create_repo(self, **kw):
            calls["create_repo"] = kw

        def create_commit(self, **kw):
            calls["create_commit"] = {
                "repo_id": kw["repo_id"],
                "repo_type": kw["repo_type"],
                "ops": {op.path_in_repo: op.path_or_fileobj for op in kw["operations"]},
            }
            return type("Commit", (), {"commit_url": "https://huggingface.co/datasets/natew/orrery-zero-private/commit/abc"})()

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    uploaded = hf_pro_stream.publish_factory_dataset_to_hf(
        data_dir,
        "natew/orrery-zero-private",
        proof_path=proof_path,
        manifest_path=manifest_path,
        private=True,
        dry_run=False,
    )
    assert uploaded["uploaded"] is True
    assert uploaded["commit_url"].endswith("/commit/abc")
    assert calls["create_repo"]["repo_type"] == "dataset"
    assert calls["create_repo"]["private"] is True
    assert calls["create_commit"]["repo_type"] == "dataset"
    assert isinstance(calls["create_commit"]["ops"]["README.md"], bytes)
    assert ".env" not in calls["create_commit"]["ops"]
    assert "scratch.pt" not in calls["create_commit"]["ops"]


# --------------------------------------------------------------------------------------
# 5. HF Cloud: ZeroGPU Space + HF Jobs burst
# --------------------------------------------------------------------------------------

_HF_CLOUD_DIR = Path(__file__).resolve().parents[2] / "orrery-zero" / "hf_cloud"


def _load_module_from_path(mod_name: str, file_path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_zerogpu_frontmatter_and_requirements():
    space_dir = _HF_CLOUD_DIR / "space_zerogpu"
    readme_text = (space_dir / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---")
    frontmatter = readme_text.split("---", 2)[1]
    kv = {}
    for line in frontmatter.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()

    assert kv["sdk"] == "gradio"
    assert kv["title"] == "Orrery-Zero Studio"
    assert kv["license"] == "mit"
    assert kv["suggested_hardware"] == "zero-a10g"
    assert kv["app_file"] == "app.py"
    assert "8x" in readme_text and "ZeroGPU" in readme_text

    reqs = [
        line.strip()
        for line in (space_dir / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    req_joined = "\n".join(reqs)
    for pkg in ("transformers>=5.24", "torch", "gradio", "spaces", "safetensors"):
        assert pkg in req_joined


def test_space_zerogpu_app_imports_and_inference_mocked(tmp_path, monkeypatch):
    import torch
    import transformers

    app_path = _HF_CLOUD_DIR / "space_zerogpu" / "app.py"
    # Importing locally without `spaces` or `gradio` installed must succeed with no downloads
    app = _load_module_from_path("_test_zerogpu_app", app_path)
    assert app.demo is None or app.HAS_GRADIO
    assert getattr(app.run_v3_inference, "_zerogpu_duration", 90) == 90

    # Local source resolution & validation
    local_ckpt = tmp_path / "local_v3"
    local_ckpt.mkdir()
    resolved_local, is_local = app.resolve_model_source(str(local_ckpt))
    assert is_local is True and resolved_local == str(local_ckpt.resolve())

    resolved_hub, is_hub_local = app.resolve_model_source("natew/orrery-zero-1b")
    assert is_hub_local is False and resolved_hub == "natew/orrery-zero-1b"

    with pytest.raises(ValueError, match="empty"):
        app.resolve_model_source("")
    with pytest.raises(FileNotFoundError):
        app.resolve_model_source(str(tmp_path / "does_not_exist"))

    seen_calls: list[dict] = []

    class FakeTokenizer:
        def __call__(self, text, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }

        def encode(self, text, add_special_tokens=False):
            return [99]

        def decode(self, ids, skip_special_tokens=True):
            return "def fixed():\n    return 42\n"

    class FakeV3Model:
        def __init__(self):
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.config = type(
                "Cfg",
                (),
                {
                    "use_boundary_deliberation": True,
                    "use_line_critic": True,
                    "use_span_delta": True,
                    "use_key_ridge_vault": True,
                },
            )()

        def parameters(self):
            return iter([self.p])

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate_v3(self, input_ids, **kwargs):
            seen_calls.append({"generate_v3_kwargs": kwargs})
            seq = torch.cat([input_ids, torch.tensor([[20, 21]], dtype=torch.long)], dim=1)
            return seq, {"branches": 1, "early_exits": 0, "generated": 2}

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda path, **kw: seen_calls.append({"tok": kw}) or FakeTokenizer()),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda path, **kw: seen_calls.append({"model": kw}) or FakeV3Model()),
    )

    app.clear_model_cache()
    completion, telemetry = app.run_v3_inference(
        "Fix bug",
        model_source=str(local_ckpt),
        k=3,
        max_new_tokens=32,
        branch_horizon=16,
    )
    assert "def fixed" in completion
    assert telemetry["use_boundary_deliberation"] is True
    assert telemetry["use_line_critic"] is True
    assert telemetry["tree_search"]["branches"] == 1
    assert seen_calls[0]["tok"]["trust_remote_code"] is True
    assert seen_calls[0]["tok"]["local_files_only"] is True
    assert seen_calls[1]["model"]["trust_remote_code"] is True
    assert seen_calls[2]["generate_v3_kwargs"]["k"] == 3
    assert seen_calls[2]["generate_v3_kwargs"]["newline_token_ids"] == [99]


def test_hf_jobs_burst_dry_run_default_and_flavors():
    burst = _load_module_from_path("_test_hf_jobs_burst", _HF_CLOUD_DIR / "hf_jobs_burst.py")

    expected_19_flavors = {
        "cpu-upgrade": 0.03,
        "t4-small": 0.40,
        "t4-medium": 0.60,
        "l4x1": 0.80,
        "l4x4": 3.80,
        "l40sx1": 1.80,
        "l40sx4": 8.30,
        "l40sx8": 23.50,
        "a10g-small": 1.00,
        "a10g-large": 1.50,
        "a10g-largex2": 3.00,
        "a10g-largex4": 5.00,
        "a100-large": 2.50,
        "a100x4": 10.00,
        "a100x8": 20.00,
        "rtx-pro-6000": 2.75,
        "rtx-pro-6000x2": 5.50,
        "rtx-pro-6000x4": 11.00,
        "rtx-pro-6000x8": 22.00,
    }
    table = {row["flavor"]: row for row in burst.pricing_table()}
    assert set(table) == set(expected_19_flavors)
    for flavor, rate in expected_19_flavors.items():
        assert table[flavor]["hourly_usd_est"] == pytest.approx(rate, abs=1e-6)
        assert table[flavor]["hf_flavor"] == flavor

    assert burst.PRO_MONTHLY_CREDITS_USD == pytest.approx(2.00)
    assert burst.DEFAULT_CREDIT_CAP_USD == pytest.approx(1.77)
    assert burst.DEFAULT_FLAVOR == "rtx-pro-6000"
    assert burst.resolve_flavor("l40s-1x")[0] == "l40sx1"
    for prof in (
        "free-credit-smoke",
        "trunk-1.5b-firehose",
        "sweetspot-4.5b-moe",
        "max-9b-fp8",
        "pretrain-3b",
        "context-32k",
        "sft-eval",
    ):
        assert prof in burst.BURST_PROFILES
    assert burst.BURST_PROFILES["free-credit-smoke"]["default_max_minutes"] == 35

    # Missing required --max-minutes exits
    with pytest.raises(SystemExit):
        burst.main(["--flavor", "l40s-1x"])

    res = burst.main(["--flavor", "l40s-1x", "--max-minutes", "30", "--profile", "context-32k"])
    assert res["dry_run"] is True
    assert res["executed"] is False
    assert res["flavor"] == "l40sx1"
    assert res["max_minutes"] == 30
    assert res["estimated_cost_usd"] == pytest.approx(0.90, abs=1e-4)
    assert res["credit_cap_usd"] == pytest.approx(1.77)
    assert res["uv_run_command"][:6] == ["hf", "jobs", "uv", "run", "--flavor", "l40sx1"]
    assert "--timeout" in res["uv_run_command"] and "30m" in res["uv_run_command"]

    # Default free-credit-smoke (35m = $1.6042) stays within $1.77 remaining Pro credit cap
    smoke_spec = burst.build_burst_job_spec(
        flavor="rtx-pro-6000",
        max_minutes=35,
        name="smoke-job",
        labels={"name": "should-be-stripped", "stage": "smoke"},
        profile="free-credit-smoke",
    )
    assert smoke_spec["estimated_cost_usd"] == pytest.approx(1.6042, abs=1e-4)
    assert smoke_spec["credit_cap_usd"] == pytest.approx(1.77)
    assert smoke_spec["pro_monthly_credits_usd"] == pytest.approx(2.00)
    assert smoke_spec["exceeds_credit_cap"] is False
    assert smoke_spec["exceeds_pro_credits"] is False
    assert "name" not in smoke_spec["run_uv_job_kwargs"]["labels"]
    assert "name" not in smoke_spec["run_job_kwargs"]["labels"]
    assert smoke_spec["run_uv_job_kwargs"]["name"] == "smoke-job"

    # 40m RTX PRO 6000 ($1.8333) is blocked by default $1.77 cap, allowed with --credit-cap-usd 2.00
    with pytest.raises(ValueError, match=r"1\.77"):
        burst.build_burst_job_spec(flavor="rtx-pro-6000", max_minutes=40, profile="free-credit-smoke")
    cli_cap_res = burst.main(
        ["--flavor", "rtx-pro-6000", "--max-minutes", "40", "--profile", "free-credit-smoke", "--credit-cap-usd", "2.00"]
    )
    assert cli_cap_res["estimated_cost_usd"] == pytest.approx(1.8333, abs=1e-3)
    assert cli_cap_res["credit_cap_usd"] == pytest.approx(2.00)
    assert cli_cap_res["exceeds_credit_cap"] is False
    assert cli_cap_res["exceeds_pro_credits"] is False


def test_hf_jobs_burst_guardrails_secrets_and_execute(monkeypatch):
    import huggingface_hub

    burst = _load_module_from_path("_test_hf_jobs_burst2", _HF_CLOUD_DIR / "hf_jobs_burst.py")

    # Exceeding wall-time cap without force_high_cost fails
    with pytest.raises(ValueError, match="safe cap"):
        burst.build_burst_job_spec(flavor="t4-small", max_minutes=300)

    # Exceeding Pro $1.77 active cap / $2.00/mo allowance without force_high_cost fails
    with pytest.raises(ValueError, match="2.00/mo"):
        burst.build_burst_job_spec(flavor="a100-large", max_minutes=60)
    with pytest.raises(ValueError, match=r"1\.77"):
        burst.build_burst_job_spec(flavor="a100-large", max_minutes=45)

    # Approaching active $1.77 cap emits warning without failing (40m a100-large = $1.6667 <= $1.77)
    warn_spec = burst.build_burst_job_spec(flavor="a100-large", max_minutes=40)
    assert warn_spec["exceeds_credit_cap"] is False
    assert warn_spec["exceeds_pro_credits"] is False
    assert any("BUDGET WARNING" in w for w in warn_spec["warnings"])

    # force_high_cost overrides cap and includes HIGH COST WARNING
    override_spec = burst.build_burst_job_spec(
        flavor="a100-large",
        max_minutes=60,
        profile="pretrain-3b",
        force_high_cost=True,
    )
    assert override_spec["exceeds_pro_credits"] is True
    assert any("HIGH COST WARNING" in w for w in override_spec["warnings"])

    # Plain env / args must reject secret keys or token strings
    with pytest.raises(ValueError, match="secret-named key"):
        burst.build_burst_job_spec(flavor="t4-small", max_minutes=30, env={"HF_TOKEN": "anything"})
    with pytest.raises(ValueError, match="token/secret"):
        burst.build_burst_job_spec(flavor="t4-small", max_minutes=30, env={"MY_VAR": "hf_AbCdEf123456"})
    with pytest.raises(ValueError, match="token/secret"):
        burst.build_burst_job_spec(flavor="t4-small", max_minutes=30, script_args=["--tok", "hf_AbCdEf123456"])

    # Secret references via secret_names keep spec clean and use --secrets NAME
    secret_ref_spec = burst.build_burst_job_spec(
        flavor="l4x1",
        max_minutes=30,
        secret_names=["HF_TOKEN"],
    )
    assert "--secrets" in secret_ref_spec["uv_run_command"]
    assert "HF_TOKEN" in secret_ref_spec["uv_run_command"]
    assert "secrets" not in secret_ref_spec["run_uv_job_kwargs"]

    calls: dict = {}

    class FakeApi:
        def run_uv_job(self, **kw):
            calls["uv"] = kw
            return type("Job", (), {"id": "job-123", "url": "https://huggingface.co/jobs/u/job-123"})()

        def run_job(self, **kw):
            calls["container"] = kw
            return type("Job", (), {"id": "job-456", "url": "https://huggingface.co/jobs/u/job-456"})()

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", "hf_FakeExecutionSecret999")
    submitted = burst.submit_hf_burst_job(secret_ref_spec, execute=True, mode="uv")
    assert submitted["executed"] is True
    assert submitted["job_id"] == "job-123"
    assert "hf_FakeExecutionSecret999" not in json.dumps(submitted)
    assert calls["uv"]["secrets"] == {"HF_TOKEN": "hf_FakeExecutionSecret999"}

    submitted_container = burst.submit_hf_burst_job(warn_spec, execute=True, mode="container")
    assert submitted_container["job_id"] == "job-456"
    assert calls["container"]["flavor"] == "a100-large"


# --------------------------------------------------------------------------------------
# 6. orrery_cloud_train.py controller + remote worker + SETUP.md
# --------------------------------------------------------------------------------------


def test_cloud_train_setup_md_and_preflight(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    setup_text = (_HF_CLOUD_DIR / "SETUP.md").read_text(encoding="utf-8")
    for tok in ("preflight", "stage", "launch", "status", "logs", "cancel", "pull", "rtx-pro-6000"):
        assert tok in setup_text

    ct = _load_module_from_path("_test_orrery_cloud_train", _HF_CLOUD_DIR / "orrery_cloud_train.py")

    # Missing proof -> proof_verified False
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(hf_constants, "HF_TOKEN_PATH", str(tmp_path / "missing_tok"))
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    missing_pre = ct.run_preflight(proof_path=tmp_path / "missing.json")
    assert missing_pre["ready"] is False
    assert missing_pre["proof_verified"] is False
    assert missing_pre["recommended_flavor"] == "rtx-pro-6000"
    assert len(missing_pre["pricing_table"]) == 19

    # Valid proof + Pro auth -> ready True without exposing token
    _, proof_path, _ = _make_factory_fixture(tmp_path, blocked_hits=0)
    secret = "hf_CloudPreflightSecret777"

    class ProApi:
        def whoami(self):
            return {"type": "user", "name": "natew", "isPro": True}

    ok_pre = ct.run_preflight(proof_path=proof_path, token=secret, api=ProApi())
    assert ok_pre["ready"] is True
    assert ok_pre["authenticated"] is True
    assert ok_pre["is_pro"] is True
    assert ok_pre["proof_verified"] is True
    assert ok_pre["proof"]["blocked_hits"] == 0
    assert secret not in json.dumps(ok_pre)


def test_cloud_train_stage_and_launch_dry_run_and_execute(tmp_path, monkeypatch):
    ct = _load_module_from_path("_test_orrery_cloud_train_stage", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    data_dir, proof_path, manifest_path = _make_factory_fixture(tmp_path, blocked_hits=0, separate_factory_dir=True)
    # Stray files in data_dir must never be staged
    (data_dir / ".env").write_text("HF_TOKEN=secret", encoding="utf-8")
    (data_dir / "bad.pt").write_bytes(b"pt")

    # Nonzero blocked_hits refuses staging
    _, bad_proof, _ = _make_factory_fixture(tmp_path / "dirty", blocked_hits=1)
    with pytest.raises(ValueError, match="blocked_hits=1"):
        ct.stage_training_bundle(
            staging_repo="u/orrery-zero-staging",
            proof_path=bad_proof,
            dry_run=True,
        )

    plan = ct.stage_training_bundle(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        data_dir=data_dir,
        proof_path=proof_path,
        manifest_path=manifest_path,
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["executed"] is False
    assert plan["private"] is True
    assert plan["blocked_hits"] == 0
    assert "DECONTAMINATION-PROOF-ZERO.json" in plan["files"]
    assert "FACTORY-MANIFEST.json" in plan["files"]
    assert "orrery/modeling_orrery.py" in plan["files"]
    assert "data/train.jsonl" in plan["files"]
    assert "data/.env" not in plan["files"]
    assert "data/bad.pt" not in plan["files"]

    stage_calls: list[dict] = []

    class FakeApi:
        def create_repo(self, **kw):
            stage_calls.append({"create_repo": kw})

        def create_commit(self, **kw):
            stage_calls.append({"create_commit": kw})
            return type("Commit", (), {"commit_url": "https://huggingface.co/datasets/u/orrery-zero-staging/commit/1"})()

        def run_uv_job(self, **kw):
            stage_calls.append({"run_uv_job": kw})
            return type("Job", (), {"id": "job-rtx6000-1", "url": "https://huggingface.co/jobs/u/job-rtx6000-1"})()

    uploaded_stage = ct.stage_training_bundle(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        data_dir=data_dir,
        proof_path=proof_path,
        manifest_path=manifest_path,
        dry_run=False,
        token="hf_StageSecret111",
        api=FakeApi(),
    )
    assert uploaded_stage["executed"] is True
    assert len(stage_calls) == 3  # staging dataset repo + checkpoint model repo + commit
    assert stage_calls[0]["create_repo"]["private"] is True
    assert stage_calls[1]["create_repo"]["repo_type"] == "model"

    # Launch defaults to dry_run=True and free-credit-smoke on rtx-pro-6000 (35m = $1.6042 <= $1.77)
    dry_launch = ct.launch_cloud_training(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        profile="free-credit-smoke",
    )
    assert dry_launch["dry_run"] is True
    assert dry_launch["executed"] is False
    assert dry_launch["flavor"] == "rtx-pro-6000"
    assert dry_launch["max_minutes"] == 35
    assert dry_launch["estimated_cost_usd"] == pytest.approx(1.6042, abs=1e-4)
    assert dry_launch["credit_cap_usd"] == pytest.approx(1.77)
    assert dry_launch["exceeds_credit_cap"] is False
    assert dry_launch["exceeds_pro_credits"] is False
    assert "--remote-worker" in dry_launch["run_uv_job_kwargs"]["script_args"]
    assert "name" not in dry_launch["run_uv_job_kwargs"]["labels"]
    assert "secrets" not in dry_launch["run_uv_job_kwargs"]

    # CLI launch --profile free-credit-smoke dry-run works without explicit repos, and respects --credit-cap-usd
    cli_dry_launch = ct.main(["launch", "--profile", "free-credit-smoke"])
    assert cli_dry_launch["dry_run"] is True
    assert cli_dry_launch["max_minutes"] == 35
    assert cli_dry_launch["estimated_cost_usd"] == pytest.approx(1.6042, abs=1e-4)
    assert cli_dry_launch["credit_cap_usd"] == pytest.approx(1.77)
    with pytest.raises(ValueError, match=r"1\.77"):
        ct.main(["launch", "--profile", "free-credit-smoke", "--max-minutes", "40"])
    cli_cap_launch = ct.main(["launch", "--profile", "free-credit-smoke", "--max-minutes", "40", "--credit-cap-usd", "2.00"])
    assert cli_cap_launch["max_minutes"] == 40
    assert cli_cap_launch["estimated_cost_usd"] == pytest.approx(1.8333, abs=1e-3)
    assert cli_cap_launch["credit_cap_usd"] == pytest.approx(2.00)
    with pytest.raises(ValueError, match="--staging-repo"):
        ct.main(["launch", "--profile", "free-credit-smoke", "--execute"])

    secret_tok = "hf_LaunchSecret222"
    exec_launch = ct.launch_cloud_training(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        profile="free-credit-smoke",
        execute=True,
        token=secret_tok,
        api=FakeApi(),
    )
    assert exec_launch["executed"] is True
    assert exec_launch["job_id"] == "job-rtx6000-1"
    assert secret_tok not in json.dumps(exec_launch)
    assert stage_calls[-1]["run_uv_job"]["secrets"] == {"HF_TOKEN": secret_tok}


def test_cloud_train_management_status_logs_cancel_pull(tmp_path):
    ct = _load_module_from_path("_test_orrery_cloud_train_mgmt", _HF_CLOUD_DIR / "orrery_cloud_train.py")

    class FakeMgmtApi:
        def __init__(self):
            self.canceled = []

        def inspect_job(self, *, job_id, namespace=None):
            return type(
                "Job",
                (),
                {
                    "id": job_id,
                    "url": f"https://huggingface.co/jobs/u/{job_id}",
                    "flavor": "rtx-pro-6000",
                    "status": type("St", (), {"stage": "RUNNING", "message": "step 10"})(),
                    "created_at": "2026-12-03T00:00:00Z",
                },
            )()

        def list_jobs(self, *, labels=None, namespace=None):
            return [self.inspect_job(job_id="j1")]

        def fetch_job_logs(self, *, job_id, namespace=None, follow=False, tail=None):
            return ["starting job", "token=hf_LeakInLogShouldRedact999 done"]

        def cancel_job(self, *, job_id, namespace=None):
            self.canceled.append(job_id)

    api = FakeMgmtApi()
    st_one = ct.job_status(job_id="j42", api=api)
    assert st_one["job"]["id"] == "j42" and st_one["job"]["stage"] == "RUNNING"
    st_list = ct.job_status(api=api)
    assert st_list["jobs"][0]["id"] == "j1"

    lines = ct.job_logs(job_id="j42", tail=20, api=api)
    assert len(lines) == 2
    assert "hf_LeakInLogShouldRedact999" not in "\n".join(lines)
    assert "[REDACTED]" in lines[1]

    c_res = ct.cancel_cloud_job(job_id="j42", api=api)
    assert c_res["canceled"] is True and api.canceled == ["j42"]

    # pull must refuse writing inside REPO
    with pytest.raises(ValueError, match="outside REPO"):
        ct.pull_cloud_checkpoint(
            checkpoint_repo="u/ckpt",
            run_name="r1",
            out_root=ct.REPO_ROOT / "bad_place",
        )

    out_root = tmp_path / "work" / "checkpoints"

    def fake_snap(*, repo_id, repo_type, local_dir, token=None):
        p = Path(local_dir)
        (p / "CLOUD-TRAIN-RECEIPT.json").write_text('{"steps_completed": 10}', encoding="utf-8")
        return local_dir

    pulled = ct.pull_cloud_checkpoint(
        checkpoint_repo="u/ckpt",
        run_name="run-01",
        out_root=out_root,
        downloader=fake_snap,
    )
    assert pulled["files"] == ["CLOUD-TRAIN-RECEIPT.json"]


def test_cloud_train_remote_worker_offline_smoke_and_ddp_spawn(tmp_path, monkeypatch):
    import shutil
    import subprocess
    import torch

    ct = _load_module_from_path("_test_orrery_cloud_worker", _HF_CLOUD_DIR / "orrery_cloud_train.py")

    def fake_staged_download(*, repo_id, repo_type, local_dir, token=None):
        dst = Path(local_dir)
        dst_orrery = dst / "orrery"
        dst_orrery.mkdir(parents=True, exist_ok=True)
        for src_py in (ct.REPO_ROOT / "orrery").glob("*.py"):
            shutil.copy2(src_py, dst_orrery / src_py.name)
        (dst / "DECONTAMINATION-PROOF-ZERO.json").write_text(
            json.dumps({"blocked_hits": 0, "eval_sources_checked_count": 38}),
            encoding="utf-8",
        )
        data_d = dst / "data"
        data_d.mkdir(parents=True, exist_ok=True)
        (data_d / "train.jsonl").write_text(
            json.dumps({"text": "def fix_zero(x):\n    return 0 if x is None else x\n"}) + "\n",
            encoding="utf-8",
        )
        return str(dst)

    uploads: dict = {}

    class FakeWorkerApi:
        def create_repo(self, **kw):
            uploads["create_repo"] = kw

        def create_commit(self, **kw):
            uploads["ops"] = [op.path_in_repo for op in kw["operations"]]
            return type("Commit", (), {"commit_url": "https://huggingface.co/u/ckpt/commit/99"})()

    # Run tiny_smoke on CPU (2 steps), force_single_process=True
    receipt = ct.run_remote_worker(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        max_minutes=10,
        safety_margin_minutes=1.0,
        steps=2,
        seq_len=32,
        batch_size=1,
        grad_accum=1,
        tiny_smoke=True,
        work_dir=tmp_path / "worker_cpu",
        api=FakeWorkerApi(),
        downloader=fake_staged_download,
        force_single_process=True,
    )
    assert receipt["steps_completed"] == 2
    assert receipt["uploaded"] is True
    assert receipt["staged_proof_blocked_hits"] == 0
    assert "CLOUD-TRAIN-RECEIPT.json" in uploads["ops"]
    assert "model.safetensors" in uploads["ops"]
    assert "v3_core.py" in uploads["ops"]
    assert "delta_core.py" in uploads["ops"]
    assert uploads["create_repo"]["private"] is True

    # Verify multi-GPU DDP spawn path invokes torchrun cleanly when device_count() == 4
    spawned: list[list[str]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, check=False: spawned.append(cmd) or type("P", (), {"returncode": 0})(),
    )

    ddp_res = ct.run_remote_worker(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        max_minutes=20,
        steps=10,
        work_dir=tmp_path / "worker_ddp",
        downloader=fake_staged_download,
    )
    assert ddp_res["ddp_spawned"] is True
    assert ddp_res["gpu_count"] == 4
    assert spawned and spawned[0][:3] == ["torchrun", "--standalone", "--nproc_per_node=4"]
    assert "--remote-worker" in spawned[0] and "--ddp-child" in spawned[0]


# --------------------------------------------------------------------------------------
# 7. ZeroGPU Space batch endpoints & daily harvest
# --------------------------------------------------------------------------------------


def test_space_zerogpu_run_v3_batch_and_score_v3_batch_mocked(tmp_path, monkeypatch):
    import torch
    import transformers

    app = _load_module_from_path("_test_zerogpu_app_batch", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")
    assert getattr(app.run_v3_batch, "_zerogpu_duration", 75) == 75
    assert getattr(app.score_v3_batch, "_zerogpu_duration", 75) == 75

    local_ckpt = tmp_path / "batch_ckpt"
    local_ckpt.mkdir()

    class FakeTok:
        def __call__(self, text, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
            }

        def encode(self, text, add_special_tokens=False):
            return [99]

        def decode(self, ids, skip_special_tokens=True):
            tok_id = int(ids[-1].item()) if ids.numel() else 0
            return f"def sol():\n    return {tok_id}\n"

    class FakeModel:
        def __init__(self):
            self.p = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self.p])

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate_v3(self, input_ids, **kw):
            seq = torch.cat([input_ids, torch.tensor([[10]], dtype=torch.long)], dim=1)
            return seq, {"branches": 1, "early_exits": 0}

        def generate(self, input_ids, **kw):
            return torch.cat([input_ids, torch.tensor([[11]], dtype=torch.long)], dim=1)

        def __call__(self, input_ids, labels=None, use_cache=False):
            return type("Out", (), {"loss": torch.tensor(0.5)})()

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: FakeTok()),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *a, **kw: FakeModel()),
    )

    app.clear_model_cache()
    out_json = app.run_v3_batch(
        json.dumps([{"id": "p1", "prompt": "Return 10"}, {"id": "p2", "prompt": "Return 11"}]),
        repo_id=str(local_ckpt),
        k=3,
        max_new_tokens=16,
    )
    parsed = json.loads(out_json)
    assert parsed["k"] == 3
    assert len(parsed["results"]) == 2
    assert len(parsed["results"][0]["candidates"]) == 3
    assert "return 10" in parsed["results"][0]["candidates"][0]["text"]
    assert "return 11" in parsed["results"][0]["candidates"][1]["text"]

    score_json = app.score_v3_batch(
        json.dumps([{"id": "d1", "text": "def clean(): return 1"}]),
        repo_id=str(local_ckpt),
    )
    score_parsed = json.loads(score_json)
    assert score_parsed["results"][0]["tokens"] == 4
    assert score_parsed["results"][0]["loss"] == pytest.approx(0.5, abs=1e-4)
    assert score_parsed["results"][0]["quality_score"] == pytest.approx(1.0 / 1.5, abs=1e-4)


def test_zerogpu_daily_harvest_quota_ledger_and_workflows(tmp_path):
    hv = _load_module_from_path("_test_zerogpu_harvest", _HF_CLOUD_DIR / "zerogpu_daily_harvest.py")
    assert hv.PRO_DAILY_ZEROGPU_MINUTES == 40.0
    assert hv.DEFAULT_MAX_DAILY_MINUTES == 36.0

    ledger = tmp_path / "state" / "zerogpu_ledger.json"
    out_dir = tmp_path / "harvest"
    day = "2026-12-03"

    # Reject ledger or out_dir inside REPO
    with pytest.raises(ValueError, match="outside REPO"):
        hv.load_ledger(hv.REPO_ROOT / "bad_ledger.json")
    with pytest.raises(ValueError, match="outside REPO"):
        hv.harvest_zerogpu_daily(
            space_id="u/space",
            model_repo_id="u/model",
            items=[{"id": "t1", "prompt": "p", "tests": ["assert f() == 1"]}],
            out_dir=hv.REPO_ROOT / "bad_harvest",
            ledger_path=ledger,
            dry_run=True,
        )

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "t1", "prompt": "Implement add1", "tests": ["assert add1(2) == 3"]}),
                json.dumps({"id": "t2", "prompt": "Implement mul2", "tests": ["assert mul2(3) == 6"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # CLI defaults to --dry-run (zero ledger mutations, zero Space calls)
    dry = hv.main(
        [
            "--space-id",
            "u/orrery-zero-studio",
            "--model-repo-id",
            "u/orrery-zero",
            "--mode",
            "rollouts",
            "--input-jsonl",
            str(tasks_file),
            "--out-dir",
            str(out_dir),
            "--ledger-path",
            str(ledger),
        ]
    )
    assert dry["dry_run"] is True
    assert dry["executed"] is False
    assert dry["planned_batches"] == 1
    assert dry["daily_cap_seconds"] == pytest.approx(36.0 * 60.0)
    assert not ledger.exists()

    # Rollouts mode -> mocked Space /run_v3_batch + local WasiJudgePool stub
    def fake_rollouts_client(api_name, args):
        assert api_name == "/run_v3_batch"
        prompts = json.loads(args[0])
        res = []
        for p in prompts:
            tid = p["id"]
            if tid == "t1":
                cands = [
                    {"candidate_index": 0, "text": "```python\ndef add1(x): return x + 1\n```"},
                    {"candidate_index": 1, "text": "def add1(x): return x - 1"},
                ]
            else:
                cands = [
                    {"candidate_index": 0, "text": "def mul2(x): return x * 2"},
                    {"candidate_index": 1, "text": "def mul2(x): return x + 2"},
                ]
            res.append({"id": tid, "prompt": p["prompt"], "candidates": cands})
        return json.dumps({"results": res})

    class FakeJudgePool:
        def check(self, code, tests, imports=()):
            if "x + 1" in code or "x * 2" in code:
                return {"status": "passed", "detail": ""}
            return {"status": "failed", "detail": "AssertionError"}

    roll_res = hv.harvest_zerogpu_daily(
        space_id="u/orrery-zero-studio",
        model_repo_id="u/orrery-zero",
        mode="rollouts",
        input_jsonl=tasks_file,
        out_dir=out_dir,
        ledger_path=ledger,
        batch_size=1,
        k=4,
        burst_seconds=60.0,
        utc_date=day,
        space_client=fake_rollouts_client,
        judge_pool=FakeJudgePool(),
    )
    assert roll_res["executed"] is True
    assert roll_res["bursts_completed"] == 2
    assert roll_res["used_seconds_today"] == pytest.approx(120.0)
    assert roll_res["dpo_pairs_count"] == 2
    assert roll_res["critic_rows_count"] == 4
    dpo_lines = [
        json.loads(ln)
        for ln in (out_dir / f"dpo_pairs_{day}.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert dpo_lines[0]["chosen"] == "def add1(x): return x + 1"
    assert dpo_lines[0]["rejected"] == "def add1(x): return x - 1"

    # Score mode -> mocked Space /score_v3_batch
    def fake_score_client(api_name, args):
        assert api_name == "/score_v3_batch"
        docs = json.loads(args[0])
        return json.dumps(
            {
                "results": [
                    {
                        "id": docs[0]["id"],
                        "tokens": 64,
                        "loss": 1.2,
                        "perplexity": 3.32,
                        "quality_score": 0.45,
                    },
                    {
                        "id": docs[1]["id"],
                        "tokens": 32,
                        "loss": 5.0,
                        "perplexity": 148.4,
                        "quality_score": 0.16,
                    },
                ]
            }
        )

    score_res = hv.harvest_zerogpu_daily(
        space_id="u/orrery-zero-studio",
        model_repo_id="u/orrery-zero",
        mode="score",
        items=[
            {"id": "good", "text": "def clean(): return 1"},
            {"id": "noisy", "text": "asdf qwerty"},
        ],
        out_dir=out_dir,
        ledger_path=ledger,
        batch_size=2,
        max_ppl=50.0,
        burst_seconds=60.0,
        utc_date=day,
        space_client=fake_score_client,
    )
    assert score_res["scored_docs_count"] == 2
    assert score_res["accepted_docs_count"] == 1
    assert score_res["used_seconds_today"] == pytest.approx(180.0)

    # Hard-stop before 36m/40m cap, plus graceful mid-loop stop & --allow-paid-overage override
    hv.record_burst_usage(1950.0, ledger_path=ledger, utc_date=day)  # total now 2130s = 35.5m
    # With 30s remaining (< 60s burst), 0 bursts fit -> ZeroGPUQuotaExceeded
    with pytest.raises(hv.ZeroGPUQuotaExceeded, match="allow-paid-overage"):
        hv.harvest_zerogpu_daily(
            space_id="u/orrery-zero-studio",
            model_repo_id="u/orrery-zero",
            mode="score",
            items=[{"id": "x", "text": "x = 1"}],
            out_dir=out_dir,
            ledger_path=ledger,
            burst_seconds=60.0,
            utc_date=day,
            space_client=fake_score_client,
        )

    # Now top up past 40m via allow_paid_overage=True and verify warning + overage tracking
    overage_res = hv.harvest_zerogpu_daily(
        space_id="u/orrery-zero-studio",
        model_repo_id="u/orrery-zero",
        mode="score",
        items=[{"id": "good", "text": "x = 1"}, {"id": "noisy", "text": "y = 2"}],
        out_dir=out_dir,
        ledger_path=ledger,
        batch_size=2,
        burst_seconds=300.0,  # 2130 + 300 = 2430s = 40.5m > 40m
        max_daily_minutes=60.0,
        allow_paid_overage=True,
        utc_date=day,
        space_client=fake_score_client,
    )
    assert overage_res["bursts_completed"] == 1
    assert any("PAID OVERAGE WARNING" in w for w in overage_res["warnings"])
    ledger_data = hv.load_ledger(ledger)
    assert ledger_data["dates"][day]["overage_seconds"] == pytest.approx(300.0)

    # Secret redaction on Space failure
    secret = "hf_HarvestSecretLeak999"

    def broken_client(api_name, args):
        raise RuntimeError(f"auth failed with {secret}")

    with pytest.raises(RuntimeError) as exc_info:
        hv.harvest_zerogpu_daily(
            space_id="u/orrery-zero-studio",
            model_repo_id="u/orrery-zero",
            mode="score",
            items=[{"id": "good", "text": "x = 1"}],
            out_dir=out_dir,
            ledger_path=ledger,
            burst_seconds=30.0,
            utc_date="2026-12-04",
            space_client=broken_client,
            token=secret,
        )
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)



