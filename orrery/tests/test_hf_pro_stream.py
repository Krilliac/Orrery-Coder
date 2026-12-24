"""Offline unit tests for Orrery v3/Zero `push_to_hf.py` and `hf_pro_stream.py`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from orrery import hf_pro_stream, push_to_hf
from orrery.release_hygiene import CANONICAL_AUTO_MAP
from orrery.tests.notice_fixture import MINIMAL_NOTICE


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
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "vocab_size": 16,
        "auto_map": dict(CANONICAL_AUTO_MAP),
    }
    if "auto_map" not in cfg:
        cfg = {**cfg, "auto_map": dict(CANONICAL_AUTO_MAP)}
    (rel_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for fname in ("configuration_orrery.py", "modeling_orrery.py", "tokenizer.json", "model.safetensors"):
        (rel_dir / fname).write_text("stub", encoding="utf-8")
    (rel_dir / "LICENSE").write_text("MIT licence text\n", encoding="utf-8")
    (rel_dir / "NOTICE.md").write_text(MINIMAL_NOTICE, encoding="utf-8")
    for extra in extras:
        (rel_dir / extra).write_text("stub", encoding="utf-8")
    card_tags = tags if tags is not None else ["orrery", "custom_code"]
    tag_yaml = "\n".join(f"- {t}" for t in card_tags)
    (rel_dir / "README.md").write_text(f"---\nlicense: mit\ntags:\n{tag_yaml}\n---\n# Model\n", encoding="utf-8")
    return rel_dir


def _write_valid_gguf(
    path: Path,
    *,
    tensor_name: str = "blk.0.attn_q.weight",
    embedding_length: int = 8,
    block_count: int = 1,
    vocab_size: int = 16,
) -> Path:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 1, 4)  # version=3, n_tensors=1, n_kv=4
    # general.architecture = "qwen3", then the dimensions that tie it to a release config
    buf += pack_str("general.architecture")
    buf += struct.pack("<I", 8)  # string type
    buf += pack_str("qwen3")
    for key, value in (
        ("qwen3.embedding_length", embedding_length),
        ("qwen3.block_count", block_count),
        ("qwen3.vocab_size", vocab_size),
    ):
        buf += pack_str(key) + struct.pack("<II", 4, value)  # uint32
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
                "files": {
                    "train.jsonl": {
                        "rows": 1,
                        "sha256": hashlib.sha256(train_jsonl.read_bytes()).hexdigest(),
                        "blocked_hits": blocked_hits,
                    }
                },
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

        def list_repo_files(self, **kw):
            return []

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

REPO_ROOT = Path(__file__).resolve().parents[2]
_HF_CLOUD_DIR = REPO_ROOT / "orrery-zero" / "hf_cloud"


@pytest.fixture(autouse=True)
def _isolated_hf_state(tmp_path_factory, monkeypatch):
    """Point the HF Jobs spend ledger and work root at temp locations for the hf_cloud tests (never repo-wide)."""
    base = tmp_path_factory.mktemp("hf-state")
    (base / "work").mkdir()
    monkeypatch.setenv("ORRERY_HF_SPEND_LEDGER", str(base / "spend-ledger.json"))
    monkeypatch.setenv("ORRERY_WORK_ROOT", str(base / "work"))
    # The launcher resolves the job's dependencies for Linux with uv (network). Tests never do that implicitly: the
    # controller's resolver is replaced here; the real one is exercised only by the opt-in ORRERY_NET_TESTS test.
    for p_str in (str(_HF_CLOUD_DIR), str(REPO_ROOT)):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)
    import hf_jobs_burst as _controller_burst  # type: ignore[import-not-found]

    monkeypatch.setattr(
        _controller_burst,
        "resolve_linux_dependencies",
        lambda deps, python_version="3.12", **kw: {
            "platform": "x86_64-manylinux_2_28", "python": str(python_version), "packages": len(list(deps)), "versions": {}
        },
    )


def _bound_proof_json(data_dir) -> str:
    """A minimal passing proof bound to the staged data manifest (the worker and stage both require the binding)."""
    return json.dumps(
        {
            "blocked_hits": 0,
            "eval_sources_checked_count": 38,
            "data_manifest_sha256": hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest(),
        }
    )


def _bind_proof(proof_path, data_dir) -> None:
    """Add the data-manifest binding to an existing fixture proof file."""
    proof = json.loads(Path(proof_path).read_text(encoding="utf-8"))
    proof["data_manifest_sha256"] = hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
    Path(proof_path).write_text(json.dumps(proof), encoding="utf-8")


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
    for pkg in ("transformers>=5.25.0", "torch>=2.13.0", "gradio", "spaces", "safetensors"):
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
    monkeypatch.setenv("ORRERY_ALLOWED_LOCAL_PATHS", str(tmp_path))
    resolved_local, is_local = app.resolve_model_source(str(local_ckpt))
    assert is_local is True and resolved_local == str(local_ckpt.resolve())

    monkeypatch.setenv("ORRERY_MODEL_ID", "natew/orrery-zero-1b")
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

    from orrery.modeling_orrery import OrreryForCausalLM

    monkeypatch.setattr(
        transformers.PreTrainedTokenizerFast,
        "from_pretrained",
        staticmethod(lambda path, **kw: seen_calls.append({"tok": kw}) or FakeTokenizer()),
    )
    monkeypatch.setattr(
        OrreryForCausalLM,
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
    assert seen_calls[0]["tok"]["trust_remote_code"] is False
    assert seen_calls[0]["tok"]["local_files_only"] is True
    assert seen_calls[1]["model"]["trust_remote_code"] is False
    assert seen_calls[2]["generate_v3_kwargs"]["k"] == 3
    assert seen_calls[2]["generate_v3_kwargs"]["newline_token_ids"] == [99]


def test_hf_jobs_burst_dry_run_default_and_flavors():
    burst = _load_module_from_path("_test_hf_jobs_burst", _HF_CLOUD_DIR / "hf_jobs_burst.py")
    ct = _load_module_from_path("_test_ct_parsers", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    from orrery import train_lm

    expected_flavors = {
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
        "h200": 5.00,
        "h200x2": 10.00,
        "h200x4": 20.00,
        "h200x8": 40.00,
    }
    table = {row["flavor"]: row for row in burst.pricing_table()}
    assert set(table) == set(expected_flavors)
    for flavor, rate in expected_flavors.items():
        assert table[flavor]["hourly_usd_est"] == pytest.approx(rate, abs=1e-6)
        assert table[flavor]["hf_flavor"] == flavor

    assert burst.PRO_MONTHLY_CREDITS_USD == pytest.approx(2.00)
    assert burst.DEFAULT_CREDIT_CAP_USD == pytest.approx(1.77)
    assert burst.DEFAULT_FLAVOR == "rtx-pro-6000"
    assert burst.DEFAULT_BURST_SCRIPT == "orrery-zero/hf_cloud/orrery_cloud_train.py"
    assert burst.resolve_flavor("l40s-1x")[0] == "l40sx1"

    # B4 + T1: No multi-GPU (2x/4x/8x) profiles exist; EVERY profile parses cleanly through worker + train_lm argparse
    assert "max-9b-fp8" not in burst.BURST_PROFILES
    worker_parser = ct._build_remote_worker_parser()
    lm_parser = train_lm.build_arg_parser()
    for prof_name, prof in burst.BURST_PROFILES.items():
        assert not burst._is_multi_gpu_flavor(prof["recommended_flavor"]), prof_name
        w_args = worker_parser.parse_args(
            ["--remote-worker", "--staging-repo", "u/s", "--checkpoint-repo", "u/c", "--profile", prof_name, *prof["default_args"]]
        )
        assert w_args.preset == prof["preset"]
        lm_args = lm_parser.parse_args(prof["default_args"])
        assert lm_args.preset == prof["preset"]

    assert burst.BURST_PROFILES["free-credit-smoke"]["preset"] == "zero-core-smoke-60m"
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
    assert res["model_param_summary"]["preset"] == "zero-core-150m-hybrid"
    assert res["uv_run_command"][:6] == ["hf", "jobs", "uv", "run", "--flavor", "l40sx1"]
    assert "--timeout" in res["uv_run_command"] and "30m" in res["uv_run_command"]

    # Default free-credit-smoke uses zero-core-smoke-60m (39.33M <= 150M cap) and 35m ($1.6042 <= $1.77)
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
    assert smoke_spec["model_param_summary"]["total_params"] == 39_331_328
    assert smoke_spec["model_param_summary"]["max_params"] == 150_000_000
    assert "name" not in smoke_spec["run_uv_job_kwargs"]["labels"]
    assert "name" not in smoke_spec["run_job_kwargs"]["labels"]
    assert smoke_spec["run_uv_job_kwargs"]["name"] == "smoke-job"

    # T1: --max-params rejects oversized presets; B4: multi-GPU flavor refused without allow_multi_gpu
    with pytest.raises(ValueError, match="exceeding max_params"):
        burst.build_burst_job_spec(flavor="rtx-pro-6000", max_minutes=30, preset="zero-core-350m-gqa", max_params=150_000_000)
    with pytest.raises(ValueError, match="Multi-GPU"):
        burst.build_burst_job_spec(flavor="rtx-pro-6000x2", max_minutes=10)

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
        profile="core-150m-gqa",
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
# 6. orrery_cloud_train.py bootstrap, B1-B6, T1-T8 offline remediation tests
# --------------------------------------------------------------------------------------


_MICRO_PRESET_TEST = {
    "hidden_size": 48,
    "intermediate_size": 96,
    "num_prelude_layers": 0,
    "num_trunk_layers": 2,
    "num_coda_layers": 0,
    "num_recursions": 1,
    "max_recursions": 1,
    "prelude_layer_types": [],
    "trunk_layer_types": ["gqa", "gqa"],
    "coda_layer_types": [],
    "num_attention_heads": 3,
    "num_key_value_heads": 1,
    "deltanet_heads": 3,
    "deltanet_head_dim": 16,
    "deltanet_chunk_size": 8,
    "deltanet_decay_mode": "mamba2",
    "loop_lora_rank": 0,
    "use_loop_cond": False,
    "use_prelude_injection": False,
    "use_mor_gating": False,
    "use_engram": False,
    "num_experts": 1,
    "logit_softcap": 0.0,
    "use_chunked_ce": True,
    "use_value_residual": False,
    "max_position_embeddings": 64,
}


def _make_cloud_shard_bundle(base_dir: Path, *, vocab_size: int = 512, seq_len: int = 16) -> tuple[Path, Path]:
    """Create a 40-special code tokenizer and pretokenized format-2 .bin shards."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from orrery import train_lm
    from orrery.data_pipeline import prepare_shards

    base_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = base_dir / "tokenizer"
    data_dir = base_dir / "data"
    tok_docs = [
        {"text": f"def fn_{i}(a_{i}, b_{i}):\n    out = a_{i} + b_{i} * {(i % 7) + 1}\n    return out\n"}
        for i in range(120)
    ]
    pq_file = base_dir / "tok.parquet"
    pq.write_table(pa.table({"text": [d["text"] for d in tok_docs]}), pq_file)
    train_lm.build_or_load_tokenizer(
        tok_dir,
        dataset_name="synthetic/cloud-test",
        dataset_config="v1",
        vocab_size=vocab_size,
        sample_bytes=65536,
        seed=1337,
        data_files=str(pq_file),
    )
    train_docs = [
        {"text": f"def worker_fn_{i}(x):\n    val = (x + {i}) * 3\n    return val ^ {(i % 11) + 1}\n"}
        for i in range(160)
    ]
    prepare_shards(
        out_dir=data_dir,
        tokenizer_dir=tok_dir,
        dataset="synthetic/cloud-test",
        config="v1",
        skip_tokenizer_docs=0,
        val_docs=16,
        train_tokens=max(seq_len * 128, 2048),
        shard_tokens=max(seq_len * 64, 1024),
        dataset_iter=train_docs,
    )
    return tok_dir, data_dir


def _build_fake_hub_state():
    """In-memory fake HF Hub repo for testing staging, commit ordering (B3), and slow uploads (B5)."""
    repos: dict[str, dict[str, bytes]] = {}
    commit_log: list[dict] = []

    class FakeHubApi:
        def __init__(self, *, commit_sleep_s: float = 0.0):
            self.commit_sleep_s = float(commit_sleep_s)

        def list_repo_files(self, repo_id, repo_type=None, token=None):
            return list(repos.get(repo_id, {}))

        def create_repo(self, **kw):
            repos.setdefault(kw["repo_id"], {})
            commit_log.append({"op": "create_repo", **kw})

        def repo_info(self, repo_id, repo_type=None, token=None):
            return type("RepoInfo", (), {"private": True})()

        def create_commit(self, **kw):
            if self.commit_sleep_s > 0:
                import time

                time.sleep(self.commit_sleep_s)
            repo = repos.setdefault(kw["repo_id"], {})
            op_paths: list[str] = []
            for op in kw["operations"]:
                if type(op).__name__ == "CommitOperationDelete":
                    repo.pop(op.path_in_repo, None)
                    op_paths.append(f"-{op.path_in_repo}")
                    continue
                src = op.path_or_fileobj
                if isinstance(src, (str, Path)):
                    data = Path(src).read_bytes()
                else:
                    data = src.read() if hasattr(src, "read") else bytes(src)
                repo[op.path_in_repo] = data
                op_paths.append(op.path_in_repo)
            commit_log.append({"op": "create_commit", "repo_id": kw["repo_id"], "paths": op_paths})
            return type("Commit", (), {"commit_url": f"https://huggingface.co/{kw['repo_id']}/commit/{len(commit_log)}"})()

    def file_downloader(*, repo_id: str, filename: str, repo_type: str, local_dir: str, token=None):
        repo = repos.get(repo_id, {})
        if filename not in repo:
            raise FileNotFoundError(f"404 Entry Not Found: {repo_id}/{filename}")
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(repo[filename])
        return str(dst)

    return repos, commit_log, FakeHubApi, file_downloader


def test_cloud_train_setup_md_and_preflight(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants as hf_constants

    setup_text = (_HF_CLOUD_DIR / "SETUP.md").read_text(encoding="utf-8")
    for tok in ("preflight", "stage", "launch", "status", "logs", "cancel", "pull", "rtx-pro-6000", "0.43-0.54B"):
        assert tok in setup_text
    assert "2B-3.5B tokens" not in setup_text

    ct = _load_module_from_path("_test_orrery_cloud_train", _HF_CLOUD_DIR / "orrery_cloud_train.py")

    # Missing proof -> proof_verified False
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(hf_constants, "HF_TOKEN_PATH", str(tmp_path / "missing_tok"))
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    missing_pre = ct.run_preflight(proof_path=tmp_path / "missing.json")
    assert missing_pre["ready"] is False
    assert missing_pre["proof_verified"] is False
    assert missing_pre["recommended_flavor"] == "rtx-pro-6000"
    assert len(missing_pre["pricing_table"]) == 23

    # T3: Run all 6 training preflight checks on CPU and emit JSON receipt
    _, proof_path, _ = _make_factory_fixture(tmp_path, blocked_hits=0)
    secret = "hf_CloudPreflightSecret777"

    class ProApi:
        def whoami(self):
            return {"type": "user", "name": "natew", "isPro": True}

    receipt_path = tmp_path / "preflight_receipt.json"
    ok_pre = ct.run_preflight(
        proof_path=proof_path,
        token=secret,
        api=ProApi(),
        run_checks=True,
        device_spec="cpu",
        overfit_max_steps=160,
        receipt_out=receipt_path,
        use_micro_for_tests=True,
        min_throughput_tok_s=None,  # CPU speed is machine dependent: informational here, enforced in its own test
    )
    assert ok_pre["ready"] is True
    assert ok_pre["authenticated"] is True
    assert ok_pre["is_pro"] is True
    assert ok_pre["proof_verified"] is True
    assert secret not in json.dumps(ok_pre)
    tp = ok_pre["training_preflight"]
    assert tp["passed"] is True
    assert tp["checks"]["init_ce"]["abs_diff"] <= 0.3
    assert tp["checks"]["single_batch_overfit"]["final_ce"] < 0.05
    assert tp["checks"]["optimizer_group_grads"]["ok"] is True
    assert tp["checks"]["resume_equivalence"]["max_step_loss_diff"] <= 1e-5
    assert tp["checks"]["heldout_eval"]["template_overlap_hits"] == 0
    assert receipt_path.is_file()


def test_cloud_train_stage_and_launch_dry_run_and_execute(tmp_path):
    ct = _load_module_from_path("_test_orrery_cloud_train_stage", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    _, proof_path, manifest_path = _make_factory_fixture(tmp_path, blocked_hits=0, separate_factory_dir=True)
    _bind_proof(proof_path, data_dir)
    # Stray files in data_dir must never be staged
    (data_dir / ".env").write_text("HF_TOKEN=secret", encoding="utf-8")
    (data_dir / "bad.pt").write_bytes(b"pt")

    # T2: Staging without a tokenizer fails hard
    with pytest.raises(ValueError, match="tokenizer"):
        ct.stage_training_bundle(
            staging_repo="u/orrery-zero-staging",
            data_dir=data_dir,
            proof_path=proof_path,
            tokenizer_path=None,
            dry_run=True,
        )

    # T2: Staging with a tampered tokenizer mismatched against manifest.json fails hard
    bad_tok = tmp_path / "bad_tok"
    bad_tok.mkdir()
    (bad_tok / "tokenizer.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ct.stage_training_bundle(
            staging_repo="u/orrery-zero-staging",
            data_dir=data_dir,
            proof_path=proof_path,
            tokenizer_path=bad_tok,
            dry_run=True,
        )

    # Nonzero blocked_hits refuses staging
    _, bad_proof, _ = _make_factory_fixture(tmp_path / "dirty", blocked_hits=1)
    with pytest.raises(ValueError, match="blocked_hits=1"):
        ct.stage_training_bundle(
            staging_repo="u/orrery-zero-staging",
            proof_path=bad_proof,
            tokenizer_path=tok_dir,
            dry_run=True,
        )

    plan = ct.stage_training_bundle(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        data_dir=data_dir,
        proof_path=proof_path,
        manifest_path=manifest_path,
        tokenizer_path=tok_dir,
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["executed"] is False
    assert plan["private"] is True
    assert plan["blocked_hits"] == 0
    assert "DECONTAMINATION-PROOF-ZERO.json" in plan["files"]
    assert "FACTORY-MANIFEST.json" in plan["files"]
    assert "orrery/train_lm.py" in plan["files"]
    assert "tokenizer/tokenizer.json" in plan["files"]
    assert "data/manifest.json" in plan["files"]
    assert "data/.env" not in plan["files"]
    assert "data/bad.pt" not in plan["files"]

    stage_calls: list[dict] = []

    class FakeApi:
        def create_repo(self, **kw):
            stage_calls.append({"create_repo": kw})

        def list_repo_files(self, **kw):
            return []

        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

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
        tokenizer_path=tok_dir,
        dry_run=False,
        token="hf_StageSecret111",
        api=FakeApi(),
    )
    assert uploaded_stage["executed"] is True
    assert len(stage_calls) == 3

    # Single launch path: free-credit-smoke -> zero-core-smoke-60m, 35m ($1.6042 <= $1.77), prints params
    dry_launch = ct.launch_cloud_training(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        profile="free-credit-smoke",
    )
    assert dry_launch["dry_run"] is True
    assert dry_launch["flavor"] == "rtx-pro-6000"
    assert dry_launch["preset"] == "zero-core-smoke-60m"
    assert dry_launch["model_param_summary"]["total_params"] == 39_331_328
    assert dry_launch["max_minutes"] == 35
    assert dry_launch["estimated_cost_usd"] == pytest.approx(1.6042, abs=1e-4)
    assert "--launch-epoch" in dry_launch["run_uv_job_kwargs"]["script_args"]
    assert "secrets" not in dry_launch["run_uv_job_kwargs"]

    # CLI launch --profile free-credit-smoke dry-run works without explicit repos
    cli_dry_launch = ct.main(["launch", "--profile", "free-credit-smoke"])
    assert cli_dry_launch["dry_run"] is True
    assert cli_dry_launch["max_minutes"] == 35
    assert cli_dry_launch["model_param_summary"]["total_params"] == 39_331_328
    with pytest.raises(ValueError, match=r"1\.77"):
        ct.main(["launch", "--profile", "free-credit-smoke", "--max-minutes", "40"])
    with pytest.raises(ValueError, match="--staging-repo"):
        ct.main(["launch", "--profile", "free-credit-smoke", "--execute"])

    secret_tok = "hf_LaunchSecret222"
    exec_launch = ct.launch_cloud_training(
        staging_repo="u/orrery-zero-staging",
        checkpoint_repo="u/orrery-zero-checkpoints",
        profile="free-credit-smoke",
        total_tokens=4_000_000,
        execute=True,
        token=secret_tok,
        api=FakeApi(),
        spend_ledger_override=True,
        allow_owner_token_in_job=True,
    )
    assert exec_launch["executed"] is True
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
    assert ct.job_status(job_id="j42", api=api)["job"]["id"] == "j42"
    lines = ct.job_logs(job_id="j42", tail=20, api=api)
    assert "hf_LeakInLogShouldRedact999" not in "\n".join(lines) and "[REDACTED]" in lines[1]
    assert ct.cancel_cloud_job(job_id="j42", api=api)["canceled"] is True

    with pytest.raises(ValueError, match="outside REPO"):
        ct.pull_cloud_checkpoint(checkpoint_repo="u/ckpt", run_name="r1", out_root=ct.REPO_ROOT / "bad_place")


def test_b1_standalone_bootstrap_and_t2_tampered_tokenizer(tmp_path):
    """B1 + T2: Copy ONLY orrery_cloud_train.py to isolated empty dir; run pure-stdlib worker & check SHA failure."""
    import shutil
    import subprocess
    import sys

    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    isolated_dir = tmp_path / "isolated_container"
    isolated_dir.mkdir()
    isolated_script = isolated_dir / "orrery_cloud_train.py"
    shutil.copy2(_HF_CLOUD_DIR / "orrery_cloud_train.py", isolated_script)

    # Verify importing isolated script imports zero non-stdlib modules
    probe_code = (
        "import sys; sys.path=['', r'" + str(isolated_dir) + "'] + [p for p in sys.path if 'publish-orrery' not in p]; "
        "import orrery_cloud_train as m; "
        "bad = [k for k in sys.modules if k == 'orrery' or k.startswith(('orrery.', 'torch', 'huggingface_hub', 'hf_jobs_burst'))]; "
        "assert not bad, bad; assert m.REPO_ROOT is None"
    )
    proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout

    # Load from isolated path (outside REPO) and run worker mode writing staged bundle via fake downloader
    iso_ct = _load_module_from_path("_iso_cloud_train_b1", isolated_script)
    assert iso_ct.REPO_ROOT is None

    def _stage_bundle(tamper_tok: bool = False):
        def _dl(*, repo_id, repo_type, local_dir, token=None, allow_patterns=None):
            dst = Path(local_dir)
            (dst / "orrery").mkdir(parents=True, exist_ok=True)
            for p in (REPO_ROOT / "orrery").glob("*.py"):
                shutil.copy2(p, dst / "orrery" / p.name)
            shutil.copytree(tok_dir, dst / "tokenizer", dirs_exist_ok=True)
            shutil.copytree(data_dir, dst / "data", dirs_exist_ok=True)
            if tamper_tok:
                raw_tok = json.loads((dst / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
                raw_tok["added_tokens"][0]["content"] = "<tampered_tok>"
                (dst / "tokenizer" / "tokenizer.json").write_text(json.dumps(raw_tok), encoding="utf-8")
            (dst / "DECONTAMINATION-PROOF-ZERO.json").write_text(
                _bound_proof_json(data_dir), encoding="utf-8"
            )
            return str(dst)

        return _dl

    _, _, FakeHubApi, file_dl = _build_fake_hub_state()
    with pytest.raises(ValueError, match="Tokenizer SHA-256 mismatch"):
        iso_ct.run_remote_worker(
            staging_repo="u/s",
            checkpoint_repo="u/c",
            preset="tiny",
            max_minutes=10,
            steps=2,
            seq_len=16,
            batch_size=1,
            grad_accum=1,
            device_spec="cpu",
            work_dir=tmp_path / "w_bad",
            api=FakeHubApi(),
            downloader=_stage_bundle(tamper_tok=True),
            file_downloader=file_dl,
            force_single_process=True,
        )

    # Now train with micro preset injected on valid staged bundle
    from orrery import train_lm

    orig_tiny = dict(train_lm.PRESETS["tiny"])
    train_lm.PRESETS["tiny"] = dict(_MICRO_PRESET_TEST)
    try:
        rec = iso_ct.run_remote_worker(
            staging_repo="u/s",
            checkpoint_repo="u/c",
            preset="tiny",
            max_minutes=10,
            steps=2,
            seq_len=16,
            batch_size=2,
            grad_accum=1,
            warmup=1,
            eval_every=0,
            save_state_every=1,
            device_spec="cpu",
            work_dir=tmp_path / "w_ok",
            api=FakeHubApi(),
            downloader=_stage_bundle(tamper_tok=False),
            file_downloader=file_dl,
            force_single_process=True,
        )
        assert rec["steps_completed"] == 2
        assert rec["uploaded"] is True
        assert rec["tokens_seen"] == 64
    finally:
        train_lm.PRESETS["tiny"] = orig_tiny


def test_b2_b3_real_trainer_resume_and_ignore_minus100(tmp_path, monkeypatch):
    """B2 + B3: Distinct batch hashes per step, bit-identical -100 ignore_index, and 2-burst remote resume <= 1e-5."""
    import shutil
    import torch
    from orrery import train_lm
    from orrery.checkpointing import load_state_file
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    ct = _load_module_from_path("_test_cloud_b2_b3", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))

    # B2(b): Appending -100-masked padding leaves CE loss bit-identical
    m_cfg = OrreryConfig(vocab_size=512, **_MICRO_PRESET_TEST)
    torch.manual_seed(9)
    mod = OrreryForCausalLM(m_cfg).eval()
    base_ids = torch.randint(4, 500, (1, 16), dtype=torch.long)
    padded_ids = torch.cat([base_ids, torch.zeros((1, 8), dtype=torch.long)], dim=1)
    padded_lbl = torch.cat([base_ids, torch.full((1, 8), -100, dtype=torch.long)], dim=1)
    with torch.no_grad():
        loss_unpadded = float(mod(input_ids=base_ids, labels=base_ids, use_cache=False).loss.item())
        loss_padded = float(mod(input_ids=padded_ids, labels=padded_lbl, use_cache=False).loss.item())
    assert loss_unpadded == pytest.approx(loss_padded, abs=1e-7)

    # Record batch hashes across uninterrupted 6-step run
    batch_hashes: list[str] = []
    orig_next_batch = train_lm.PinnedShardLoader.next_batch

    def _spy_next_batch(self, dev):
        x, y = orig_next_batch(self, dev)
        batch_hashes.append(hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest())
        return x, y

    monkeypatch.setattr(train_lm.PinnedShardLoader, "next_batch", _spy_next_batch)
    straight_out = tmp_path / "straight"
    train_lm.main(
        [
            "--preset", "tiny", "--device", "cpu", "--data-dir", str(data_dir), "--tokenizer-dir", str(tok_dir),
            "--out", str(straight_out), "--optimizer", "muon", "--steps", "6", "--seq-len", "16", "--batch-size", "2",
            "--grad-accum", "1", "--warmup", "1", "--eval-every", "0", "--log-every", "1", "--save-state-every", "0",
            "--save-every-minutes", "0", "--skip-samples", "--seed", "1337",
        ]
    )
    assert len(batch_hashes) == 6
    assert len(set(batch_hashes)) == 6, "Every step must see distinct batches"
    ref_losses = [
        json.loads(ln)["loss"]
        for ln in (straight_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("event") == "train"
    ]
    assert len(ref_losses) == 6

    # B3: Two consecutive fake-hub bursts (steps=3 then steps=6) match uninterrupted 6-step losses within 1e-5
    repos, commit_log, FakeHubApi, file_dl = _build_fake_hub_state()

    def _dl_staged(*, repo_id, repo_type, local_dir, token=None, allow_patterns=None):
        dst = Path(local_dir)
        (dst / "orrery").mkdir(parents=True, exist_ok=True)
        for p in (REPO_ROOT / "orrery").glob("*.py"):
            shutil.copy2(p, dst / "orrery" / p.name)
        shutil.copytree(tok_dir, dst / "tokenizer", dirs_exist_ok=True)
        shutil.copytree(data_dir, dst / "data", dirs_exist_ok=True)
        (dst / "DECONTAMINATION-PROOF-ZERO.json").write_text(
            _bound_proof_json(data_dir), encoding="utf-8"
        )
        return str(dst)

    b1 = ct.run_remote_worker(
        staging_repo="u/s", checkpoint_repo="u/ckpt", preset="tiny", max_minutes=10, steps=3, seq_len=16,
        batch_size=2, grad_accum=1, warmup=1, eval_every=0, save_state_every=3, upload_every_minutes=0.002,
        device_spec="cpu", seed=1337, work_dir=tmp_path / "burst1", api=FakeHubApi(), downloader=_dl_staged,
        file_downloader=file_dl, force_single_process=True,
    )
    assert b1["steps_completed"] == 3
    assert "state/step_000003/training_state.pt" in repos["u/ckpt"]
    assert "latest.json" in repos["u/ckpt"]
    # Pointer latest.json must be written AFTER state payload commit (B3)
    commit_paths = [c["paths"] for c in commit_log if c["op"] == "create_commit"]
    state_indices = [i for i, p in enumerate(commit_paths) if "state/step_000003/training_state.pt" in p]
    latest_indices = [i for i, p in enumerate(commit_paths) if "latest.json" in p]
    assert state_indices and latest_indices
    assert state_indices[-1] < latest_indices[-1]
    for li in latest_indices:
        assert li > 0 and any(p.startswith("state/step_") and p.endswith("/training_state.pt") for p in commit_paths[li - 1])

    saved_pt = tmp_path / "burst1_state.pt"
    saved_pt.write_bytes(repos["u/ckpt"]["state/step_000003/training_state.pt"])
    loaded = load_state_file(saved_pt)
    for req_key in ("optimizer_state_dict", "step", "loader_state_dict", "rng_state"):
        assert req_key in loaded
    assert loaded["loader_state_dict"]["cursor"] == 3 * 32

    # Note: Train burst 2 on fresh work_dir using 6-step schedule matching uninterrupted run; pass --steps 6 & resume state!
    # We run burst 1 cleanly with steps=6 + --max-seconds or pre-set latest? Wait: validate_resume_config checks steps!
    # Re-run a 2-burst pair where BOTH bursts pass steps=6 (burst 1 stops at step 3 via max_steps/state & burst 2 completes 4..6)!
    repos.clear()
    commit_log.clear()
    out_b1 = tmp_path / "b1_exact"
    try:
        orig_fwd = train_lm.OrreryForCausalLM.forward
        calls = {"n": 0}

        def stop_at_4(self, *a, **kw):
            out = orig_fwd(self, *a, **kw)
            if self.training:
                calls["n"] += 1
                if calls["n"] == 4:
                    raise KeyboardInterrupt
            return out

        monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", stop_at_4)
        with pytest.raises(KeyboardInterrupt):
            train_lm.main(
                [
                    "--preset", "tiny", "--device", "cpu", "--data-dir", str(data_dir), "--tokenizer-dir", str(tok_dir),
                    "--out", str(out_b1), "--optimizer", "muon", "--steps", "6", "--seq-len", "16", "--batch-size", "2",
                    "--grad-accum", "1", "--warmup", "1", "--eval-every", "0", "--log-every", "1", "--save-state-every", "1",
                    "--skip-samples", "--seed", "1337",
                ]
            )
    finally:
        monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", orig_fwd)

    ct._upload_training_state_snapshot(
        api_obj=FakeHubApi(),
        checkpoint_repo="u/ckpt",
        local_state_file=out_b1 / "training_state.pt",
        step=3,
        run_id="b1",
        work_dir=tmp_path,
        token=None,
    )
    b2 = ct.run_remote_worker(
        staging_repo="u/s", checkpoint_repo="u/ckpt", preset="tiny", max_minutes=10, steps=6, seq_len=16,
        batch_size=2, grad_accum=1, warmup=1, eval_every=0, save_state_every=1, upload_every_minutes=0.002,
        device_spec="cpu", seed=1337, work_dir=tmp_path / "burst2", api=FakeHubApi(), downloader=_dl_staged,
        file_downloader=file_dl, force_single_process=True,
    )
    assert b2["resumed_from_remote"]["step"] == 3
    assert b2["steps_completed"] == 6
    b1_losses = [
        json.loads(ln)["loss"]
        for ln in (out_b1 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("event") == "train"
    ]
    b2_losses = [
        json.loads(ln)["loss"]
        for ln in (tmp_path / "burst2" / "train_out" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("event") == "train"
    ]
    combined = b1_losses + b2_losses
    assert len(combined) == 6
    for s_idx, (got, ref) in enumerate(zip(combined, ref_losses), 1):
        assert got == pytest.approx(ref, abs=1e-5), f"step {s_idx}: got={got}, ref={ref}"


_B4_RANK_DEADLINE_S = 600


def _b4_cleanup_ranks(processes):
    errors = []

    def attempt(operation, *args):
        for _ in range(2):
            try:
                return operation(*args)
            except BaseException as exc:
                errors.append(exc)

    started = [process for process in processes if process.pid is not None]
    for process in started:
        attempt(process.kill)
    for process in started:
        attempt(process.join, 10)
    exitcodes = [attempt(getattr, process, "exitcode") for process in processes]
    for process in processes:
        attempt(process.close)  # Also reports a child still alive after the bounded join.
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("DDP rank cleanup failed", errors)
    return exitcodes


def test_b4_two_rank_gloo_cpu_ddp_matches_parameters(tmp_path, monkeypatch):
    """B4: 2-rank gloo CPU DDP (3 steps, grad_accum=2) processes disjoint shards & matches weights cleanly."""
    import multiprocessing as mp
    from multiprocessing.connection import wait
    import signal
    import socket
    import time

    # Prepend the repo last so package imports take precedence over the helper directory.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from _orrery_b4_rank import _b4_gloo_rank

    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    ctx = mp.get_context("spawn")
    for attempt in range(2):
        # Closing the probe leaves a small race, so retry a failed bind once.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        out_dir = tmp_path / f"ddp_out_{attempt}"
        out_dir.mkdir()
        cancel_peer = ctx.Semaphore(0) if attempt == 0 else None
        processes = [
            ctx.Process(
                target=_b4_gloo_rank,
                args=(rank, port, data_dir, tok_dir, out_dir, _MICRO_PRESET_TEST, cancel_peer if rank == 1 else None),
            )
            for rank in range(2)
        ]
        # Hang guard only: each spawned rank imports torch+transformers+fla (30-150 s on a loaded Windows box).
        deadline = time.monotonic() + _B4_RANK_DEADLINE_S
        failures = []
        interrupted = False

        def record_interrupt(_signum, _frame):
            nonlocal interrupted
            interrupted = True

        # Defer SIGINT until every child has been accounted for, including during Process.start().
        old_handler = signal.signal(signal.SIGINT, record_interrupt)
        try:
            pending = {}
            for process in processes:
                if interrupted:
                    break
                process.start()
                pending[process.sentinel] = process
            while pending and not interrupted:
                if any(process.exitcode not in (None, 0) for process in processes):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failures.append(f"DDP ranks exceeded the shared {_B4_RANK_DEADLINE_S} second deadline")
                    break
                for sentinel in wait(list(pending), timeout=min(0.1, remaining)):
                    if pending[sentinel].exitcode is not None:
                        del pending[sentinel]
            # A peer connection failure can exit before rank 0 finishes reporting its bind failure.
            if (
                attempt == 0 and not interrupted and processes[1].exitcode == 1
                and (out_dir / "rank_1_connect.error").is_file() and processes[0].exitcode is None
            ):
                processes[0].join(min(10, max(0, deadline - time.monotonic())))
            before_cleanup = [process.exitcode for process in processes]
            reported = {p.name for p in out_dir.glob("*.error")}
            retry_collision = (
                attempt == 0 and not failures and before_cleanup[0] == 1
                and "port_in_use.error" in reported
            )
            if retry_collision and not interrupted and before_cleanup[1] is None:
                if reported == {"port_in_use.error"}:
                    cancel_peer.release()
                processes[1].join(min(10, max(0, deadline - time.monotonic())))
        finally:
            try:
                exitcodes = _b4_cleanup_ranks(processes)
            finally:
                signal.signal(signal.SIGINT, old_handler)
                if interrupted:
                    raise KeyboardInterrupt

        errors = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in sorted(out_dir.glob("*.error"))}
        peer_connect_failed = exitcodes[1] == 1 and "rank_1_connect.error" in errors
        if (
            retry_collision and errors.keys() <= {"port_in_use.error", "rank_1_connect.error"}
            and (exitcodes[1] == 0 or peer_connect_failed)
        ):
            continue
        failures.extend(f"DDP rank {rank} exited with code {code}" for rank, code in enumerate(exitcodes) if code != 0)
        if failures or errors:
            pytest.fail("\n".join([*failures, *errors.values()]))
        break

    import torch

    r0 = torch.load(out_dir / "rank_0.pt", weights_only=True)
    r1 = torch.load(out_dir / "rank_1.pt", weights_only=True)
    assert r0["steps"] == r1["steps"] == 3
    # 3 steps * grad_accum=2 * 2 ranks * (2 * 16 = 32 tokens) = 384 global tokens (accurate, NOT N-fold wrong)
    assert r0["tokens_seen"] == r1["tokens_seen"] == 3 * 2 * 2 * 32
    assert len(r0["hashes"]) == len(r1["hashes"]) == 6
    assert set(r0["hashes"]).isdisjoint(set(r1["hashes"])), "DDP ranks must read disjoint shards"
    assert set(r0["weights"]) == set(r1["weights"])
    for k in r0["weights"]:
        torch.testing.assert_close(r0["weights"][k], r1["weights"][k], atol=1e-6, rtol=1e-5, msg=k)


def test_b5_wall_deadline_with_slow_upload_and_sigterm_flush(tmp_path, monkeypatch):
    """B5: (a) Fake API sleeping triggers dynamic margin stop before deadline; (b) SIGTERM flushes loadable state."""
    import os
    import shutil
    import subprocess
    import sys
    import time
    from orrery import train_lm
    from orrery.checkpointing import load_state_file

    ct = _load_module_from_path("_test_cloud_b5", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))

    repos, _, FakeHubApi, file_dl = _build_fake_hub_state()

    def _dl_staged(*, repo_id, repo_type, local_dir, token=None, allow_patterns=None):
        dst = Path(local_dir)
        (dst / "orrery").mkdir(parents=True, exist_ok=True)
        for p in (REPO_ROOT / "orrery").glob("*.py"):
            shutil.copy2(p, dst / "orrery" / p.name)
        shutil.copytree(tok_dir, dst / "tokenizer", dirs_exist_ok=True)
        shutil.copytree(data_dir, dst / "data", dirs_exist_ok=True)
        (dst / "DECONTAMINATION-PROOF-ZERO.json").write_text(
            _bound_proof_json(data_dir), encoding="utf-8"
        )
        return str(dst)

    # (a) Each create_commit sleeps 1.8s (3.6s/upload cycle); 3.0x margin = 10.8s stops training around ~7.2s of 18s budget!
    launch_ts = time.time()
    res = ct.run_remote_worker(
        staging_repo="u/s",
        checkpoint_repo="u/ckpt",
        preset="tiny",
        max_minutes=18.0 / 60.0,
        safety_margin_minutes=0.5 / 60.0,
        save_state_every=1,
        save_every_minutes=0.0,
        upload_every_minutes=0.002,
        launch_epoch=launch_ts,
        steps=5000,
        seq_len=16,
        batch_size=2,
        grad_accum=1,
        warmup=1,
        eval_every=0,
        allow_epochs=True,
        device_spec="cpu",
        work_dir=tmp_path / "w_slow_up",
        api=FakeHubApi(commit_sleep_s=1.8),
        downloader=_dl_staged,
        file_downloader=file_dl,
        force_single_process=True,
    )
    assert res["stopped_by_clock"] is True
    assert res["steps_completed"] < 5000
    assert res["background_upload_count"] >= 1
    assert res["upload_errors"] == []
    assert res["finished_before_deadline"] is True
    # The receipt's state upload records are exactly what the background thread (plus final flush) completed.
    assert len(res["state_uploads"]) == res["background_upload_count"] >= 1
    assert res["state_uploaded"] is True and res["uploaded"] is True
    last = res["state_uploads"][-1]
    hub = repos["u/ckpt"]
    assert last["pointer_sha256"] == hashlib.sha256(hub["latest.json"]).hexdigest()
    assert last["sha256"] == hashlib.sha256(hub[last["path"]]).hexdigest()
    assert json.loads(hub["latest.json"].decode("utf-8"))["path"] == last["path"]

    # (b) SIGTERM mid-training cleanly flushes loadable training_state.pt
    sig_out = tmp_path / "sigterm_out"
    sig_code = f'''
import signal, sys
from pathlib import Path
sys.path.insert(0, r"{REPO_ROOT}")
from orrery import train_lm
train_lm.PRESETS["tiny"] = {repr(_MICRO_PRESET_TEST)}
orig_fwd = train_lm.OrreryForCausalLM.forward
cnt = {{"n": 0}}
def fire_term(self, *a, **kw):
    out = orig_fwd(self, *a, **kw)
    if self.training:
        cnt["n"] += 1
        if cnt["n"] == 3:
            signal.raise_signal(signal.SIGTERM)
    return out
train_lm.OrreryForCausalLM.forward = fire_term
res = train_lm.main([
    "--preset", "tiny", "--device", "cpu", "--data-dir", r"{data_dir}", "--tokenizer-dir", r"{tok_dir}",
    "--out", r"{sig_out}", "--optimizer", "muon", "--steps", "10", "--seq-len", "16", "--batch-size", "2",
    "--grad-accum", "1", "--warmup", "1", "--eval-every", "0", "--log-every", "1", "--save-state-every", "0",
    "--save-every-minutes", "10", "--skip-samples", "--seed", "1337"
])
assert res["stopped_by_signal"] == "SIGTERM", res
assert res["steps_completed"] == 2
'''
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    sig_proc = subprocess.run([sys.executable, "-c", sig_code], capture_output=True, text=True, env=env, timeout=180)
    assert sig_proc.returncode == 0, sig_proc.stdout + "\n" + sig_proc.stderr
    state_pt = sig_out / "training_state.pt"
    assert state_pt.is_file()
    loaded_sig = load_state_file(state_pt)
    assert loaded_sig["step"] == 2


def test_t4_t6_t7_t8_b6_fp8_calibration_pins_and_smoke(tmp_path, monkeypatch):
    """T4 (strict --fp8), B6/T6 (calibrate + lr sweep), T7 (exact pins), T8 (smoke_orrery_zero_phase1)."""
    import shutil
    import torch
    from orrery import train_lm

    ct = _load_module_from_path("_test_cloud_t4_t8", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    burst = _load_module_from_path("_test_burst_t7", _HF_CLOUD_DIR / "hf_jobs_burst.py")

    # T4: strict=True fails hard when torchao is missing or fails
    real_import = __import__

    def _missing_torchao(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("torchao"):
            raise ImportError("torchao not installed")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _missing_torchao)
    with pytest.raises(RuntimeError, match="refusing silent BF16 fallback"):
        train_lm.maybe_enable_fp8(torch.nn.Sequential(torch.nn.Linear(256, 256)), strict=True)
    monkeypatch.undo()

    # T7: Verify exact pinned versions in requirements.txt & WORKER_DEPENDENCIES
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pin in ("torch==2.14.1", "torchao==0.18.0", "flash-linear-attention==0.6.0", "transformers==5.25.0"):
        assert pin in req_text
        assert pin in ct.WORKER_DEPENDENCIES
        assert pin in burst.WORKER_DEPENDENCIES

    # B6 + T6: calibration + LR sweep + min_tokens_per_usd gate
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))
    _, _, FakeHubApi, file_dl = _build_fake_hub_state()

    def _dl_staged(*, repo_id, repo_type, local_dir, token=None, allow_patterns=None):
        dst = Path(local_dir)
        (dst / "orrery").mkdir(parents=True, exist_ok=True)
        for p in (REPO_ROOT / "orrery").glob("*.py"):
            shutil.copy2(p, dst / "orrery" / p.name)
        shutil.copytree(tok_dir, dst / "tokenizer", dirs_exist_ok=True)
        shutil.copytree(data_dir, dst / "data", dirs_exist_ok=True)
        (dst / "DECONTAMINATION-PROOF-ZERO.json").write_text(
            _bound_proof_json(data_dir), encoding="utf-8"
        )
        return str(dst)

    cal_res = ct.run_remote_worker(
        staging_repo="u/s", checkpoint_repo="u/cal", preset="tiny", max_minutes=5.0, steps=10, seq_len=16,
        batch_size=2, grad_accum=1, warmup=1, eval_every=0, save_state_every=0, save_every_minutes=0.0,
        calibrate_minutes=0.02, min_tokens_per_usd=1.0, hourly_usd_est=2.75, lr_sweep=True,
        allow_projected_calibration=True,
        muon_lr_grid=(1e-3, 3e-3), adam_lr_grid=(3e-4, 6e-4), device_spec="cpu", work_dir=tmp_path / "w_cal",
        api=FakeHubApi(), downloader=_dl_staged, file_downloader=file_dl, force_single_process=True,
    )
    assert cal_res["calibration"]["measured_tok_s"] > 0
    assert cal_res["calibration"]["tokens_per_usd"] > 0
    assert cal_res["calibration"]["aborted_below_plan"] is False
    assert cal_res["calibration"]["projected"] is True
    assert cal_res["calibration"]["measured_device"] == cal_res["device"]
    assert len(cal_res["lr_sweep_table"]) == 2

    with pytest.raises(RuntimeError, match="min_tokens_per_usd"):
        ct.run_remote_worker(
            staging_repo="u/s", checkpoint_repo="u/cal2", preset="tiny", max_minutes=5.0, steps=4, seq_len=16,
            batch_size=2, grad_accum=1, warmup=1, eval_every=0, save_state_every=0, save_every_minutes=0.0,
            calibrate_minutes=0.02, min_tokens_per_usd=1e15, hourly_usd_est=2.75, device_spec="cpu",
            allow_projected_calibration=True,
            work_dir=tmp_path / "w_cal_fail", api=FakeHubApi(), downloader=_dl_staged, file_downloader=file_dl,
            force_single_process=True,
        )

    # T8: smoke_orrery_zero_phase1.py drives real train_lm.main (HybridMuonAdamW)
    smoke_mod = _load_module_from_path("_test_t8_smoke", REPO_ROOT / "orrery-zero" / "train" / "smoke_orrery_zero_phase1.py")
    t8_receipt = tmp_path / "t8_receipt.json"
    t8_res = smoke_mod.run_smoke(
        device_spec="cpu",
        steps=4,
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        out_dir=tmp_path / "t8_out",
        receipt_out=t8_receipt,
        tiny_smoke=True,
    )
    assert t8_res["trainer_entrypoint"] == "orrery.train_lm.main"
    assert t8_res["optimizer"] == "muon"
    assert t8_res["reload_max_abs_logit_diff"] == 0.0
    assert t8_res["push_to_hf_dry_run_returncode"] == 0
    assert t8_receipt.is_file()


# --------------------------------------------------------------------------------------
# 6b. Remaining cloud findings (T1, T3, NEW-1, NEW-2, NEW-3, NEW-6, NEW-7, --compile)
# --------------------------------------------------------------------------------------


def _staged_downloader(tok_dir: Path, data_dir: Path):
    import shutil

    def _dl(*, repo_id, repo_type, local_dir, token=None, allow_patterns=None):
        dst = Path(local_dir)
        (dst / "orrery").mkdir(parents=True, exist_ok=True)
        for p in (REPO_ROOT / "orrery").glob("*.py"):
            shutil.copy2(p, dst / "orrery" / p.name)
        shutil.copytree(tok_dir, dst / "tokenizer", dirs_exist_ok=True)
        shutil.copytree(data_dir, dst / "data", dirs_exist_ok=True)
        (dst / "DECONTAMINATION-PROOF-ZERO.json").write_text(
            _bound_proof_json(data_dir), encoding="utf-8"
        )
        return str(dst)

    return _dl


def test_t1_hf_jobs_burst_main_refuses_execute(capsys):
    burst = _load_module_from_path("_test_burst_t1_refuse", _HF_CLOUD_DIR / "hf_jobs_burst.py")
    with pytest.raises(ValueError, match="orrery_cloud_train.py launch"):
        burst.main(["--profile", "free-credit-smoke", "--max-minutes", "35", "--execute"])
    # dry-run stays available and unchanged
    res = burst.main(["--profile", "free-credit-smoke", "--max-minutes", "35"])
    assert res["executed"] is False


def test_new1_allow_multi_gpu_refused_and_new6_total_tokens_required(tmp_path):
    ct = _load_module_from_path("_test_cloud_new1_new6", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    with pytest.raises(ValueError, match="allow-multi-gpu"):
        ct.launch_cloud_training(profile="free-credit-smoke", flavor="rtx-pro-6000x2", allow_multi_gpu=True)
    with pytest.raises(ValueError, match="allow-multi-gpu"):
        ct.main(["launch", "--profile", "free-credit-smoke", "--allow-multi-gpu"])

    class Api:
        def repo_info(self, **kw):
            return type("Info", (), {"private": True})()

        def run_uv_job(self, **kw):
            return type("Job", (), {"id": "j", "url": "u"})()

    with pytest.raises(ValueError, match="--total-tokens"):
        ct.launch_cloud_training(
            staging_repo="u/s", checkpoint_repo="u/c", execute=True, token="hf_TotalTok123456", api=Api(),
            allow_owner_token_in_job=True,
        )
    ok = ct.launch_cloud_training(
        staging_repo="u/s", checkpoint_repo="u/c", total_tokens=5_000_000, execute=True,
        token="hf_TotalTok123456", api=Api(), spend_ledger_override=True, allow_owner_token_in_job=True,
    )
    assert ok["executed"] is True
    # Dry runs do not need a horizon, but carry it through when given
    dry = ct.launch_cloud_training(
        profile="free-credit-smoke", total_tokens=7_000_000, spend_ledger_path=tmp_path / "fresh-ledger.json"
    )
    args = dry["run_uv_job_kwargs"]["script_args"]
    assert args[args.index("--total-tokens") + 1] == "7000000"


def test_new3_launch_worker_args_flavor_gate_default_compile():
    ct = _load_module_from_path("_test_cloud_new3_args", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    import inspect

    assert ct.DEFAULT_MIN_TOKENS_PER_USD > 0
    assert (
        inspect.signature(ct.run_remote_worker).parameters["min_tokens_per_usd"].default == ct.DEFAULT_MIN_TOKENS_PER_USD
    )
    assert inspect.signature(ct.launch_cloud_training).parameters["min_tokens_per_usd"].default == ct.DEFAULT_MIN_TOKENS_PER_USD
    assert ct._build_remote_worker_parser().get_default("min_tokens_per_usd") == ct.DEFAULT_MIN_TOKENS_PER_USD

    dry = ct.launch_cloud_training(profile="free-credit-smoke", calibrate_minutes=1.0)
    a = dry["run_uv_job_kwargs"]["script_args"]
    assert a[a.index("--min-tokens-per-usd") + 1] == str(float(ct.DEFAULT_MIN_TOKENS_PER_USD))
    assert a[a.index("--flavor") + 1] == "rtx-pro-6000"
    assert "RTX PRO 6000" in a[a.index("--flavor-gpu") + 1]
    assert a[a.index("--hourly-usd-est") + 1] == "2.75"
    assert "--compile" in a and "--allow-projected-calibration" not in a
    a2 = ct.launch_cloud_training(
        profile="free-credit-smoke", compile=False, allow_projected_calibration=True
    )["run_uv_job_kwargs"]["script_args"]
    assert "--compile" not in a2 and "--allow-projected-calibration" in a2
    # CLI --no-compile
    a3 = ct.main(["launch", "--profile", "free-credit-smoke", "--no-compile"])["run_uv_job_kwargs"]["script_args"]
    assert "--compile" not in a3
    # CPU flavor defaults compile off
    a4 = ct.launch_cloud_training(profile="free-credit-smoke", flavor="cpu-upgrade")["run_uv_job_kwargs"]["script_args"]
    assert "--compile" not in a4

    m = ct._device_matches_flavor
    pro = "NVIDIA RTX PRO 6000 Blackwell 96GB GDDR7"
    assert m("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", pro) is True
    assert m("NVIDIA GeForce RTX 5070 Ti", pro) is False
    assert m("NVIDIA L40S", "NVIDIA L40S 48GB") is True
    assert m("NVIDIA L40S", "NVIDIA L4 24GB") is False
    assert m("cpu", "NVIDIA T4 16GB") is False
    assert m("NVIDIA T4", None) is False
    h200 = "NVIDIA H200 141GB HBM3e"
    assert m("NVIDIA H200", h200) is True and m("NVIDIA H200 NVL", h200) is True
    assert m("NVIDIA H100 80GB HBM3", h200) is False
    assert m("NVIDIA RTX PRO 6000 Blackwell Server Edition", pro) is True
    assert m("NVIDIA GeForce RTX 5070 Ti", h200) is False


def test_t3_preflight_real_shards_overlap_computed_throughput_enforced(tmp_path, monkeypatch):
    from orrery import train_lm

    ct = _load_module_from_path("_test_cloud_t3_real", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))
    common = dict(
        preset="tiny", data_dir=data_dir, tokenizer_dir=tok_dir, device_spec="cpu", seq_len=16, batch_size=2,
        overfit_max_steps=10, use_micro_for_tests=True,
    )

    # Real shards: the overlap check decodes real train/val text and enforces the throughput floor.
    res = ct.run_training_preflight_checks(min_throughput_tok_s=1e12, overlap_ngram_chars=24, **common)
    held = res["checks"]["heldout_eval"]
    assert held["overlap_source"] == "decoded_shards"
    assert held["overlap_computed"] is True
    assert held["overlap_val_sequences"] > 0 and held["overlap_train_sequences"] > 0
    assert held["template_overlap_hits"] > 0  # the fixture's val/train docs share a template -> check can FAIL
    assert held["ok"] is False
    tput = res["checks"]["throughput"]
    assert tput["ok"] is False and tput["informational"] is False and tput["min_tokens_per_sec"] == 1e12
    assert res["passed"] is False

    # Informational throughput: only needs > 0 tok/s and says so in the receipt
    monkeypatch.setattr(
        ct, "_decode_shard_text_samples", lambda **kw: (_ for _ in ()).throw(ValueError("cannot decode"))
    )
    res2 = ct.run_training_preflight_checks(min_throughput_tok_s=None, **common)
    assert res2["checks"]["throughput"]["informational"] is True
    assert res2["checks"]["throughput"]["ok"] is True
    held2 = res2["checks"]["heldout_eval"]
    assert held2["overlap_computed"] is False and "cannot decode" in held2["overlap_error"]
    assert held2["ok"] is False and res2["passed"] is False


def test_new2_lr_sweep_choice_persisted_in_latest_json_and_reused_on_resume(tmp_path, monkeypatch):
    from orrery import train_lm

    ct = _load_module_from_path("_test_cloud_new2", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))
    repos, _, FakeHubApi, file_dl = _build_fake_hub_state()
    dl = _staged_downloader(tok_dir, data_dir)

    common = dict(
        staging_repo="u/s", checkpoint_repo="u/lr", preset="tiny", max_minutes=10, seq_len=16, batch_size=2,
        grad_accum=1, warmup=1, eval_every=0, save_state_every=2, upload_every_minutes=0.002, device_spec="cpu",
        seed=1337, api=FakeHubApi(), downloader=dl, file_downloader=file_dl, force_single_process=True,
        lr_sweep=True, muon_lr_grid=(1e-3, 3e-3), adam_lr_grid=(3e-4, 6e-4),
    )
    b1 = ct.run_remote_worker(steps=2, work_dir=tmp_path / "burst1", **common)
    pointer = json.loads(repos["u/lr"]["latest.json"].decode("utf-8"))
    chosen = pointer["lr_choice"]
    assert chosen["source"] == "lr_sweep"
    assert chosen["muon_lr"] in (1e-3, 3e-3) and chosen["adam_lr"] in (3e-4, 6e-4)
    assert b1["lr_choice"] == chosen
    assert len(b1["lr_sweep_table"]) == 2

    # Burst 2 (CLI LRs differ): the worker must pass the swept LRs, not the CLI ones, and must not re-sweep.
    seen: dict = {}

    def _fake_main(argv):
        seen["argv"] = list(argv)
        raise RuntimeError("stop-after-argv")

    monkeypatch.setattr(train_lm, "main", _fake_main)
    with pytest.raises(RuntimeError, match="stop-after-argv"):
        ct.run_remote_worker(steps=2, work_dir=tmp_path / "burst2", muon_lr=0.0123, lr=0.0456, **common)
    argv = seen["argv"]
    assert float(argv[argv.index("--muon-lr") + 1]) == chosen["muon_lr"]
    assert float(argv[argv.index("--adam-lr") + 1]) == chosen["adam_lr"]
    assert "--resume-state" in argv
    assert not (tmp_path / "burst2" / "lr_sweep").exists()

    # A resumed burst re-persists the swept choice with source resumed_lr_sweep
    monkeypatch.undo()
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))
    b2 = ct.run_remote_worker(steps=2, work_dir=tmp_path / "burst2b", muon_lr=0.0123, lr=0.0456, **common)
    assert b2["lr_choice"]["source"] == "resumed_lr_sweep"
    assert b2["lr_choice"]["muon_lr"] == chosen["muon_lr"]
    ptr2 = json.loads(repos["u/lr"]["latest.json"].decode("utf-8"))
    assert ptr2["lr_choice"]["source"] == "resumed_lr_sweep"

    # Flag off (real worker path, lr_sweep=False) => pointer has the previous schema plus the run fingerprint
    off_common = {k: v for k, v in common.items() if k not in ("lr_sweep", "muon_lr_grid", "adam_lr_grid")}
    off_common["checkpoint_repo"] = "u/off"
    off = ct.run_remote_worker(steps=2, work_dir=tmp_path / "burst_off", lr_sweep=False, **off_common)
    assert off["lr_choice"]["source"] == "cli"
    assert set(json.loads(repos["u/off"]["latest.json"].decode("utf-8"))) == {
        "step", "run_id", "path", "sha256", "size_bytes", "updated_utc", "run_fingerprint",
    }


def test_new3_calibration_requires_matching_flavor_or_explicit_projection(tmp_path, monkeypatch):
    from orrery import train_lm

    ct = _load_module_from_path("_test_cloud_new3_run", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET_TEST))
    _, _, FakeHubApi, file_dl = _build_fake_hub_state()
    dl = _staged_downloader(tok_dir, data_dir)
    common = dict(
        staging_repo="u/s", preset="tiny", max_minutes=5.0, steps=4, seq_len=16, batch_size=2, grad_accum=1,
        warmup=1, eval_every=0, save_state_every=0, save_every_minutes=0.0, calibrate_minutes=0.02,
        hourly_usd_est=2.75, device_spec="cpu", api=FakeHubApi(), downloader=dl, file_downloader=file_dl,
        force_single_process=True, min_tokens_per_usd=1.0,
    )
    # CPU throughput priced with a GPU flavor: refused before training starts
    with pytest.raises(RuntimeError, match="PROJECTED"):
        ct.run_remote_worker(
            checkpoint_repo="u/c1", work_dir=tmp_path / "w1", flavor="rtx-pro-6000",
            flavor_gpu="NVIDIA RTX PRO 6000 Blackwell 96GB GDDR7", **common,
        )
    assert not (tmp_path / "w1" / "train_out" / "metrics.jsonl").exists()

    res = ct.run_remote_worker(
        checkpoint_repo="u/c2", work_dir=tmp_path / "w2", flavor="rtx-pro-6000",
        flavor_gpu="NVIDIA RTX PRO 6000 Blackwell 96GB GDDR7", allow_projected_calibration=True, compile=True,
        **common,
    )
    cal = res["calibration"]
    assert cal["projected"] is True and cal["device_matches_flavor"] is False
    assert cal["flavor"] == "rtx-pro-6000"
    assert "PROJECTED" in cal["price_basis"] and "rtx-pro-6000" in cal["price_basis"]
    assert cal["measured_device"] == res["device"]
    # --compile is forwarded and recorded in the receipt
    assert res["compile_requested"] is True


def test_compile_flag_forwarded_to_train_argv_default_off(tmp_path, monkeypatch):
    from orrery import train_lm

    ct = _load_module_from_path("_test_cloud_compile", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    _, _, FakeHubApi, file_dl = _build_fake_hub_state()
    dl = _staged_downloader(tok_dir, data_dir)
    captured: list[list[str]] = []

    def _fake_main(argv):
        captured.append(list(argv))
        raise RuntimeError("stop-after-argv")

    monkeypatch.setattr(train_lm, "main", _fake_main)
    base = dict(
        staging_repo="u/s", checkpoint_repo="u/cmp", preset="tiny", max_minutes=5, steps=2, seq_len=16, batch_size=2,
        grad_accum=1, device_spec="cpu", api=FakeHubApi(), downloader=dl, file_downloader=file_dl,
        force_single_process=True,
    )
    for i, flag in enumerate((False, True)):
        kw = {"compile": True} if flag else {}
        with pytest.raises(RuntimeError, match="stop-after-argv"):
            ct.run_remote_worker(work_dir=tmp_path / f"w{i}", **base, **kw)
    assert "--compile" not in captured[0]
    assert "--compile" in captured[1]
    # Only that one flag is added (paths differ per work dir, so compare lengths)
    assert len(captured[1]) == len(captured[0]) + 1


def test_new7_flush_failure_does_not_mask_training_exception(tmp_path, monkeypatch, capsys):
    from orrery import train_lm

    ct = _load_module_from_path("_test_cloud_new7", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    _, _, FakeHubApi, file_dl = _build_fake_hub_state()
    dl = _staged_downloader(tok_dir, data_dir)

    def _boom(argv):
        raise ValueError("training exploded")

    def _bad_flush(self, *, final_metrics=None):
        raise OSError("hub unreachable during flush")

    monkeypatch.setattr(train_lm, "main", _boom)
    monkeypatch.setattr(ct._BackgroundCheckpointUploader, "stop_and_flush", _bad_flush)
    with pytest.raises(ValueError, match="training exploded") as ei:
        ct.run_remote_worker(
            staging_repo="u/s", checkpoint_repo="u/n7", preset="tiny", max_minutes=5, steps=2, seq_len=16,
            batch_size=2, grad_accum=1, device_spec="cpu", work_dir=tmp_path / "w", api=FakeHubApi(),
            downloader=dl, file_downloader=file_dl, force_single_process=True,
        )
    assert "hub unreachable" not in str(ei.value)
    assert "hub unreachable during flush" in capsys.readouterr().err

    # A flush failure after a SUCCESSFUL training run still surfaces (it must not be swallowed), but only after the
    # release commit and the receipt (which records the failure) have been written.
    rel = tmp_path / "rel"
    rel.mkdir()
    (rel / "model.safetensors").write_bytes(b"w")
    monkeypatch.setattr(train_lm, "main", lambda argv: {"steps_completed": 0, "release_dir": str(rel)})
    monkeypatch.setattr(ct, "_retry_sleep", lambda seconds: None)
    repos, _, FakeHubApi2, _ = _build_fake_hub_state()
    with pytest.raises(RuntimeError, match="Final training-state upload failed.*hub unreachable"):
        ct.run_remote_worker(
            staging_repo="u/s", checkpoint_repo="u/n7b", preset="tiny", max_minutes=5, steps=2, seq_len=16,
            batch_size=2, grad_accum=1, device_spec="cpu", work_dir=tmp_path / "w2", api=FakeHubApi2(),
            downloader=dl, file_downloader=file_dl, force_single_process=True,
        )
    receipt = json.loads(repos["u/n7b"]["CLOUD-TRAIN-RECEIPT.json"].decode("utf-8"))
    assert "model.safetensors" in repos["u/n7b"] and receipt["state_uploaded"] is False
    assert "hub unreachable" in receipt["final_state_flush_error"]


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
    monkeypatch.setenv("ORRERY_ALLOWED_LOCAL_PATHS", str(tmp_path))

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

    from orrery.modeling_orrery import OrreryForCausalLM

    monkeypatch.setattr(
        transformers.PreTrainedTokenizerFast,
        "from_pretrained",
        staticmethod(lambda *a, **kw: FakeTok()),
    )
    monkeypatch.setattr(
        OrreryForCausalLM,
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


def test_space_zerogpu_refuses_unlisted_repo_and_never_trusts_remote_code(monkeypatch):
    import transformers
    from orrery.modeling_orrery import OrreryForCausalLM

    app = _load_module_from_path("_test_zerogpu_app_allowlist", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")
    monkeypatch.delenv("ORRERY_ALLOWED_REPO_IDS", raising=False)
    monkeypatch.setenv("ORRERY_MODEL_ID", "owner/ours")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    calls: list[tuple[str, dict]] = []

    def _tok(path, **kw):
        calls.append(("tok", kw))
        return object()

    def _model(path, **kw):
        calls.append(("model", kw))
        raise RuntimeError("stop after loader call")

    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", staticmethod(_tok))
    monkeypatch.setattr(OrreryForCausalLM, "from_pretrained", staticmethod(_model))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda *a, **k: pytest.fail("Auto loader must not be used")))
    app.clear_model_cache()

    with pytest.raises(PermissionError):
        app.load_model_and_tokenizer("attacker/evil", use_cache=False)
    assert calls == []  # nothing fetched, token never sent

    monkeypatch.setenv("ORRERY_ALLOWED_REPO_IDS", "owner/other, owner/third")
    with pytest.raises(PermissionError):
        app.load_model_and_tokenizer("attacker/evil", use_cache=False)
    assert calls == []

    with pytest.raises(RuntimeError, match="stop after loader call"):
        app.load_model_and_tokenizer("owner/ours", use_cache=False)
    assert calls[0][0] == "tok" and calls[0][1]["trust_remote_code"] is False
    assert calls[1][1]["trust_remote_code"] is False
    assert app.allowed_repo_ids() == frozenset({"owner/ours", "owner/other", "owner/third"})


def test_space_zerogpu_fails_closed_when_package_module_missing(monkeypatch):
    import transformers
    from orrery.modeling_orrery import OrreryForCausalLM

    app = _load_module_from_path("_test_zerogpu_app_missing", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")
    monkeypatch.setenv("ORRERY_MODEL_ID", "owner/ours")
    app.check_package_modules()  # the repo's own package has every required module
    real = app._package_module_present
    monkeypatch.setattr(app, "_package_module_present", lambda name: False if name == "v3_core" else real(name))
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained",
                        staticmethod(lambda *a, **k: pytest.fail("download attempted")))
    monkeypatch.setattr(OrreryForCausalLM, "from_pretrained",
                        staticmethod(lambda *a, **k: pytest.fail("download attempted")))
    app.clear_model_cache()
    with pytest.raises(RuntimeError, match=r"orrery/v3_core\.py"):
        app.load_model_and_tokenizer("owner/ours", use_cache=False)


def test_space_zerogpu_local_paths_need_operator_allowlist(tmp_path, monkeypatch):
    app = _load_module_from_path("_test_zerogpu_app_local", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    monkeypatch.delenv("ORRERY_ALLOWED_LOCAL_PATHS", raising=False)
    monkeypatch.delenv("ORRERY_MODEL_ID", raising=False)
    with pytest.raises(PermissionError):
        app.resolve_model_source(str(ckpt))
    monkeypatch.setenv("ORRERY_ALLOWED_LOCAL_PATHS", str(tmp_path / "other"))
    with pytest.raises(PermissionError):
        app.resolve_model_source(str(ckpt))
    monkeypatch.setenv("ORRERY_ALLOWED_LOCAL_PATHS", str(tmp_path))
    assert app.resolve_model_source(str(ckpt)) == (str(ckpt.resolve()), True)
    # Regular file inside allowlisted root must be rejected as non-directory, and traversal outside denied.
    non_dir = tmp_path / "not_a_dir.txt"
    non_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="directory"):
        app.resolve_model_source(str(non_dir))
    with pytest.raises(PermissionError):
        app.resolve_model_source(str(ckpt / ".." / ".." / "outside"))


def test_space_zerogpu_model_cache_is_bounded(tmp_path, monkeypatch):
    import transformers
    from orrery.modeling_orrery import OrreryForCausalLM

    app = _load_module_from_path("_test_zerogpu_app_lru", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")
    names = ("a", "b", "c")
    for n in names:
        (tmp_path / n).mkdir()
    monkeypatch.setenv("ORRERY_ALLOWED_LOCAL_PATHS", str(tmp_path))
    monkeypatch.setattr(app, "check_package_modules", lambda: None)
    monkeypatch.setattr(app, "restore_release_document_start", lambda *a, **k: None)
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", staticmethod(lambda *a, **k: object()))

    class _M:
        def to(self, d): return self
        def eval(self): return self

    monkeypatch.setattr(OrreryForCausalLM, "from_pretrained", staticmethod(lambda *a, **k: _M()))
    app.clear_model_cache()
    for n in names:
        app.load_model_and_tokenizer(str(tmp_path / n))
    assert len(app._MODEL_CACHE) == app.MODEL_CACHE_SIZE == 2
    assert (str((tmp_path / "a").resolve()), True) not in app._MODEL_CACHE
    app.clear_model_cache()


def test_space_zerogpu_revision_is_pinned_per_repo(monkeypatch):
    import transformers
    from orrery.modeling_orrery import OrreryForCausalLM

    app = _load_module_from_path("_test_zerogpu_app_rev", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")
    monkeypatch.setenv("ORRERY_MODEL_ID", "owner/one@rev-one")
    monkeypatch.setenv("ORRERY_ALLOWED_REPO_IDS", "owner/two@rev-two, owner/three")
    monkeypatch.setattr(app, "check_package_modules", lambda: None)
    assert app.allowed_repo_revisions() == {"owner/one": "rev-one", "owner/two": "rev-two", "owner/three": None}
    with pytest.raises(PermissionError):  # a request cannot smuggle its own revision
        app.resolve_model_source("owner/one@evil")
    seen: dict[str, object] = {}

    def _tok(path, **kw):
        seen[path] = kw.get("revision", "absent")
        return object()

    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", staticmethod(_tok))
    monkeypatch.setattr(OrreryForCausalLM, "from_pretrained",
                        staticmethod(lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop"))))
    for repo in ("owner/one", "owner/two", "owner/three"):
        with pytest.raises(RuntimeError, match="stop"):
            app.load_model_and_tokenizer(repo, use_cache=False)
    assert seen == {"owner/one": "rev-one", "owner/two": "rev-two", "owner/three": "absent"}


def test_space_zerogpu_uses_checkpoint_document_format(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    from orrery import code_tokenizer, formats
    from orrery.tests.tokenizer_fixture import shard_prompt_tokens

    app = _load_module_from_path("_test_zerogpu_app_file_format", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")
    tok = code_tokenizer.train_code_tokenizer(tmp_path / "tok", ["def f():\n    pass\n"], vocab_size=400)
    sep = tok.get_vocab()[formats.FILE_SEP]
    seen = []

    class Model(torch.nn.Module):
        config = SimpleNamespace(document_start={"id": sep, "kind": "file_sep"})

        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_ids, **kwargs):
            seen.append(input_ids[0].tolist())
            return input_ids

        def forward(self, input_ids, **kwargs):
            seen.append(input_ids[0].tolist())
            return SimpleNamespace(loss=torch.tensor(0.5))

    monkeypatch.setattr(app, "load_model_and_tokenizer", lambda *a, **kw: (model, tok))
    model = Model()
    text, path = "def f():\n    # <eos>", "task.py"
    app.run_v3_inference(text, "stub")
    app.run_v3_batch([{"prompt": text, "path": path}], repo_id="stub", k=1)
    app.score_v3_batch([{"text": text, "path": path}], repo_id="stub")
    empty_path = shard_prompt_tokens(tok, "", text, sep)
    named_path = shard_prompt_tokens(tok, path, text, sep)
    assert seen == [empty_path, named_path, named_path]


def test_zerogpu_daily_harvest_quota_ledger_and_workflows(tmp_path):
    hv = _load_module_from_path("_test_zerogpu_harvest", _HF_CLOUD_DIR / "zerogpu_daily_harvest.py")
    assert hv.PRO_DAILY_ZEROGPU_MINUTES == 40.0
    assert hv.DEFAULT_MAX_DAILY_MINUTES == 30.0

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
    assert dry["daily_cap_seconds"] == pytest.approx(30.0 * 60.0)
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
    # 2 bursts, each charged 2 x (75 s endpoint duration + 60 s lease overhead)
    assert roll_res["used_seconds_today"] == pytest.approx(540.0)
    assert roll_res["dpo_pairs_count"] == 2
    assert roll_res["critic_rows_count"] == 4
    dpo_lines = [
        json.loads(ln)
        for ln in Path(roll_res["output_files"][0]).read_text(encoding="utf-8").splitlines()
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
    assert score_res["used_seconds_today"] == pytest.approx(810.0)  # a third burst of 270 s

    # Hard-stop before the 30m/40m cap, plus graceful mid-loop stop & --allow-paid-overage override
    hv.record_burst_usage(800.0, ledger_path=ledger, utc_date=day)  # total now 1610s = 26.8m
    # With 190s remaining (< a 270s burst), 0 bursts fit -> ZeroGPUQuotaExceeded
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
        burst_seconds=400.0,  # 1610 + 2 x (400 + 60) = 2530s = 42m > 40m
        max_daily_minutes=60.0,
        allow_paid_overage=True,
        utc_date=day,
        space_client=fake_score_client,
    )
    assert overage_res["bursts_completed"] == 1
    assert any("PAID OVERAGE WARNING" in w for w in overage_res["warnings"])
    ledger_data = hv.load_ledger(ledger)
    assert ledger_data["dates"][day]["overage_seconds"] == pytest.approx(920.0)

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
            # a fresh ledger: 2026-12-03's usage now counts against 2026-12-04 (rolling 24 h window), which is
            # the point of the guard, and this case is about redaction of a Space failure
            ledger_path=tmp_path / "state" / "redaction_ledger.json",
            burst_seconds=30.0,
            utc_date="2026-12-04",
            space_client=broken_client,
            token=secret,
        )
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert exc_info.value.__cause__ is None  # raised from None: the original may carry the token



