"""CPU unit tests for --staging-family single-family selection in orrery_cloud_train.py."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CLOUD_DIR = REPO_ROOT / "orrery-zero" / "hf_cloud"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HF_CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(HF_CLOUD_DIR))

import orrery_cloud_train as oct_mod  # noqa: E402


def test_validate_staging_family_rejects_unsafe_names() -> None:
    assert oct_mod._validate_staging_family(None) is None
    assert oct_mod._validate_staging_family("pretrain_v4_fim") == "pretrain_v4_fim"
    assert oct_mod._validate_staging_family("fam-1_ok") == "fam-1_ok"
    for bad in ("", "   ", " pretrain", "../etc", "a/b", "a\\b", "a*", "a.b"):
        with pytest.raises(ValueError, match="staging-family"):
            oct_mod._validate_staging_family(bad)


def test_launch_dry_run_forwards_staging_family() -> None:
    res = oct_mod.launch_cloud_training(
        staging_repo="krill156/orrery-optb-stage2-staging",
        checkpoint_repo="krill156/orrery-optb-stage1-cloud-ckpt",
        profile="core-1b-gqa",
        preset="zero-core-1b-gqa",
        flavor="rtx-pro-6000",
        max_minutes=15,
        total_tokens=1_000_000_000,
        recipe="d1",
        decay_frac=0.0,
        allow_epochs=True,
        staging_family="pretrain_v4_fim",
        execute=False,
        linux_resolver=lambda deps, py: {"platform": "linux", "python": py, "packages": len(deps), "versions": {}},
    )
    assert res["staging_family"] == "pretrain_v4_fim"
    sargs = res["run_uv_job_kwargs"]["script_args"]
    idx = sargs.index("--staging-family")
    assert sargs[idx + 1] == "pretrain_v4_fim"


def test_worker_staging_family_downloads_only_selected_and_uses_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a minimal staged bundle directory with two families and verify Pass 2 only requests fam_a.
    src_repo = tmp_path / "remote_repo"
    (src_repo / "data" / "fam_a").mkdir(parents=True)
    (src_repo / "data" / "fam_b").mkdir(parents=True)
    (src_repo / "tokenizer").mkdir(parents=True)
    (src_repo / "orrery").mkdir(parents=True)

    tok_bytes = b'{"model":{"vocab":{"a":0}}}'
    (src_repo / "tokenizer" / "tokenizer.json").write_bytes(tok_bytes)
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()

    shard_a = b"\x00\x00\x01\x00" * 64
    val_a = b"\x00\x00\x01\x00" * 32
    (src_repo / "data" / "fam_a" / "train_000.bin").write_bytes(shard_a)
    (src_repo / "data" / "fam_a" / "val.bin").write_bytes(val_a)
    (src_repo / "data" / "fam_b" / "train_000.bin").write_bytes(shard_a)
    (src_repo / "data" / "fam_b" / "val.bin").write_bytes(val_a)

    def _mk_manifest(tok_hash: str) -> dict[str, Any]:
        return {
            "tokenizer_json_sha256": tok_hash,
            "shards": {
                "train_shards": [
                    {
                        "filename": "train_000.bin",
                        "num_tokens": 128,
                        "num_bytes": len(shard_a),
                        "sha256": hashlib.sha256(shard_a).hexdigest(),
                    }
                ],
                "val": {
                    "filename": "val.bin",
                    "num_tokens": 64,
                    "num_bytes": len(val_a),
                    "sha256": hashlib.sha256(val_a).hexdigest(),
                },
            },
            "token_counts": {"train": 128, "val": 64},
        }

    ma_bytes = json.dumps(_mk_manifest(tok_sha)).encode("utf-8")
    mb_bytes = json.dumps(_mk_manifest(tok_sha)).encode("utf-8")
    (src_repo / "data" / "fam_a" / "manifest.json").write_bytes(ma_bytes)
    (src_repo / "data" / "fam_b" / "manifest.json").write_bytes(mb_bytes)
    fam_list = [
        {"name": "fam_a", "manifest": "fam_a/manifest.json", "weight": 0.5, "fim_rate": 0.5},
        {"name": "fam_b", "manifest": "fam_b/manifest.json", "weight": 0.5, "fim_rate": 0.0},
    ]
    (src_repo / "data" / "families.json").write_text(json.dumps(fam_list), encoding="utf-8")

    proof = {
        "schema": "orrery-zero-decontamination-proof-v1",
        "blocked_hits": 0,
        "eval_sources_checked": ["humaneval"],
        "family_manifest_sha256": {
            "fam_a": hashlib.sha256(ma_bytes).hexdigest(),
            "fam_b": hashlib.sha256(mb_bytes).hexdigest(),
        },
    }
    (src_repo / "DECONTAMINATION-PROOF-ZERO.json").write_text(json.dumps(proof), encoding="utf-8")

    download_calls: list[list[str]] = []

    def fake_downloader(*, repo_id: str, repo_type: str, local_dir: str, token: Any = None, allow_patterns: list[str]) -> str:
        import fnmatch
        import shutil

        download_calls.append(list(allow_patterns))
        dst = Path(local_dir)
        for p in src_repo.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(src_repo).as_posix()
            if any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns):
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
        return str(dst)

    captured_argv: list[str] = []

    class FakeApi:
        def list_repo_files(self, **kw: Any) -> list[str]:
            return []

        def create_repo(self, **kw: Any) -> None:
            return None

        def repo_info(self, **kw: Any) -> Any:
            return type("Info", (), {"private": True})()

        def create_commit(self, **kw: Any) -> Any:
            return type("Commit", (), {"commit_url": "https://example.invalid/commit"})()

    import orrery.data_pipeline as dp_mod
    import orrery.train_lm as tlm_mod

    monkeypatch.setattr(dp_mod, "verify_manifest", lambda d, tokenizer_dir=None: None)

    def fake_train_main(argv: list[str]) -> dict[str, Any]:
        captured_argv.extend(argv)
        out_dir = Path(argv[argv.index("--out") + 1])
        rel_dir = out_dir / "release"
        rel_dir.mkdir(parents=True, exist_ok=True)
        return {
            "steps_completed": 2,
            "tokens_seen": 256,
            "non_pad_tokens": 256,
            "tokens_per_sec": 1000.0,
            "device": "cpu",
            "release_dir": str(rel_dir),
            "param_summary": {"active_params_per_token": 1000},
        }

    monkeypatch.setattr(tlm_mod, "main", fake_train_main)

    res = oct_mod.run_remote_worker(
        staging_repo="u/staging",
        checkpoint_repo="u/ckpt",
        preset="tiny",
        max_minutes=10,
        steps=2,
        seq_len=32,
        batch_size=1,
        grad_accum=1,
        device_spec="cpu",
        work_dir=tmp_path / "work",
        api=FakeApi(),
        downloader=fake_downloader,
        fresh_run=True,
        staging_family="fam_a",
    )

    assert len(download_calls) == 2
    assert "data/fam_a/train_000.bin" in download_calls[1]
    assert "data/fam_b/train_000.bin" not in download_calls[1]
    assert "--data-dir" in captured_argv
    assert "--data-families" not in captured_argv
    dd = captured_argv[captured_argv.index("--data-dir") + 1]
    assert Path(dd).name == "fam_a"
    assert res["staging_family"] == "fam_a"
    assert res["tokens_seen"] == 256

    # Verify unknown family raises ValueError cleanly before pass 2.
    with pytest.raises(ValueError, match="not found in staged data/families.json"):
        oct_mod.run_remote_worker(
            staging_repo="u/staging",
            checkpoint_repo="u/ckpt",
            preset="tiny",
            max_minutes=10,
            steps=2,
            device_spec="cpu",
            work_dir=tmp_path / "work_bad",
            api=FakeApi(),
            downloader=fake_downloader,
            fresh_run=True,
            staging_family="does_not_exist",
        )
