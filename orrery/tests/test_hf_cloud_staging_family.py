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


def test_launch_dry_run_forwards_staging_family(tmp_path: Path) -> None:
    res = oct_mod.launch_cloud_training(
        staging_repo="u/staging-bundle",
        checkpoint_repo="u/ckpt-repo",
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
        spend_ledger_path=tmp_path / "spend.json",
        linux_resolver=lambda deps, py: {"platform": "linux", "python": py, "packages": len(deps), "versions": {}},
    )
    assert res["staging_family"] == "pretrain_v4_fim"
    sargs = res["run_uv_job_kwargs"]["script_args"]
    idx = sargs.index("--staging-family")
    assert sargs[idx + 1] == "pretrain_v4_fim"


def test_launch_xet_disabled_uses_https_hub_script_transport_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_1234567890")
    monkeypatch.setenv("ORRERY_TEST_JOB_TOKEN", "hf_scoped_job_token_1234567890")
    ledger_path = tmp_path / "spend.json"

    class FakeHubApi:
        def __init__(self, private: bool = True) -> None:
            self.private = private
            self.uploaded: list[dict[str, Any]] = []
            self.run_job_calls: list[dict[str, Any]] = []
            self.run_uv_job_calls: list[dict[str, Any]] = []

        def create_repo(self, **kw: Any) -> None:
            return None

        def repo_info(self, **kw: Any) -> Any:
            return type("Info", (), {"private": self.private})()

        def upload_file(self, **kw: Any) -> Any:
            self.uploaded.append(kw)
            return type("CommitInfo", (), {"oid": "deadbeef1234567890"})()

        def run_job(self, **kw: Any) -> Any:
            self.run_job_calls.append(kw)
            return type("JobInfo", (), {"id": "job-https-1", "url": "https://huggingface.co/jobs/u/job-https-1"})()

        def run_uv_job(self, **kw: Any) -> Any:
            self.run_uv_job_calls.append(kw)
            raise AssertionError("run_uv_job should not be called when HF_HUB_DISABLE_XET=1")

    # 1. Fail-closed on non-private checkpoint repo BEFORE recording pending spend
    pub_api = FakeHubApi(private=False)
    with pytest.raises(RuntimeError, match="not private"):
        oct_mod.launch_cloud_training(
            staging_repo="u/staging-bundle",
            checkpoint_repo="u/public-ckpt",
            profile="core-1b-gqa",
            preset="zero-core-1b-gqa",
            flavor="rtx-pro-6000",
            max_minutes=15,
            total_tokens=1_000_000_000,
            staging_family="pretrain_v4_fim",
            execute=True,
            job_token_env="ORRERY_TEST_JOB_TOKEN",
            api=pub_api,
            spend_ledger_path=ledger_path,
            linux_resolver=lambda deps, py: {"platform": "linux", "python": py, "packages": len(deps), "versions": {}},
        )
    assert not ledger_path.exists()
    assert len(pub_api.run_job_calls) == 0

    # 2. Private checkpoint repo stages _runner/orrery_cloud_train.py with commit OID + sha256 verify and calls run_job
    priv_api = FakeHubApi(private=True)
    res = oct_mod.launch_cloud_training(
        staging_repo="u/staging-bundle",
        checkpoint_repo="u/private-ckpt",
        profile="core-1b-gqa",
        preset="zero-core-1b-gqa",
        flavor="rtx-pro-6000",
        max_minutes=15,
        total_tokens=1_000_000_000,
        staging_family="pretrain_v4_fim",
        execute=True,
        job_token_env="ORRERY_TEST_JOB_TOKEN",
        api=priv_api,
        spend_ledger_path=ledger_path,
        linux_resolver=lambda deps, py: {"platform": "linux", "python": py, "packages": len(deps), "versions": {}},
    )
    assert res["executed"] is True
    assert res["job_id"] == "job-https-1"
    assert len(priv_api.uploaded) == 1
    assert priv_api.uploaded[0]["path_in_repo"] == "_runner/orrery_cloud_train.py"
    assert len(priv_api.run_job_calls) == 1
    assert len(priv_api.run_uv_job_calls) == 0
    cmd_str = " ".join(str(x) for x in priv_api.run_job_calls[0]["command"])
    assert "deadbeef1234567890" in cmd_str
    assert "runner sha256 mismatch" in cmd_str
    assert "assert " not in cmd_str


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
