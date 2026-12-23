"""Unit tests for portable HF cloud Stage 2.5 / 3A / 3B / 3D runners and pre-stage preflight auditor."""
from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

HF_CLOUD_DIR = Path(__file__).resolve().parent
REPO_ROOT = HF_CLOUD_DIR.parents[1]
for _p in (str(REPO_ROOT), str(HF_CLOUD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_stage25_8k
import run_stage3a_sft
import run_stage3b_and_3d
import stage_preflight_audit
import stage_runner_common


def _make_tarball(path: Path, entries: dict[str, bytes], *, extra_infos: list[tarfile.TarInfo] | None = None) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        for info in extra_infos or []:
            tf.addfile(info)
    return path


def test_stage_runner_arg_invariants(tmp_path: Path) -> None:
    s25 = run_stage25_8k.build_stage25_train_args(tmp_path / "s25", resume_state="latest")
    assert "--rope-theta" in s25 and s25[s25.index("--rope-theta") + 1] == "150000"
    assert "--seq-len" in s25 and s25[s25.index("--seq-len") + 1] == "8192"
    assert "--intra-doc-mask" not in s25  # inherited from --resume checkpoint config
    assert "--intra-doc-backend" in s25 and s25[s25.index("--intra-doc-backend") + 1] == "flex"
    assert "--fused-projections" in s25
    assert "--ocp-fp8-skip-narrow-kv" not in s25
    assert "--reinit-control-rows" not in s25
    assert "--resume-state" in s25 and s25[s25.index("--resume-state") + 1] == "latest"

    s3a = run_stage3a_sft.build_stage3a_train_args(tmp_path / "s3a")
    assert "--ocp-fp8-linear" not in s3a  # Stage 3A SFT must run pure BF16
    assert "--sr-bf16-weights" in s3a
    assert "--intra-doc-mask" not in s3a
    assert "--intra-doc-backend" in s3a and s3a[s3a.index("--intra-doc-backend") + 1] == "flex"
    assert "--reinit-control-rows" not in s3a

    s3b = run_stage3b_and_3d.build_stage3b_dpo_args(
        model=tmp_path / "m", train=tmp_path / "tr.jsonl", validation=tmp_path / "va.jsonl", out=tmp_path / "dpo"
    )
    assert "--allow-agent-markers" in s3b
    assert "--lr-schedule" in s3b and s3b[s3b.index("--lr-schedule") + 1] == "cosine"

    s3d = run_stage3b_and_3d.build_stage3d_mtp_args(
        trunk_checkpoint=tmp_path / "best", out=tmp_path / "mtp", shard=tmp_path / "mtp.bin"
    )
    assert "--self-distill-alpha" in s3d and s3d[s3d.index("--self-distill-alpha") + 1] == "0.5"


def test_runner_parsers_match_real_cli_contracts(tmp_path: Path) -> None:
    res = stage_preflight_audit.audit_runner_parsers()
    assert res == {
        "stage25_parser_ok": True,
        "stage25_resume_parser_ok": True,
        "stage3a_parser_ok": True,
        "stage3a_resume_parser_ok": True,
        "dpo_parser_ok": True,
        "mtp_parser_ok": True,
    }

    # Negative check: prove train_lm._validate_run_args genuinely rejects --resume + --intra-doc-mask.
    from orrery import train_lm

    fam = tmp_path / "fam.json"
    fam.write_text(json.dumps([{"name": "code", "manifest": str(tmp_path / "m.json"), "weight": 1.0}]), encoding="utf-8")
    bad_argv = run_stage25_8k.build_stage25_train_args(
        tmp_path / "out", stage2_winner=tmp_path / "m", families_json=fam, tok_dir=tmp_path / "tok"
    ) + ["--intra-doc-mask"]
    ns = train_lm.build_arg_parser().parse_args(bad_argv)
    with pytest.raises(ValueError, match="intra-doc-mask"):
        train_lm._validate_run_args(ns)


def test_bucket_checkpoint_roundtrip_and_path_injection_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orrery.checkpointing import resolve_resume_target

    # Real `orrery.train_lm` layout: `local_run/metrics.jsonl` + `local_run/runs/<run_id>/state.step*.pt`.
    local_run = tmp_path / "local_run"
    bucket_run = tmp_path / "bucket_run"
    rel = "runs/20261223T190000-abcd/state.step000000500.pt"
    ckpt = local_run / rel
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"fake-checkpoint-payload")
    (local_run / "metrics.jsonl").write_text('{"step": 500, "loss": 1.1}\n', encoding="utf-8")
    (local_run / "latest.json").write_text(
        json.dumps({"run_id": "20261223T190000-abcd", "step": 500, "path": rel}),
        encoding="utf-8",
    )

    meta, final_pt = stage_runner_common.backup_latest_checkpoint(local_run, bucket_run)
    assert meta["step"] == 500
    assert final_pt.resolve() == ckpt.resolve()
    assert (bucket_run / rel).is_file()
    assert (bucket_run / "latest.json").is_file()
    assert (bucket_run / "metrics.jsonl").read_text(encoding="utf-8").strip() == '{"step": 500, "loss": 1.1}'

    # Flat top-level `path="training_state.pt"` + top-level `metrics.jsonl` must also succeed cleanly.
    flat_local = tmp_path / "flat_local"
    flat_bucket = tmp_path / "flat_bucket"
    flat_local.mkdir()
    (flat_local / "training_state.pt").write_bytes(b"flat-state")
    (flat_local / "metrics.jsonl").write_text('{"step": 10}\n', encoding="utf-8")
    (flat_local / "latest.json").write_text(json.dumps({"step": 10, "path": "training_state.pt"}), encoding="utf-8")
    flat_meta, _ = stage_runner_common.backup_latest_checkpoint(flat_local, flat_bucket)
    assert flat_meta["step"] == 10
    assert (flat_bucket / "training_state.pt").is_file()
    assert (flat_bucket / "metrics.jsonl").is_file()

    # TOCTOU check: mutating `local_run/latest.json` mid-copy must NOT publish the newer uncopied step.
    toctou_bucket = tmp_path / "toctou_bucket"
    real_copy = stage_runner_common.copy_file_atomic

    def mutating_copy(src: Path, dst: Path) -> None:
        real_copy(src, dst)
        if src.suffix == ".pt":
            (local_run / "latest.json").write_text(
                json.dumps({"run_id": "20261223T190000-abcd", "step": 999, "path": "runs/20261223T190000-abcd/state.step000000999.pt"}),
                encoding="utf-8",
            )

    monkeypatch.setattr(stage_runner_common, "copy_file_atomic", mutating_copy)
    stage_runner_common.backup_latest_checkpoint(local_run, toctou_bucket)
    monkeypatch.setattr(stage_runner_common, "copy_file_atomic", real_copy)
    published_meta = json.loads((toctou_bucket / "latest.json").read_text(encoding="utf-8"))
    assert published_meta["step"] == 500
    assert published_meta["path"] == rel

    # Reset `local_run/latest.json` back to step 500 for restore & syncer checks.
    (local_run / "latest.json").write_text(
        json.dumps({"run_id": "20261223T190000-abcd", "step": 500, "path": rel}),
        encoding="utf-8",
    )

    # Restore into a fresh local directory and confirm real CheckpointRotator resolver finds it.
    restored_local = tmp_path / "restored_local"
    restored_local.mkdir()
    assert stage_runner_common.restore_latest_checkpoint(bucket_run, restored_local) == "latest"
    resolved = resolve_resume_target("latest", restored_local / "training_state.pt")
    assert resolved.resolve() == (restored_local / rel).resolve()

    # CheckpointSyncThread with seed_from_local skips redundant re-upload, then mirrors a new step.
    sync_bucket = tmp_path / "sync_bucket"
    sync_bucket.mkdir()
    seeded_syncer = stage_runner_common.CheckpointSyncThread(
        restored_local, sync_bucket, interval_s=60.0, seed_from_local=True
    )
    assert seeded_syncer.sync_once() is False  # already mirrored on restore

    syncer = stage_runner_common.CheckpointSyncThread(local_run, sync_bucket, interval_s=60.0)
    assert syncer.sync_once() is True
    assert syncer.sync_once() is False
    assert (sync_bucket / rel).is_file()

    # path=null must return None gracefully (no TypeError).
    null_bucket = tmp_path / "null_bucket"
    null_bucket.mkdir()
    (null_bucket / "latest.json").write_text(json.dumps({"step": 10, "path": None}), encoding="utf-8")
    assert stage_runner_common.restore_latest_checkpoint(null_bucket, tmp_path / "fresh") is None

    # Path traversal / injection payloads must raise ValueError.
    for evil in ("../escape.pt", "/etc/passwd", "runs/../../evil.pt", r"runs\..\evil.pt", "Z:/evil.pt", ""):
        evil_bucket = tmp_path / f"evil_{abs(hash(evil))}"
        evil_bucket.mkdir(exist_ok=True)
        (evil_bucket / "latest.json").write_text(json.dumps({"step": 1, "path": evil}), encoding="utf-8")
        with pytest.raises(ValueError):
            stage_runner_common.restore_latest_checkpoint(evil_bucket, tmp_path / "fresh2")


def test_safe_extract_and_audit_code_tar(tmp_path: Path) -> None:
    required_files = {
        "orrery/train_lm.py": b"# train_lm\n",
        "orrery/export_training_core.py": b"# export_training_core\n",
        "orrery/posttrain_preferences.py": b"# --allow-agent-markers --lr-schedule\n",
        "orrery/posttrain_code.py": b"# posttrain_code\n",
        "orrery/stage3c_red_green_miner.py": b"# miner\n",
        "orrery/eval_stage3f_pentest.py": b"# pentest\n",
        "orrery/average_checkpoints.py": b"# avg\n",
        "orrery/eval_val_by_lang.py": b"# eval\n",
        "orrery/export_gguf.py": b"# gguf\n",
        "orrery-zero/ladder/train_mtp_head_posthoc.py": b"# mtp\n",
    }
    good_tar = _make_tarball(tmp_path / "good.tar.gz", {f"./{k}": v for k, v in required_files.items()})
    res = stage_preflight_audit.audit_code_tar(good_tar)
    assert res["entries"] == len(required_files)
    extracted = stage_runner_common.safe_extract_code_tar(good_tar, tmp_path / "out_code")
    assert (extracted / "orrery" / "export_training_core.py").is_file()

    # Missing export_training_core.py must fail closed.
    incomplete = dict(required_files)
    incomplete.pop("orrery/export_training_core.py")
    missing_tar = _make_tarball(tmp_path / "missing.tar.gz", incomplete)
    with pytest.raises(ValueError, match="export_training_core.py"):
        stage_preflight_audit.audit_code_tar(missing_tar)

    # Path traversal and symlink tar entries must fail closed.
    evil_tar = _make_tarball(tmp_path / "evil.tar.gz", {"../escape.py": b"bad"})
    with pytest.raises(ValueError, match="Unsafe"):
        stage_runner_common.safe_extract_code_tar(evil_tar, tmp_path / "out_evil")

    sym = tarfile.TarInfo(name="orrery/link.py")
    sym.type = tarfile.SYMTYPE
    sym.linkname = "/etc/passwd"
    sym_tar = _make_tarball(tmp_path / "sym.tar.gz", required_files, extra_infos=[sym])
    with pytest.raises(ValueError, match="non-regular"):
        stage_preflight_audit.audit_code_tar(sym_tar)

    # Duplicate normalized paths inside a tarball must fail closed.
    dup_tar = tmp_path / "dup.tar.gz"
    with tarfile.open(dup_tar, "w:gz") as tf:
        for name in ("orrery/a.py", "./orrery/a.py"):
            info = tarfile.TarInfo(name=name)
            data = b"# x\n"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="duplicate member path"):
        stage_preflight_audit.audit_code_tar(dup_tar)


def test_publish_dir_atomic_and_env_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    src1 = tmp_path / "src1"
    src1.mkdir()
    (src1 / "model.txt").write_text("v1", encoding="utf-8")
    dst = bucket / "stage25-8k-winner"
    stage_runner_common.publish_dir_atomic(src1, dst, bucket_root=bucket)
    assert (dst / "model.txt").read_text(encoding="utf-8") == "v1"

    src2 = tmp_path / "src2"
    src2.mkdir()
    (src2 / "model.txt").write_text("v2", encoding="utf-8")
    stage_runner_common.publish_dir_atomic(src2, dst, bucket_root=bucket)
    assert (dst / "model.txt").read_text(encoding="utf-8") == "v2"

    # Publishing outside bucket_root must be refused.
    with pytest.raises(ValueError, match="outside bucket root"):
        stage_runner_common.publish_dir_atomic(src2, tmp_path / "escape", bucket_root=bucket)

    # Empty env vars and escaping bucket overrides must fail closed.
    monkeypatch.setenv("ORRERY_TEST_PATH", "")
    with pytest.raises(ValueError, match="must not be empty"):
        stage_runner_common.resolve_env_path("ORRERY_TEST_PATH", bucket / "ok")

    monkeypatch.setenv("ORRERY_TEST_PATH", str(tmp_path / "outside"))
    with pytest.raises(ValueError, match="strictly inside"):
        stage_runner_common.resolve_env_path("ORRERY_TEST_PATH", bucket / "ok", must_be_under=bucket)

    monkeypatch.setenv("ORRERY_TEST_FLOAT", "nan")
    with pytest.raises(ValueError, match="finite float"):
        stage_runner_common.resolve_positive_float_env("ORRERY_TEST_FLOAT", "0.1")


def test_preflight_family_and_cli_fail_closed(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps([
            {"name": "stage3_teacher_megapack_v1", "manifest": "/m1", "weight": 0.06},
            {"name": "other", "manifest": "/m2", "weight": 0.94},
        ]),
        encoding="utf-8",
    )
    out = stage_preflight_audit.audit_family_json(
        good, max_epoch_checks={"stage3_teacher_megapack_v1": (250_000_000, 7_958_134, 2.2)}
    )
    assert out["weight_sum"] == 1.0
    assert out["stage3_teacher_megapack_v1"] == pytest.approx(1.8849, abs=1e-3)

    # Exceeding 2.2x offline epoch cap must raise loudly.
    with pytest.raises(ValueError, match="exceeds cap"):
        stage_preflight_audit.audit_family_json(
            good, max_epoch_checks={"stage3_teacher_megapack_v1": (250_000_000, 5_000_000, 2.2)}
        )

    # NaN, negative weights summing to 1.0, duplicate names, and missing manifests must fail closed.
    for label, payload in (
        ("bad_sum", [{"name": "only", "manifest": "/m", "weight": 0.5}]),
        ("neg_weight", [{"name": "a", "manifest": "/m1", "weight": 1.5}, {"name": "b", "manifest": "/m2", "weight": -0.5}]),
        ("dup_name", [{"name": "a", "manifest": "/m1", "weight": 0.5}, {"name": "a", "manifest": "/m2", "weight": 0.5}]),
        ("no_manifest", [{"name": "a", "weight": 1.0}]),
    ):
        p = tmp_path / f"{label}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            stage_preflight_audit.audit_family_json(p)

    nan_p = tmp_path / "nan.json"
    nan_p.write_text('[{"name": "a", "manifest": "/m", "weight": NaN}]', encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        stage_preflight_audit.audit_family_json(nan_p)

    # CLI partial-arg fail-closed checks + MTP smoke.
    mtp = tmp_path / "mtp.bin"
    mtp.write_bytes(b"\x01\x00" * 16)
    assert stage_preflight_audit.main(["--mtp-bin", str(mtp), "--min-mtp-tokens", "16"]) == 0
    with pytest.raises(ValueError, match="invalid uint16"):
        stage_preflight_audit.main(["--mtp-bin", str(mtp), "--min-mtp-tokens", "32"])
    with pytest.raises(ValueError, match="must be passed together"):
        stage_preflight_audit.main(["--dpo-train", str(tmp_path / "tr.jsonl")])
    with pytest.raises(ValueError, match="requires --stage3a-families"):
        stage_preflight_audit.main(["--stage3a-megapack-tokens", "1000"])
    with pytest.raises(ValueError, match="requires --stage25-families"):
        stage_preflight_audit.main(["--check-doc-starts"])


def test_pep668_pip_install_cmd_and_doc_start_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sysconfig

    fake_stdlib = tmp_path / "stdlib"
    fake_stdlib.mkdir()
    (fake_stdlib / "EXTERNALLY-MANAGED").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "sys"))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "sys"))
    monkeypatch.setattr(sysconfig, "get_path", lambda k: str(fake_stdlib) if k == "stdlib" else "")
    cmd_ext = stage_runner_common._pip_install_cmd()
    assert "--break-system-packages" in cmd_ext

    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    cmd_venv = stage_runner_common._pip_install_cmd()
    assert "--break-system-packages" not in cmd_venv

    # Doc-start consistency guard must catch (15, 'file_sep') vs (1, 'bos') locally.
    class _FakeTok:
        bos_token_id = 1

    import transformers

    monkeypatch.setattr(
        transformers.PreTrainedTokenizerFast,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _FakeTok()),
    )
    m_sep = tmp_path / "m_sep.json"
    m_sep.write_text(
        json.dumps({"document_format": "<|file_sep|>{path}\\n{code}<eos>", "file_sep_token_id": 15}),
        encoding="utf-8",
    )
    m_bos = tmp_path / "m_bos.json"
    m_bos.write_text(json.dumps({"bos_token_id": 1}), encoding="utf-8")
    fam_bad = tmp_path / "fam_bad.json"
    fam_bad.write_text(
        json.dumps([
            {"name": "fresh_code", "manifest": str(m_sep), "weight": 0.5},
            {"name": "long_code_8k_v1", "manifest": str(m_bos), "weight": 0.5},
        ]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagree on document_start"):
        stage_preflight_audit.audit_family_doc_starts(fam_bad, tmp_path)

    m_sep2 = tmp_path / "m_sep2.json"
    m_sep2.write_text(
        json.dumps({"document_format": "<|file_sep|>{path}\\n{code}<eos>", "file_sep_token_id": 15}),
        encoding="utf-8",
    )
    fam_good = tmp_path / "fam_good.json"
    fam_good.write_text(
        json.dumps([
            {"name": "fresh_code", "manifest": str(m_sep), "weight": 0.5},
            {"name": "long_code_8k_v1", "manifest": str(m_sep2), "weight": 0.5},
        ]),
        encoding="utf-8",
    )
    res = stage_preflight_audit.audit_family_doc_starts(fam_good, tmp_path)
    assert res["document_start"] == [15, "file_sep"]
    assert res["missing_local"] == []
