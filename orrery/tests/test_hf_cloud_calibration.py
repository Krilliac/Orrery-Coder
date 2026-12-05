"""Offline tests for the 1B cloud calibration path: h200 catalog, D1 recipe passthrough, shard subsets, spend ledger."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orrery.tests.test_hf_pro_stream import (
    _HF_CLOUD_DIR,
    _load_module_from_path,
    _make_cloud_shard_bundle,
    _make_factory_fixture,
)

D1_FLAGS = ["--normuon", "--normuon-beta2=0.95", "--attn-value-residual", "--intra-doc-mask", "--doc-shuffle"]


@pytest.fixture(scope="module")
def burst():
    return _load_module_from_path("_test_cal_burst", _HF_CLOUD_DIR / "hf_jobs_burst.py")


@pytest.fixture(scope="module")
def ct():
    return _load_module_from_path("_test_cal_ct", _HF_CLOUD_DIR / "orrery_cloud_train.py")


def _launch(ct, ledger: Path, **kw):
    base = dict(
        profile="core-1b-gqa",
        preset="zero-core-1b-gqa",
        flavor="h200",
        max_minutes=12,
        recipe="d1",
        calibrate_minutes=4,
        compile=False,
        total_tokens=100_000_000,
        spend_ledger_path=ledger,
    )
    base.update(kw)
    return ct.launch_cloud_training(**base)


def test_h200_catalog_matches_installed_enum(burst):
    from huggingface_hub._jobs_api import JobHardware

    enum_values = {m.value for m in JobHardware}
    rates = {"h200": 5.0, "h200x2": 10.0, "h200x4": 20.0, "h200x8": 40.0}
    for name, rate in rates.items():
        meta = burst.GPU_BURST_CATALOG[name]
        assert meta["hf_flavor"] in enum_values
        assert meta["hourly_usd_est"] == rate
        assert meta["safe_max_minutes"] == int(2.0 / rate * 60)
    assert burst.GPU_BURST_CATALOG["h200"]["vram_gb"] == 141
    for name in ("h200x2", "h200x4", "h200x8"):
        with pytest.raises(ValueError, match="Multi-GPU"):
            burst.build_burst_job_spec(flavor=name, max_minutes=1)


def test_train_flag_allowlist_refuses_unlisted(ct):
    assert ct.normalize_train_flags(["--grad-checkpoint", "--grad-checkpoint"]) == ["--grad-checkpoint"]
    for bad in ("--out", "--resume-state", "--data-dir=/x", "--normuon=1", "--normuon-beta2", "--normuon-beta2=nan", "grad-checkpoint"):
        with pytest.raises(ValueError):
            ct.normalize_train_flags([bad])
    with pytest.raises(ValueError, match="Conflicting"):
        ct.normalize_train_flags(["--normuon-beta2=0.9", "--normuon-beta2=0.95"])
    assert ct.train_flag_argv(["--normuon-beta2=0.9", "--no-batched-ns"]) == ["--normuon-beta2", "0.9", "--no-batched-ns"]


def test_every_allowlisted_flag_exists_in_train_lm():
    ct_text = (_HF_CLOUD_DIR / "orrery_cloud_train.py").read_text(encoding="utf-8")
    train_text = (_HF_CLOUD_DIR.parents[1] / "orrery" / "train_lm.py").read_text(encoding="utf-8")
    ct = _load_module_from_path("_test_cal_ct_flags", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    assert ct_text
    for flag in ct.TRAIN_FLAG_ALLOWLIST:
        assert f'"{flag}"' in train_text, flag


def test_launch_recipe_d1_dry_run(ct, tmp_path):
    ledger = tmp_path / "ledger.json"
    res = _launch(ct, ledger, train_flags=["--grad-checkpoint"])
    args = res["run_uv_job_kwargs"]["script_args"]
    assert res["run_uv_job_kwargs"]["timeout"] == "12m"
    assert res["estimated_cost_usd"] == pytest.approx(1.0)
    assert res["train_flags"] == [*D1_FLAGS, "--grad-checkpoint"]
    for f in [*D1_FLAGS, "--grad-checkpoint"]:
        assert f"--train-flag={f}" in args
    assert args[args.index("--muon-lr") + 1] == "0.001"
    assert args[args.index("--lr") + 1] == "0.0006"
    assert args[args.index("--seq-len") + 1] == "2048"
    assert args[args.index("--warmup") + 1] == "20"
    assert "--compile" not in args
    assert not ledger.exists()  # dry-run never writes the ledger


def test_launch_refuses_unlisted_train_flag(ct, tmp_path):
    with pytest.raises(ValueError, match="allowlist"):
        _launch(ct, tmp_path / "l.json", train_flags=["--out=somewhere"])


def test_worker_reapplies_allowlist(ct):
    wp = ct._build_remote_worker_parser()
    ns = wp.parse_args(
        ["--remote-worker", "--staging-repo", "a/b", "--checkpoint-repo", "a/c", "--train-flag=--evil", "--recipe", "d1"]
    )
    assert ns.train_flag == ["--evil"]
    with pytest.raises(ValueError, match="allowlist"):
        ct.run_remote_worker(staging_repo="a/b", checkpoint_repo="a/c", train_flags=ns.train_flag)


def test_cap_per_job_and_cumulative_at_default(ct, burst, tmp_path):
    ledger = tmp_path / "ledger.json"
    assert burst.DEFAULT_CREDIT_CAP_USD == 1.77
    h200 = _launch(ct, ledger, flavor="h200")
    rtx = _launch(ct, ledger, flavor="rtx-pro-6000")
    assert h200["estimated_cost_usd"] == pytest.approx(1.0)
    assert rtx["estimated_cost_usd"] == pytest.approx(0.55)
    # 15 minutes on each also fits the default cap on its own ($1.25 and $0.6875)
    assert _launch(ct, ledger, flavor="h200", max_minutes=15)["estimated_cost_usd"] == pytest.approx(1.25)
    assert _launch(ct, ledger, flavor="rtx-pro-6000", max_minutes=15)["estimated_cost_usd"] == pytest.approx(0.6875)
    # 24 minutes of h200 is $2.00: over the cap and over the safe wall time
    with pytest.raises(ValueError, match="exceeds"):
        _launch(ct, ledger, flavor="h200", max_minutes=24)


def test_spend_ledger_cumulative(ct, tmp_path):
    ledger = tmp_path / "ledger.json"
    submitted: list[dict] = []

    class FakeJob:
        id = "job-1"
        url = "u"

    class FakeApi:
        def run_uv_job(self, **kw):
            submitted.append(kw)
            return FakeJob()

    def execute(flavor):
        return _launch(
            ct, ledger, flavor=flavor, execute=True, token="tok", api=FakeApi(),
            staging_repo="u/s", checkpoint_repo="u/c",
        )

    first = execute("h200")
    assert first["executed"] and first["cumulative_spend_usd"] == pytest.approx(1.0)
    assert ct.recorded_spend_usd(ledger) == pytest.approx(1.0)
    second = execute("rtx-pro-6000")  # 1.00 + 0.55 = 1.55 <= 1.77
    assert second["cumulative_spend_usd"] == pytest.approx(1.55)
    assert ct.recorded_spend_usd(ledger) == pytest.approx(1.55)
    with pytest.raises(ValueError, match="Cumulative spend"):
        execute("rtx-pro-6000")  # 1.55 + 0.55 = 2.10 > 1.77
    assert len(submitted) == 2
    assert ct.recorded_spend_usd(ledger) == pytest.approx(1.55)
    # a dry run reports the recorded spend and refuses the same way
    with pytest.raises(ValueError, match="Cumulative spend"):
        _launch(ct, ledger, flavor="h200")
    assert len(json.loads(ledger.read_text(encoding="utf-8"))["entries"]) == 2


def test_spend_ledger_must_be_outside_repo(ct):
    with pytest.raises(ValueError, match="outside the repository"):
        ct.load_spend_ledger(_HF_CLOUD_DIR / "ledger.json")


def test_stage_subset_manifest_is_consistent(ct, tmp_path):
    from orrery.data_pipeline import manifest_train_shards, verify_manifest

    tok_dir, data_dir = _make_cloud_shard_bundle(tmp_path / "shards")
    _, proof_path, manifest_path = _make_factory_fixture(tmp_path, blocked_hits=0, separate_factory_dir=True)
    src_manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    total = len(manifest_train_shards(src_manifest))
    assert total >= 2
    # a heldout file the worker never reads must not be staged in subset mode
    (data_dir / "x-heldout_c.jsonl").write_text("{}\n", encoding="utf-8")

    plan = ct.stage_training_bundle(
        staging_repo="u/s", data_dir=data_dir, proof_path=proof_path, manifest_path=manifest_path,
        tokenizer_path=tok_dir, dry_run=True, max_train_shards=1,
    )
    train_files = [f for f in plan["files"] if f.startswith("data/") and f.endswith(".bin")]
    kept = manifest_train_shards(src_manifest)[:1]
    assert sorted(train_files) == sorted(
        [f"data/{kept[0]['filename']}", f"data/{src_manifest['shards']['val']['filename']}"]
    )
    assert "data/x-heldout_c.jsonl" not in plan["files"]
    assert plan["subset"]["train_shards_kept"] == 1 and plan["subset"]["train_shards_source"] == total
    import hashlib

    assert plan["subset"]["source_manifest_sha256"] == hashlib.sha256((data_dir / "manifest.json").read_bytes()).hexdigest()

    # The derived manifest, laid out with only the staged shards, passes the worker's verify_manifest.
    derived, _ = ct._derive_subset_manifest(src_manifest, 1, "0" * 64)
    out = tmp_path / "staged_data"
    out.mkdir()
    for f in train_files:
        (out / Path(f).name).write_bytes((data_dir / Path(f).name).read_bytes())
    (out / "manifest.json").write_text(json.dumps(derived), encoding="utf-8")
    verify_manifest(out, tokenizer_dir=tok_dir)

    # Mutation: a manifest that still claims the full token count must be rejected by verify_manifest.
    broken = json.loads(json.dumps(derived))
    broken["token_counts"]["train"] = src_manifest["token_counts"]["train"]
    (out / "manifest.json").write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="token count mismatch"):
        verify_manifest(out, tokenizer_dir=tok_dir)

    with pytest.raises(ValueError, match="not smaller"):
        ct._derive_subset_manifest(src_manifest, total, "0" * 64)
    with pytest.raises(ValueError, match="--data-dir"):
        ct.stage_training_bundle(
            staging_repo="u/s", proof_path=proof_path, tokenizer_path=tok_dir, dry_run=True, max_train_shards=1
        )
