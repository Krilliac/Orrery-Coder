"""Unit tests for portable HF cloud Stage 2.5 / 3A / 3B / 3D runners and pre-stage preflight auditor."""
from __future__ import annotations

import json
import sys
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


def test_stage25_and_stage3a_runner_arg_invariants() -> None:
    s25 = run_stage25_8k.build_stage25_train_args(Path("/tmp/s25"), skip_narrow_kv=True)
    assert "--rope-theta" in s25 and s25[s25.index("--rope-theta") + 1] == "150000"
    assert "--seq-len" in s25 and s25[s25.index("--seq-len") + 1] == "8192"
    assert "--ocp-fp8-skip-narrow-kv" in s25
    assert "--reinit-control-rows" not in s25

    s3a = run_stage3a_sft.build_stage3a_train_args(Path("/tmp/s3a"))
    assert "--ocp-fp8-linear" not in s3a  # Stage 3A SFT must run pure BF16
    assert "--sr-bf16-weights" in s3a
    assert "--reinit-control-rows" not in s3a


def test_runner_parsers_match_real_cli_contracts() -> None:
    res = stage_preflight_audit.audit_runner_parsers()
    assert res == {"dpo_parser_ok": True, "mtp_parser_ok": True}


def test_preflight_family_epoch_cap_fails_closed(tmp_path: Path) -> None:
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

    bad_sum = tmp_path / "bad_sum.json"
    bad_sum.write_text(json.dumps([{"name": "only", "manifest": "/m", "weight": 0.5}]), encoding="utf-8")
    with pytest.raises(ValueError, match="sum to"):
        stage_preflight_audit.audit_family_json(bad_sum)


def test_preflight_audit_cli_smoke(tmp_path: Path) -> None:
    mtp = tmp_path / "mtp.bin"
    mtp.write_bytes(b"\x01\x00" * 16)
    rc = stage_preflight_audit.main(["--mtp-bin", str(mtp), "--min-mtp-tokens", "16"])
    assert rc == 0
    with pytest.raises(ValueError, match="invalid uint16"):
        stage_preflight_audit.main(["--mtp-bin", str(mtp), "--min-mtp-tokens", "32"])
