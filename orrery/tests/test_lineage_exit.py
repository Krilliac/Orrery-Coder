"""train_lm's lineage refusals as a distinct exit code (78), and a failed resume-time pointer update as fatal.

The restart supervisor (``orrery.supervise_train``) passes ``--resume-state latest`` on every restart and relies on two
train_lm guarantees checked here: a refused lineage exits 78 before anything is written under the state root, and a
resumed run that reaches ``run_start`` has ``latest`` resolving to the state it resumed from. CPU-only and synthetic.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.tests.test_training_fixes import (  # noqa: E402,F401  (run_env is a fixture)
    _load_state,
    _patch_training_forward,
    _read_jsonl,
    run_env,
)


def _runs_entries(out: Path) -> list[str]:
    runs = out / "runs"
    return sorted(p.name for p in runs.iterdir()) if runs.is_dir() else []


def _tree(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))


# ---------------------------------------------------------------- L1 / L2: exit 78 for lineage refusals
def _prepare_refusal(out: Path, case: str) -> tuple[str, ...]:
    """Lay out ``out`` for one refusal case; returns the extra train_lm arguments of that case."""
    out.mkdir(parents=True, exist_ok=True)
    if case == "husk":
        husk = out / "runs" / "20261201T000000-abcd"
        husk.mkdir(parents=True)
        (husk / "run.json").write_text("{}", encoding="utf-8")
    elif case == "null_latest":
        (out / "latest.json").write_text(
            json.dumps({"run_id": "20261201T000000-abcd", "step": 3, "path": None, "parent_file": "elsewhere.pt"}),
            encoding="utf-8",
        )
    elif case == "states_no_flag":
        (out / "training_state.pt").write_bytes(b"not a real state")
        return ()
    return ("--resume-state", "latest")


@pytest.mark.parametrize("case", ["empty", "husk", "null_latest", "states_no_flag"])
def test_l1_cli_main_returns_78_for_a_refused_lineage_and_writes_nothing(run_env, capsys, case):
    out = run_env["out"]
    extra = _prepare_refusal(out, case)
    before = _tree(out)
    rc = train_lm.cli_main(run_env["argv"]("--steps", "2", "--save-state-every", "1", *extra))
    assert rc == train_lm.LINEAGE_REFUSED_EXIT_CODE == 78
    assert "LINEAGE REFUSED (exit 78)" in capsys.readouterr().err
    assert _tree(out) == before, "a refused launch wrote under the state root"
    assert _runs_entries(out) == ([] if case != "husk" else ["20261201T000000-abcd"])


def test_l2_main_raises_the_original_types_and_an_untagged_error_still_propagates(run_env):
    out = run_env["out"]
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="neither") as missing:
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1", "--resume-state", "latest"))
    assert getattr(missing.value, "lineage_refused", False) is True
    (out / "latest.json").write_text(json.dumps({"run_id": "r", "path": None}), encoding="utf-8")
    with pytest.raises(ValueError, match="names no usable state") as unusable:
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1", "--resume-state", "latest"))
    assert getattr(unusable.value, "lineage_refused", False) is True
    with pytest.raises(ValueError, match="Refusing to start a new run") as refused:
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1"))
    assert getattr(refused.value, "lineage_refused", False) is True

    # A ValueError decided outside the lineage block (no --data-dir) is not a lineage refusal: cli_main re-raises it.
    argv = run_env["argv"]("--steps", "2", "--resume-state", "latest")
    i = argv.index("--data-dir")
    del argv[i:i + 2]
    with pytest.raises(ValueError, match="require --data-dir") as untagged:
        train_lm.cli_main(argv)
    assert not getattr(untagged.value, "lineage_refused", False)

