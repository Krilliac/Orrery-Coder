"""--max-doc-views: refuse a run that shows the same document too many times (shard-set repeat x passes).

Pure Python, no model is built. The Stage 1 numbers: a 5.05e9-token shard set, a 15e9-token run (2.97 passes),
small languages repeated 4x inside the set.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.doc_views import check_doc_views, planned_doc_views  # noqa: E402

SET_TOKENS = 5_050_000_000
STAGE1_RUN = 15_000_000_000


def _manifest(small_repeat: float = 4.0, big_repeat: float = 0.6, *, with_mix: bool = True) -> dict:
    small = 50_000_000
    big = SET_TOKENS - small
    m: dict = {"token_counts": {"val": 1, "train": SET_TOKENS}, "target_train_tokens": SET_TOKENS}
    if with_mix:
        m["mix"] = {
            "max_repeat": 4,
            "per_language": {
                "cmake": {"actual_train_tokens": small, "effective_repeat": small_repeat, "tokens_available": small // 4},
                "python": {"actual_train_tokens": big, "effective_repeat": big_repeat, "tokens_available": int(big / 0.6)},
            },
        }
    return m


def test_stage1_run_is_refused_at_default_and_names_the_language():
    args = train_lm.build_arg_parser().parse_args([])
    assert args.max_doc_views == 4.0
    views = planned_doc_views(_manifest(), STAGE1_RUN)
    assert views is not None and views["cmake"] == pytest.approx(4.0 * STAGE1_RUN / SET_TOKENS)  # ~11.9
    with pytest.raises(ValueError, match=r"cmake 11\.9x") as err:
        check_doc_views(_manifest(), STAGE1_RUN, args.max_doc_views)
    assert "python" not in str(err.value).split("worst:")[1]
    assert "--max-doc-views 0" in str(err.value) and "--total-tokens" in str(err.value)


def test_zero_disables_and_a_higher_cap_allows():
    assert check_doc_views(_manifest(), STAGE1_RUN, 0.0) is None
    parsed = train_lm.build_arg_parser().parse_args(["--max-doc-views", "0"])
    assert parsed.max_doc_views == 0.0
    assert check_doc_views(_manifest(), STAGE1_RUN, parsed.max_doc_views) is None
    lang, top = check_doc_views(_manifest(), STAGE1_RUN, 12.0)
    assert lang == "cmake" and top == pytest.approx(4.0 * STAGE1_RUN / SET_TOKENS)


def test_equal_to_the_cap_is_allowed_and_one_past_is_not():
    lang, top = check_doc_views(_manifest(), SET_TOKENS, 4.0)  # one pass, repeat 4.0 -> exactly 4.0 views
    assert (lang, top) == ("cmake", pytest.approx(4.0))
    with pytest.raises(ValueError):
        check_doc_views(_manifest(), SET_TOKENS + SET_TOKENS // 100, 4.0)


def test_a_set_built_exactly_to_the_cap_at_document_granularity_passes_one_pass():
    # effective_repeat 4.0012 (one document past 4.0) in a one-pass run: within the 1e-3 tolerance
    assert check_doc_views(_manifest(small_repeat=4.0012), SET_TOKENS, 4.0)[0] == "cmake"
    with pytest.raises(ValueError):
        check_doc_views(_manifest(small_repeat=4.02), SET_TOKENS, 4.0)


def test_subset_manifest_uses_token_counts_train_as_the_denominator():
    m = _manifest()
    m["token_counts"]["train"] = SET_TOKENS // 2
    m["subset"] = {"kind": "first-n-train-shards"}
    assert planned_doc_views(m, SET_TOKENS)["cmake"] == pytest.approx(8.0)
    del m["subset"]  # without the record the per-language sum is the denominator
    assert planned_doc_views(m, SET_TOKENS)["cmake"] == pytest.approx(4.0)


def test_a_set_built_with_a_higher_max_repeat_fails_even_in_one_pass():
    with pytest.raises(ValueError, match="cmake 8.0x"):
        check_doc_views(_manifest(small_repeat=8.0), SET_TOKENS, 4.0)


def test_manifest_without_mix_skips_the_check():
    m = _manifest(with_mix=False)
    assert planned_doc_views(m, STAGE1_RUN) is None
    assert check_doc_views(m, STAGE1_RUN * 100, 4.0) is None
    assert planned_doc_views({"mix": {"per_language": {}}}, STAGE1_RUN) is None


def test_passes_use_the_whole_set_not_a_worker_slice():
    # DiLoCo, world_size 2: the global --total-tokens (15e9) is divided by the whole set (5.05e9), not by one
    # worker's 2.525e9 slice (which would give 5.94 passes and 23.8 views).
    slice_tokens = SET_TOKENS // 2
    views = planned_doc_views(_manifest(), STAGE1_RUN)
    assert views["cmake"] == pytest.approx(4.0 * 15e9 / 5.05e9)
    assert views["cmake"] != pytest.approx(4.0 * 15e9 / slice_tokens)
    # a 2-worker run of 2.5e9 global tokens is half a pass: 2.0 views, allowed
    assert check_doc_views(_manifest(), 2_500_000_000, 4.0)[1] == pytest.approx(4.0 * 2.5e9 / 5.05e9)


def test_negative_flag_is_rejected():
    args = train_lm.build_arg_parser().parse_args(["--max-doc-views", "-1"])
    with pytest.raises(ValueError, match="--max-doc-views"):
        train_lm._validate_run_args(args)
