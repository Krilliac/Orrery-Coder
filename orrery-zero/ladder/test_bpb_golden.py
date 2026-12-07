"""Golden check that moving the byte-length table to ``orrery.bpb`` left the ladder's val-shard bpb unchanged.

Uses the on-demand tiny ByteLevel BPE fixture, so it never skips for a missing tokenizer. The golden numbers were
measured before the move (HEAD a0668ef) with the same inputs.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_ladder as L  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402

GOLDEN_TABLE_SUM = 1139
GOLDEN_VAL_BYTES = 583
GOLDEN_VAL_BPB = 3.9605906402499316


def _fixture():
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(tiny_tokenizer_dir()), local_files_only=True)


def test_ladder_reexports_the_bpb_module_names():
    import orrery.bpb as B

    assert L.build_byte_length_table is B.build_byte_length_table
    assert L.check_byte_length_table is B.check_byte_length_table
    assert L._bytes_to_unicode is B._bytes_to_unicode
    assert L.SPECIAL_SAMPLE_TEXTS is B.SPECIAL_SAMPLE_TEXTS


def test_byte_table_golden_sum():
    table = L.build_byte_length_table(_fixture())
    assert int(table.sum()) == GOLDEN_TABLE_SUM


def test_eval_val_shard_bpb_golden(tmp_path):
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    tok = _fixture()
    table = L.build_byte_length_table(tok)
    rng = np.random.default_rng(7)
    toks = rng.integers(4, len(tok), size=8 * 33, dtype=np.uint16)
    val = tmp_path / "val.bin"
    toks.astype("<u2").tofile(val)
    ctx = SimpleNamespace(val_shard=val, val_sha256=hashlib.sha256(val.read_bytes()).hexdigest(), byte_table=table)
    torch.manual_seed(0)
    cfg = OrreryConfig(
        vocab_size=len(tok), hidden_size=48, intermediate_size=96, num_prelude_layers=0, num_trunk_layers=2,
        num_coda_layers=0, num_attention_heads=3, num_key_value_heads=1, prelude_layer_types=[],
        trunk_layer_types=["gqa", "gqa"], coda_layer_types=[], use_engram=False, bos_token_id=1,
    )
    model = OrreryForCausalLM(cfg).eval()
    res = L.eval_val_shard(model, ctx, seq_len=33, batch_size=2, min_tokens=8 * 32, device=torch.device("cpu"),
                           want_unigram=False)
    assert res["val_bytes"] == GOLDEN_VAL_BYTES
    assert res["val_bpb"] == pytest.approx(GOLDEN_VAL_BPB, rel=1e-5)
