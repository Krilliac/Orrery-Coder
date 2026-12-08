"""orrery/bpb.py: the moved byte-table helpers (ladder re-exports them) and ``bpb(nll_sum, n_bytes)``."""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_ladder as L  # noqa: E402
from orrery import bpb as B  # noqa: E402

FIXTURE_TEXTS = (
    "def foo(x):\r\n    return x + 1\r\n",  # CRLF
    "caf\u00e9 \u4e16\u754c \U0001f600 \t\r\n",  # non-ASCII, 4-byte, tab
    "    # \u00fcber\n",
)


def test_ladder_reexports_are_the_bpb_module_objects():
    assert L.build_byte_length_table is B.build_byte_length_table
    assert L.check_byte_length_table is B.check_byte_length_table
    assert L._bytes_to_unicode is B._bytes_to_unicode
    assert L.SPECIAL_SAMPLE_TEXTS is B.SPECIAL_SAMPLE_TEXTS
    assert L.bpb is B.bpb


def test_bytes_to_unicode_is_the_gpt2_alphabet():
    table = B._bytes_to_unicode()
    assert len(table) == 256 and len(set(table.values())) == 256
    assert table[ord("A")] == "A" and table[0x20] == "\u0120" and table[0x0A] == "\u010a"


def test_bpb_formula_and_guard():
    nll, n_bytes = 123.456, 789
    assert B.bpb(nll, n_bytes) == nll / (n_bytes * math.log(2.0))
    assert B.bpb(0.0, 5) == 0.0
    # one byte at ln 2 nats is exactly one bit
    assert B.bpb(math.log(2.0), 1) == pytest.approx(1.0, abs=1e-15)
    for bad in (0, -3):
        with pytest.raises(ValueError, match="positive byte count"):
            B.bpb(1.0, bad)


def test_bpb_matches_loss_times_tokens_identity():
    tokens, nats_per_token, n_bytes = 4096, 2.31, 15000
    assert B.bpb(nats_per_token * tokens, n_bytes) == pytest.approx(nats_per_token * tokens / (n_bytes * math.log(2.0)))


@pytest.fixture(scope="module")
def fixture_tok(tmp_path_factory):
    from orrery import code_tokenizer

    corpus = list(FIXTURE_TEXTS) + ["def f():\n    pass\n", "x = 3\n"] * 20
    return code_tokenizer.train_code_tokenizer(tmp_path_factory.mktemp("tok"), corpus, vocab_size=400)


def test_byte_table_sums_to_utf8_length_on_fixtures(fixture_tok):
    table = B.build_byte_length_table(fixture_tok)
    assert table.numel() >= len(fixture_tok)
    for text in FIXTURE_TEXTS:
        ids = fixture_tok.encode(text, add_special_tokens=False)
        assert int(sum(int(table[i]) for i in ids)) == len(text.encode("utf-8")), text
    B.check_byte_length_table(fixture_tok, table)
    # a special marker inside the text is one id that carries 0 bytes
    with_marker = "a = 1<eos>b = 2"
    ids = fixture_tok.encode(with_marker, add_special_tokens=False)
    assert int(sum(int(table[i]) for i in ids)) == len("a = 1b = 2".encode("utf-8"))
    # a special marker inside the text is one id that carries 0 bytes
    ids = fixture_tok.encode("a = 1<eos>b = 2", add_special_tokens=False)
    assert int(sum(int(table[i]) for i in ids)) == len("a = 1b = 2".encode("utf-8"))
    # special ids carry zero bytes
    for sid in fixture_tok.all_special_ids:
        assert int(table[sid]) == 0


def test_check_catches_wrong_table_through_both_entry_points(fixture_tok):
    table = B.build_byte_length_table(fixture_tok)
    bad = table.clone()
    bad[fixture_tok.encode("def", add_special_tokens=False)[0]] += 1
    for check in (B.check_byte_length_table, L.check_byte_length_table):
        with pytest.raises(ValueError, match="byte-length table mismatch"):
            check(fixture_tok, bad, texts=("def f():\n    pass\n",))


TOKENIZER_DIR = L.DEFAULT_TOKENIZER_DIR


@pytest.mark.skipif(not (TOKENIZER_DIR / "tokenizer.json").is_file(), reason="tok32k_code_v2 not available")
def test_golden_table_identical_to_pre_move_implementation():
    """sha256 of the int64 table for tok32k_code_v2, recorded from run_ladder.py before the move (d2c1dbb)."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
    table = L.build_byte_length_table(tok)
    assert len(tok) == 32768 and int(table.sum()) == 206027
    assert hashlib.sha256(table.numpy().tobytes()).hexdigest() == (
        "1e8b0524f9c3dd73d4f7ec5290286611af90b71805905130c4c077628f95a58b")
