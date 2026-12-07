"""Bits-per-byte helpers shared by the ladder, the trainer and the evaluators.

Cross-lane contract (plan C5-B): ``run_ladder`` re-exports ``_bytes_to_unicode``,
``build_byte_length_table`` and ``check_byte_length_table`` from here, and trainer code calls
``bpb(nll_sum, n_bytes)``. Everything is pure and thread-safe; no module state.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

__all__ = [
    "SPECIAL_SAMPLE_TEXTS",
    "bpb",
    "build_byte_length_table",
    "check_byte_length_table",
]

SPECIAL_SAMPLE_TEXTS = (
    "def foo(x):\n    return x + 1\n",
    "# h\u00e9llo \u4e16\u754c \U0001f600\nclass A:\n\tpass\n",
    "    ".join(["alpha_beta", "GammaDelta", "0x1F", "\r\n"]),
)


def bpb(nll_sum: float, n_bytes: int) -> float:
    """Bits per byte: ``nll_sum`` (summed natural-log NLL in nats) over ``n_bytes`` UTF-8 bytes.

    ``nll_sum / (n_bytes * ln 2)``. ``n_bytes`` must be positive: a zero-byte denominator is an
    error rather than a silent 0 or inf.
    """
    if n_bytes <= 0:
        raise ValueError(f"bpb needs a positive byte count, got {n_bytes}")
    return float(nll_sum) / (n_bytes * math.log(2.0))


def _bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte-level BPE alphabet (what the `tokenizers` ByteLevel pre-tokenizer uses)."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    chars = keep[:]
    extra = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars)}


def build_byte_length_table(tokenizer: Any):
    """``int64[vocab]``: UTF-8 bytes each token id contributes to the decoded text; special tokens are 0.

    Raises ``ValueError`` if a non-special token contains a character outside the byte-level alphabet (then the
    tokenizer is not byte-level BPE and a per-token byte count cannot be read off the vocabulary).
    """
    import torch

    u2b = {ch: b for b, ch in _bytes_to_unicode().items()}
    vocab = tokenizer.get_vocab()
    added = dict(getattr(tokenizer, "added_tokens_decoder", {}) or {})
    special_ids = {int(i) for i, tok in added.items() if getattr(tok, "special", False)}
    special_ids |= {int(i) for i in getattr(tokenizer, "all_special_ids", [])}
    size = max(len(tokenizer), max(vocab.values()) + 1)
    table = torch.zeros(size, dtype=torch.int64)
    for tok_str, tid in vocab.items():
        tid = int(tid)
        if tid in special_ids:
            continue
        if tid in added:  # a non-special added token is literal text
            table[tid] = len(str(added[tid].content).encode("utf-8"))
            continue
        if not all(ch in u2b for ch in tok_str):
            raise ValueError(f"token id {tid} ({tok_str!r}) is outside the byte-level alphabet; not a byte-level BPE vocab")
        table[tid] = len(tok_str)  # one alphabet character per byte
    return table


def check_byte_length_table(tokenizer: Any, table: Any, texts: Sequence[str] = SPECIAL_SAMPLE_TEXTS) -> None:
    """Fail loudly unless summing the table over an encoding reproduces ``len(text.encode('utf-8'))``."""
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        got = int(sum(int(table[i]) for i in ids))
        want = len(text.encode("utf-8"))
        if got != want:
            raise ValueError(f"byte-length table mismatch on {text!r}: table says {got} bytes, UTF-8 is {want}")
