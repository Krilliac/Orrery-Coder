"""Bits per byte: the byte-length table of a byte-level BPE tokenizer and the nats-to-bpb conversion.

Shared by the training validation (``orrery.train_lm``) and the scaling ladder (``orrery-zero/ladder``).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

SPECIAL_SAMPLE_TEXTS = (
    "def foo(x):\n    return x + 1\n",
    "# h\u00e9llo \u4e16\u754c \U0001f600\nclass A:\n\tpass\n",
    "    ".join(["alpha_beta", "GammaDelta", "0x1F", "\r\n"]),
)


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


def bpb(nll_sum_nats: float, n_bytes: int) -> float:
    """Bits per byte from a summed negative log-likelihood (nats) over ``n_bytes`` UTF-8 bytes."""
    return float(nll_sum_nats) / (max(1, int(n_bytes)) * math.log(2.0))
