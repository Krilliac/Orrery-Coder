"""Orrery external-data import gate, stage 1.

New package: nothing in the existing factory or ``orrery`` trees is edited. Existing helpers (secret/PII
filters, dedup digest, decontaminator, shard writers) are imported read-only through ``reuse``.
"""
from __future__ import annotations

GATE_VERSION = "import-gate-1.3.0"

# Stable bit positions: the index of a gate id in this tuple is its bit in gates_evaluated / pass_bits.
GATE_IDS: tuple[str, ...] = (
    "intake_schema",     # 0
    "lang_scope",        # 1
    "path_blocklist",    # 2
    "exercise",          # 3
    "row_licence",       # 4
    "date",              # 5
    "meta_size",         # 6
    "prefetch_dedup",    # 7
    "fetch_verify_decode",  # 8
    "hygiene",           # 9
    "file_licence",      # 10
    "ai_marker",         # 11
    "english",           # 12
    "parse",             # 13
    "exact_dedup",       # 14
    "heldout_overlap",   # 15
    "near_dup_v4",       # 16
    "decon",             # 17
    "placeholder",       # 18
    "oracle",            # 19
)


# Run order. Separate from the bit numbers above: a new gate takes the next free bit (append to GATE_IDS, published
# pass_bits stay valid) and is slotted anywhere here.
RUN_ORDER: tuple[str, ...] = GATE_IDS

if sorted(RUN_ORDER) != sorted(GATE_IDS):  # pragma: no cover - import-time invariant
    raise ImportError("RUN_ORDER must list exactly the gates in GATE_IDS")


def gate_bit(gate_id: str) -> int:
    return GATE_IDS.index(gate_id)


EXIT_OK = 0
EXIT_USAGE = 2
EXIT_BLOCKED = 3
EXIT_LOW_DISK = 4
EXIT_LOCK = 5
EXIT_CANARY_SURVIVED = 6
EXIT_ANOMALY = 7
EXIT_EVAL_FREEZE = 8
