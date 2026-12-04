"""Entry point: run ``orrery/posttrain_code.py --tool-dialogues`` on the data from ``build_sft.py``.

``posttrain_code`` only knows the six built-in actions (shell, read, edit, tests, docs, final) and always declares their
schemas in the system turn. This wrapper widens the action set to ``run``/``read_file``/``write_file`` and swaps the
declared schemas for ``protocol.tool_schemas()`` (see ``protocol.install_posttrain_shim``; no file under ``orrery/`` is
changed), then forwards every argument::

    python posttrain_tooluse.py --model <ckpt> --tokenizer <tok> --train out/train.jsonl --validation out/validation.jsonl \
        --out <dir> --steps 300

``--tool-dialogues`` is added when absent. Export (``export_gguf`` / ``export_hf_qwen3``) is unaffected: the tools exist
only in the training text and the system prompt, not in the architecture.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tooluse import protocol  # noqa: E402


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--tool-dialogues" not in args:
        args.append("--tool-dialogues")
    protocol.install_posttrain_shim()
    from orrery import posttrain_code

    posttrain_code.main(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
