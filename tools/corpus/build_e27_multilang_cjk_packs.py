"""Wave 4 CJK and global text packer. The sibling E26 module owns the streaming writer."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
if __name__ == "__main__":
    sys.dont_write_bytecode = True

if __package__:
    from .build_e26_multilang_eu_packs import Family, run
else:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from build_e26_multilang_eu_packs import Family, run


# Han is shared. Require actual kana for Japanese, and keep kana and
# Hangul out of the Chinese pool even when Han dominates a short passage.
KANA = ("Hiragana", "Katakana")
FAMILIES = {
    "e27_japanese": Family("ja", 230000, ("Han", *KANA), require_any=KANA, forbid=("Hangul",)),
    "e27_chinese": Family("zh", 230000, ("Han",), forbid=(*KANA, "Hangul")),
    "e27_korean": Family("ko", 190000, ("Hangul",)),
    "e27_arabic": Family("ar", 180000, ("Arabic",)),
    "e27_hindi": Family("hi", 170000, ("Devanagari",)),
}


def main(argv=None):
    return run("E27", FAMILIES, argv)


if __name__ == "__main__":
    raise SystemExit(main())
