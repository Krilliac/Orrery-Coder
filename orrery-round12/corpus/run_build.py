"""Lightweight Windows spawn entrypoint for WASI-verified corpus scripts.

Never imports torch, transformers, or tokenizers so spawned WASI worker processes start fast.
"""
import importlib.util
from pathlib import Path
import sys

if __name__ == "__main__":
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location("orrery_r12_corpus_job", script)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    job.main()
