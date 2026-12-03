"""Keep the Windows spawn entry point small so isolated WASI workers can start promptly."""
import importlib.util
from pathlib import Path
import sys

if __name__=="__main__":
    script=Path(sys.argv[1]).resolve()
    sys.argv=[str(script),*sys.argv[2:]]
    sys.path.insert(0,str(script.parent))
    spec=importlib.util.spec_from_file_location("orrery_owned_training_job",script)
    job=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    job.main()
