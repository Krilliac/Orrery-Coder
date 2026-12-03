"""Prepare the dedicated Orrery source integration checkout."""
from pathlib import Path
import shutil

DEST = Path("D:/CodexScratch/orrery-source-integration-20261201")
RUN = Path("D:/CodexScratch/orrery-coder-20261201")

def write(name, content):
    path = DEST / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf8") != content:
        path.write_text(content, encoding="utf8", newline="\n")

def main():
    shutil.copyfile(Path(__file__).with_name("prepare_wasi.py"), DEST/"orrery/prepare_wasi.py")
    write("requirements-training.txt", """-r requirements.txt
numpy==2.5.5
datasets==5.2.0
pyarrow==26.0.1
huggingface-hub==2.5.0
""")
    write("requirements-test.txt", """-r requirements-training.txt
pytest==9.2.0
wasmtime==51.0.0
tree-sitter==0.27.0
tree-sitter-c-sharp==0.24.0
tree-sitter-cpp==0.23.4
""")
    docs=DEST/"orrery/CODING.md"
    body=docs.read_text(encoding="utf8")
    begin=body.index("Current dense candidate exports include")
    begin2=body.index("Each post-training export contains",begin)
    commands=body.index("For the following commands")
    after=body.index("Sparse candidates require their own",commands)
    new="""# Coding model operations

Run the commands from the repository root. The examples use PowerShell.
Install the inference requirements for chat, the training requirements for
data preparation and tuning, or the test requirements for the Python judge.
The checkpoint download uses your authenticated GitHub CLI.

```powershell
python -m pip install -r requirements-training.txt
python fetch_weights.py dense-214m
$model = (Resolve-Path checkpoints/dense-214m).Path
$run = Join-Path $PWD 'local-runs'
```

Use `moe-1b` or `moe-3b` as the download name for a sparse checkpoint.
Keep datasets and generated checkpoints under a working directory of your
choice. Examples below use `$run` for that directory. Training commands
expect you to supply the named training and validation files.
The release decision and held-out per-model results are in [EVALUATION.md](../EVALUATION.md).

## Training and inference artifacts

""" + body[begin2:commands] + body[after:]
    new=new.replace('Consult `RESULTS.md` and the selection receipts for','Consult [EVALUATION.md](../EVALUATION.md) for')
    new=new.replace('The assertions should match the actual module', '''For the WASI judge, install its dependencies and prepare the guest once.
The installer checks the upstream archive and each guest file against the judge's
pinned digests. An already-downloaded archive can be supplied with `--archive`.

```powershell
python -m pip install -r requirements-test.txt
python -m orrery.prepare_wasi --assets "$run/eval"
```

The assertions should match the actual module''')
    write("orrery/CODING.md",new)
    readme=DEST/"README.md"
    data=readme.read_text(encoding="utf8")
    insert=data.index("## Checkpoints")
    intro="""## Working with the source

The `orrery/` package contains the model, data pipeline, trainers, checkpoint
growth and export, evaluation, constrained workspace tools and their tests.
From a clone, install `requirements-training.txt` to prepare data and train or
`requirements-test.txt` for the test suite. CUDA-specific features use the
matching PyTorch build for your hardware. Flash Linear Attention, TorchAO and
DirectML are optional backends with their own platform requirements.

```console
python -m orrery.train_lm --help
python -m orrery.posttrain_code --help
python -m pytest -q orrery/tests tests
```

[Coding and training commands](orrery/CODING.md) · [Architecture](orrery/README.md) · [Source provenance](SOURCE_MAP.md)

"""
    if "## Working with the source" not in data:
        write("README.md",data[:insert]+intro+data[insert:])
    for name in ("PYTHON-LICENSE.txt","WASMTIME-LICENSE.txt","WLR-LICENSE.txt"):
        target=DEST/"notices/wasi"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(RUN/"eval/wasm"/name,target)

if __name__=="__main__":
    main()
