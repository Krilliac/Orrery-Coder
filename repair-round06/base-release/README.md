# Exact dense 538M round04 base

This private prerelease preserves the exact base required by the separately distributed round06 repair adapter. It is a limited experimental coding model; this release makes no general coding quality claim.

Target source commit: `e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c`.

Download every asset from this release into one new directory. Keep the filenames unchanged, then run:

```powershell
python .\restore_model.py
```

Restoration checks every asset before creating `model.safetensors` exclusively. An existing output is never overwritten. The restored file is exactly 2,152,013,608 bytes, SHA256 `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`. The seventeen parts are ordinary sequential byte chunks, not individually loadable safetensors files: sixteen 128 MiB parts and a 4,529,960-byte final part. The manifest records their SHA256 values and sizes.

Use a compatible local Python environment with PyTorch, safetensors, tokenizers and Transformers (export version 5.24.1). The included model/configuration code enables local Hugging Face loading:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
path = r"C:\models\orrery-538m-base"
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    path, local_files_only=True, trust_remote_code=True
)
```

`trust_remote_code=True` runs the included custom model implementation; inspect it before use. The model's config/tokenizer/model sources and chat template are copied byte for byte from the exact round04 export. No training data, run logs, host metadata, other model weights, or experimental adapter are included. Source code is distributed under the accompanying MIT license. Model quality and adapter performance are evaluated separately.
