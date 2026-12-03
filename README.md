# Orrery Coder

The [Round 13 & Orrery-v3 report](releases/dense-1b-round13/README.md) ([full metrics](orrery-round13/RESULTS.md)) documents decontaminated `Orrery-Delta v2` (`orrery-delta-v2-1b`, `1,019,762,311` total / `1,011,374,727` active params, `+50%` blind `f03_humaneval_64` to `6/64`, `1/24` blind `f03_mbpp_24`, `3/3 True` CPU+WASI audits, F16 GGUF `0.02223` logit diff), the 5-pillar `Orrery-v3` architecture ([`orrery/v3_core.py`](orrery/v3_core.py), `orrery-v3-1b`, `1,072,372,367` total / `1,063,984,783` active params), Node1 RX 9060 XT `3:1` hybrid + `16k` KV/state scaling results, and the `Orrery-Zero` 100%-from-scratch WASI factory + fused WY kernel roadmap. See also the [Round 12 & Orrery-Delta report](releases/dense-1b-round12/README.md) ([full metrics](orrery-round12/RESULTS.md)) and [dense 1B round-eleven report](releases/dense-1b-round11/README.md).

Small, experimental native PyTorch coding checkpoints, published for reproducible
inference and further research. They generate code and structured tool actions,
but their measured coding and autonomous-debugging success is limited.

## Working with the source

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

## Checkpoints

| Download name | Architecture | Total parameters | Local directory | Release tag |
| --- | --- | ---: | --- | --- |
| `dense-214m` | Dense transformer | 213,953,536 | `checkpoints/dense-214m` | `dense-214m-v1` |
| `moe-1b` | Shared expert plus top-2 of 5 routed experts per block | 1,142,031,361 | `checkpoints/moe-1b` | `moe-1b-v1` |
| `moe-3b` | Shared expert plus top-2 of 5 per block | 3,056,315,393 | `checkpoints/moe-3b` | `moe-3b-v1` |

The checkpoints use the original 32,768-token tokenizer and a 2,048-token context window.
The 1.142B MoE has 16 blocks and approximately 491.9M nominal active parameters per
token. That is parameter accounting, not a measured memory or FLOP requirement:
all stored weights still need storage. Its 234.9M-parameter host lookup table
remained frozen, with an untrained value projection, in this release.

The 214M dense checkpoint remains the default. The held-out comparison covers
the released models and three new candidates. The trained 3.056B MoE passed
8 of 88 Python functions and completed 0 of 10 fresh debugging workspaces.
[Evaluation and selection results](EVALUATION.md)

## Download

Use a Python 3.12 environment and install the repository dependencies:

```console
python -m pip install -r requirements.txt
```

Install GitHub CLI and authenticate an account that can access this private
repository and its release assets. If needed, run `gh auth login`, then:

```console
python fetch_weights.py dense-214m
python fetch_weights.py moe-1b
```

The checkpoints are self-contained Hugging Face directories after download.
Weight bytes are GitHub Release assets rather than ordinary Git objects. The
tracked manifests
[dense weights.json](checkpoints/dense-214m/weights.json) and
[MoE weights.json](checkpoints/moe-1b/weights.json) record the repository, release
tag, asset filenames, and SHA-256 hashes. Each release tag targets the repository
commit containing its manifest and checkpoint configuration; the asset bytes are
pinned separately by their checksums. Use the manifests from that release
checkout; the downloader verifies the recorded bytes. Release assets are listed
on this repository's Releases page under the tags above. Authentication
uses the installed GitHub CLI's current account; credentials do not belong in
notebooks or committed configuration.

## Generate locally

For a single prompt on a CUDA GPU, load the checkpoint in BF16 to reduce
weight storage. The MoE keeps its lookup table in system RAM.

```console
python chat.py moe-1b --device cuda --dtype bf16 --prompt "Write a Python function that adds two integers."
```

Omit `--prompt` for interactive chat. The default precision follows the
checkpoint. A BF16 load leaves the original download intact.

The released 1.142B MoE also supports mixed INT4 inference on a compatible CUDA
GPU. Install the optional TorchAO package alongside the tested PyTorch version.

```console
python -m pip install torchao==0.18.0
python chat.py moe-1b --device cuda --dtype int4 --prompt "Write a Python function that adds two integers."
```

This packs attention and feed-forward projections at load time. It keeps the CPU
lookup table, embeddings and routers in BF16. The checkpoint on disk stays at
its original precision. See the [matched memory measurements](PRECISION.md).

This CPU BF16 example uses only the downloaded directory. Replace the directory
with `checkpoints/moe-1b` to load the sparse checkpoint. Framework/runtime buffers
need memory beyond the parameter storage, and CPU generation can be slow.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

directory = "checkpoints/dense-214m"
tokenizer = AutoTokenizer.from_pretrained(
    directory, local_files_only=True, trust_remote_code=True
)
model = AutoModelForCausalLM.from_pretrained(
    directory,
    local_files_only=True,
    trust_remote_code=True,
    dtype=torch.bfloat16,
).eval()

messages = [{
    "role": "user",
    "content": "Write a Python function that adds two integers."
}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
        ],
    )
print(tokenizer.decode(
    output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
))
```

The custom architecture is supplied with the checkpoint;
`trust_remote_code=True` lets Transformers load that packaged implementation.
Keep the native chat template and tokenizer. The context limit includes both
the prompt and generated tokens. Loading these weights generates text; executing
tool actions requires a separately configured host harness. Review generated
code and use isolated execution before relying on it.

Both packaged exports previously passed local-only standard Hugging Face CPU
reload checks: tied embeddings, matching vocabulary, saved chat template, finite
BF16 logits, and short greedy generation. Those are package-operability checks,
not coding-quality measurements.

## Earlier independent measurements

These measurements belong to the exact earlier released checkpoints named above.
Each coding task received one greedy completion with a 256-new-token limit,
without retrieval or tool assistance. These are small sampled/restricted suites,
not full benchmark leaderboard results.

| Checkpoint | Original Python tasks | Sampled MBPP | Python repairs | Restricted C++ | Restricted C# |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense 214M | 0/20 | 4/60 | 0/12 | 0/8 | 0/8 |
| MoE 1.142B | 0/20 | 2/60 | 0/12 | 0/8 | 0/8 |

The original Python tasks used a bounded interpreter. MBPP and repair candidates
ran in CPython/WASI. C++/C# scoring used a restricted parser/interpreter rather
than native compiler coverage. In a separate independent workspace evaluation
with a 12-action limit, **both checkpoints completed 0/10 verified tasks**. No
confidence forecasts were emitted in that evaluation, so Brier scores were
undefined. Autonomous repository repair remains experimental.

The earlier 48-pair reliability preference exercise favored the authored preferred
response on 48/48 pairs for both checkpoints **and the original base model**.
It detected no improvement from post-training and does not establish reliable
spontaneous confidence or debugging behavior. A separate dense debugging trial
with one visible assertion and up to three attempts passed 0/20 tasks on the
remaining unseen checks.

## Training provenance and limitations

The lineage includes FineWeb-Edu base pretraining, BigCode coding material,
selected public library implementation files, Magicoder multilingual instruction
examples, and original synthetic/executed tool and reliability examples. Recorded
pretraining progress reached 256,278,528 tokens before the subsequent supervised
and tool-adaptation stages. The sparse release added 360 routed adaptation
updates; a larger stored parameter count alone does not show a quality gain.
See [DATA_SOURCES.md](DATA_SOURCES.md) for pinned sources and attribution.

The checkpoints can produce incorrect code, invalid tool actions, unsupported
claims, and inconsistent instructions. Training filters and exact overlap checks
do not prove complete semantic benchmark decontamination. Python received the
strongest execution-based checks; wider language, framework, long-context, and
production-workload coverage remains unmeasured. There is no guarantee of
correctness, safe execution, calibrated confidence, or task completion.

The repository [MIT license](LICENSE) applies to its implementation. Third-party
materials retain their own notices and terms in [notices/](notices/). This card
does not assert a blanket license grant for model weights, training data, or
generated programs; consult the verified source records and applicable upstream
terms.

Measured CPU and GPU resource use is documented in [HARDWARE.md](HARDWARE.md). The ongoing larger-model track has separate [data provenance](FOUNDATION_PROVENANCE.md).

See the separate [3B model card](checkpoints/moe-3b/MODEL_CARD.md) for its training and release scope.
