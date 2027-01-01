# Data sources and attribution

This document describes the provenance of the `dense-214m-v1` and `moe-1b-v1`
checkpoints. It is not a claim that either model consumed an entire upstream
dataset or that later training experiments are included in these release tags.
Per-checkpoint [dense](checkpoints/dense-214m/weights.json) and
[MoE](checkpoints/moe-1b/weights.json) manifests identify the released artifacts.

The top-level [MIT license](LICENSE) covers repository implementation code and
the released model weights, including `dense-214m-v1`, `moe-1b-v1`, and later
Orrery checkpoints. It does not relicense source datasets, copied third-party
files, or their underlying works. Retain the source-specific attribution and
full license notices bundled under [notices/](notices/).

## Base web pretraining

**HuggingFaceFW/FineWeb-Edu**, by the Hugging Face FineWeb/FineData contributors,
is part of the inherited core's pretraining provenance. It contains educational
web text selected from FineWeb/Common Crawl. The publisher identifies its dataset
license as **Open Data Commons Attribution 1.0 (ODC-By)**. A dataset/database
license does not establish uniform rights for every underlying web document.

- [Official dataset and attribution card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [FineWeb paper](https://arxiv.org/abs/2406.17557)
- [ODC-By 1.0 terms](https://opendatacommons.org/licenses/by/1-0/)

The inherited training-origin record accounts for 196,608,000 previously trained
tokens. This is checkpoint progress, not a claim of unique-document coverage or
training on the full FineWeb-Edu collection.

## Coding instructions and continuation

### BigCode / StarCoder2 self-alignment

Source: **bigcode/self-oss-instruct-sc2-exec-filter-50k**, revision
`356bb069eee815daa6e23e9a282eeefe1490ad44`.

BigCode describes this collection as the final StarCoder2-Instruct self-alignment
data, with generated instructions and execution-validated responses seeded by
Python functions from the MultiPL-T pipeline. The collection is published under
**ODC-By 1.0**. Its dataset-level license is not a blanket relicensing statement
for underlying source code.

Filtered Python instructions and extracted Python response blocks contributed to
the coding stages. Source parquet SHA-256:
`7bd6092e9940aedebe31f7049c460ba1549a920de5cb4b9bb36b0093cd51fc93`.
Static screening and syntax checks in the initial preparation should not be
confused with independently rerunning every upstream response.

- [Official dataset card](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k)
- [Pinned dataset revision](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k/tree/356bb069eee815daa6e23e9a282eeefe1490ad44)
- [ODC-By 1.0 terms](https://opendatacommons.org/licenses/by/1-0/)

### Magicoder multilingual instructions

Source: **ise-uiuc/Magicoder-OSS-Instruct-75K**, revision
`5f839b1f368a76b161028bb9edff055db34022b2`.

The iSE-UIUC authors describe OSS-Instruct problem/solution pairs generated with
`gpt-3.5-turbo-1106` from open-source code seeds. The dataset card lists **MIT**;
the retained project notice credits **Copyright (c) 2023 iSE-UIUC**. Preserve that
notice and its full terms. The source card also contains a model-provider usage
notice; this document does not expand or reinterpret those terms.

The ordinary-programming selection supplied Python, C++, C#, JavaScript, and
TypeScript instruction material. Source file SHA-256:
`f988f14d3516a9f958eeea310f63903727c6d3463bc9cb435288b6ca4bb09cf9`.
Non-Python screening is not native compilation or proof that all solutions work.

- [Official dataset card](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K)
- [Pinned dataset revision](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/tree/5f839b1f368a76b161028bb9edff055db34022b2)
- [Magicoder project](https://github.com/ise-uiuc/magicoder)
- [Retained project-license revision](https://github.com/ise-uiuc/magicoder/blob/900f6bde22ef9799bdbbba52bf1e132fc23c753c/LICENSE)

### Public library source code

The code-continuation stages included selected source files from these projects.
Recorded versions below identify preparation inputs, not a dependency list or a
claim that their entire repositories were trained on. Distribution source files
were checked against their recorded SHA-256 entries, and the applicable package
and bundled-component notices were retained.

| Project / recorded input | Attribution and license information |
| --- | --- |
| [SymPy](https://github.com/sympy/sympy), 1.14.0 | SymPy development contributors; BSD-style license and retained component notices. |
| [NumPy](https://github.com/numpy/numpy), 2.5.5 | NumPy contributors; BSD-3-Clause plus recorded 0BSD, MIT, Zlib and CC0 component notices. |
| [pandas](https://github.com/pandas-dev/pandas), 3.1.1 | pandas contributors; BSD-3-Clause and bundled notices. |
| [NetworkX](https://github.com/networkx/networkx), 3.7 | NetworkX developers; BSD-3-Clause. |
| [PyTorch](https://github.com/pytorch/pytorch), 2.14.1+cu130 | PyTorch contributors; retained BSD, Apache-2.0/LLVM-exception, BSL-1.0 and MIT component notices. |
| [Transformers](https://github.com/huggingface/transformers), 5.24.1 | Hugging Face and contributors; Apache-2.0. |
| [mpmath](https://github.com/mpmath/mpmath), 1.3.0 | mpmath contributors; BSD-style notice. |
| [einops](https://github.com/arogozhnikov/einops), 0.8.2 | einops contributors; MIT. |
| [Pygments](https://github.com/pygments/pygments), 2.21.0 | Pygments contributors; BSD-style notice. |

This table summarizes retained notices; it does not replace the complete text or
assign a single license to every bundled file. The release preserves applicable
notices in [notices/](notices/), including the original SymPy and package notices.

## Stage 2 fresh-data sources (planned, 2024+; not part of any released checkpoint)

Owner decision, 2026-12-10 (Nathan, in chat: "Allow recent code"): Stage 2 may use recent code. The import gate's blanket
date cutoff (2022-06-01; tldr 2023-01-01) no longer applies to the sources below, which use a date window instead (the evidence date must be
2024-01-01 or later; the card says the crawl ended 2025-08-07); the existing import sources keep their cutoff. Licence policy for these sources is
**permissive only**: no unlicensed files, no share-alike, no non-commercial. A repository/path blocklist (humaneval, mbpp,
leetcode, livecodebench, codeforces, swe-bench, apps, codecontests, advent-of-code, euler and similar) runs before the
decontamination gate and its counts go into each run report.

- **HuggingFaceCode/stack-v3-train** (The Stack v3), source `stack_v3_train_fresh`: per-file licences apply; only permissive
  files of repositories whose snapshot is dated 2024-01-01 or later, in the 25 Stage 1 languages. Measured on one shard: every
  file of a repo carries the same `file_timestamp`, the repository snapshot time, so the window selects repositories maintained
  in 2024-2025 (their current state), not code written then; about 94% of the bytes are `no_license` and are dropped. Field
  names come from the dataset card; the card's terms are not yet verified and must be accepted by the owner before any download.
- **UltraData-Stack-v3-L2 (fresh variant)**, source `ultradata_stack_v3_l2_fresh`: the same dataset as the existing
  UltraData source (ODC-By 1.0 dataset licence, per-file licences), restricted to permissive files whose `file_timestamp` is 2024-01-01 or later (a snapshot time, as above).
- **Official documentation repositories** (CPython `Doc/`, Rust book / reference / edition guide / Rust by Example,
  Next.js `docs/`, kotlin-web-site, golang/website), source
  `official_docs_fresh`: pinned local checkouts, permissive licences only (`licence_allow ["permissive"]`; share-alike is refused). The CC-BY-4.0 docs repos (TypeScript-Website, react.dev, dotnet/docs, PowerShell-Docs) are excluded for now, to be revisited. Pins, globs and licences are still `TODO-PIN` / unverified. MDN, cppreference and Stack Exchange are not used.

Nothing from these sources is in any released checkpoint; per-source attribution and notices are produced by the import gate's
`notices` command when (and only if) a run is published. Details, the open verification list and the decision ledger:
`orrery-zero/factory/import_external/docs/stage2_fresh_data.md` and `DECISIONS.md`.

## Original post-training material

Original authored synthetic coding/reliability situations and execution-recorded
workspace demonstrations supplemented the public sources. Their supervision
includes code inspection, literal edits, local documentation lookup, retesting,
and evidence-based completion or abstention. Scripted teacher demonstrations are
training material, not measurements of the model's autonomous performance.
The earlier independent results are reported in [README.md](README.md).

Benchmark/reference data, including [HumanEval](https://github.com/openai/human-eval)
and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp), served
as exclusion and evaluation material rather than intended training examples.
Exact hashes, source-group separation, and 15-word overlap filters reduce direct
leakage; they do not establish complete semantic decontamination or independent
correctness of generated training solutions.

Newer continuation/foundation datasets and experimental larger checkpoints are
outside the provenance claimed for these two original release tags unless a
separate future release explicitly records them.

## Orrery-Zero Phase 1 provenance (permissive defaults vs. opt-in LLM datasets)

Orrery-Zero explicitly separates **human-authored permissive defaults** from **opt-in
LLM-generated CC-BY-4.0 / ODC-By datasets** (`--allow-llm-generated-seeds` defaults to `False`
across `orrery/code_tokenizer.py`, `orrery-zero/factory/build_pretrain_corpus.py`, and
`orrery-zero/factory/build_orrery_zero_corpus.py`):

### Default permissive human-authored corpus & WASI factory sources (`--allow-llm-generated-seeds False`)

- **Foundation 03 (`release-004` ONLY — `release-001` through `release-003` are permanently superseded and excluded)**:
  Pinned official upstream source archives (CPython 3.13.11 PSF-2.0, SciPy 1.16.3 BSD, NumPy 2.3.5 BSD,
  SymPy 1.14.0 BSD/MIT, pandas 2.3.3 BSD, scikit-learn 1.7.2 BSD, statsmodels 0.14.6 BSD, Boost Math &
  Boost Geometry 1.89.0 BSL-1.0/MIT, NetworkX 3.5 BSD, NLTK 3.9.2 Apache-2.0, spaCy 3.8.11 MIT,
  scikit-image 0.25.2 BSD/MIT, seaborn 0.13.2 BSD, xarray 2025.11.0 Apache-2.0, attrs 25.4.0 MIT,
  more-itertools 10.8.0 MIT, mpmath 1.3.0 BSD, PyYAML 6.0.3 MIT, sortedcontainers 2.4.0 Apache-2.0),
  recorded in `orrery-zero/factory/PRETRAIN-CORPUS-MANIFEST.json` and `orrery-zero/tokenizer/TOKENIZER-V2-MANIFEST.json`.
- **Code continuation library documents (`cpt-v2` permissive subset, excluding `bigcode-code-blocks`)**:
  SHA-256 distribution-verified installed library code from Transformers 5.24.1 (Apache-2.0),
  PyTorch 2.14.1+cu130 (BSD/retained notices), SymPy 1.14.0, pandas 3.1.1, Pygments 2.21.0,
  NetworkX 3.7, NumPy 2.5.5, mpmath 1.3.0, and einops 0.8.2.
- **Original authored Python & multi-file software engineering repair seeds**:
  Execution-checked human-authored exercises (`coding_curriculum.py` / `original-python-curriculum-v1`),
  pure-Python doctest functions & multi-function closures extracted from `release-004` + permissive `cpt-v2`,
  and authored multi-file caller+callee Python/config/docs workspaces executed in CPython WASI (`wasmtime==51.0.0`).
  Zero `nvidia/OpenCodeInstruct` and zero `bigcode/self-oss-instruct-sc2-exec-filter-50k` rows are
  consumed unless explicitly opted in.

### Opt-in LLM-generated CC-BY-4.0 / ODC-By datasets (`--allow-llm-generated-seeds True` only)

When explicitly enabled via CLI opt-in (`--allow-llm-generated-seeds` with configurable paths
such as `--opencodeinstruct-dir`, `--tools03-dir`, `--instruct03-dir`, `--verified-funcs-dir`):
- **nvidia/OpenCodeInstruct** (CC-BY-4.0, upstream synthetic/LLM-generated instructions & tests)
- **bigcode/self-oss-instruct-sc2-exec-filter-50k** (ODC-By-1.0, StarCoder2 self-alignment blocks)

Every Orrery-Zero artifact passes strict decontamination (`OrreryZeroDecontaminator` covering 38+ eval sources,
docstring-stripped identifier-normalized AST hashes, and test-case literal IO signatures) recorded in
`orrery-zero/factory/DECONTAMINATION-PROOF-ZERO.json` with `blocked_hits == 0`.
