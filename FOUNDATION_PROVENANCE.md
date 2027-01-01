# Foundation-track data provenance

This page records the prepared sources for the ongoing Orrery foundation and
3B-family experiments. It does **not** announce an uploaded or available trained
3B checkpoint, establish training completion, or transfer earlier model scores
to a new model. Prepared counts below describe data artifacts; a checkpoint's
own training record must identify what it actually consumed, including any
mixture exclusions or repeated sampling.

This repository's MIT license covers the implementation and the released model
weights. It does not relicense these sources. Original authors and projects
retain their notices and terms. No source owner endorses this project. The
publication contains public attribution/license documents and aggregate hashes
only, rather than training examples, source archives, private tasks, or
execution journals.

## Consolidated library corpus: release-004

Only the sealed **release-004** corpus is the foundation-source snapshot described
here. It replaces the superseded release-001, release-002 and release-003 sets;
they must not be added to its counts. Its **12,977 training documents contain
72,200,082 tokens**, and **585 validation documents contain 2,710,713 tokens**.
Those 13,562 documents use the original 32,768-token tokenizer and document/group
separation with zero recorded split-group overlap. Token counts include document
boundaries. Exact prior-corpus duplicate and benchmark fingerprint checks are
bounded filters, not proof of semantic novelty or complete decontamination.

Selected ordinary-programming library implementations, tests and examples were
read as inert source text, filtered, grouped and tokenized. Package source was
not executed to establish correctness. Archive hashes and all retained notice
hashes are recorded in [sources.json](notices/foundation-03/sources.json).
The following are exact input versions or commits; they are not runtime
dependencies or claims of training on entire projects. Full notices, including
bundled and historical terms, take precedence over the short family summaries.

| Public source / exact version | Training documents | Validation documents | Retained notice families |
| --- | ---: | ---: | --- |
| [cpython v3.13.11](https://codeload.github.com/python/cpython/tar.gz/627894459a84be3488a1789919679c997056a03c) | 83 | 0 | [PSF-2.0-and-retained-historical-notices](notices/foundation-03/upstream/cpython/) |
| [scipy 1.16.3](https://files.pythonhosted.org/packages/0a/ca/d8ace4f98322d01abcd52d381134344bf7b431eba7ed8b42bdea5a3c2ac9/scipy-1.16.3.tar.gz) | 2,421 | 11 | [BSD-style](notices/foundation-03/upstream/scipy/) |
| [scikit-learn 1.7.2](https://files.pythonhosted.org/packages/98/c2/a7855e41c9d285dfe86dc50b250978105dce513d6e459ea66a6aeb0e1e0c/scikit_learn-1.7.2.tar.gz) | 707 | 77 | [BSD-style](notices/foundation-03/upstream/scikit-learn/) |
| [sympy 1.14.0](https://files.pythonhosted.org/packages/83/d3/803453b36afefb7c2bb238361cd4ae6125a569b4db67cd9e79846ba2d68c/sympy-1.14.0.tar.gz) | 898 | 17 | [BSD-style, MIT](notices/foundation-03/upstream/sympy/) |
| [numpy 2.3.5](https://files.pythonhosted.org/packages/76/65/21b3bc86aac7b8f2862db1e808f1ea22b028e30a225a34a5ede9bf8678f2/numpy-2.3.5.tar.gz) | 1,389 | 139 | [BSD-style](notices/foundation-03/upstream/numpy/) |
| [pandas 2.3.3](https://files.pythonhosted.org/packages/33/01/d40b85317f86cf08d853a4f495195c73815fdf205eef3993821720274518/pandas-2.3.3.tar.gz) | 1,256 | 6 | [BSD-style](notices/foundation-03/upstream/pandas/) |
| [boost-math boost-1.89.0](https://codeload.github.com/boostorg/math/tar.gz/5e088ffe2ed0e237b9069e3a7352865283d8f196) | 1,316 | 60 | [BSL-1.0, MIT](notices/foundation-03/upstream/boost-math/) |
| [boost-geometry boost-1.89.0](https://codeload.github.com/boostorg/geometry/tar.gz/617d75e0cda78b1f05590319200973514b609097) | 1,626 | 122 | [BSL-1.0, MIT](notices/foundation-03/upstream/boost-geometry/) |
| [attrs 25.4.0](https://files.pythonhosted.org/packages/6b/5c/685e6633917e101e5dcb62b9dd76946cbb57c26e133bae9e0cd36033c0a9/attrs-25.4.0.tar.gz) | 48 | 1 | [MIT](notices/foundation-03/upstream/attrs/) |
| [more-itertools 10.8.0](https://files.pythonhosted.org/packages/ea/5d/38b681d3fce7a266dd9ab73c66959406d565b3e85f21d5e66e1181d93721/more_itertools-10.8.0.tar.gz) | 4 | 0 | [MIT](notices/foundation-03/upstream/more-itertools/) |
| [mpmath 1.3.0](https://files.pythonhosted.org/packages/e0/47/dd32fa426cc72114383ac549964eecb20ecfd886d1e5ccf5340b55b02f57/mpmath-1.3.0.tar.gz) | 36 | 1 | [BSD-style](notices/foundation-03/upstream/mpmath/) |
| [networkx 3.5](https://files.pythonhosted.org/packages/6c/4f/ccdb8ad3a38e583f214547fd2f7ff1fc160c43a75af88e6aec213404b96a/networkx-3.5.tar.gz) | 491 | 18 | [BSD-style](notices/foundation-03/upstream/networkx/) |
| [nltk 3.9.2](https://files.pythonhosted.org/packages/f9/76/3a5e4312c19a028770f86fd7c058cf9f4ec4321c6cf7526bab998a5b683c/nltk-3.9.2.tar.gz) | 282 | 19 | [Apache-2.0](notices/foundation-03/upstream/nltk/) |
| [pyyaml 6.0.3](https://files.pythonhosted.org/packages/05/8e/961c0007c59b8dd7729d542c61a4d537767a59645b82a0b521206e1e25c2/pyyaml-6.0.3.tar.gz) | 36 | 1 | [MIT](notices/foundation-03/upstream/pyyaml/) |
| [scikit-image 0.25.2](https://files.pythonhosted.org/packages/c7/a8/3c0f256012b93dd2cb6fda9245e9f4bff7dc0486880b248005f15ea2255e/scikit_image-0.25.2.tar.gz) | 438 | 53 | [BSD-style, MIT](notices/foundation-03/upstream/scikit-image/) |
| [seaborn 0.13.2](https://files.pythonhosted.org/packages/86/59/a451d7420a77ab0b98f7affa3a1d78a313d2f7281a57afb1a34bae8ab412/seaborn-0.13.2.tar.gz) | 120 | 4 | [BSD-style](notices/foundation-03/upstream/seaborn/) |
| [sortedcontainers 2.4.0](https://files.pythonhosted.org/packages/e8/c4/ba2f8066cceb6f23394729afe52f3bf7adec04bf9ed2c820b39e19299111/sortedcontainers-2.4.0.tar.gz) | 5 | 0 | [Apache-2.0](notices/foundation-03/upstream/sortedcontainers/) |
| [spacy 3.8.11](https://files.pythonhosted.org/packages/59/9f/424244b0e2656afc9ff82fb7a96931a47397bfce5ba382213827b198312a/spacy-3.8.11.tar.gz) | 719 | 50 | [MIT](notices/foundation-03/upstream/spacy/) |
| [statsmodels 0.14.6](https://files.pythonhosted.org/packages/0d/81/e8d74b34f85285f7335d30c5e3c2d7c0346997af9f3debf9a0a9a63de184/statsmodels-0.14.6.tar.gz) | 930 | 0 | [BSD-style](notices/foundation-03/upstream/statsmodels/) |
| [xarray 2025.11.0](https://files.pythonhosted.org/packages/39/ad/b072c970cfb2e2724509bf1e8d7fb4084cc186a90d486c9ac4a48ff83186/xarray-2025.11.0.tar.gz) | 172 | 6 | [Apache-2.0](notices/foundation-03/upstream/xarray/) |

The CPython and Boost archives are pinned to full Git commits in the source
catalog. Python package source distributions are pinned by version, official
archive URL and SHA-256. Retained composite licenses may describe bundled
components not selected into the corpus; retaining their complete text does not
claim those components trained the model or assign one license to every file.

## NVIDIA OpenCodeInstruct derivatives

**NVIDIA Corporation**, *OpenCodeInstruct: A Large-scale Instruction Tuning Dataset
for Code LLMs* (Ahmad et al., 2025), is the upstream source for all three datasets
below. The official source identifies **CC BY 4.0**. These are modified selections:
filtering, duplicate rejection, partitioning, formatting, and additional checks
were applied; tools-03 additionally transforms code and constructs debugging
demonstrations. Preserve NVIDIA attribution, the source revision and these
indications of change when redistributing derived material.

- [Official dataset at revision 8f3ba5bafe4d6e8db46082cf7ae6741bc370604d](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d)
- [Retained official card and citation](notices/foundation-03/opencodeinstruct/UPSTREAM_README.md)
- [Full CC BY 4.0 text](notices/foundation-03/opencodeinstruct/CC-BY-4.0.txt), from [Creative Commons](https://creativecommons.org/licenses/by/4.0/legalcode.txt)
- [OpenCodeInstruct paper](https://arxiv.org/abs/2504.04030)

| Prepared dataset | Training amount | Development amount | Evidence scope |
| --- | --- | --- | --- |
| instruct-03 | 8,564 instruction/code rows | 436 rows | Every admitted program has matching source/tests/imports/runtime WASI evidence; 7,751 checks use explicitly audited receipt reuse, 1,299 are fresh; an additional fresh 64/64 sample passed. |
| program-foundation-03 | 27,740 documents; 17,560,195 tokens | 1,494 documents; 945,074 tokens | Provider-reported test agreement; a separate 32/32 WASI sample passed. The full corpus is not host-verified. |
| tools-03 | 517 workspaces; 3,196 action targets | 33 workspaces; 205 action targets | Actual source-byte and negative/positive WASI replay for all 550 workspaces; scripted teacher trajectories, not model success. |

instruct-03 selects standalone ordinary Python functions from official shards
00 and 01. program-foundation-03 uses separate official shards 10, 20, 30, 40
and 49, excludes instruct-03 duplicates, and formats source problems/code as
continuation documents. Its smaller actual token count is reported rather than
the unreached preparation goal.

tools-03 consumes only instruct-03's original TRAIN items. Comments, docstrings
and annotations are removed for compactness. A single-line comparison, operation,
literal, Boolean or builtin mutation is admitted only after an actual failing
guest test and a passing corrected reference; 17 workspaces instead inspect an
already-correct source. Real workspace read/test/edit/retest operations supply
the observations. The 3,401 targets retain selected complete evidence-bearing
turns within 1,024 tokens, with zero partially truncated rows. Its internal
development partition holds out original TRAIN source groups; related ordinary
and tool rows must be excluded from mixed training by the same parent group.

Provider-generated solutions and tests share a generating process. Actual WASI
agreement proves agreement with those supplied tests, not an independently
authored correctness oracle. These artifacts are explicitly not independent
correctness proof. Aggregate sealed-artifact hashes are retained in the source
catalog; raw programs, tests, prompt text and execution receipts are not bundled.

## Inherited pretraining and earlier adaptation

The foundation track also inherits the earlier dense core's web/code pretraining
and adaptation lineage: **HuggingFaceFW/FineWeb-Edu**, BigCode's
**self-oss-instruct-sc2-exec-filter-50k**, **Magicoder-OSS-Instruct-75K**, selected
public library code, and original authored or executed reliability/tool examples.
The pinned BigCode/Magicoder revisions, source hashes, notices and scope caveats
are retained in [DATA_SOURCES.md](DATA_SOURCES.md) and [notices/](notices/).
Those inherited sources are not counted as fresh release-004 or NVIDIA-derived
documents above. Dataset-level ODC-By or MIT labels do not establish uniform
rights for all underlying web documents or source seeds.

Benchmark material was used for exclusion and separate measurement, rather than
intended positive training input. Exact, structural and text-overlap checks have
limits; no comprehensive semantic-independence claim follows from them. No
private repository tasks or frozen evaluation questions/solutions are published
in this notice bundle.
