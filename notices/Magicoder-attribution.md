# Multilingual coding instructions

The training and development sets derive from ise-uiuc/Magicoder-OSS-Instruct-75K, revision 5f839b1f368a76b161028bb9edff055db34022b2. The full 203,201,169-byte source file has SHA256 f988f14d3516a9f958eeea310f63903727c6d3463bc9cb435288b6ca4bb09cf9, matching the official dataset LFS object.

Magicoder marks this dataset MIT. Preserve the original Copyright (c) 2023 iSE-UIUC notice and MIT terms in LICENSE when redistributing the corpus. The dataset card is retained in raw/README.md.

The local recipe selects ordinary algorithm, collection, numerical, parsing, date and formatting tasks. Security, weaponization, OS manipulation, process execution, direct file/network IO and dynamic code execution are excluded by static screening. Python code is AST-parsed and uses a standalone standard-library import allowlist. Other languages receive label, prompt-language, bracket and header screening. No downloaded reference was compiled or executed on this host.

The response code fence defines the target language. The original source-seed language and indexes remain in each source record. Seed content, normalized prompts and normalized solution code connect examples into one split before prompt/solution deduplication. Source IDs include language because the dataset reuses indexes across languages.

Official HumanEval and MBPP reference fields, plus the existing public-code SFT development set, are used exclusively for exact 15-word overlap exclusion. Benchmark names are also excluded. These filters reduce direct contamination. Semantic decontamination is unproven.

Primary source https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K

Pinned project license https://raw.githubusercontent.com/ise-uiuc/magicoder/900f6bde22ef9799bdbbba52bf1e132fc23c753c/LICENSE

Use train.jsonl and dev.jsonl. raw/ contains the original source and preliminary filtering artifacts, which are outside both training outputs.
