# Coding SFT data attribution

The prepared training and development sets derive from BigCode's StarCoder2 self-alignment dataset, bigcode/self-oss-instruct-sc2-exec-filter-50k, revision 356bb069eee815daa6e23e9a282eeefe1490ad44.

BigCode publishes this database under the Open Data Commons Attribution License 1.0. Attribution should accompany redistributed databases and their substantial extracts.

- Dataset page https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k
- License https://opendatacommons.org/licenses/by/1-0/
- Source file data/train-00000-of-00001.parquet
- Source SHA256 7bd6092e9940aedebe31f7049c460ba1549a920de5cb4b9bb36b0093cd51fc93
- Preparation filters, grouped split, output hashes and counts are recorded in coding_data_manifest.json.
- Exact source and benchmark revisions are recorded in source_metadata.json.
- The repository's source card describes responses as execution-validated. This preparation performs static screening and syntax parsing. It does not re-execute downloaded solutions.
- HumanEval and MBPP files in raw/ are used exclusively to reject benchmark overlap. They are absent from both training outputs.

This is an initial standalone Python corpus. Filtering excludes external dependencies, input/output calls and security-related tasks. Exact shared source-seed, normalized-prompt and complete-code-AST groups are assigned to one split. These checks reduce direct leakage while making no claim of complete semantic benchmark decontamination.
