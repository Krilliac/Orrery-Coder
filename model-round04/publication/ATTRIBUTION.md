# Round-four source and data attribution

The original mechanistic workspaces and their generation/verification scripts were
written for Orrery round four. Their fixtures and expected results derive from
the explicitly specified algorithms in `curriculum_build.py`.

The provider-function mutation recipe transforms the previously verified **training**
split of [NVIDIA OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct),
pinned revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`. NVIDIA is the dataset
publisher and the source carries **Creative Commons Attribution 4.0 International**.
The transformations remove comments/docstrings and type annotations, generate one
AST mutation, select short supplied assertions and demonstrate an exact source
repair through the native tool protocol. Per-row provenance in the external
prepared dataset retains upstream row/code hashes and original verification
receipt identities.

[Dataset source and card](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d)
· [CC-BY-4.0 terms](https://creativecommons.org/licenses/by/4.0/)
· [Repository source attribution](../../FOUNDATION_PROVENANCE.md)

Prior replay also includes earlier source mixtures whose source notices remain
recorded in the repository's `DATA_SOURCES.md`, `FOUNDATION_PROVENANCE.md` and
`notices/`. This directory includes no provider data, full tool observations,
task fixtures, evaluation answers or model weights. The implementation's repository
license applies to its code. Source materials retain their recorded terms.

The WASI evaluation uses the pinned CPython 3.12.0 runtime and Wasmtime 51.0.0.
Their existing notices remain under `notices/wasi/`. Model and data fingerprints
describe the actual experiment artifacts and do not grant additional rights in
those artifacts.
