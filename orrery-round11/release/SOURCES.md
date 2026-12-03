# Training sources and identity

The inherited checkpoint uses the Orrery code and the previously recorded foundation and post-training lineage. The selected 538M source weights have SHA256 `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`. The 1B initialization widens the 20 dense feed-forward layers. Its training receipts identify the workstation adapter and the Node1 contribution.

The round-eleven code repair examples use screened training functions from NVIDIA OpenCodeInstruct, revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`, attributed to NVIDIA Corporation under CC BY 4.0. Changes include extracting standalone Python functions, generating controlled defects and supervised actions, and verifying candidate behavior against supplied assertions in a restricted WASI runtime. Full source row IDs and test receipts are retained in the training workspace. [Upstream dataset and attribution](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The round also uses source text from the local CPython standard library, original project-question fixtures and source-verified project observations. The CPython license is included in `licenses/CPython.txt`. The code implementation license is in `licenses/Orrery.txt`. The inherited base has its own training-source history. [Orrery source and data provenance](https://github.com/Krilliac/Orrery-Coder)

The release manifest binds the distributed GGUF and the evaluation receipt to their SHA256 hashes. The memory snapshot is generated after the benchmark and records aggregate scores with their source fingerprints.
