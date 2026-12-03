# Orrery dense 1B

This kit contains an experimental dense model with 1,009,856,512 parameters, an F16 GGUF, the local memory client and a scoped project-memory snapshot. The model was initialized from the earlier 538M checkpoint and trained on the workstation and Node1. The model evaluation file records the results of strict model-generated tool calls and executable Python repairs.

Extract the complete archive on Windows x64. The tested installation uses Python 3.12 with NumPy, Sonder Inference, and the Prism b12128 llama.cpp CPU DLLs. The launcher accepts `--si-binary` and `--runtime-dir` if those components are installed at different locations. It verifies the GGUF fingerprint before startup and uses a bounded loopback instance.

```powershell
python -I -B kit.py restore
python -I -B kit.py recall "How many parameters does the round eleven widened dense model contain?"
python -I -B kit.py serve --minutes 25
```

In a second terminal in the same extracted directory, use the following commands.

```powershell
python -I -B kit.py ask "How many parameters does the round eleven widened dense model contain?"
python -I -B kit.py stop
```

`recall` reads a verified source fact. `ask` lets the model generate its own docs action, query and final answer. The optional `--mode assisted` supplies verified evidence with the question. Responses report their origin and retain malformed or incorrect model outputs for inspection.

The CPU backend restores the checkpoint's final-logit soft cap of 30 before selecting the next token. A generic Qwen3 GGUF backend can read the file and can produce different probabilities when it omits that operation. The inference binaries, Python and NumPy are installation prerequisites. The memory client and its pinned Windows WASI evaluator are included.

Training used the inherited Orrery base, supervised project-scope and code-edit examples, local CPython standard-library code, and screened NVIDIA OpenCodeInstruct functions with original provider assertions. The matched working/defect curriculum and later review used a restricted WASI runtime. Source records, release notices and checkpoint hashes accompany the training workspace. [NVIDIA OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct)
