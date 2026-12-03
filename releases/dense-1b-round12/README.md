# Orrery 1B & Orrery-Delta, Round 12

Round 12 advances `Orrery` from the Round-11 1B baseline ([`dense-1b-round11`](../dense-1b-round11/README.md)) across four tracks:

1. **`selected-1b`** (`1,009,856,512` dense params): 80/20 weight blend of RTX 5070 Ti Stage-2 post-training (`step-288`) and Node1 RX 9060 XT repair LoRA (`rx-repair-delta`, `step-141`). Eliminated `assisted`-mode JSON envelope leaks (**8/10 -> 0/10** on dev) and lifted `r11-historical` harder repairs from **1/8 -> 2/8** and `r12-fresh` Python synthesis from **0/16 -> 1/16**.
2. **`orrery-delta-1b`** (`1,019,762,311` total params; `1,011,374,727` active per token; `8,388,608` in host-RAM CPU PKM): Drop-in step-0-lossless 4-pillar architecture in [`orrery/delta_core.py`](../../orrery/delta_core.py) (`AdaptiveMiddleLoop`, `DeltaOutputHead`, `ProductKeyMicroMemory` + `EpisodicVault`, and `MentalCompilerHead`). On sealed benchmarks at `K=1`, **`Orrery-Delta-1B` achieved the top overall score**, matching **2/8** `r11-historical` harder repairs, passing **`1/8`** `r12-fresh` single-edit repair (`compact_sparse_offsets`), and doubling standalone Python synthesis to **`2/16` (`12.5%`)** with **0** JSON leaks.
3. **4-Way Node1 RX 9060 XT Architecture Shootout (`s135m`, 300 steps):** On equal seeds and tokens, **`arm3_adaptive` (Adaptive Middle Loop + 65k CPU PKM)** beat both standard Dense (`1.94501`) and FlexOlmo MoE (`1.95163`) on held-out loss (**1.92544**) and diverging-token accuracy (**22.56%**), while running faster than MoE (`2,245.5` vs `1,884.7 tok/s`) with lower VRAM.
4. **Full Runtime Parity & Branch Unification:** Verified **512/512** greedy token parity between native FP32 PyTorch and `orrery-1b-r12-f16.gguf` (`3d2c94dd...`) with `logit_softcap=30.0`, passed live Sonder HTTP self-upgrading memory verification (`0` JSON leaks vs `4/4` in R11), demonstrated zero-grad `EpisodicVault` live logit steering, and unified all **44** remote repository branches into `main`.

## Reproducing Without Binary Blobs in Git

Consistent with Nathan's repository policy, multi-GB `.safetensors` and `.gguf` weights are kept off GitHub while every training script, frozen curriculum, config manifest, and SHA-256 verification receipt is tracked in [`orrery-round12/`](../../orrery-round12/):

- Detailed benchmark tables & local SHA-256 inventory: [Round 12 Results](../../orrery-round12/RESULTS.md) · [Shootout Summary](../../orrery-round12/evaluation/runs/SHOOTOUT-SUMMARY.json)
- `Orrery-Delta` architecture & tests: [`orrery/delta_core.py`](../../orrery/delta_core.py) · [`orrery/tests/test_delta_core.py`](../../orrery/tests/test_delta_core.py)
- Dual-GPU training & 2B scaling scripts: [`stage2_train.py`](../../orrery-round12/rtx/stage2_train.py) · [`train_delta_1b.py`](../../orrery-round12/delta/train_delta_1b.py) · [`grow_stage2.py`](../../orrery-round12/node1/grow_stage2.py) · [`SCALE-2B-RECEIPT.json`](../../orrery-round12/node1/SCALE-2B-RECEIPT.json)
- Parity & runtime verification: [`audit_parity.py`](../../orrery-round12/runtime/audit_parity.py) · [`live_sonder_test.py`](../../orrery-round12/runtime/live_sonder_test.py) · [`episodic_vault_demo.py`](../../orrery-round12/runtime/episodic_vault_demo.py)
