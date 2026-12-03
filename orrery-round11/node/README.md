# Round11 private RX contribution and full-weight continuation

The chosen compact contribution is `physical01/delta.safetensors`, SHA256 `61415c44674b551069a9231846dc372b18d79bd7015a946e4889f1992fe57f33`. Its merger manifest is `physical01/root-update.json`. It **replaces** the pilot down contribution; never add both down patches. The pilot stays sealed in `pilot01/` with its own `root-update.json`.

## Chosen physical new-capacity update

All20 actual FFNs were widened4096→9216 with the root modulo/fraction recipe. The dense backbone has1,009,856,512 parameters. Only180,224 FP32 factor parameters trained: blocks18/19 down input slice4096:8192 rank8, and gate/up output rows4096:8192 rank4. The zero-initialized gate/up output factors changed to nonzero values, so the new copies learned independent features. The722,168-byte update has12 FP32 tensors with verified geometry.

512 genuine BF16/FP32-master optimizer steps used frozen new R11 examples:512 train rows,22 selection examples,24 group-disjoint confirmation examples and5 separately reserved guard rows from4 working-source families. Selection CE fell.63982→.26912; confirmation CE.70458→.30285 (code3 cases.21041→.16257; QA21 cases.87822→.35214). Guard CE.56655→.28554. Fixed post-freeze greedy target actions stayed0/8 exact for both pilot and candidate; both proposed0 changed edits on the4 working examples. This is a checked capacity/likelihood update, **not demonstrated functional repair improvement**.

Actual optimizer time75.727s;4,367 input tokens/s; peak allocated5.219GB and reserved8.636GB. Worker time160.063s. `physical01/receipt.json`, `guard-actions.json`, `PHYSICAL-PROTOCOL.json`, and `PHYSICAL-PATCH-CHECK.json` retain evidence.

## Full-gradient scaling probe

`fullgrad01.json` records a disposable baseline run matching all224 root checkpoint tensors bit-for-bit. It used the same264 input positions/30 supervised targets as the root probe: FP32 weights/gradients, BF16 autocast with cache disabled, nonreentrant checkpointing and Adafactor lr.00035. All1,009,856,512 parameters had gradient tensors. One warmup took4.334s; three measured updates averaged0.564945s. Peak allocated8,624,751,104 bytes; sampled gate weights changed. No resulting weights were saved. This short fixed-row probe establishes capacity, not generalization. Root RTX total time includes load/first step and is not comparable to this steady-step mean.

## ONE full-weight code continuation

The separate `full-local/` candidate starts from the exact root joint initialization: base45a30f84..., selected qualityA e0d2c200..., and the complete physical01 patch applied once after widening. All224 initial FP32 tensor byte hashes matched the actual joint checkpoint before any gradient update. `continuation-data.json` freezes128 working+128 repair training rows from the approved new counterfactual corpus, all≤1024 tokens, plus18 held-out rows from8 source-disjoint dev families. No dev row entered gradients; one terminal snapshot was predetermined.

It completed256 full-weight Adafactor updates at lr.0002 (eight-step warmup), FP32 parameters/gradients and BF16 computation. Optimizer time271.252s, throughput854.23 input tokens/s; peak allocated8,719,320,064/reserved11,142,168,576 bytes. Held-out working CE improved.0113135→.0000142833, while repair CE **worsened**.164783→.177328. No promotion is implied.

All224 dense learned deltas were exported as FP16: `FP16(trained_FP32 - exact_initial_FP32)`. 1,009,803,380 FP32 entries changed; 1,008,281,915 FP16 entries are nonzero. The21 shards total2,019,737,280 bytes. Maximum absolute delta rounding error is3.69548798e-06. No optimizer state was uploaded.

Local `full-local/manifest.json` (identical to `transfer.json`) SHA256 `329cc7ed2c6b0741074a7cc21afb3095f8a9b6abb4911828144d66ff57e8d3d2` contains component identities,224 initial raw hashes, all shard hashes, tensor statistics and weight map. `TRANSFER-VERIFIED.json` confirms all21 local checksums; `HEADER-AUDIT.json` confirms224 unique F16 tensor names and shapes matching the root joint model, with no duplicate lm_head alias.

Reconstruct Node weights as `joint_init + Node_delta.float()`. The only predeclared mixture is `0.8*main_trained + 0.2*(joint_init+Node_delta)` for root's development evaluation; **do not simply add0.2*Node_delta to the complete main update**. Root owns all semantic evaluation and promotion. This candidate has mixed held-out loss results.

## Scope and final state

Only the approved existing private Node1 Orrery workload and this local folder were written. Fixed jobs used the existing strict-host-key `node1` SSH alias. No repository mirror, public listener, driver, power-cap or service change occurred. Resident538M package and source adapters were checksum-verified. NumPy reconstruction avoided transferring an extra4GB initialization artifact.

Every owned GPU job has exited; both display devices report Code0. The RX has16,943,939,584 of17,095,983,104 bytes free again. `NODE-FINAL-STATE.txt` records the final observation. The chosen physical01 file remains byte-identical after the scaling probe and full continuation. No more optimization or queued work is running.
