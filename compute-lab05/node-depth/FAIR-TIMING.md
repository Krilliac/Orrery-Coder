# Corrected output-head timing

The original 2.13x measurement compared a native output projection across all
prefix positions with a final-position projection on the truncated path.
This correction applies the same final-position head to both paths.

`fair_timing.py` uses BF16 output projection and the native
`30 * tanh(logits / 30)` softcap. The baseline runs all 16 blocks through
`model.model`, then projects only its last hidden position. The frozen candidate
stops at block 9 and extrapolates its hidden state with alpha 1 before applying
the same head. Both operate on the same batch of eight, width 115.

Each path receives five warm-up calls. Five blocks of ten calls alternate the
measurement order, with synchronization around each timed block. The median
block means were **22.60 ms** for full depth and **12.79 ms** for truncated depth.
The fair wall-clock speedup is **1.77x**, superseding the original speed claim.

Full-depth last-position projection reproduced all eight native argmax values.
Its maximum BF16 logit difference was 0.0625. Truncated outputs reproduced the
frozen policy's predictions. The original confirmation accuracy remains
16/128 for full depth and 0/128 for the selected truncation policy. The timing
correction therefore leaves the policy rejected.

`fair-timing.json` contains all ten timing blocks and GPU event observations.
Wall-clock timing is primary because this small batch incurs CPU dispatch and
synchronization overhead. After completion, both GPUs reported Code 0 and no
research worker remained. Original receipts were preserved separately.
