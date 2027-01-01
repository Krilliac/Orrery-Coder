# Per-family overfitting control

SFT mixes can include small families that wrap many times while larger families are still improving.
`train_lm.py` can watch each family's held-out `family_val_loss` and act when that loss rises for
several evaluations past its best. The default is off, so existing runs keep the same training,
resume checks, and receipts.

These flags need `--data-families`. Validation still scores the original mix weights, so a live
down-weight or drop does not change `val_loss_contract`.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--family-overfit-patience N` | `0` (off) | Trigger after `N` consecutive evals with that family's val above its best. |
| `--family-overfit-action` | `drop` | `cap` (no further wraps), `downweight`, `drop` (live mix weight 0), or `stop` the run. |
| `--family-overfit-downweight F` | `0.5` | With `downweight`, multiply the live mix weight by `F` in `(0, 1)`. |
| `--family-overfit-min-delta D` | `0` | Ignore moves of size `D` or smaller when updating the best or counting a rise. |
| `--save-best-weights` | off | Keep one weights-only export at `<out>/best_weights`, replaced when the metric improves. Chat/SFT runs persist the serving contract (`eos_token_id` `[5, 2]`, `chat_template` in `tokenizer_config.json`) unless `--no-configure-chat` is set. |
| `--best-checkpoint-metric` | `combined` | `combined` uses headline `val_loss`. `family_weighted` uses a weighted mean of family val losses. |
| `--best-checkpoint-family-weights JSON` | equal | With `family_weighted`, a JSON object of family → positive weight. |

`--help` on `orrery/train_lm.py` repeats these descriptions.

## Per-family wrap cap

A `--data-families` entry may set `"max_wraps": N` (`N >= 0`). That family may start a new epoch at
most `N` times (`0` means one pass). The run needs `--family-exhaustion wrap` or `--allow-epochs`.
When the family finishes its last allowed pass it leaves the training mix. If every family is gone,
the run stops and the receipt records `stopped_by_mix_exhausted`.

## Resume and receipts

Patience counters, live mix weights, wrap caps, and the best-checkpoint record are saved in the
training state. A resume with the same flags continues those counters and skips replaying the
evaluation of the resumed step. Changing the flags or a family's `max_wraps` is refused like any
other `run_config` / `data_order` change.

When control is on, the run receipt and `metrics.jsonl` record `family_overfit` (per-family best,
patience, trigger, live weight, wraps, events). `--save-best-weights` adds `best_checkpoint` with
the metric, value, step, and export path.
