# TOKENIZER-V2-MANIFEST.json is stale

`TOKENIZER-V2-MANIFEST.json` in this folder describes `tok32k_code_v2` (`tokenizer_json_sha256` 5d1b9e1d...), not the
tokenizer the current corpus is built on. Verifiers and write-ups must not cite it. The tokenizer behind the ml_v2 and v4
shards is `tok32k_ml_v2` (sha256 `4fd99c54...`), and the freeze below uses its restamp `tok32k_ml_v2r1`.

# Tokenizer freeze record (plan C2-C5-C13 2026-12-06, lane freeze-tok)

## D1 shard invariant (pretraining shards stay plain)

Ids below 40 in `pretrain_shards_ml_v4`, `pretrain_shards_ml_v4r1`, `pretrain_shards_ml_v2r1` and any re-filtered v4 are
only {2 (`<eos>`), 15 (`<|file_sep|>`)}. Structural tool ids (4, 5, 16-19, ...) exist only in mid-train/SFT data, which
carries a loss-mask sidecar and a manifest `kind: midtrain-structured` with an `allowed_special_ids` list.
`factory/restamp_tokenizer.py` enforces this with an `np.bincount` over every train/val `.bin` and refuses a pretraining
set that holds any other id below 40 (or any id at or above the vocab size); it writes `token_histogram.npy` for the
under-trained-token report. A later rename of reserved ids 22-39 is a new restamped tokenizer directory, never a
re-tokenization and never a mutation.

## Single-digit tokenizer arm: NO-GO for this freeze (decision D7)

* v2 already uses the `\p{N}{1,3}` cl100k/llama3 split (`formats.LLAMA3_PRETOKENIZE_REGEX`).
* The research addendum marks digit splitting "untested by either paper" (verdict: partly).
* The arm needs a tokenizer retrain plus a 5.05B-token re-tokenization, blocked on the `_encode_docs` RAM issue.
* The C3-1 probe values alternate digits and words, so recall does not hinge on it.
* Post-freeze signal: the C13-B arithmetic probes.

## Restamp to `tok32k_ml_v2r1` (C5-T0)

Same vocab, merges, pre-tokenizer and 40 specials as `tok32k_ml_v2`; `post_processor: null` (no automatic `<bos>`;
the shards never contain id 1); `tokenizer_config.json` gains `document_format` and `add_bos_token: false`. Shard sets are
restamped into NEW directories (`pretrain_shards_ml_v4r1`, `pretrain_shards_ml_v2r1`) whose `.bin` files are hardlinks
(copies across volumes) of the originals, with a new `manifest.json` and a `restamp.json`
(`orrery-tokenizer-restamp-v1`). The frozen `tok32k_ml_v2`, `pretrain_shards_ml_v4` and `pretrain_shards_ml_v2` are never
modified. Run:

    python orrery-zero/factory/restamp_tokenizer.py --old-tokenizer-dir <tok32k_ml_v2> --new-tokenizer-dir <tok32k_ml_v2r1> \
        --shard-dir <pretrain_shards_ml_v4>=<pretrain_shards_ml_v4r1> \
        --docs-jsonl "<split_ml_v4>/gen-<id>/heldout/*.jsonl"

`--docs-jsonl` takes a file or a glob and may repeat; quote the glob so the script expands it. `restamp.json` records
`sample_source` (`kind` `split` or `synthetic`, the file names and count, and the JSONL/synthetic doc counts), so a run
without `--docs-jsonl` is visible as `synthetic`.

Resume note: `tokenizer_config.json` changes, so `tokenizer_sidecars_sha256` (`train_lm`) changes and checkpoints made on
`tok32k_ml_v2` refuse to resume on v2r1. Runs on v2r1 start fresh; existing v2 checkpoints stay on v2. Cloud staging
compares the manifest and tokenizer sha; v4r1 + v2r1 are consistent, so no cloud edit is needed. Ladder receipts across
the restamp pair only through `restamp_tokenizer.restamp_alias(load_restamp(<shard dir>), data_a, data_b)`, which is True
only when the manifest and tokenizer shas differ exactly as recorded and the train/val sha256 are equal (the ladder hook
in `run_ladder --summarize` is the ladder lane's C5-RA step).

E1 harness: `run_e1_harness.py` encodes with `add_special_tokens=True`, so E1 scores shift once the BOS is gone; v2-era E1
receipts are tagged `tokenizer: v2-bos` and are never compared with v2r1 ones.
