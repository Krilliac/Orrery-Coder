# 03. Data pipeline

> Historical research snapshot; see [source and status](README.md#source-and-status).

Scope: how text becomes training tokens in Orrery: the tokenizer build (`orrery/train_lm.py`), corpus reading, the document-disjoint train/validation/tokenizer split, the shard format and manifest, verification, and prep resume (`orrery/data_pipeline.py`). Source: base commit `91a7421f`, read only. Dataset facts marked "measured 2026-11-28" were supplied by the requester from measurement and were not re-measured here; everything else is read from code or computed from code-read values.

Citation form: `orrery/<file>.py:<line>`; "(inferred)" marks conclusions not stated by the code.

## 1. End-to-end flow

```mermaid
flowchart TD
    PQ["FineWeb-Edu parquet files  (--data-files; sorted by file name)"] --> RG["list_parquet_row_groups: (file_index, row_group, rows) from footers"]
    RG --> ORD["row_group_stride_order(groups, seed): golden-ratio stride, deterministic"]
    ORD --> TS["tokenizer sample: whole row groups in stride order until sample_bytes of text"]
    TS --> BPE["ByteLevel BPE training, vocab 32768, 64 specials at ids 0..63"]
    BPE --> TJ["tokenizer.json + tokenizer_build.json  (records row_groups read)"]
    TJ --> SPLIT
    ORD --> SPLIT["prepare_shards: exclude tokenizer row groups; take val row groups next in the same stride order until val_tokens; train = all remaining row groups in file order"]
    SPLIT --> ENC["encode_literal_batch: special-token text in documents stays plain text"]
    ENC --> PACK["pack:  bos + ids + eos  as little-endian uint16"]
    PACK --> W["shard writer: val.bin, then train_000.bin ...  (documents shuffled inside each shard)"]
    W --> MAN["manifest.json rewritten atomically after every finished shard (complete flag)"]
    MAN --> FIN{"source ran out before target?"}
    FIN -- yes --> FZ["--finalize-exhausted: prove exhaustion, complete=true, target = actual"]
    FIN -- no --> VER
    FZ --> VER["verify_manifest: structure + SHA-256 (optionally trusted from sidecar)"]
    VER --> LD["PinnedShardLoader: mmap shards as one stream, pinned ring, exact resume"]
    LD --> TR["train_lm.py step loop"]
```

## 2. Tokenizer

Built by `build_or_load_tokenizer` (`orrery/train_lm.py:772-966`); loaded unchanged if `<tok_dir>/tokenizer.json` exists (legacy check, below).

### 2.1 Algorithm and configuration

| Property | Value | Source |
|---|---|---|
| Model | `tokenizers.models.BPE(unk_token="<unk>")` | `train_lm.py:885` |
| Pre-tokenizer | `ByteLevel(add_prefix_space=False)` | `:886` |
| Decoder | `ByteLevel` | `:887` |
| Trainer | `BpeTrainer(vocab_size, min_frequency=2, special_tokens, initial_alphabet=ByteLevel.alphabet())` | `:888-893` |
| Vocab size | `--vocab-size`, default 32,768 (`DEFAULT_VOCAB_SIZE`) | `:659`, `:1577` |
| Alphabet | all 256 byte symbols forced into the vocabulary so any UTF-8 text round-trips; a trained tokenizer lacking any byte symbol is deleted and an error raised | `:917-920` |
| Post-processor | `TemplateProcessing(single="<bos> $A", pair="<bos> $A $B")`: prepends `<bos>` only (no `<eos>`) when called with special tokens | `:900-905` |
| Wrapper | `PreTrainedTokenizerFast(bos="<bos>", eos="<eos>", pad="<pad>", unk="<unk>", clean_up_tokenization_spaces=False)` | `:909-916` |
| Minimum vocab | `vocab_size >= 64 + 256` else `ValueError` | `:833-836` |

At vocab 32,768 the vocabulary partitions into 64 special tokens, 256 byte symbols, and 32,448 learned entries (computed: 32768 - 64 - 256; assumes the trainer fills the budget, which `vocab_size: len(fast)` in the build record would show).

### 2.2 The 64 special tokens

`build_special_tokens(total=64)` (`train_lm.py:669-674`) returns `["<pad>", "<bos>", "<eos>", "<unk>"]` + `["<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>"]` + `<|reserved_0|> ... <|reserved_53|>`. They are passed as `special_tokens` to the trainer, which places them at the lowest ids in the given order. A CPU test of `build_or_load_tokenizer` on a tiny corpus (vocab 600 requested, 369 produced) confirmed ids 0 through 11 map to the first twelve names in order and `<|reserved_53|>` is id 63, matching `bos_token_id=1`, `eos_token_id=2`, `pad_token_id=0` in `OrreryConfig` and the tokenizer's `unk_token_id=3` (an ad hoc scratch check run by the documenting agent on this repository's code with a toy corpus; the script and its output were not archived, so the numbers are not reproducible from an artefact. The same code path is used at 32,768. The 369-vs-600 shortfall is presumably the toy corpus running out of merges (inferred)).

| Id | Token | Role |
|---|---|---|
| 0 | `<pad>` | padding (also the zero-history id the Engram hash sees at sequence start) |
| 1 | `<bos>` | document start (inserted by the pipeline, not by the encoder) |
| 2 | `<eos>` | document end |
| 3 | `<unk>` | BPE unknown (not expected to occur with the full byte alphabet) |
| 4 | `<\|im_start\|>` | chat marker |
| 5 | `<\|im_end\|>` | chat marker |
| 6 | `<\|system\|>` | chat role |
| 7 | `<\|user\|>` | chat role |
| 8 | `<\|assistant\|>` | chat role |
| 9 | `<\|tool\|>` | chat role |
| 10-63 | `<\|reserved_0\|>` ... `<\|reserved_53\|>` | 54 reserved tokens, untrained at the data level (pretraining text never produces them, see 4.3) |

The constants are `NUM_SPECIAL_TOKENS = 64`, `CORE_SPECIAL_TOKENS`, `CHAT_SPECIAL_TOKENS` (`train_lm.py:664-666`).

### 2.3 Tokenizer training sample

`sample_tokenizer_texts` (`:724-769`) yields non-empty documents until `target_bytes` (default `1 << 30` = 1 GiB, `DEFAULT_TOKENIZER_SAMPLE_BYTES`) of UTF-8 text have been kept; an optional per-document keep probability uses `random.Random(seed)`; with the default `keep_prob = 1.0` every non-empty document is used. Three sources:

1. **Local parquet (`--data-files`)**: row groups in `row_group_stride_order(groups, seed)` order, each read whole through `iter_parquet_row_groups` until the byte target is reached; the last group counts in full even if the target was reached inside it. `tokenizer_build.json` records `sample_layout = "row_groups"`, the `row_groups` read as `[file_index, row_group]` pairs, `rows_read`, `docs_consumed: null`, and `row_group_order` (`seed`, `num_row_groups`, `start`, `step`) (`train_lm.py:938-948`).
2. **`dataset_iter`** or the **Hub stream** (unshuffled): the head of the stream; `docs_consumed` records how many leading documents were read (head-biased).
3. The seed is the training `--seed` (default 1337) (`orrery/train_lm.py:1832`).

`tokenizer_build.json` is written next to `tokenizer.json` (`:922-949`) and is what `prepare_shards` reads to keep the tokenizer's documents out of validation and training.

### 2.4 Legacy tokenizer handling

An existing tokenizer is returned unchanged, but `legacy_tokenizer_problems` (`:704-717`) flags a missing byte symbol or a missing `<bos>` post-processor. A new training run refuses such a tokenizer (`LegacyTokenizerError`) unless `--allow-legacy-tokenizer`; resuming and `--build-tokenizer-only` never refuse (`:1824-1836`).

## 3. Corpus reading

### 3.1 File resolution and row groups

* `resolve_data_files` (`orrery/data_pipeline.py:439-462`): accepts a directory (its `*.parquet`, non-recursive), a glob, a file, or a sequence; resolves to absolute paths, de-duplicates, and sorts by `(file name, full path)` so document order does not depend on directory listing order.
* `describe_data_files` (`:465-475`) records `{name, num_bytes, num_rows}` per file from the parquet footer.
* `list_parquet_row_groups` (`:483-495`) returns `(file_index, row_group_index, num_rows)` for every row group in file then group order, reading footers only.
* Readers load one row group's `text` column at a time (`read_row_group(index, columns=[text_field])`, `:478-480`); null cells become the empty string so row indices stay exact (`:588`, `:624`). Memory is bounded by the largest row group.

### 3.2 Stride order (the row-group "sampling" rule)

`row_group_stride_order(groups, seed)` (`:498-525`) orders the `G` non-empty row groups as `position_i = (start + i * step) mod G` for `i = 0..G-1` where

* `step` is the integer nearest `G / golden_ratio` (`round(G * 0.6180339887498949)`), increased until `gcd(step, G) == 1` so every group is visited exactly once (`:521-523`);
* `start` is the first 8 bytes of `SHA-256(JSON([seed, [[file, group, rows], ...]]))` taken big-endian modulo `G` (`:519-520`).

The order depends only on the seed and the row-group table (file order, groups per file, rows per group), so it is reproducible. With this stride the first `n` groups for any `n` are spread roughly evenly over the whole corpus (docstring); this matters because the number of groups needed for the tokenizer's byte target is only known after reading.

Row-group counts for the measured corpus (14 parquet files) were not provided and are not computed here.

## 4. Document-disjoint splits

### 4.1 Local parquet layout (the mode used for `shards_v1`)

`prepare_shards` (`:1006-1682`) with `data_files` defines three disjoint sets of whole row groups:

| Set | Definition | Source |
|---|---|---|
| Tokenizer | the row groups listed in `tokenizer_build.json["row_groups"]` (when the build record names the same files), plus the row groups holding rows `[0, skip_tokenizer_docs)` when a skip count applies | `:1180-1217` |
| Validation | whole row groups taken in `row_group_stride_order(groups, split_seed)` order, skipping the tokenizer's, until `val_tokens` tokens are written (default `DEFAULT_VAL_TOKENS = 2,097,152`); `split_seed` defaults to the tokenizer build's `sample_seed` (else 1337), so validation continues the stride where the tokenizer sample stopped | `:1220-1223`, `:1469-1506` |
| Train | every row of every remaining row group, in file order | `:1554-1571` |

Because validation takes whole row groups, `val.bin` holds at least `val_tokens` tokens and can exceed it (the code stops after the group that crosses the target; the exact `val.bin` size of `shards_v1` was not provided).

### 4.2 Enforcement of disjointness

Disjointness is checked at three points:

1. **At prep time**: `_row_group_split()` (`:1360-1380`) raises `RuntimeError` (and no manifest is written) if tokenizer and validation groups overlap, if a validation group appears twice, or if any excluded group appears in `train_read_log` (the log of row groups actually read for training). The training iterator is built with `exclude_row_groups = tokenizer | validation` so excluded groups are neither read nor counted (`:1557-1571`).
2. **In the manifest**: `row_group_split` records `tokenizer`, `val`, `excluded_from_train` (the union, sorted), `val_target_tokens`, `disjoint: true`, plus the stride parameters (`seed`, `num_row_groups`, `start`, `step`) (`:1369-1380`). `tokenizer_sample.disjoint_from_val_and_train` is `true` only when the build record names the same source (same file names, byte sizes and row counts in the same order, `_same_document_source`, `:653-687`); it is `null` when disjointness from the tokenizer sample cannot be checked (no record, or a different source).
3. **At every launch/verify**: `verify_manifest` re-checks `split.disjoint is True`, non-empty validation, `tokenizer & val == empty`, `excluded == tokenizer | val`, and consistent counts (`:252-275`).

For a Hub-stream prep (no `--data-files`) the layout is positional and head-biased: stream documents `[0, skip)` are the tokenizer's, `[skip, skip + val_docs)` (default 1,500 documents, `DEFAULT_VAL_DOCS`) are validation, and the rest train; `verify_manifest` requires `skip[0] == 0`, `skip[1] <= val[0] < val[1] <= train[0] < train[1]` (`:276-291`). A tokenizer-skip count smaller than the recorded `docs_consumed` for the same source is refused (`:1206-1211`, `:1243-1248`).

### 4.3 What the guarantee covers

The code enforces disjointness of row groups (documents are never split across groups) and of document index ranges. It does not perform content-level deduplication or near-duplicate detection between the sets (inferred from absence). Special-token text inside documents is encoded as plain text (`encode_literal_batch`, `data_pipeline.py:412-436`: the `tokenizers` backend switch `encode_special_tokens` is enabled for the call and restored afterwards), so the only special ids in a shard are `<bos>` and `<eos>`, which the pipeline inserts itself (`:1608`, `:1487-1490`).

## 5. Shard format

### 5.1 Binary layout

* Files `val.bin` and `train_NNN.bin` (`NNN` zero-padded to three digits: `train_000.bin`, `train_001.bin`, ...) in manifest format 2 (`MANIFEST_FORMAT_VERSION_SHARDED = 2`); a single `train.bin` in the legacy format 1 (`:47-48`, `:1589`).
* Raw little-endian `uint16` token ids with no header: `_pack_to_uint16_bytes` rejects ids outside `[0, 65535]` and writes `astype("<u2")` (`:690-701`). `prepare_shards` additionally refuses a tokenizer with more than 65,536 ids (`:1127-1130`).
* Each non-empty document is `[bos_id] + ids + [eos_id]` (`:1608`); empty documents and documents encoding to nothing are skipped but still counted as raw documents (`:717-746`).
* `num_bytes == 2 * num_tokens` is enforced at verify and load (`:371-375`, `:1765-1768`); the loader requires a non-zero, even byte length.

### 5.2 Shard cutting and shuffling

* With `--shard-tokens N` (CLI default 100,000,000 tokens; 0 selects the legacy single file) each shard takes a contiguous run of documents and closes at the first document boundary at or past `N` tokens (`:1617`). A 100M-token shard is 200,000,000 bytes (computed from 2 bytes per token), consistent with "~200 MB each".
* With `--shuffle-seed S` (CLI default 1337; `-1` keeps stream order) the packed documents of one shard are buffered in memory (2 bytes per token) and permuted with `numpy.random.default_rng([S, shard_index])` before being written (`:1598`, `:1622-1627`). The shuffle window is exactly one shard; shards stay in corpus order.
* A shard's `doc_range` therefore names the contiguous source documents it holds, not the byte order inside it (inferred).

### 5.3 Manifest fields (`_build_manifest`, `:1382-1460`)

| Field | Meaning |
|---|---|
| `format_version` | 1 or 2 |
| `dtype` | `"uint16"` |
| `dataset`, `config`, `split`, `text_field`, `dataset_revision` | source identity (recorded as given for local files) |
| `data_files` | `[{name, num_bytes, num_rows}]` of the parquet inputs |
| `tokenizer_sample` | `docs_consumed`, `same_source`, `disjoint_from_val_and_train`, and for local files `layout`, `row_groups`, `row_groups_source` |
| `tokenizer_dir`, `tokenizer_json_sha256` | tokenizer identity |
| `vocab_size`, `bos/eos/pad/unk_token_id`, `special_token_ids` | token ids |
| `doc_ranges` | `tokenizer_skip`, `val`, `train`; for local files only `train` is a range (`[0, end)` in the "rows of data_files without excluded row groups" index space) and `index_space` is recorded |
| `doc_counts` | `tokenizer_skip`, `val_raw_docs`, `val_nonempty_docs`, `train_raw_docs`, `train_nonempty_docs` |
| `token_counts` | `val`, `train` |
| `target_train_tokens` | requested train tokens (replaced by the actual count when finalized) |
| `shuffle` | `{seed, scope: "within_shard"}` or `null` |
| `shards.val` | `{filename, num_tokens, num_bytes, sha256}` |
| `shards.train_shards` (format 2) / `shards.train` (format 1) | per shard: `filename`, `num_tokens`, `num_bytes`, `sha256`, `doc_range`, `raw_docs`, `nonempty_docs` |
| `shard_tokens`, `complete` (format 2) | shard target and completion flag |
| `row_group_split` (local files) | see 4.2 |
| `finalized` (only after finalization) | `reason: "source_exhausted"`, `original_target`, `finalized_utc`, optional `code_commit` |
| `elapsed_seconds`, `created_utc` | timing |

### 5.4 Write protocol and `complete`

Each shard is written to `<name>.tmp`, flushed and fsynced, and renamed into place; after every finished shard the manifest is rewritten atomically (`_atomic_write_json`: `.tmp`, fsync, `os.replace`) with `complete = (total_written >= train_tokens)` (`:1643-1646`, `:754-767`). The legacy single-file path renames `val.bin` and `train.bin` at the end (`:1662-1666`). An interrupted prep therefore keeps every finished shard and a manifest saying `complete: false`; `verify_manifest` refuses such a manifest unless `--allow-incomplete-data` (`:223-229`). On any exception temporary files are removed (`:1668-1675`).

If the source runs out before `train_tokens`, `prepare_shards` raises `ValueError("Dataset exhausted ...")` (`:1651-1655`) after the per-shard manifest rewrites, leaving `complete: false`. Such a manifest can be converted with `data_pipeline.py --finalize-exhausted --data-files <same files>` (`finalize_exhausted_prep`, `:832-933`), which:

1. refuses a manifest without `complete: false`, without a `row_group_split` (stream preps cannot prove exhaustion), or whose recorded files differ in name/bytes/rows from `--data-files`;
2. verifies every shard's size and full SHA-256 (`verify_manifest(allow_incomplete=True)`);
3. proves exhaustion: shard `doc_range`s run contiguously from 0 to the number of non-excluded source rows and the shards' recorded `raw_docs` sum to the same number (`_prove_parquet_source_exhausted`, `:785-829`);
4. backs up the old manifest as `manifest.pre-finalize.json`, then atomically writes `complete: true`, `target_train_tokens = actual`, and a `finalized` record.

Finalizing changes `manifest.json`'s bytes, so training states that stored the old manifest SHA-256 will not resume until `manifest.pre-finalize.json` is copied back (`:929-932`; see 02_training_system.md section 11.3).

## 6. Verification

`verify_manifest` (`:190-409`) is described in the verification flow in 02_training_system.md section 12. In summary: refuse incomplete manifests, validate the `finalized` record, check split/range disjointness, compare `tokenizer.json`'s SHA-256 with `tokenizer_json_sha256`, check contiguity of shard `doc_range`s, token totals, byte sizes, then SHA-256 every shard (`val.bin` first, then train shards in manifest order) unless the sidecar `.verified_sha256.json` vouches for an unchanged file. Digests are computed with `hashlib.file_digest(f, "sha256")` (`:55-61`). A hash mismatch raises and drops the failing entry from the sidecar.

The `--verify-data` modes are `cached` (default) and `full` (`train_lm.py:1710-1717`). The code has no mode named "strict"; the closest equivalents are `--verify-data full` and `verify_manifest(use_cache=False)` (which never reads or writes the sidecar).

## 7. Prep resume

`prepare_shards(resume=True)` (multi-shard only) calls `_load_resumable_prep` (`:936-1003`):

1. The existing manifest must be format 2 and must equal the new run's settings on `dataset`, `config`, `split`, `text_field`, `tokenizer_json_sha256`, `shard_tokens`, `shuffle`, `dataset_revision` and `data_files`; otherwise `ValueError` with the differing values.
2. `val.bin` must exist with matching size and SHA-256 (it is kept untouched and not regenerated).
3. Train shards are kept from the front while each has the expected name `train_NNN.bin`, at least `shard_tokens` tokens, a `doc_range` that begins exactly where the previous one ended, a matching size and a matching SHA-256. The first shard failing any test, and everything after it, is redone; in particular a trailing short shard (cut at an earlier target) is redone so prep-plus-append yields the same shards as a single pass.
4. For local files the saved `row_group_split` (stride seed/start/step, tokenizer groups, validation target) must equal the requested one and the saved validation groups must be valid and disjoint from the tokenizer's (`:1294-1322`); for streams the saved skip/val ranges must match.
5. Reading restarts from the beginning: a stream is re-read to the resume point; local files skip whole leading row groups using footer row counts (`iter_parquet_documents(skip_rows=...)`, `:540-590`) without reading them.

## 8. Loader

`PinnedShardLoader` (`:1689-2107`) is summarised here for completeness; the training-loop interaction is in 02_training_system.md section 8.

| Aspect | Behaviour |
|---|---|
| Storage | each shard `np.memmap` as `<u2`; shards concatenated logically; cumulative bounds with `bisect` lookup (`:1769-1787`, `:1915-1930`) |
| Partition | `world_size` contiguous balanced slices of the concatenated stream: `base = N // W`, first `N % W` ranks get one extra token (`:1789-1794`) |
| Batch | `batch_size x seq_len` tokens read sequentially into `int64` host buffers; consecutive windows are adjacent in the stream; `y` is `x` |
| Pinned ring | `ring_size = 3` pinned int64 buffers (CUDA), non-blocking H2D copy, one CUDA event per slot synchronised before the slot is reused (`:1845-1867`, `:1972-1999`) |
| Epochs | wrap raises `EpochWrapError` unless `allow_epochs`; later epochs start at `default_rng([epoch_seed, rank, epoch]).integers(0, shard_len)` and read the slice as a ring (`:1886-1913`) |
| State | `state_dict`: cursor, epoch, epoch offset and seed, rank, world size, `shard_sha256` (single shard: its digest; several: SHA-256 of the newline-joined digests), shard count, slice bounds, batch/seq shape, tokens yielded (`:2002-2020`, `:1779-1783`) |
| Restore | refuses a different `shard_sha256` or topology; checks cursor and offset bounds (`:2022-2073`) |
| `set_shape` | changes batch/seq (sequence-length warmup) without moving the cursor and releases the ring (`:1869-1884`) |
| Validation | `load_val_tokens`: first `min(val_tokens, tokens in val.bin)` tokens, whole sequences only, grouped by batch size (`:2163-2192`) |

## 9. Dataset facts (measured 2026-11-28, supplied by the requester)

| Item | Value |
|---|---|
| Corpus | FineWeb-Edu, `sample/10BT` configuration |
| Source files | 14 parquet files |
| Common Crawl dumps represented | 95 |
| Source tokens | 9,972,918,177, summed from the dataset's own `token_count` field (a count under the dataset's tokenizer, not `tok32k_v1`) |
| Tokenizer | `tok32k_v1` (32,768 vocab, 64 specials) |
| Shard set | `shards_v1`: 98 train shards (about 200 MB each) + `val.bin` |
| Manifest | `complete = true`, `target_train_tokens = 9,767,530,710` |
| Verification | full re-hash passed: `verify_manifest(use_cache=False)` over every shard and `val.bin`, `complete=true` (2026-11-28) |

Cross-checks against the code:

* 200 MB per shard equals 100,000,000 tokens x 2 bytes, the CLI default `--shard-tokens`; the supplied figure is consistent with the default but the code cannot confirm which value was used.
* If `shard_tokens = 100,000,000` was used, shards 0-96 each hold at least 100,000,000 tokens (a shard closes at the first document boundary at or past the target, `:1617`), so the 98th shard holds at most `9,767,530,710 - 97 x 100,000,000 = 67,530,710` tokens (computed bound; it is partial). This is consistent with 98 files.
* `9,767,530,710` is not a round number. A normal prep sets `target_train_tokens` to the requested `--train-tokens` (`:1424`); a non-round value with `complete = true` is the form written by `finalize_exhausted_prep` (`target_train_tokens := actual`, `:898-899`), so the manifest was most likely finalized after the parquet source ran out (inferred). If so, `manifest.pre-finalize.json` and a `finalized` block (with `original_target`) should exist; they were not inspected here.
* The two token counts (9,972,918,177 and 9,767,530,710) are in different tokenizations and do not describe the same quantity: the first is the dataset's recorded count over all documents, the second is `tok32k_v1` tokens including one `<bos>` and one `<eos>` per non-empty training document, over the train row groups only (tokenizer and validation row groups removed). The difference is therefore not a loss figure. A per-document overhead of 2 tokens is included in the second number by construction (`:1610`).

## Known limitations / open questions

* **Packed windows cross document boundaries.** The training loop calls `model(input_ids=x, labels=y)` with no `attention_mask` (`train_lm.py:2429`) and the loader serves adjacent stream windows, so attention, DeltaNet state and RoPE positions run across `<eos> <bos>` boundaries with positions restarting only at the window start; the loss also includes predicting `<bos>` after `<eos>` (inferred from the code path; the pipeline provides no per-document masks or position resets).
* **No content-level deduplication** between tokenizer, validation and training row groups; only index/row-group disjointness is enforced. FineWeb-Edu is built from many Common Crawl dumps; cross-dump near-duplicates are not addressed in this code (inferred from absence).
* **Training order follows file order.** Train row groups are read in sorted file-name order and the shuffle window is a single ~100M-token shard, so for a one-epoch run the document order is largely the source order (inferred); the loader's later-epoch random offsets only matter with `--allow-epochs`.
* **Validation size is not exactly 2,097,152 tokens** because whole row groups are added until the target is crossed; the training loop then takes the first `--val-tokens` of it, so the evaluated slice is the head of `val.bin` and, by construction, concentrated in the first validation row group(s) in stride order (inferred).
* **Validation tokenisation shares the training pack format** (`<bos> doc <eos>`), so `val_loss` includes the cost of predicting `<bos>` after `<eos>` and `<eos>` itself.
* **`tokenizer_sample.disjoint_from_val_and_train`** is `null` whenever the tokenizer build record is missing or names a different source; training can still proceed with the disjointness from the tokenizer unverified (manifest records it but training does not gate on it).
* **`verify-data cached`** replaces SHA-256 with a stat identity check for unchanged files; on Windows no ctime is compared (see 02). The loader's recorded shard digest comes from the manifest, not from re-reading bytes.
* **uint16 ceiling.** The format hard-limits vocabularies to 65,536 ids and has no header or version byte in the `.bin` files; layout is described only by the manifest.
* **Memory staging.** Shards are 2 bytes/token on disk but staged as int64 on the host (4x), with per-batch conversion (`np.memmap -> int64 ring`).
* **Prep is single-threaded** (docstring) and re-reads the source from the beginning on resume; for a stream that is a full re-download/re-parse up to the resume point.
* **`--train-tokens` default is 20,000,000** in the prep CLI (`:2243`), far below the corpus; a full-corpus prep requires passing a target larger than the source and finalizing afterwards (inferred from the finalization design).
* **Shard-name width** `train_{idx:03d}.bin` is three digits; the resume check expects the same format (`:986`, `:1589`); more than 1,000 shards would produce four-digit names that sort correctly only lexicographically under the same rule (inferred; not exercised).
* **Special tokens `<|im_start|>` etc. and the 54 reserved ids never occur in pretraining shards**, so they are never model inputs during pretraining; with tied embeddings their rows still receive the softmax gradient that pushes their output logits down on every position (inferred), but no positive signal; chat-format behaviour must come from later training (inferred from `encode_literal_batch`).
* **The tokenizer sample is 1 GiB of text drawn at a fixed stride**, but its composition depends on the row-group table and seed; the number of row groups consumed is recorded in `tokenizer_build.json` (not supplied here).
