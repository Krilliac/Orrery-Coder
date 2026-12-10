# Stage 2 fresh-data sources (2024+)

Owner decision, 2026-12-10 (Nathan, in chat): **"Allow recent code"**. The import gate's blanket date cutoff
(`date_policy.cutoff` 2022-06-01 in every existing source config, 2023-01-01 for tldr, mode `require_provable`) no longer
applies to the Stage 2 fresh-data sources below. The existing sources keep their policy unchanged (their configs were not
edited). Licence policy for the new sources is permissive-only, even where the global policy allows more. See
`DECISIONS.md` for the ledger row.

## What was added

| piece | where | behaviour |
|---|---|---|
| date policy mode `window` | `spec.py` `DatePolicy`, `dates.py` `DateGate` | `{"mode": "window", "not_before": "2024-01-01", "not_after": null, "allow_undated": false}`. The earliest provable date-evidence value decides (an evidence date, not the date the code was written): inside the window passes, before it is quarantined `before_window`, after it `after_window`, undated is quarantined `undated` unless `allow_undated` is true. `not_after` is inclusive of its whole day. `cutoff` is omitted or equal to `not_before` (provenance records read `cutoff`). `require_provable` / `report_only` are unchanged and reject window keys. |
| licence narrowing | `spec.py` `licence_allow`, `licence.py` `RowLicenceGate` | A list drawn from `permissive`, `attribution`, `no_license`; anything else (`copyleft`, `per_file`, `unknown`, ...) is a `SpecError` ("would widen"). Applied after every global check: a row whose id classes or `license_type` label is outside the list is DROPPED `licence_not_allowed`. Permissive-only = `["permissive"]` (no `no_license`, no CC-BY attribution ids, no share-alike). It never relaxes a global drop or quarantine. |
| repo/path blocklist | `spec.py` `decon_blocklist` / `decon_blocklist_file`, `hygiene.py` `PathBlocklistGate`, `config/recent_code_blocklist.json` | Case-insensitive regexes (`{name, regex, scope: repo\|path\|both}`) matched on repo name and file path, applied in gate 2, before the decon gate. Reason `decon_blocklist:<name>`. The run report gets `decon_blocklist_blocked` (count per pattern) and a line in `GATE-REPORT.md`. A blocklist must match the canary probe repo `canary/humaneval-solutions`, and a canary proves it on every run. |
| run identity | `runner.py` | Window, licence list and blocklist enter the run identity only when set, so existing journals/identities are byte-identical. |
| canaries | `canary.py` | Window specs get in-window / before-window evidence; `date_undated` is skipped when `allow_undated`; fixture labels are rewritten when the narrowing would stop them before their target gate; new canaries `licence_not_allowed` and `decon_blocklist_repo`. Unchanged for other specs. |

(The `window` bucket names are `in_window`, `before_window`, `after_window`, `undated`; tags `date:<bucket>`.)

## Sources (config/sources)

* `stack_v3_train_fresh` (adapter `adapters/stack_v3_train.py`): HuggingFaceCode/stack-v3-train, one parquet row per repo with
  nested files, flattened to file rows (repo, path, language, licence, `file_timestamp`). Field names (from the dataset card:
  `repo_path`, `files[].file_path`, ...) are configurable under `adapter`. Each unit's schema is checked against them and a missing
  name raises `SchemaError` listing it; a missing key inside a record also fails loudly, a null `content` becomes
  `missing_field`. 25 Stage 1 languages (via the repo's language mapping in the language gate; `prefilter_languages` skips
  early and counts). Window not_before 2024-01-01, permissive-only, blocklist. The adapter's `stats` (files, dated files, files
  stamped 2024+, unparseable timestamps, skipped languages) is printed to stderr after a run.
* `ultradata_stack_v3_l2_fresh`: the existing UltraData adapter (`file_meta.file_timestamp` is its date evidence, so the window
  works) under its own source name, same dataset, window 2024-01-01, permissive-only, blocklist. Languages stay
  `canonical_minus_markdown` like the base config.
* `official_docs_fresh` (adapter `adapters/docs_repos.py`): local, pinned checkouts of CPython `Doc/`, rust-lang
  book / reference / edition-guide / rust-by-example, next.js `docs/`, kotlin-web-site, golang/website. Permissive-only
  (`licence_allow ["permissive"]`). Excluded: CC-BY-4.0, revisit (TypeScript-Website, react.dev, dotnet/docs, PowerShell-Docs;
  see DECISIONS.md). No MDN, cppreference or Stack Exchange. Checkouts are read from
  `<--input>/<slug>` (or the directory named by `ORRERY_DOCS_CHECKOUTS`); the code never clones. Every pin is the placeholder
  `TODO-PIN` and **refuses to run** until a human pins a 40-hex commit. The run `--revision` must equal the docs manifest
  revision (`python -m import_external docs-revision` prints it: sha1 of the sorted `slug=pin` lines). Per-repo SPDX licences
  are checked against the licence policy; share-alike (CC-BY-SA), GPL-family, MPL, non-commercial and unknown ids raise
  `SourceBlocked` (exit 3). Date evidence is the pinned commit's committer date. The dataset licence token is `docs-per-repo`
  (added to `PER_FILE_TOKENS`).

## What the date window means for Stack v3 (measured)

On shard `part-00000` of HuggingFaceCode/stack-v3-train, in all 14,565 multi-file repositories every file carries the
identical `file_timestamp`: it is the **repository snapshot time**, not a per-file date. The `window` policy therefore
selects repositories whose snapshot / HEAD is 2024-01-01 or later (the current state of maintained repos), **not code that was
written in 2024+**. The card says the crawl ended 2025-08-07, which is the effective end of the window (`not_after` is left
open). The date gate judges an evidence date, nothing more.

Single-shard yield (one shard, 1.23 GB uncompressed text per 399 MB shard, 21,025 repos in 11 row groups; measured by the
coordinator's probe, not by the gate): files in scope and permissive and not vendor = 41 MB; of that, 2024+ = 9 MB. About 94%
of the bytes are `no_license`, which permissive-only drops. Bytes per token with the 32k tokenizer is about 3.82. Extrapolation
to the whole dataset is unverified.

## Repo-level documents

`python -m import_external repo-docs --family <published family dir> --out docs.jsonl [--budget-tokens 4096] [--tokenizer-dir D]`
packs the **kept** file rows of one repo into documents in the existing `repo_4k` family layout, record for record the one
`build_stage2_repo_4k_fim._build_continuation_doc` writes (a test compares them): `{"segments": [...], "meta": {...}}` with an
opener segment `<|repo_name|>` (special id 14, unsupervised), a `"<repo>\n"` segment (unsupervised) and one supervised segment
per file, `--- FILE: <path> ---\n<code>\n` (with a leading `\n` after the first). **There is no `<|file_sep|>`**: id 15 is the
document-start token in training, `--doc-shuffle` splits and shuffles on it and the intra-document attention mask restarts at it,
so a repo document built with it would be cut into separate files. The encoder appends EOS; the budget (default 4096 tokens)
counts opener + EOS, the repo line and every file segment. Code is cleaned like the family builder (CRLF to LF, strip), files are
ordered by (directory, path), 2 to 8 files per document, and a file that cannot fit alone is skipped and counted, never
truncated. Without `--tokenizer-dir` tokens are estimated as `ceil(utf8_bytes/3)` (conservative). It applies no policy of its
own. (The runtime/inference repo prompt, which does use `<|file_sep|>`, is a separate open owner decision; `formats.py` was not
changed.)

## Still to verify

1. Stack v3: dataset-card terms and the `stack-v3-per-file` licence token (owner must accept terms before any download); the
   family/provenance choice. Field names are now taken from the card and the shard schema (see above); the first gate run on the
   shard is recorded in the run report of that run.
2. The yield beyond one shard, per language, and the post-gate yield per language (GATE-REPORT counters, adapter `stats`).
3. Gating: first runs use `--sample-rows`; check `licence_not_allowed`, `before_window`, `undated` and `decon_blocklist` counts and
   the blocklist false-positive rate (`apps` and `euler` are deliberately narrow; `multipl_e`, `codecontests`, `ds1000` are
   anchored).
4. Docs: pins, include globs and per-repo licences against the LICENSE files at each pin; every pinned commit must be dated
   2024-01-01 or later; mix caps: `official_docs_fresh` is `human_curated` and so falls under the 5,000,000-token family cap in
   `config/mix_caps.json` (shared with tldr). `mix_caps.json` was not edited.
5. The canary set of a source without Python (the docs source, tldr) now gets its own date canaries in its first language, so
   its canary set changed (tldr passes).

## Rebuilding the v4 digests and index on this machine (2026-12-10)

No `dedup_sha1.bin` survives anywhere, but `fetch_multilang_corpus` stores `sha1 = dedup_digest(raw_text).hex()` in every
corpus row, and the same 20 bytes were appended to `dedup_sha1.bin`. The split corpus
(`split_ml_v4/<gen>/train/<lang>.jsonl`) keeps that field, so:

```
python -m import_external rebuild-v4-digests --split-dir <split_ml_v4/gen>/train --out <scratch>/dedup_sha1.bin
python -m import_external build-v4-index --v4-raw <split_ml_v4/gen>/train --v4-heldout <gen>/heldout/heldout_clean.jsonl \
    --dedup-file <scratch>/dedup_sha1.bin --out <scratch>/v4idx
```

`--dedup-file` (new) lets the corpus stay read-only: nothing is written under it. The digest count equals the row count (the check
`build_v4_index` enforces): 4,962,051 digests for 4,962,051 train rows. Order across languages differs from the original append
order, which does not matter (the digests are sorted and de-duplicated). **Not fully verified:** recomputing
`dedup_digest(text)` agrees with the stored value for only about half of the sampled rows (119,780 agree, 114,908 do not, among
rows without redaction tokens), so the text of the other rows changed after the digest was taken (cause not established). The
stored values are the original-time digests; the current texts are covered by the k2 (normalised-text) and k3 indexes that
`build_v4_index` derives from the text itself. The heldout side is `heldout_clean.jsonl` (15,178 documents).

## First gate run on one shard (2026-12-10, probe; not a published family)

Shard `part-00000` of stack-v3-train (21,025 repos, 268,932 files, all with a parseable `file_timestamp`, 102,163 stamped 2024+),
source `stack_v3_train_fresh`, real v4 index (rebuilt as above) and an eval freeze of 69 files. Canaries: 60 run, none survived.
(The canary bodies were made tag-unique for this run: with a real v4 index the old generic bodies overlapped held-out lines and
were stopped by `heldout_overlap` instead of the gate under test.) Result: 1,829 files kept (3.35 MB, about 0.88 M tokens at
3.82 bytes/token), 1,791 quarantined `before_window`, 204 `file_licence:licence_unknown_spdx`, 9 `row_licence:licence_unknown`.
First-fail drops by gate: lang_scope 40,243 (outside the 25 languages), path_blocklist 6,496 (leetcode 3,338, codeforces 614,
advent_of_code 535, euler 43, vendor 1,893), exercise 5,969, row_licence 207,501 (`licence_not_allowed`, i.e. `no_license`),
meta_size 184, hygiene 482, file_licence 53, english 119, parse 86, exact_dedup against v4 48 (k1 21, k2 27), heldout_overlap 2,311,
near_dup_v4 17, decon 1,209 (problem_id 987, 13gram 199), placeholder 149; phase B: repo cap 123, near-dup within the import 109,
decon repo 3. Two zero-drop anomalies (fetch_verify_decode, ai_marker) were acknowledged. Kept bytes are dominated by TypeScript
(1.74 MB) and C# (0.63 MB). The held-out line-overlap drop is large because generic short files share many lines with the
held-out set; its threshold (0.20) was not changed. The eval freeze used a stand-in for the one missing required file
(`orrery-zero/eval_cache/mbpp_sanitized_test.jsonl` does not exist anywhere on this machine): MBPP task ids 11 to 510 from
`evalsets/mbpp`, a superset of the sanitized test set; a real freeze needs the real file.

## Known limits of the fresh sources (read before training)

* **Unmarked AI-generated code.** Code dated 2024 or later may contain AI-generated code that carries no marker, and no gate
  detects it. The `ai_marker` gate only sees explicit markers (co-author trailers, generator banners). The owner accepted
  recent code knowing this ("Allow recent code", 2026-12-10).
* **Stand-in eval files.** `freeze-evals --allow-stand-in ID_OR_PATH=REASON` freezes a stand-in file and marks the freeze
  (`stand_in` in the freeze, part of `eval_freeze_sha256`). `run` then refuses unless `--accept-stand-in-freeze` is given; an
  accepted run prints and records `NON-CANONICAL EVAL FREEZE` (GATE-REPORT.json / .md, FAMILY-MANIFEST.json
  `non_canonical_eval_freeze`), and `tokens`, `shards` and `repo-docs` refuse such a family without the same flag. The one stand-in
  used so far is `mbpp_sanitized_test.jsonl` (MBPP ids 11 to 510 from `evalsets/mbpp`, a superset of the sanitized test set).
  Sanitized MBPP rewrites some prompts, so the 13-gram prompt decontamination may miss the sanitized wording; the problem id
  and code checks still cover those tasks. A canonical freeze needs the real file.
* **Repo documents** cost 3 framing tokens each (doc start id 15, the id-14 opener, EOS), checked against the real tok32k
  encoder in `test_repo_document_budget_matches_the_real_encoder_output` (skipped if the tokenizer directory is absent; set
  `ORRERY_TOK32K_DIR`). `prepare_stage2_annealing.row_to_segments` reads only `segments`; the extra `meta` keys (`repo`,
  `paths`, `tokens`) are ignored there.
