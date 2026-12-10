# Stage 2 fresh-data sources (2024+)

Owner decision, 2026-12-10 (Nathan, in chat): **"Allow recent code"**. The import gate's blanket date cutoff
(`date_policy.cutoff` 2022-06-01 in every existing source config, 2023-01-01 for tldr, mode `require_provable`) no longer
applies to the Stage 2 fresh-data sources below. The existing sources keep their policy unchanged (their configs were not
edited). Licence policy for the new sources is permissive-only, even where the global policy allows more. See
`DECISIONS.md` for the ledger row.

## What was added

| piece | where | behaviour |
|---|---|---|
| date policy mode `window` | `spec.py` `DatePolicy`, `dates.py` `DateGate` | `{"mode": "window", "not_before": "2024-01-01", "not_after": null, "allow_undated": false}`. The earliest provable date evidence decides: inside the window passes, before it is quarantined `before_window`, after it `after_window`, undated is quarantined `undated` unless `allow_undated` is true. `not_after` is inclusive of its whole day. `cutoff` is omitted or equal to `not_before` (provenance records read `cutoff`). `require_provable` / `report_only` are unchanged and reject window keys. |
| licence narrowing | `spec.py` `licence_allow`, `licence.py` `RowLicenceGate` | A list drawn from `permissive`, `attribution`, `no_license`; anything else (`copyleft`, `per_file`, `unknown`, ...) is a `SpecError` ("would widen"). Applied after every global check: a row whose id classes or `license_type` label is outside the list is DROPPED `licence_not_allowed`. Permissive-only = `["permissive"]` (no `no_license`, no CC-BY attribution ids, no share-alike). It never relaxes a global drop or quarantine. |
| repo/path blocklist | `spec.py` `decon_blocklist` / `decon_blocklist_file`, `hygiene.py` `PathBlocklistGate`, `config/recent_code_blocklist.json` | Case-insensitive regexes (`{name, regex, scope: repo\|path\|both}`) matched on repo name and file path, applied in gate 2, before the decon gate. Reason `decon_blocklist:<name>`. The run report gets `decon_blocklist_blocked` (count per pattern) and a line in `GATE-REPORT.md`. A blocklist must match the canary probe repo `canary/humaneval-solutions`, and a canary proves it on every run. |
| run identity | `runner.py` | Window, licence list and blocklist enter the run identity only when set, so existing journals/identities are byte-identical. |
| canaries | `canary.py` | Window specs get in-window / before-window evidence; `date_undated` is skipped when `allow_undated`; fixture labels are rewritten when the narrowing would stop them before their target gate; new canaries `licence_not_allowed` and `decon_blocklist_repo`. Unchanged for other specs. |

(The `window` bucket names are `in_window`, `before_window`, `after_window`, `undated`; tags `date:<bucket>`.)

## Sources (config/sources)

* `stack_v3_train_fresh` (adapter `adapters/stack_v3_train.py`): HuggingFaceCode/stack-v3-train, one parquet row per repo with
  nested files, flattened to file rows (repo, path, language, licence, `file_timestamp`). All field names are configurable
  under `adapter` and are **TODO-VERIFY** (defaults mirror UltraData). Each unit's schema is checked against them and a missing
  name raises `SchemaError` listing it; a missing key inside a record also fails loudly, a null `content` becomes
  `missing_field`. 25 Stage 1 languages (via the repo's language mapping in the language gate; `prefilter_languages` skips
  early and counts). Window not_before 2024-01-01, permissive-only, blocklist. The adapter's `stats` (files, dated files, files
  stamped 2024+, unparseable timestamps, skipped languages) is printed to stderr after a run.
* `ultradata_stack_v3_l2_fresh`: the existing UltraData adapter (`file_meta.file_timestamp` is its date evidence, so the window
  works) under its own source name, same dataset, window 2024-01-01, permissive-only, blocklist. Languages stay
  `canonical_minus_markdown` like the base config.
* `official_docs_fresh` (adapter `adapters/docs_repos.py`): local, pinned checkouts of CPython `Doc/`, rust-lang
  book / reference / edition-guide / rust-by-example, TypeScript-Website, react.dev, next.js `docs/`, kotlin-web-site,
  golang/website, dotnet/docs, PowerShell-Docs. No MDN, cppreference or Stack Exchange. Checkouts are read from
  `<--input>/<slug>` (or the directory named by `ORRERY_DOCS_CHECKOUTS`); the code never clones. Every pin is the placeholder
  `TODO-PIN` and **refuses to run** until a human pins a 40-hex commit. The run `--revision` must equal the docs manifest
  revision (`python -m import_external docs-revision` prints it: sha1 of the sorted `slug=pin` lines). Per-repo SPDX licences
  are checked against the licence policy; share-alike (CC-BY-SA), GPL-family, MPL, non-commercial and unknown ids raise
  `SourceBlocked` (exit 3). Date evidence is the pinned commit's committer date. The dataset licence token is `docs-per-repo`
  (added to `PER_FILE_TOKENS`).

## Repo-level documents

`python -m import_external repo-docs --family <published family dir> --out docs.jsonl [--budget-tokens 4096] [--tokenizer-dir D]`
packs the **kept** file rows of one repo into documents of `<|file_sep|>{path}\n{code}` per file
(`orrery.formats.build_repo_context`, the trainer's runtime format; not the `--- FILE: path ---` layout), files sorted by path, at
most the token budget per document (default 4096). Files that exceed the budget alone are skipped and counted, never truncated.
Without `--tokenizer-dir` tokens are estimated as `ceil(utf8_bytes/3)` (conservative). It applies no policy of its own: only rows
that passed every gate as file rows are packed. A repo's files can span languages, so records are first sharded by repo hash.

## Still to verify on the real data (nothing here has seen a real file)

1. Stack v3 field names, nesting, dtypes (see TODO-VERIFY in `stack_v3_train_fresh.json`), the `license_type` /
   `detected_licenses` value vocabulary, and whether `content_id` exists and which hash it is.
2. Dataset-card terms and licence of `HuggingFaceCode/stack-v3-train` (the `stack-v3-per-file` token and `licence_url` were
   not read); dataset terms must be accepted by the owner before any download.
3. What `file_timestamp` really is (commit time, crawl time, last-modified) and how reliable it is. The window gate trusts it as
   a provable bound exactly like the cutoff gate does for UltraData. Note a bound is an upper bound on when the content
   existed: a file first committed in 2015 but re-snapshotted in 2024 would be dated 2024.
4. Share of files dated 2024+ per language (adapter `stats`), share undated, share with unparseable timestamps; and the
   post-gate yield per language (GATE-REPORT counters).
5. Gating: the first real run must be `--sample-rows` first; check the `licence_not_allowed`, `before_window`, `undated` and
   `decon_blocklist` counts for plausibility, and the false-positive rate of the blocklist (`apps` and `euler` patterns are
   deliberately narrow; extend, do not silently shorten).
6. Docs: pins, include globs and per-repo licences against the LICENSE files at each pin; the pinned commit date must be
   2024-01-01 or later; mix caps: `official_docs_fresh` is `human_curated` and so falls under the family cap
   (`max_total_tokens` 5,000,000 in `config/mix_caps.json`, shared with tldr); `stack_v3_train_fresh` is `human_model_selected`
   (family and provenance unverified). `config/mix_caps.json` was not edited.
