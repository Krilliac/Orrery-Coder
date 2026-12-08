# Public eval exports (E5b)

Evals are only used to measure Orrery and to decontaminate against; they are never trained on. `export_public_evals.py` writes
`<root>/<set>/problems.jsonl` (one JSON object per line, sorted keys, UTF-8, LF) and `<root>/manifest.json` from pinned sources.
`config/public_eval_manifest.json` is a copy of the manifest of the export that was frozen.

**Freeze <-> manifest.** `freeze-evals` and `verify_freeze` check the sha256 of every `evalsets` file against
`config/public_eval_manifest.json`, and that manifest's entry against the `manifest.json` the exporter wrote next to the files.
A hand-edited or truncated file, a set the committed manifest does not know, or a `--force` re-export with different content
therefore fails (exit 8) until `config/public_eval_manifest.json` is replaced by the new root `manifest.json` in the same change
(and the table below updated; a test compares it with the manifest).

```
python -m import_external.export_public_evals --root <dir>      # or set ORRERY_PUBLIC_EVAL_ROOT; run from orrery-zero/factory
```

* Idempotent: an existing export is re-hashed against the manifest (no network); a changed file, an unknown file or a changed pin is an error (`--force` re-exports).
* Two source types. `hub`: a pinned Hugging Face dataset revision (parquet/jsonl/ndjson/json/csv data files only). `archive`: an official GitHub repo pinned to a full commit sha and fetched as the codeload archive, or an official release asset pinned by `archive_sha256` (APPS).
* Archives are tar.gz only (zip support was removed: no shipped spec uses it and its random-access reader cannot be bounded by real bytes). They are read in place, never extracted: a path-traversal, absolute, drive-letter or backslash member name refuses the whole archive; selected members must be regular files (symlinks and hard links refuse); a member name that occurs twice (in `files`, `pairs` and `problem_dirs` modes) or a truncated member refuses the archive. Limits count real bytes: the compressed download (2 GiB), the decompressed stream through a counting reader (declared sizes + 256 MiB), the bytes a pax / GNU long-name header may consume while the next member is located (1 MiB, so a crafted header cannot force a huge allocation), and each selected member (512 MiB); the declared-size total (8 GiB) and member count (500000) are an early guard. Only json/jsonl/ndjson/csv/tsv/txt/yaml/yml data is read (markdown is not); nothing from an archive is executed or imported. Licences are read from the archive's LICENSE file(s) and recorded.
* Downloads follow redirects hop by hop: every hop (not only the final url) must be https on an allowlisted host (codeload.github.com, github.com, people.eecs.berkeley.edu; default port, no query, params or fragment, clean path), and when the pinned url carries a 40-hex commit sha every hop must stay under the same `owner/repo` prefix on GitHub and match that exact sha in its path. An https-to-http hop, an off-allowlist hop, a query/fragment hop, a repo swap or a hop with another sha is refused before it is requested.
* Downloads are staged under `<root>/.staging` and removed; nothing is written outside the root.
* English sets are registered with `lang` `english` and are required keys. The 13-gram tier cannot see items under 13 words, so the gate has an English tier (below).

## English decontamination tier (`DeconSuite`, `english_*` reasons)

Text is normalised to casefolded `\w+` words (lower case, punctuation and whitespace runs removed).
* `english_exact`: a whole item string occurs as a contiguous word span of the document. Item strings: the question / goal / sentence / ctx / text / passage fields, plus context + gold answer for HellaSwag (ctx + gold ending), ARC (question + gold choice), PIQA (goal + gold solution) and WinoGrande (sentence with the gold option filled in). Indexed only when the string has at least 5 words of which at least 3 are not stopwords.
* `english_8gram`: an 8-word window of a question-like field occurs in the document; indexed only when the window has at least 5 non-stopwords (no stopword-only matches) and the window is not in the generic-phrase stoplist.
* Stoplist (`decon.ENGLISH_GENERIC_PHRASES`, applied at index time to the 8-gram tier only; the exact tier is unchanged): a short curated list of phrases that web and code text repeats regardless of any eval, e.g. the pangram "the quick brown fox jumps over the lazy dog", filler text, counting sequences and stock encyclopedia openers. Every 8-word window of a listed phrase is skipped. They were found as the top hits of `v5/english_decon_probe` (its `top_matches`); extend the list only with phrases that are generic on their own, never with eval-specific text.
* Canary seeds `english_exact` (an item under 13 words) and `english_8gram` are taken from the frozen sets and must be dropped by this tier.
* `v5/english_decon_probe.py` measures hits on a capped, strided sample of a training shard (false-positive probe) and reports the most frequent matched windows (`top_matches`).

## Token-AST tier coverage

The tier hashes function bodies (identifiers -> ID, comments dropped, at least 30 tokens) of every non-Python eval record whose language has a tree-sitter grammar (`parsing._TREE_SITTER_MODULES`). Grammars are PyPI wheels pinned in `requirements-data.txt` and installed into the training venv with `uv pip install --python <venv python> --no-deps <pkg>==<version>`; pinned: tree-sitter 0.27.0 (ABI 13-15), tree-sitter-cpp 0.23.4, tree-sitter-pwsh 0.38.1 (existing) plus tree-sitter-javascript 0.25.0, tree-sitter-typescript 0.23.2, tree-sitter-c-sharp 0.24.0, tree-sitter-rust 0.24.2, tree-sitter-go 0.25.0, tree-sitter-java 0.23.5, tree-sitter-bash 0.25.1, tree-sitter-c 0.24.2, tree-sitter-php 0.25.2, tree-sitter-ruby 0.23.1, tree-sitter-lua 0.5.0.
* A record's language is its `language` / `lang` / `programming_language` field, else the registry entry's `lang` (MultiPL-E's `go_test.go`, `cs`, `rb`, `sh`... are aliased).
* CodeContests has no top-level language: each entry of `solutions` is typed by its own `language` code (1 Python 2, 2 C++, 3 Python 3, 4 Java; Python is covered by the base decontaminator).
* Completion-style records (the PowerShell and bash suites) hash `prompt + canonical + stop token` (the function the two fields only form together); MultiPL-E records, which publish no body, hash the closed prompt stub followed by its `tests`.
* Building the suite from a freeze fails (`DeconAstTierError`, exit 8) when a language that is present in the freeze and has a grammar mapping yields zero hashes (grammar missing/not loaded, or no function reaching the floor): the missing package is named. `DeconSuite.token_ast_counts` records the per-language hash counts.

## Shell skeleton tier

tldr pages are matched by command skeleton (`tar -xzf ARG -C ARG`) against `bash`, `command`, `cmd`, `cm`, `shell`, `ground_truth`, `gold` strings of the evals (`cm` is the nl2bash command column). Generic skeletons (`sudo ARG`, `ls ARG`, `rm -rf ARG`, `echo ARG | ARG`) would drop ordinary tldr pages, so only skeletons of at least 3 tokens with at least 2 content tokens (besides `sudo`, `ARG` and pipeline operators) and not in `decon.GENERIC_SHELL_SKELETONS` are indexed. Measured on tldr-pages main (7672 non-destructive English pages): 12.58% dropped with every skeleton indexed, 3.39% without `cm`, 0.68% with `cm` and the specificity rule.

## Exports

| set | source | revision | split | rows | licence | sha256 of problems.jsonl | archive sha256 |
|---|---|---|---|---|---|---|---|
| apps | https://github.com/hendrycks/apps | sha256:6ef8e98ecca10b0159df0da4b524ecc1ca782a3b9473c57fc547ebccbbc2d0ca | test (5000 problems) of the official APPS.tar.gz release; input_output.json (1.1 GB of test I/O numbers) not exported | 5000 | MIT (LICENSE) | 0f26c3791b23dd3207aa419b1289bbced715ea1359447eac6121bb2f0c62a5a8 | 6ef8e98ecca10b0159df0da4b524ecc1ca782a3b9473c57fc547ebccbbc2d0ca |
| arc_challenge | allenai/ai2_arc | 210d026faf9955653af8916fad021475a3f00453 | ARC-Challenge test | 1172 | cc-by-sa-4.0 | a00c3127fa2437025957049bb97760ce0e7e974bcf5a918b7621f36ab9c3fed8 |  |
| arc_easy | allenai/ai2_arc | 210d026faf9955653af8916fad021475a3f00453 | ARC-Easy test | 2376 | cc-by-sa-4.0 | 00feb782af96f8b74a16f63b6cb72246b3ee5c84b74342342302564afad8b846 |  |
| bfcl | gorilla-llm/Berkeley-Function-Calling-Leaderboard | 61fc0608cfd831fcfbbaa676ebdfef0ed963eeda | v3 question files plus possible_answer files | 8852 | apache-2.0 | f68014ee85e3aba2135469ff14b7b9208b27f04c4b74ebf43caab19f12374efe |  |
| boolq | google/boolq | 35b264d03638db9f4ce671b711558bf7ff0f80d5 | validation | 3270 | cc-by-sa-3.0 | c81b6520f1a51a8b96de45420b3d1f78184aee00373c77852132b297f2e567ef |  |
| codecontests | deepmind/code_contests | 802411c3010cb00d1b05bad57ca77365a3c699d6 | validation+test (generated/private tests and incorrect solutions dropped) | 282 | cc-by-4.0 | 1b3c144996345efb4449776aac1a043ef6a5cf7a07ddaf202e01345e3dffca19 |  |
| cruxeval | cruxeval-org/cruxeval | b96af0450242eb4da433032b90998f25588a5d0f | test | 800 | mit | b0b63fa36c203638e38c21f2884ffe0aba2299de93e79fa315682055f555d6a6 |  |
| ds1000 | xlangai/DS-1000 | 5971d92ccc491efd513c72e5f80e1e97a07a269b | test | 1000 | cc-by-sa-4.0 | e42722201a308721913d77a33bbb18fe8a9806b7cf91a7ad73c7cd89c23ba989 |  |
| hellaswag | Rowan/hellaswag | 218ec52e09a7e7462a5400043bb9a69a41d06b76 | validation | 10042 | not stated on the dataset card | 2bc407195a57477b62ad939e34237e467aef1bd0116a5459c58900517845ebd7 |  |
| humaneval | openai/openai_humaneval | 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544 | test | 164 | mit | e5ea46f61edfa7e3cbd5a86af0fb11e4a8a1048d9b905f2436be8bcdcf66f6d6 |  |
| humaneval_plus | evalplus/humanevalplus | d32357cf319e50e9c8d8dab5ea876c72b0fd321b | test | 164 | apache-2.0 | bf8d2340c4ab60fc0bb566fd785859f3e6d605d61c12c38a256e2314ce502cc7 |  |
| intercode | https://github.com/princeton-nlp/intercode | c3e46d827cfc9d4c704ec078f7abf9f41e3191d8 | bash (data/nl2bash) and sql (bird, spider dev, wikisql dev) task files | 1792 | MIT (LICENSE.md) | 48e75ac55a4fcceed1e72b46fff4796a3912f69787f06c0755793ce8ef428aa0 | 60fae74bde2ba079ab6a11bd87d23a5cf780c1fb91386b0d32a0c1535b41431f |
| lambada | EleutherAI/lambada_openai | 900124bf3b8235c6daf21033af9948b3f07346c4 | test (OpenAI version) | 5153 | mit | 05ae9755847286957976eca1a513750eeb542019e97af8837baa488483398d78 |  |
| livecodebench | livecodebench/code_generation_lite | 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 | test, releases v1-v6 (private_test_cases dropped: compressed blobs) | 1055 | cc | 3404b525f8ce35b8f652fafc811b60295cba7c11ccac5f5db418853508d79c2c |  |
| mbpp | google-research-datasets/mbpp | 4bb6404fdc6cacfda99d4ac4205087b89d32030c | full config, all splits (prompt+train+validation+test) | 974 | cc-by-4.0 | 6ebd46002ff05f9416a52b4d8791ef34576f3c7ab21b978548912068dfb6b4b0 |  |
| mbpp_plus | evalplus/mbppplus | b2d74c91837c3f2a20c1299ae98133cbe7cfa077 | test | 378 | apache-2.0 | 638a1af25846b29d819e396844082fd1d162f37504a8203124263f0f4cf53986 |  |
| mcp_universe | https://github.com/SalesforceAIResearch/MCP-Universe | 0df6c42717f2a618d34f5b271efd05be462b9e4d | benchmark task definitions (mcpuniverse/*/*.json, mcpmark/configs/**/*.json) | 359 | Apache-2.0 (LICENSE.txt) | 831c2014449e21467c92532e60ce1c48227cf3d7d813f61cd02a86d543845e5b | c2a1c7c9be210aae3041cc2797a1882267f69951bb5115240f7d368801900f1f |
| multipl_e | nuprl/MultiPL-E | 28441b6024e71d4a1c1c0f6bf171c935cd5a43f2 | test, every humaneval-<lang> and mbpp-<lang> config | 12667 | mit | 336a29229ace8721755ef79bf23bae2bcb0105102e13178e0ddce9eec7b442e9 |  |
| nl2bash | https://github.com/TellinaTool/nl2bash | d6b9f5bdff45621d190134e31ab63b7bf7002190 | data/bash/all.nl + all.cm (the whole corpus; repo GPL-3.0, data directory MIT; eval/decon use only) | 12607 | GPL-3.0 (LICENSE); MIT (data/bash/LICENSE) | 3c14fa4545e16a8cb7228f6e6ac756a53866b9bc33e1340ce77fe943c376ad6a | c44a55db9dc90e924bd54393a9e7cf23bff4483ca7211644f6a476cf76178e89 |
| nl2sh_alfa | westenfelder/NL2SH-ALFA | a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba | test | 300 | mit | 1ad69fde0be78828b1d379eafe7c16e772b4dea46a07ac1bfb04b1944391b1e4 |  |
| piqa | ybisk/piqa | 142c51238b3ca2bc61e9a075913871b8b600e8e1 | validation (Hub parquet conversion) | 1838 | unknown | 256cd78377a0090efcbc05662c15821c9b60f98a708bf48115d0d9af80c67313 |  |
| shio | jragsdale1/ShIO-bash-26.1 | 874dab0b804daaf4334fc56f1062ad52338347d9 | eval config, test split (data/eval/*.ndjson) | 347 | cc-by-4.0 | 9eb10598d39d615741b31c942fea99f95a4ba7a4c98d21ebf979b948cd1fdb85 |  |
| tau2 | https://github.com/sierra-research/tau2-bench | 65e418bb7cea9cbf546811ac9ec96e7f4468e6c4 | task definitions (domains/*/tasks.json; voice, db and result files not read) | 2557 | MIT (LICENSE) | 5bfa2b494105e1b454e7dff8e3c15103d27b29e97eff67b602239f255c9c2f39 | f1310c812afc1116f1ab3b881709db94fbe1bf7ed98dc37cdc8b33da1a90d2c6 |
| winogrande | allenai/winogrande | 01e74176c63542e6b0bcb004dcdea22d94fb67b5 | winogrande_xl validation | 1267 | not stated on the dataset card | 8e8671d6097f314f4ddc6c9734e382810926a1e0c3e76664715786d25b4a78d4 |  |

Notes: `piqa` (ybisk/piqa) only ships a loading script, so its data comes from the Hub's own parquet conversion (`refs/convert/parquet`, pinned by commit); the licence is read from the main-branch card at `card_revision`. `nl2sh_alfa` ships csv only. `codecontests` keeps validation+test with the generated/private tests and incorrect solutions dropped; `livecodebench` drops `private_test_cases`. `mbpp` holds every split. `apps` is the test split of the official APPS.tar.gz without `input_output.json` (1.1 GB of test I/O). `nl2bash` is GPL-3.0 at the repo level (data/bash is MIT): a local copy for decontamination/eval only, never training data. `shio` is the `eval` config of jragsdale1/ShIO-bash-26.1 (test split, 347 rows from user logs); the GCS, UCS and NL2CMD configs are the training configs and are not exported.

## Unavailable evals

A registry entry may carry `"required": false` and a non-empty `"unavailable"` reason, but only for the sets the code lists in `export_public_evals.SKIPPED` (`decon.optional_eval_keys()`): a registry edit alone cannot drop a required set, in `freeze-evals` or in `verify_freeze`. `freeze-evals` then records it under `unavailable` in the freeze (part of the freeze digest, cross-checked against the registry by `verify_freeze`) instead of failing when its file is missing; a file that exists is frozen normally. `cli run` / `cli canary` print every unavailable eval and refuse to run (exit 8) unless `--ack-unavailable` is given. No set is unavailable at present.
