# Public eval exports (E5b)

Evals are only used to measure Orrery and to decontaminate against; they are never trained on. `export_public_evals.py` writes
`<root>/<set>/problems.jsonl` (one JSON object per line, sorted keys, UTF-8, LF) and `<root>/manifest.json` from pinned Hugging Face
dataset revisions. `config/public_eval_manifest.json` is a copy of the manifest of the export that was frozen.

```
python -m import_external.export_public_evals --root <dir>      # or set ORRERY_PUBLIC_EVAL_ROOT; run from orrery-zero/factory
```

* Idempotent: an existing export is re-hashed against the manifest (no network); a changed file, an unknown file or a changed pin is an error (`--force` re-exports).
* Only data files are read (parquet, jsonl, json lines, csv). No dataset script is run and nothing from a repo is executed.
* Downloads are staged under `<root>/.staging` and removed; nothing is written outside the root.
* English sets are registered with `lang` `english`: no tree-sitter grammar exists for it, so the token-AST tier ignores them and the 13-gram tier applies.
  Items shorter than 13 words (most ARC, PIQA, WinoGrande items) are not indexable by the 13-gram tier; only longer items (HellaSwag contexts, BoolQ passages, LAMBADA passages) are protected by it.

| set | HF dataset | revision | split | rows | licence (as on the card) | sha256 of problems.jsonl |
|---|---|---|---|---|---|---|
| arc_challenge | allenai/ai2_arc | 210d026faf9955653af8916fad021475a3f00453 | ARC-Challenge test | 1172 | cc-by-sa-4.0 | a00c3127fa2437025957049bb97760ce0e7e974bcf5a918b7621f36ab9c3fed8 |
| arc_easy | allenai/ai2_arc | 210d026faf9955653af8916fad021475a3f00453 | ARC-Easy test | 2376 | cc-by-sa-4.0 | 00feb782af96f8b74a16f63b6cb72246b3ee5c84b74342342302564afad8b846 |
| bfcl | gorilla-llm/Berkeley-Function-Calling-Leaderboard | 61fc0608cfd831fcfbbaa676ebdfef0ed963eeda | v3 question files plus possible_answer files | 8852 | apache-2.0 | f68014ee85e3aba2135469ff14b7b9208b27f04c4b74ebf43caab19f12374efe |
| boolq | google/boolq | 35b264d03638db9f4ce671b711558bf7ff0f80d5 | validation | 3270 | cc-by-sa-3.0 | c81b6520f1a51a8b96de45420b3d1f78184aee00373c77852132b297f2e567ef |
| codecontests | deepmind/code_contests | 802411c3010cb00d1b05bad57ca77365a3c699d6 | validation+test (generated/private tests and incorrect solutions dropped) | 282 | cc-by-4.0 | 1b3c144996345efb4449776aac1a043ef6a5cf7a07ddaf202e01345e3dffca19 |
| cruxeval | cruxeval-org/cruxeval | b96af0450242eb4da433032b90998f25588a5d0f | test | 800 | mit | b0b63fa36c203638e38c21f2884ffe0aba2299de93e79fa315682055f555d6a6 |
| ds1000 | xlangai/DS-1000 | 5971d92ccc491efd513c72e5f80e1e97a07a269b | test | 1000 | cc-by-sa-4.0 | e42722201a308721913d77a33bbb18fe8a9806b7cf91a7ad73c7cd89c23ba989 |
| hellaswag | Rowan/hellaswag | 218ec52e09a7e7462a5400043bb9a69a41d06b76 | validation | 10042 | not stated on the dataset card | 2bc407195a57477b62ad939e34237e467aef1bd0116a5459c58900517845ebd7 |
| humaneval | openai/openai_humaneval | 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544 | test | 164 | mit | e5ea46f61edfa7e3cbd5a86af0fb11e4a8a1048d9b905f2436be8bcdcf66f6d6 |
| humaneval_plus | evalplus/humanevalplus | d32357cf319e50e9c8d8dab5ea876c72b0fd321b | test | 164 | apache-2.0 | bf8d2340c4ab60fc0bb566fd785859f3e6d605d61c12c38a256e2314ce502cc7 |
| lambada | EleutherAI/lambada_openai | 900124bf3b8235c6daf21033af9948b3f07346c4 | test (OpenAI version) | 5153 | mit | 05ae9755847286957976eca1a513750eeb542019e97af8837baa488483398d78 |
| livecodebench | livecodebench/code_generation_lite | 0fe84c3912ea0c4d4a78037083943e8f0c4dd505 | test, releases v1-v6 (private_test_cases dropped: compressed blobs) | 1055 | cc | 3404b525f8ce35b8f652fafc811b60295cba7c11ccac5f5db418853508d79c2c |
| mbpp | google-research-datasets/mbpp | 4bb6404fdc6cacfda99d4ac4205087b89d32030c | full config, all splits (prompt+train+validation+test) | 974 | cc-by-4.0 | 6ebd46002ff05f9416a52b4d8791ef34576f3c7ab21b978548912068dfb6b4b0 |
| mbpp_plus | evalplus/mbppplus | b2d74c91837c3f2a20c1299ae98133cbe7cfa077 | test | 378 | apache-2.0 | 638a1af25846b29d819e396844082fd1d162f37504a8203124263f0f4cf53986 |
| multipl_e | nuprl/MultiPL-E | 28441b6024e71d4a1c1c0f6bf171c935cd5a43f2 | test, every humaneval-<lang> and mbpp-<lang> config | 12667 | mit | 336a29229ace8721755ef79bf23bae2bcb0105102e13178e0ddce9eec7b442e9 |
| nl2sh_alfa | westenfelder/NL2SH-ALFA | a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba | test | 300 | mit | 1ad69fde0be78828b1d379eafe7c16e772b4dea46a07ac1bfb04b1944391b1e4 |
| piqa | ybisk/piqa | 142c51238b3ca2bc61e9a075913871b8b600e8e1 | validation (Hub parquet conversion) | 1838 | unknown | 256cd78377a0090efcbc05662c15821c9b60f98a708bf48115d0d9af80c67313 |
| winogrande | allenai/winogrande | 01e74176c63542e6b0bcb004dcdea22d94fb67b5 | winogrande_xl validation | 1267 | not stated on the dataset card | 8e8671d6097f314f4ddc6c9734e382810926a1e0c3e76664715786d25b4a78d4 |

Notes: `piqa` (ybisk/piqa) only ships a loading script, so its data comes from the Hub's own parquet conversion (`refs/convert/parquet`, pinned by commit); the licence is read from the main-branch card at `card_revision`. `nl2sh_alfa` ships csv only. `codecontests` keeps validation+test with the generated/private tests and incorrect solutions dropped; `livecodebench` drops `private_test_cases`. `mbpp` holds every split (prompt, train, validation, test).

## Skipped (no official Hub source; never replaced by a third-party copy)

* `apps`: official release is the hendrycks/apps archive (not on the Hub); codeparrot/apps is a third-party copy (and a loading-script repo), so it is not substituted
* `intercode`: official source is the princeton-nlp/intercode GitHub repo; no official Hub dataset repo exists (the Hub entries found are third-party)
* `mcp_universe`: official source is the SalesforceAIResearch/MCP-Universe GitHub repo; no official Hub dataset repo exists (the Hub entries found are third-party)
* `nl2bash`: official source is the TellinaTool/nl2bash GitHub repo; jiacheng-ye/nl2bash on the Hub is a third-party loading-script copy
* `shio`: no official source could be identified (no Hub dataset repo of that name; unverifiable), nothing exported
* `tau2`: official source is the sierra-research/tau2-bench GitHub repo; no official Hub dataset repo exists (HuggingFaceH4/tau2-bench-data and similar are third-party copies)

`freeze-evals` fails closed (exit 8) until these six have an export, because they are required keys of the registry.
