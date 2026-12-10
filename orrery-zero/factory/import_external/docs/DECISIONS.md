# Data-policy decisions (import gate)

No decisions list existed for the import gate before this file: earlier owner decisions are only referenced from code and
configs (`config/sources/_refused/*.json` "refusal" fields: owner decision 3 copyleft, owner decision 6 model-generated).
Add one row per decision, newest last, with the date and the owner's words.

| date | decision | owner's words | scope | where enforced | status |
|---|---|---|---|---|---|
| 2026-12-10 | The blanket date cutoff (`date_policy.cutoff` 2022-06-01, tldr 2023-01-01, `require_provable`) no longer applies to Stage 2 fresh-data sources; they use a recency window (not_before 2024-01-01). Existing sources keep their policy. New sources are permissive-licence-only. | "Allow recent code" (Nathan, chat) | `stack_v3_train_fresh`, `ultradata_stack_v3_l2_fresh`, `official_docs_fresh` only | `date_policy.mode = window` (`dates.py`), `licence_allow` (`licence.py` `RowLicenceGate`), blocklist (`hygiene.py`), see `stage2_fresh_data.md` | code merged on branch `feat/stage2-fresh-data`; real-data checks open (`stage2_fresh_data.md` "Still to verify") |
| 2026-12-10 | `official_docs_fresh` admits CC-BY-4.0 (attribution class) for typescript-website, react-dev, dotnet-docs and powershell-docs, with attribution notices, alongside the permissive repos (`licence_allow` `["permissive","attribution"]` for that source only). `stack_v3_train_fresh` and `ultradata_stack_v3_l2_fresh` stay permissive-only. | orchestrator's choice, pending owner objection (not an owner quote) | `official_docs_fresh` | `licence_allow` in the source config, `licence.py` `RowLicenceGate` | open until the owner objects |
