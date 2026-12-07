# v5 source registry

One JSON per source (schema `orrery-v5-source-v1`, see `stream_source.parse_spec`). It extends the import_external
registry convention (`unverified_fields` lists what was not confirmed against the real data) but is a separate
schema because import_external's `Family` / provenance enums do not fit the v5 families.

Licence handling: entries carry either a fixed `licence` (then `licence_url` and `attribution_text` are required)
or a per-row `licence_field`. The adapter only copies the licence string onto each document; it does NOT classify
it. Classification (allow / share_alike_text / quarantine / drop) happens at the gate stage through V5-C's
`licence_v5` policy, which is not on this branch yet. Free-text strings seen so far are listed below so that policy
can map them.

Field names confirmed on real 5-doc samples (2026-12-01 lane V5-A, smallest file of each source):

| source | file | licence field | strings seen |
|---|---|---|---|
| cp_arxiv_papers | arxiv-papers-0007.json.gz | metadata.license | `Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/`, `Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/` |
| cp_doab | doab-0004.json.gz | metadata.license | `Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/` |
| cp_libretexts | libretexts-0000.json.gz | metadata.license | same CC BY 4.0 string |
| cp_pressbooks | pressbooks-0000.json.gz | metadata.license | same CC BY 4.0 string |
| cp_project_gutenberg | project_gutenberg-dolma-0014.json.gz | metadata.license | `Public Domain` |
| cp_stackexchange | stackexchange-dolma-0008.json.gz | metadata.license | `Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/3.0/` |
| cp_wikimedia | wikimedia-0027.json.gz | metadata.license | `Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/` |
| cp_pes2o | peS2o-0090.json.gz | **metadata.oa_license** (url: metadata.oa_url) | `CCBY` |
| cp_peps | peps-dolma-0000.json.gz | metadata.license | `Public Domain` |

All use `text`, `id`; FineWeb's parquet footer (text, id, dump, url, date, file_path, language, language_score,
token_count) was read by HTTP range without downloading the file.

Deliberately NOT registered:
- `common-pile/stackv2_edu` and `common-pile/cccc`: classifier-selected slices (model-filtered), outside the
  `human` provenance class; register them only as `llm_filtered` after a policy decision.
- gated datasets (refused by the adapter).
- `pg19` is registered but disabled (no readable data files on the Hub).
