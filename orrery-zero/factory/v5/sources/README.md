# v5 source registry

One JSON per source (schema `orrery-v5-source-v1`, see `stream_source.parse_spec`). Extends the import_external
registry convention: `unverified_fields` lists what was not confirmed against the real data.

Deliberately NOT registered:
- `common-pile/stackv2_edu` and `common-pile/cccc`: classifier-selected slices (model-filtered), outside the
  `human` provenance class; register them only as `llm_filtered` after a policy decision.
- gated datasets (refused by the adapter).
