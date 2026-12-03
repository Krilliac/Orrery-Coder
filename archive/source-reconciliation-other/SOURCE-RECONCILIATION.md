# Orrery source reconciliation and archive handoff

The complete bundle is `orrery-source-variants-complete.bundle` (**1,300,924 bytes**, SHA-256 `294300b5c91882c4f7a5df99ef3a059b2fb8fcec373807a52840d63ecb1969be`). It contains **40 source-only refs**, **1,304 original source file entries**, and **438 unique original source blobs**, including all9 exact performance patch files. `ARCHIVE_INDEX-COMPLETE.json` is the local complete mapping (the `sources/index` ref exposes it as `ARCHIVE_INDEX.json`). Fresh independent bare import, `git fsck`, and every indexed path/blob ID/byte length/SHA-256 passed. The unchanged337 unique Python source blobs were AST parsed. No Torch/model/GPU execution or source/publication/network writes occurred.

For an owner who already imported `orrery-source-variants-final.bundle`, the **96,622-byte** `orrery-source-patches-update.bundle` adds the same patch evidence and complete catalog by two fast-forward ref updates; its SHA-256 is `ed60abbf3d3533037a1c206175f606c973721352a97b9f4e87bc883f382bc7c9`. This update path was tested against the earlier fresh-import store. The earlier final bundle remains byte-for-byte unchanged. For a fresh import, use the complete bundle only. `COMPLETE-VALIDATION.json` is the authoritative current receipt.

## What was found and what to integrate

| Material | Exact source / identity | Action |
| --- | --- | --- |
| AG original Orrery baseline | Original `90ae5e169e2489f5923df7ed55c7b3de7d43dd81`; archive `sources/ag-baseline-90ae5e16` | Already an ancestor of the initial coder HEAD `bba57f2d3114e8bdc67470204c61d3f33ccdf540`; foundational AG code is in lineage. Preserve attribution; do not roll back later fixes. |
| Current dirty authoritative AG folder | `C:/Users/Nathan/Desktop/astra_construct0/orrery`; archive `sources/ag-desktop-current`, commit `aabbd10b4d1c6c1799a7b7acae3f814b12ee63d8` | Other reconciliation lane owns runtime comparison. This snapshot preserves exact working source, including files untracked on the active library branch. |
| Independent downstream evaluator | `C:/Users/Nathan/Desktop/astra_wt/orrery-eval`, original `4702004a80be455225456ff26dfe7fa42cb22825`; archive `sources/astra-orrery-eval` | Integrate only evaluator + focused test against current APIs, rather than replacing old trainer/checkpoint files wholesale. At discovery these two files were absent from coder. The independent test file contains19 test functions; this lane did not execute those Torch tests. |
| Claude research record | `C:/Users/Nathan/Desktop/astra_wt/orrery-docs/docs/research`, original branch head `0c0aaecb52b4fdf936be86d63a8c3ffd851ec58b`; archive `sources/claude-orrery-research-docs` |13 authored documentation/figure files preserved; include as historical research, with current technical claims separately verified. |
| Orrery-specific research folder | `C:/Users/Nathan/Desktop/orrery_research`; archive `sources/orrery-research-notes` | All7 authored Markdown files preserved: main report +6 notes. |
| AG predecessor and technical experiments | `C:/Users/Nathan/Desktop/astra_construct0/astra_mcr`; `sources/ag-mcr-orrery-predecessor-current` and `sources/ag-orrery-technical-reports` | Explicitly linked by the AG Orrery report. Preserve this predecessor/history separately from canonical runtime. Technical report and4 linked experiment JSON summaries are present; no performance rerun is claimed. |
| Claude frozen experiment/profile launchers | `C:/Users/Nathan/Desktop/astra_wt/exp_runs` and `profile_runs`; corresponding `sources/claude-*-launchers` |11 experiment and6 profile source scripts preserved; logs and arrays excluded. |
| Rejected performance variants | CUDA/DirectML worktrees and reference-only QKV commit `2bd6e7aa26e7768d1d63d59e55041c667cbb185b` | Preserve sources and selection evidence. DirectML RESULTS rejects all6 candidates at the repeatable5% gate; CUDA batched Muon change was -0.3% and not retained. Pending labels remain where source-to-measurement matching was not independently established. Do not automatically enable archived prototypes. |
| Foundation-03 timed run | `sources/foundation-03-historical-timed-run`, commit `607f641ce601cb185acb865c11e5cf8824f21039` |34 exact recipe/dependency files covering runner/phases, checked data prep, growth/selection, posttrain orchestration, evaluation decision and ordinary generation/CPU-HF/fixture adapter code. Historical post-window snapshot, not a runnable new deadline or proof every superseded recipe executed. |
| Generated HF Python source copies | `sources/historical-generated-python-copies` |2 otherwise-unique Python byte variants preserved. Their generated weights/tokenizer/cache assets were not archived. |

Evaluator source SHA-256: `20c55b3581cadcc6808dbfe8a138d76705ba9d5f3cf16e8ea56adfbb921e580b`.
Focused test SHA-256: `a77f99bcb68d1a2c511279a0881f2c3e7c65519068c12a4c92a4436ab007d008`.
Timed runner SHA-256: `3459704db9da1ed0579295792c24a829b4cd5a9c44cf7b442eceb4bd94c7a581`.
Timed sparse/dense phase SHA-256: `0c672ced57842ecb4fc190e9d935ee38ebb9c7c1a08930610fe96af34fa9cd79`.
All remaining file hashes, original commits/refs, dispositions and source-relative paths are in the archive index.

## Scope and missing-state findings

28 worktrees were registered. The initial comparison found143 distinct source byte variants not identical to the coder working tree; that includes older versions and generated copies, not143 missing features. Source branches are snapshots, not imported unrelated monorepo history. Original AG/Claude attribution is supported by commit messages and exact project/report pointers; per-line agent identity is not independently signed.

No stash or remote refs were present in the inspected source ref registry. `claude/library-baseline` at `5aecb4c5803ba8479accd5e47568cee055dbd3fd` contained no `astra_mcr` namespace; the final catalog records that absence rather than presenting a license-only tree as predecessor code. Detached dirty perf variants and the unregistered QKV branch are preserved.

Two project-referencing Python processes were seen in the read-only process inventory, but no direct module/script binding was established from their wrapper command lines. That limited observation does not identify an active training job. No process was stopped, launched on GPU, or modified for this audit.

Private Claude project memory was used as an exact-linked provenance pointer only; its body and all conversations/auth stores are excluded. Only an authored technical AG report was archived. Dataset/asset payloads were not opened; manifest identities are recorded. Raw prompts/data, weights, caches, private logs and GitHub administration/upload scripts are excluded. Ordinary pre-existing source path literals are retained for exact fidelity, as authorized; absolute source inventory remains local outside the bundle.

## Local import for the integration owner

The following is an inspection/import step, not a push:

```powershell
git fetch <absolute-path-to-final-bundle> 'refs/heads/sources/*:refs/heads/sources/*'
git show sources/index:ARCHIVE_INDEX.json
```

The integration owner retains canonical-runtime and publication ownership. Archive refs document retained/rejected/pending/historical work; importing them does not merge it into main. The source-only bundle has no prerequisite objects and was tested through a fresh bare import. `COMPLETE-VALIDATION.json` records the complete artifact digests and verification result. Private absolute inventories remain in the original `source-reconciliation/other` audit folder and local `local-source-roots.json`; neither is embedded in the bundle.
