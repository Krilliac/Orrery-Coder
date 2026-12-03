# Published private prerelease; independently verified

Release: https://github.com/Krilliac/Orrery-Coder/releases/tag/dense-538m-round04-base

Published 2026-12-02T14:52:56Z, release ID 466407863, draft=false, prerelease=true. Repository privacy was rechecked before publication and in the independent final receipt. The tag points exactly to `e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c`. Publication explicitly used `make_latest=false`; latest remains `dense-214m-v1`, and main remains `05c97e289ea0bc2f67ad52534b1249820b186d94`.

All 28 published assets have GitHub-returned SHA256 digests and sizes matching local inputs. The 17 weight chunks reconstruct exactly 2,152,013,608 bytes with SHA256 `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`. Full reconstruction in a separate directory passed; existing-output refusal also passed.

Download all release assets into one new directory, then run `python restore_model.py` from that directory. The script verifies every asset and creates the output exclusively. No experimental adapter is included in this release.

Evidence: `published-receipt.json`, `github-receipt.json`, `remote-verification.json`, `v2-restoration-verification.json`, and `v2-upload-progress.json`. Staging helpers, evidence, local backups, reconstructed model, and this status file were not uploaded.

History: initial upload approval was blocked until the user explicitly authorized this exact private export. The first two-large-chunk upload hit GitHub HTTP 408 and left only the eleven small draft assets. Recovery used seventeen 128 MiB-or-smaller chunks, two bounded upload slots, per-asset remote verification, and no repeated failed strategy. Only the three verified generated metadata files on the unpublished draft were replaced after preserving their previous local copies under `v1/`. Recovery and publication completed before the explicit 15:10 UTC ceiling. No further remote mutations are needed.
