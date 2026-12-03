# Parent publication handoff

Run these after the parent independently verifies the final measured report, aggregate summaries and exact base release receipt. The script refuses existing payload/checkout destinations, preserving previous artifacts.

```powershell
python repair-round06/publication/package.py prepare --report repair-round06/REPORT.md --results repair-round06/VERIFIED_SUMMARY.json --results repair-round06/VERIFIED_TIMING.json
python repair-round06/publication/package.py check
python repair-round06/publication/package.py publish
python repair-round06/publication/package.py publish --commit-and-push
```

Replace the report and results arguments with the actual finalized paths; the example summary filenames are descriptive inputs, not existing result claims. Repeated `--results` accepts additional aggregate receipts. A custom `--payload NEW_DIRECTORY` is supported by all modes; publication also supports `--checkout NEW_DIRECTORY`. The first publish command only checks and describes the package. The final explicit flag performs commit/push on the new private experiment branch; no main merge is implemented.

Before `prepare`, update `BASE_AVAILABILITY.json` with the independent `dense-538m-round04-base` release receipt if available. Its current recorded state deliberately distinguishes an inventory completed before publication from a proposed release. The package makes no multi-GB transfer.

`TESTED.json` records successful CPU-only preparation, package verification, exact staged and reopened-file Git hashes under `core.autocrlf=true`, rejection of tampered bytes and a smoke test launching two trusted separate processes. The report is added only at `experiments/repair06/REPORT.md`; no duplicate repository-root report is created. All sealed authored evaluation fixtures are included for post-choice host scoring, and `worker_inputs.py` explicitly excludes them from generation bundles. No GPU inference, remote launch, commit or push was performed by this packaging lane. Local tests use temporary directories under this assigned publication area and clean them afterward.
