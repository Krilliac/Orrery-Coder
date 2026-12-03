# Independent candidate002 consolidation audit

The actual root-owned RTX trial changed weights,then produced before/after model events. `candidate-002-independent.json` binds the original RESULT and all four episode/guard artifacts by SHA256. This lane parsed actual raw tool JSON,validated all14live source-bound fact rows,and independently replayed all8coding-guard edits through WorkspaceTools and CPython WASI. No new model or GPU calls were made here.

| Metric | Before | After |
|---|---:|---:|
| Exact native final answers |0/8|0/8|
| Model-selected docs calls |0|0|
| Grounded end-to-end answers |0/8|0/8|
| Unseen-fact grounded answers |0/4|0/4|
| Host-scheduled observation-to-answer |0/8|4/8|
| Host-scheduled unseen answers |0/4|0/4|
| Independent functional coding guard |2/4|1/4|

The narrow improvement requires a host-scheduled source observation and occurs on seen facts. It does not demonstrate learned self-directed retrieval or unseen-fact learning. The coding guard regressed,so the independent recommendation is **WITHHELD**. Model choice and primary repair evaluations are unchanged.

Recorded teacher-target NLL increased0.0690184875857085→0.0776424368377775. Those aggregates are cross-bound between guard and RESULT files;token logits were not exported,so NLL was not independently recomputed. The frozen trial allows an NLL increase of0.20;this candidate fails the functional-count condition regardless.

Independent receipt SHA256: `9beb3ce847fa1f6e5282b9acfa1184696e71f78b1b9e2c5989d460974910a7fa`.

Read-only registry/query review found atomic pointer replacement,source freshness/catalog binding,actual docs-only dispatch and a conservative current withhold path. Two hardening findings were sent to the owning lane:derive the resolved adapter path from the candidate path whose hash was checked rather than an independently stored active path;and fail back on structurally invalid JSON registry types. No consolidation files were changed by this lane.

The final local test runner initially lacked a Windows multiprocessing main guard. Its recursive job was interrupted,the runner-only guard was corrected,and the final guarded run passed11/11tests in52.7seconds. The frozen memory implementation hash remained `4f39e53f62559acc4b674e9c46ef4c7510828c9d01acf5b0ab59b356c8efc93a` throughout this correction. `test-verification.json` and `proof-final/verification.json` are the authoritative substrate receipts. Substrate database updates are not themselves weight updates or evidence of model forgetting.
