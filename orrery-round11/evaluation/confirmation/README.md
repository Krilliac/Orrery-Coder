# Unopened confirmation set

> **Archival note.** The evaluator scripts that used to live here (`evaluate.py`, `audit.py`, `prepare*.py`, `common.py`) were removed because they depended on earlier rounds that are no longer in the tree. They remain in git history up to and including commit `8057802`. This directory keeps the frozen data and result files that the decontamination tooling reads; the commands below are historical.

This separate set is reserved for a single confirmation after a later optimization has been selected. No model has been evaluated on it. It contains six configuration facts in two new synthetic project scopes, two missing settings, two literal Python repair tasks and two working controls. Direct-answer cases are absent from this smaller set.

The reserved function families are `interleave_strings_with_tail` and `transpose_rectangular_rows`. The root received those names before any second optimization. Neither name appears in the first quality round's admitted train/dev function metadata. The setting fields also have zero exact overlap with that round's train/dev field metadata. Common language and Python primitives may recur.

`ORACLE.json` records actual pinned WASI verification of both broken/reference coding pairs and source-lookup checks for every question. `FROZEN.json` binds the fixture bytes. The local `evaluate.py`, `audit.py`, and `common.py` preserve the primary evaluator's scoring, with only root relocation and denominator changes. Its own implementation seal prevents later primary-code edits from changing confirmation scoring.

After independently selecting a checkpoint, load this directory's `evaluate.py` by explicit path and call `evaluate(actor, new_output_directory, identity={...})`. The actor must return actual greedy model text from the full messages. `audit.py OUTPUT_DIRECTORY` can independently replay all source receipts, literal edits and WASI checks. These scores belong to this eight-question/four-code set and should retain those denominators.
