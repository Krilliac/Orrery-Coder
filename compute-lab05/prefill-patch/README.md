# Optional last-position output projection

`logits-to-keep.patch` is a research patch against the canonical model source
from commit `05c97e289ea0bc2f67ad52534b1249820b186d94`. Exact raw and LF-normalized
SHA-256 values are in `manifest.json`. No production checkout was edited.

Direct `forward()` defaults to full-sequence logits. For inference, pass
`logits_to_keep=1` to project only the final position, a positive integer for the
last N positions, or a one-dimensional LongTensor for indexed positions. Zero
retains all positions. Negative scalar values and invalid tensor types/shapes
are rejected. Existing positional arguments retain their ordering.

Use `model.generate(..., logits_to_keep=1)` to opt into the optimization through
ordinary generation and cache preparation. The requested value survives
`prepare_inputs_for_generation` on prefill and decode steps. Labelled calls
retain full logits and the existing loss semantics even when selection is
requested. Chunked CE and MTP still consume the complete hidden sequence.

Seventeen random-small-model CPU tests passed. They compare last-only,
multi-position and explicit index logits, full and chunked CE losses plus
gradients, ordinary/default/opt-in greedy generation with and without cache,
cached multi-token decode, output-head sequence widths, and invalid arguments.
This proves implementation compatibility on those cases. The Node1 timing
comparison uses the same mathematical operation on a separate frozen model;
no hardware measurement was performed with this patch itself.

`work/` is the disposable source copy. `test_logits_to_keep.py` is included in
the unified patch under `orrery/tests/`. `prepare.py` reconstructs the patch and
manifest from the source path in that preparation helper. All generated source
and test files are confined to this research directory.
