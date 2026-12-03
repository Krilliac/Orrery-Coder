# Next-token computation probes

These 256 new trusted synthetic Python probes measure which token a frozen model
selects after a program prefix. They use the released Orrery tokenizer only.
Neither model weights nor predictions were read during construction or sealing.

Use `dev.jsonl` to choose a layer/decode policy and freeze that policy before
opening `confirmation.jsonl`. Each has 128 rows from eight distinct template
families. Operand identifiers use disjoint pools across the splits. Contexts
range from 26–127 tokens including BOS. The categories cover identifiers,
dataflow, arithmetic operators, comparisons/loops, punctuation and constants.

Each JSONL record has `id`, raw Python `prefix`, `input_ids` with BOS, an accepted
`target_token_ids` list, shuffled `candidate_token_ids`, `category`, `template`,
`group`, `context_tokens`, and `proof_ref`. No chat template is applied.
`target_text` includes any required leading space. The tokenizer verifies that
appending it is precisely one token, with no token resegmentation at the boundary.

Score unrestricted vocabulary argmax as the primary measure. Ranking only the
provided candidate IDs is an easier, separate measure. Record both denominators
and policies. Candidate order is seeded and shuffled. Do not use target text,
proof tests, the completion suffix or candidate ordering to alter hidden-layer
choices after confirmation starts.

The trusted generator provides one short independent description, a fixed
completion suffix and several discriminating test cases per probe. `verify.py`
independently executes all 1,248 eligible candidate continuations with a finite
line budget, checking all 256 accepted continuations. This includes monotonic
loop examples whose wrong alternatives would otherwise run forever. All tests
passed. These executions are exclusively trusted generator source, never model
output. `proof.jsonl` contains the verifier inputs; keep it out of the scorer's
model context.

`SEALED.json` binds data, tokenizer, proof and generator hashes. `VERIFIED.json`
binds the independent execution checks. The global majority-token accuracy is
12.5% in either split. Uniform choice among the candidate IDs averages 24.375%.
Rotating accepted-token labels by a fixed 17 rows yields 7.03% and 5.47% target
agreement, a simple negative control independent of model scores.

The 16 examples within each template are correlated name, constant and prefix
position variants. There are eight independent template groups per split, so
report group-level changes and paired results alongside aggregate token counts.
The short comments do not fill a long-context window. The fixed candidate list
is not a proof that every other vocabulary token is semantically wrong under
every arbitrary continuation. A correct one-token choice does not establish
that a model can finish or execute the complete function.

This is a new controlled probe set for testing inference-depth hypotheses. The
task types are established research topics. CodeXGLUE evaluates several distinct
code intelligence tasks; the Codex/HumanEval work measures complete-program
functional correctness and reports variable-binding difficulties. EvalPlus
shows that additional tests can change apparent program rankings. These results
motivate reporting token probes and whole-program execution as distinct evidence.
[CodeXGLUE](https://arxiv.org/abs/2102.04664),
[Codex/HumanEval](https://arxiv.org/abs/2107.03374),
[EvalPlus](https://arxiv.org/abs/2305.01210).

Rebuild with the project CUDA Python interpreter, CUDA hidden if desired.
`build.py` loads only the tokenizer metadata from the configured local model.
Run `verify.py` to independently check the sealed data. Rebuilding after model
scoring creates a new dataset version and must never replace an already-scored
confirmation artifact.
