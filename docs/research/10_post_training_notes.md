# 10 — Post-training notes (external work to consider)

> Historical research snapshot; see [source and status](README.md#source-and-status).

Collected ideas for Orrery's post-training phase. Every item must fit the from-scratch policy
(`07_methodology_and_integrity.md` §1): rewards are programmatic (tests, checkers, environment results), never a
judge or teacher model. Nothing here is scheduled or measured.

## 1. Model-driven context management

Source: Devoto et al., *Letting Models Manage Their Own Context: Where We Stand*, arXiv 2611.34147
(NVIDIA, submitted 2026-11-25). Read from the abstract and a summary post; the full paper has not been read.

- **Setup.** Instead of the agent harness compacting history automatically when the window fills, the model gets
  a context API: it chooses which parts of its history to summarise and when, and can retrieve originals.
  Implemented in NVIDIA's open-source agent harness (NOOA); tasks were document research and ML engineering,
  context budgets 8K–512K tokens.
- **Reported results.** Models that use the API well gain accuracy, often with fewer input tokens, mostly at
  tight budgets: one frontier model went from 21 % to 56 % on OfficeQA Pro v2 at a 32K budget; another gained
  with up to 41 % fewer input tokens. Models differ widely in how often, how aggressively and how early they
  compact, and prompt wording shifts that timing.
- **Serving.** Reusing the KV cache of the unchanged suffix after a context edit cut prefill compute by up to
  15 % per request with no measurable accuracy change.
- **Relevance to Orrery.** Not applicable to pre-training at sequence length 1024. For agentic post-training it
  is policy-compatible: the reward is task success in an environment, with no judge model. Candidate design:
  expose the same summarise/retrieve tools during RL on long-horizon tasks with a context budget below the task
  length, and reward completion and token economy. Prerequisites: a context length well above 1024
  (context-extension phase) and an inference path that supports KV-cache edits.
- **Open questions.** Does a model of a few hundred million to a few billion parameters learn useful compaction
  at all, or does it need the capability scale the paper tested? Which information gets lost in compaction
  (task facts vs user preferences) is not stated in the abstract.
