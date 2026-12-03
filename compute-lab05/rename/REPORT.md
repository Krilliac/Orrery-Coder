# Identifier-renaming probability experiment

Five alpha-renamed views helped choose between two declared identifiers on one synthetic confirmation set. The full-vocabulary result failed to hold up when declaration positions were balanced. This is a research lead for scope-constrained completion, with no evidence yet for better autonomous coding.

The frozen round04 Orrery checkpoint has 537,997,312 parameters. The experiment loaded it in BF16 on the main RTX 5070 Ti, with native cuDNN attention. Each generated snippet has one independently executable correct identifier completion. References were checked on several inputs, then all 800 reference views were also checked for the same AST after inverse alpha-renaming.

| Condition | Development /80 | Confirmation /80 |
|---|---:|---:|
| Plain full-vocabulary top1 |22|37|
| One fixed alternative-name view |24|35|
| Five-view arithmetic probability mean, full vocabulary |23|45|
| Five-view mean log-probability, full vocabulary |22|34|
| Plain ranking of the two declared names |69|61|
| Five-view arithmetic mean, same two-name ranking |64|71|
| Five-view mean log-probability, same ranking |66|68|

The initial confirmation arithmetic gain was 18 wins and 10 losses in the full-vocabulary comparison, net +8, two-sided exact paired p=0.185. The restricted comparison had 15 wins and 5 losses, net +10, p=0.041. Those unadjusted p-values treat related generated cases as independent and do not correct for multiple method comparisons. Only eight semantic recipes were sampled. Initial target roles favored the first declared parameter 60/80, so the constant first-parameter heuristic scores 60/80. The model’s restricted baseline 61/80 barely exceeds that control.

After spotting this imbalance, a separately declared posthoc control reversed the declaration order on half the cases in each family. Both target positions now occur 40 times, and generated references were independently executed after swapping positional inputs.

| Position-balanced diagnostic /80 | Plain | Five-view arithmetic |
|---|---:|---:|
| Full vocabulary |30|28|
| Same two declared-name choices |54|59|

This later diagnostic is reported separately. It uses the same recipes/names and changes declaration ordering, so it is not a fresh independently selected benchmark. It weakens the initial apparent full-vocabulary benefit.

## Computation and limits

The primary run used 800 short forwards, 14,790 input tokens and 13.27 seconds including probability aggregation, with a 1.04 GiB Torch peak. Summed measured inference times were 3.02 seconds for the original view and 12.60 seconds for all five views, a 4.17× measured increase. Views were evaluated sequentially. The balanced control added 400 forwards in 6.74 seconds. These timings cover short next-token probes and exclude model-loading time.

The first view uses the original names. Each of four further views consistently renames both local identifiers to a fixed seeded alternative pair. Each candidate’s output probability is then mapped back to its parameter role. For the full vocabulary, swapping each original/view identifier token ID defines a bijective output permutation before averaging. For the restricted control, both the baseline and ensemble rank exactly the same two declared candidates. Scope validity is supplied by the task generator.

All eligible identifier spellings encode as one token with their leading space. The 80 development cases use one identifier vocabulary and ordinary four-space indentation. The 80 confirmation cases use a disjoint original-name vocabulary, two-space indentation and a different function name. The transformed view pools can use either vocabulary, and all splits share the same eight recipe families. Method settings were fixed before the confirmation scores. The protocol’s phrase “one-view canonical names” denotes the first fixed seeded alternate-name pair. The single alternate-view control was weaker than five-view arithmetic pooling on confirmation.

Potential followups are a balanced benchmark with unseen semantic families, stronger syntax/copy baselines, view-count ablations, and equal wall-time search comparisons. The observed scoped gain alone does not justify a production decoding change.

## Research context

Semantics-preserving renaming sensitivity is established. ReCode evaluates more than 30 meaning-preserving code transformations, including identifier changes. Face/Off reports substantial lexical dependence even under semantics-preserving renaming. A copy mechanism is also an established model component. Pointer Sentinel Mixture Models combine contextual copying with vocabulary output. Those works motivate the probe, while this tiny mapped-view application to Orrery remains an experiment. This research pass does not establish literature novelty. [ReCode](https://arxiv.org/abs/2212.10264) · [Face/Off](https://arxiv.org/abs/2609.26388) · [Pointer Sentinel](https://arxiv.org/abs/1609.07843)

Artifacts include protocol.json, cases.json, results.jsonl, summary.json, audit.json and the posthoc balanced-protocol/results/summary files. probe.py and balanced.py contain the complete experiment logic. The checkpoint stayed on the main workstation throughout the experiment.
