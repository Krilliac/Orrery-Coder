# Teacher-localized replacement code

This is an auxiliary view of only the frozen `v1-safe` and `v2` supervised training/development files. It introduces no new source problems, tests or teacher solutions. Rows have one user message with the existing task/spec, broken source, actual failing public test receipt and an explicit original line range. The response is raw corrected replacement code, with `target_format="code"`. Admit through trainer `format="verified"`; its existing loader selects non-tool encoding for this field.

The fault location is privileged teacher information. This view trains code replacement conditional on that hint; it does not establish autonomous localization or general coding success. The prompt includes neither the corrected source nor its replacement answer. Already-correct frozen supervised read observations supply the comparison source; full-source UTF8 equality and AST equality are required after assignment at the given line interval.

The smallest sufficient original line/AST-statement window is selected. A deletion with an empty local answer expands to an adjacent line or containing statement so the replacement remains nonempty. Insertion/deletion assignment behavior is checked with nonexecuting structural examples. The actual inherited labels are semantic operator/constant/condition mutations; no new insertion/deletion training coverage is claimed.

Ambiguous/empty windows are excluded. Fifty-eight candidates were skipped because the replacement text was already present in the prompt. All retained rows fit 2,048 tokens; the maximum is 1,502. Original family, identity, provenance and source split are preserved. The independent all-row audit checks original public evidence, exact assignment, split separation, nonempty targets and the frozen native chat-template/target boundary contract.

Only string assignment, AST parsing and tokenization run here. Previously verified final-source labels are inherited; source examples are not executed again. No hidden assertions, evaluator fixtures, GPU or remote worker are used.
