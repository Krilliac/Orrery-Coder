"""Private structural audit; no model outputs, behavioral labels or candidate execution."""
import ast
from collections import Counter
import importlib.util
from common import H, read, sha, write

protocol = read(H/"protocol.json")
generator = H.parents[1]/protocol["static_generator"]["path"]
if sha(generator) != protocol["static_generator"]["sha256"]:
    raise ValueError("Generator seal changed")
spec = importlib.util.spec_from_file_location("grammar_only_proposals",generator)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def statements(source):
    return Counter(type(node).__name__ for node in ast.walk(ast.parse(source)) if isinstance(node,ast.stmt))

records = []
for split in ("dev","final"):
    private = {c["id"]:c for c in read(H/split/"private.json")}
    for case in read(H/split/"public.json"):
        if case["kind"] != "repair":
            continue
        reference = private[case["id"]]["reference"]
        expected = ast.dump(ast.parse(reference),include_attributes=False)
        candidates = module.propose(case["source"],k=64)
        edit = module.compact_edit(case["source"],reference)
        records.append({"id":case["id"],"family":case["family"],"split":split,
            "reference_statement_shape_outside_expression_mutation_grammar":statements(case["source"]) != statements(reference),
            "exact_reference_ast_in_examined64":any(ast.dump(ast.parse(c["source"]),include_attributes=False)==expected for c in candidates),
            "examined_candidates":len(candidates),"reference_literal_span_bytes":len(edit["old"].encode())+len(edit["new"].encode()),
            "multiline_literal_repair":max(edit["old"].count('\n'),edit["new"].count('\n'))>=2})
summary = {split:{"repairs":sum(r["split"]==split for r in records),
    "reference_statement_shape_outside":sum(r["split"]==split and r["reference_statement_shape_outside_expression_mutation_grammar"] for r in records),
    "reference_ast_reachable_in_examined64":sum(r["split"]==split and r["exact_reference_ast_in_examined64"] for r in records),
    "compact_spans_at_most80bytes":sum(r["split"]==split and r["reference_literal_span_bytes"]<=80 for r in records),
    "longer_spans_over80bytes":sum(r["split"]==split and r["reference_literal_span_bytes"]>80 for r in records),
    "multiline_literal_repairs":sum(r["split"]==split and r["multiline_literal_repair"] for r in records)} for split in ("dev","final")}
value = {"protocol_sha256":sha(H/"protocol.json"),"generator_sha256":sha(generator),"summary":summary,"records":records,
    "limitation":"Different statement shape proves this exact reference cannot be produced by the frozen expression-only edits; it does not rule out other behaviorally equivalent solutions. Examined64 is a capped source-only set,not a complete solution oracle. No model outcomes used."}
write(H/"grammar-mix.json",value)
print(summary)
