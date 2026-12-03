"""Supplement existing frozen scores with coverage and prespecified ambiguity diagnostics."""
import argparse
from common import H, read, sha, write

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir",required=True,type=__import__('pathlib').Path)
    parser.add_argument("--out",required=True,type=__import__('pathlib').Path)
    parser.add_argument("--score-seconds",type=float,help="Measured ranker scoring overhead from its independent receipt")
    args = parser.parse_args()
    value = read(args.score_dir/"summary.json")
    rows = value["private_results"]
    grammar = {r["id"]:r for r in read(H/"grammar-mix.json")["records"]}
    output = {}
    for name in sorted({r["pool"] for r in rows}):
        group = [r for r in rows if r["pool"]==name and r["kind"]=="repair"]
        ambiguous = [r for r in group if r["ambiguous_public_passing"]]
        learned = all("ranked_first" in r["methods"] for r in group)
        measurable = value["split"]=="final" and len(ambiguous)>=6 and learned
        structural = [r for r in group if grammar[r["task_id"]]["reference_statement_shape_outside_expression_mutation_grammar"]]
        output[name] = {"repairs":len(group),"oracle_solved":sum(r["oracle"] for r in group),
            "unsolved_task_ids":[r["task_id"] for r in group if not r["oracle"]],
            "structural_reference_outside_grammar":len(structural),"structural_cases_oracle_solved":sum(r["oracle"] for r in structural),
            "ambiguous_public_passing_tasks":len(ambiguous),
            "ranker_ambiguity_status":"measured" if measurable else "ranker_scores_not_supplied" if not learned else "insufficient_final_denominator",
            "ambiguous_methods":{method:{"passes":sum(r["methods"][method] for r in ambiguous),"denominator":len(ambiguous)} for method in ambiguous[0]["methods"]} if measurable else None}
    result = {"split":value["split"],"label":value["label"],"ranker_label":value["ranker_label"],"pools":output,
        "scoring_overhead_seconds":args.score_seconds,"scores_summary_sha256":sha(args.score_dir/"summary.json"),
        "source_pool_sha256":value["pool_sha256"],"score_scope":"Primaryneural4/static4/combined4 plus named static12 diagnostic; no new model selection or hidden evaluation.",
        "limitation":"Unsolved means no frozen candidate passed these behavioral tests. Structural counts concern exact reference reachability,not proof of absence of every equivalent solution."}
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite analysis")
    write(args.out,result)
    print({"complete":True,"output":str(args.out),"ranker_label":value["ranker_label"]})

if __name__=="__main__":
    main()
