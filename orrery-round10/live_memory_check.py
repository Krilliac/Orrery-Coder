"""Check deployed GGUF behavior on a new project before and after a source revision."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("portable_orrery_client", HERE/"client/orrery.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
from portable import snapshot, sha


def run(port, model, out):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    scope = "chart-renderer-fixture"
    question = "What is the configured legend width?"
    unknown = "What is the configured legend angle?"
    source = out / "fixture"
    source.mkdir()
    catalog = {"schema": "orrery-local-knowledge-v1", "scope": scope, "sources":[{
        "id": "chart-style", "path": "settings.json", "kind": "json_settings", "trusted": True,
        "revision": "fixture-v1", "facts":[{"id":"width","question":question,"pointer":["width"]}]}], "probes":{}}
    (source/"catalog.json").write_text(json.dumps(catalog), encoding="utf8")
    (source/"settings.json").write_text('{"width":37}', encoding="utf8")
    chat = app.SonderChat(port, model, max_tokens=100)
    results = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        snapshot(source/"catalog.json", scope, root/"bundle")
        state = root / "project"
        app.restore_project(root/"bundle", state, scope)
        for label, query, expected in [("original",question,"37"), ("unknown",unknown,"unknown"),
                                       ("revised",question,"61")]:
            if label == "revised":
                (state/"settings.json").write_text('{"width":61}', encoding="utf8")
            truth = app.lookup(state, query)
            assert (truth["answer"] if truth["ok"] else "unknown") == expected
            for name, fn in (("model", app.ask_model), ("assisted", app.ask_assisted)):
                episode = fn(state, query, chat)
                if name == "model":
                    answer = episode["model_answer"]
                    if truth["ok"]:
                        grounded = any(c["evidence"].get("fact_id") == truth["fact_id"] for c in episode["calls"])
                    else:
                        grounded = any(not c["evidence"]["ok"] for c in episode["calls"])
                else:
                    answer = episode["model_response"]["text"].strip()
                    grounded = False
                results.append({"case":label, "mode":name, "expected":expected, "exact_answer":answer == expected,
                                "correct_after_model_lookup":grounded and answer == expected, "episode":episode})
                (out / "progress.json").write_text(json.dumps(results, indent=2), encoding="utf8")
        assert results[0]["expected"] != results[4]["expected"]
    summary = {"model": model, "identity": chat.identity, "model_directed_exact":sum(r["exact_answer"] for r in results if r["mode"]=="model"),
               "assisted_exact":sum(r["exact_answer"] for r in results if r["mode"]=="assisted"),
               "correct_after_model_lookup":sum(r["correct_after_model_lookup"] for r in results),
               "cases_per_mode":3, "ground_truth_origin":"temporary synthetic project settings", "results":results,
               "evaluation_source_sha256":sha(Path(__file__)), "model_weights_changed":False}
    (out / "RESULT.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return {k:summary[k] for k in ("model","model_directed_exact","assisted_exact","correct_after_model_lookup","cases_per_mode")}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.port,args.model,args.out)))
