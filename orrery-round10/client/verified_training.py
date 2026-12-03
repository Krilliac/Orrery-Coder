"""Create reviewable supervised examples from current source-verified facts."""
import json
from pathlib import Path
import tempfile

from memory_snapshot import file_hash, publish_new
from orrery.tool_protocol import observation_content, wire


def build_example(library, source_type, fact, policy):
    if not library.validate_record(fact).get("valid"):
        raise ValueError("Fact no longer matches current source evidence")
    question = fact["question"]
    if source_type == "discovery":
        registration = next((item for item in library.registry if item["id"] == fact["source_id"] and item["active"]), None)
        if not registration:
            raise ValueError("Local discovery is no longer active")
        prefix = "probe: " if registration["kind"] == "wasi_probe" else "docs: "
        question = prefix + registration["canonical"]
    receipt = library.lookup({"query": question})
    if not receipt["ok"] or receipt["knowledge"]["fact_id"] != fact["fact_id"]:
        raise ValueError("Current lookup does not reproduce the validated fact")
    messages = [
        {"role":"system", "content":f"{policy} Active project scope: {library.scope}."},
        {"role":"user", "content":question},
        {"role":"assistant", "content":wire({"tool":"docs","args":{"query":question}})},
        {"role":"tool", "content":observation_content(receipt)},
        {"role":"assistant", "content":wire({"tool":"final","args":{"answer":fact["answer"],"confidence":"high","status":"complete"}})},
    ]
    proof = {key: fact[key] for key in (
        "schema", "scope", "status", "approved", "source_id", "source_path", "source_sha256", "source_revision",
        "fact_id", "tag", "question", "answer", "evidence", "evidence_digest",
    )}
    proof["verification"] = {key: fact["verification"][key] for key in (
        "kind","source_verified","passed","engine","program_sha256","assertions_sha256"
    ) if key in fact["verification"]}
    return {"scope": library.scope, "source_type": source_type, "evidence": proof, "messages": messages}


def export_examples(project, discovered, policy, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {"project": 0, "discovery": 0}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "training.jsonl"
        with staged.open("x", encoding="utf8") as output:
            for key, library in (("project",project), ("discovery",discovered)):
                facts = Path(tmp) / f"{key}.jsonl"
                library.export(facts)
                with facts.open(encoding="utf8") as source:
                    for line in source:
                        row = build_example(library, key, json.loads(line), policy)
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                        counts[key] += 1
        publish_new(staged, out)
    return {"scope":project.scope, "examples":counts, "sha256":file_hash(out), "weights_updated":False}


def verify_examples(project, discovered, policy, dataset):
    if dataset.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Dataset exceeds the bounded local training workflow")
    libraries = {"project":project, "discovery":discovered}
    checked = 0
    with dataset.open(encoding="utf8") as source:
        for line in source:
            checked += 1
            if checked > 4096 or len(line) > 65536:
                raise ValueError("Training record boundary exceeded")
            row = json.loads(line)
            if row.get("scope") != project.scope or row.get("source_type") not in libraries:
                raise ValueError("Training scope or store mismatch")
            rebuilt = build_example(libraries[row["source_type"]],row["source_type"],row["evidence"],policy)
            if row != rebuilt:
                raise ValueError("Training conversation differs from the current verified example")
    return {"valid": True, "records_checked":checked, "scope":project.scope, "sha256":file_hash(dataset)}
