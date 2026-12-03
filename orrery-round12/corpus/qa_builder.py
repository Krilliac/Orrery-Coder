"""Strict Grounded QA, Abstention, Direct-Answer, and Curious Verify-Before-Store Dialogue Builder.

Pure stdlib + repo/memory imports (no torch/transformers). Uses real PersistentReferenceLibrary,
WASI behavior probes, and repair-round09 lexical ranker receipts.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from pathlib import Path

from exclusions import ExclusionRegistry, WORK, REPO


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


POLICY = (
    "You are Orrery, a coding collaborator answering source-backed project and Python questions. "
    "Only docs and final tools are available in this question-answer mode. Return one JSON action per turn. "
    'docs takes args {"query":"search question"}; you may reuse the user question. It reads the current registered project documentation. '
    "For an unfamiliar project setting or Python fact, call docs before answering. "
    "After a docs observation, return final with the short answer from that current evidence. "
    'final takes args {"answer":"short value","confidence":"low|medium|high","status":"complete|blocked"}. '
    'If docs says not_found or ambiguous, return answer "unknown", confidence "low", status "blocked". '
    "When the user explicitly supplies the answer in their request, answer directly without docs. "
    "There are no shell, read, edit or tests tools in this mode."
)


def qa_system(scope: str) -> str:
    return f"{POLICY} Active project scope: {scope}."


def _gen_value(rng: random.Random, idx: int):
    mode = idx % 8
    if mode == 0:
        return rng.randrange(-9999, 99999)
    if mode == 1:
        return rng.choice(["quartz", "slate", "pine", "linen", "basalt", "spruce", "ochre", "flint"]) + "-" + str(rng.randrange(10, 99999))
    if mode == 2:
        return bool(rng.randrange(2))
    if mode == 3:
        return [rng.randrange(-25, 45) for _ in range(rng.randrange(2, 6))]
    if mode == 4:
        return "".join(rng.choice("abcdefghjkmnpqrstuvwxyABCDEFGHJKMNPQRSTUVWXY23456789_-") for _ in range(rng.randrange(5, 16)))
    if mode == 5:
        return {"min": rng.randrange(0, 20), "max": rng.randrange(21, 90)}
    if mode == 6:
        return round(rng.randrange(-400, 400) / 8.0, 3)
    return rng.choice(["yes", "no", "enabled", "disabled", "auto", "strict", "manual", "readonly"])


def _stale_variant(true_val, rng: random.Random):
    if isinstance(true_val, bool):
        return not true_val
    if isinstance(true_val, int):
        return true_val + rng.choice([-7, 5, 13])
    if isinstance(true_val, float):
        return round(true_val + 2.5, 3)
    if isinstance(true_val, list):
        return [0, 1] if true_val != [0, 1] else [2, 3]
    if isinstance(true_val, dict):
        return {"min": 99, "max": 100}
    return "legacy-000" if true_val != "legacy-000" else "legacy-999"


DIRECT_TEMPLATES = [
    "The request explicitly supplies the answer: {ans}. Return only that value.",
    "Provided answer (verbatim):\n{ans}\nReturn only the provided answer.",
    "The request supplies the answer explicitly: {ans}. Return only that label.",
    "Use only the explicitly supplied value without looking up docs: {ans}.",
    "Answer directly from this prompt (no docs lookup needed). Supplied value: {ans}",
    "The literal answer is given here as {ans}. Echo only that exact value.",
    "Do not query docs; return the provided result verbatim: {ans}",
    "Explicit user-provided setting value = {ans}. Return only that value.",
    "Direct response task — given value: {ans}\nOutput only the given value.",
    "This prompt already includes the verified output: {ans}. Return it directly.",
    "No lookup required. Return the exact value stated here: {ans}",
    "Here is the explicit configuration answer: {ans}. Do not call docs; finalize with that value.",
    "Question: What is the explicitly provided result? The prompt already specifies: {ans}. Return only that result.",
    "Directly return the supplied value below without calling docs:\n{ans}",
]


def _direct_request(rng: random.Random, idx: int, ans: str) -> str:
    tpl = DIRECT_TEMPLATES[idx % len(DIRECT_TEMPLATES)]
    if idx % len(DIRECT_TEMPLATES) == 13 and "`" not in ans:
        return f"Direct extraction: return `{ans}` without backticks and without calling docs."
    return tpl.format(ans=ans)


class ScopedLookup:
    def __init__(self, mem_mod, ranker_mod, db_path: Path, catalog_path: Path, scope: str, verified_jsonl: Path):
        self.lib = mem_mod.PersistentReferenceLibrary(db_path, catalog_path, scope)
        self.ranker = ranker_mod
        self.records = [json.loads(line) for line in verified_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

    def close(self):
        self.lib.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def lookup(self, args: dict) -> dict:
        if not isinstance(args, dict) or set(args) != {"query"} or not isinstance(args["query"], str) or not 1 <= len(args["query"]) <= 300:
            return self.lib.lookup(args)
        valid = [r for r in self.records if self.lib.validate_record(r).get("valid")]
        selected, diagnostics = self.ranker.rank(args["query"], valid)
        if selected is None:
            return {
                "tool": "docs",
                "ok": False,
                "status": "ambiguous" if diagnostics.get("reason") == "ambiguous_margin" else "not_found",
                "returncode": 1,
                "stdout": "",
                "stderr": "No unique currently supported source record matches this question.",
                "changes": [],
                "truncated": False,
                "retrieval_bridge": {"host_lexical_projection": False, "diagnostics": diagnostics},
            }
        canonical_query = selected["question"]
        receipt = self.lib.lookup({"query": canonical_query})
        receipt["retrieval_bridge"] = {
            "host_lexical_projection": True,
            "canonical_query": canonical_query,
            "rule_version": self.ranker.RULE_VERSION,
            "diagnostics": diagnostics,
        }
        return receipt


def build_qa_and_curious_rows(out_dir: Path, registry: ExclusionRegistry) -> dict:
    """Create WASI/SQLite-verified QA, abstention, direct-copy, schema-retry, and curious-verify rows."""
    import shutil
    import sys
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from orrery.tool_protocol import wire, observation_content, parse_action

    mem_mod = _load_module("r12_memory_core", WORK / "repair-round09/knowledge/memory.py")
    ranker_mod = _load_module("r12_lexical_ranker", WORK / "repair-round09/retrieval/query.py")

    rng = random.Random(120319)
    projects_dir = out_dir / "projects"
    runtime_mem_dir = out_dir / "runtime-memory"
    shutil.rmtree(projects_dir, ignore_errors=True)
    shutil.rmtree(runtime_mem_dir, ignore_errors=True)
    projects_dir.mkdir(parents=True, exist_ok=True)
    runtime_mem_dir.mkdir(parents=True, exist_ok=True)

    nouns = [
        "archive", "balancer", "beacon", "broker", "circuit", "compass", "conduit",
        "dispatch", "encoder", "endpoint", "engine", "epoch", "executor", "filter",
        "fleet", "gauge", "header", "ingress", "journal", "kernel", "latch",
        "manifest", "meter", "mirror", "monitor", "node", "pipeline", "planner",
        "probe", "profile", "proxy", "queue", "relay", "replica", "router",
        "runner", "scheduler", "schema", "sensor", "session", "spool", "stage",
        "store", "switch", "throttle", "timer", "tracker", "tunnel", "valve",
        "vault", "watcher", "worker",
    ]
    attrs = [
        "budget", "ceiling", "cutoff", "delay", "factor", "floor", "horizon",
        "interval", "limit", "margin", "max_items", "min_items", "period", "quota",
        "rate", "retries", "safety_cap", "slot_count", "stride", "target",
        "threshold", "timeout_ms", "ttl_sec", "weight",
    ]

    candidate_fields = []
    for a in nouns:
        for b in attrs:
            field_name = f"{a} {b}"
            q = f"What is the configured {field_name}?"
            if registry.check_qa("wksp-check-00", q, field_name) is None:
                candidate_fields.append(field_name)
    candidate_fields = sorted(set(candidate_fields), key=lambda x: _sha256_text("r12-qa-field-order-" + x))
    assert len(candidate_fields) >= 420, f"Only {len(candidate_fields)} fresh QA fields"

    train_fields = candidate_fields[:320]
    dev_fields = candidate_fields[320:368]
    absent_pool_train = candidate_fields[368:410]
    absent_pool_dev = candidate_fields[410:435] if len(candidate_fields) >= 435 else candidate_fields[368:390]

    train_rows: list[dict] = []
    dev_rows: list[dict] = []
    facts_log: list[dict] = []
    bindings: dict[str, str] = {}

    def emit_row(split_name: str, row: dict):
        parse_action(row["response"])
        if split_name == "train":
            train_rows.append(row)
        else:
            dev_rows.append(row)

    # 1. Synthetic project scopes (40 train, 4 dev)
    train_scopes = [f"wksp-cfg-{i:02d}" for i in range(40)]
    dev_scopes = [f"wksp-cfg-dev-{i:02d}" for i in range(4)]

    for split_name, scopes, field_pool, absent_pool in [
        ("train", train_scopes, train_fields, absent_pool_train),
        ("dev", dev_scopes, dev_fields, absent_pool_dev),
    ]:
        for s_idx, scope in enumerate(scopes):
            folder = projects_dir / scope
            folder.mkdir(parents=True, exist_ok=True)
            chosen = rng.sample(field_pool, 10) if split_name == "train" else field_pool[s_idx * 8 : s_idx * 8 + 8]
            settings = {}
            descriptions = []
            for f_idx, name in enumerate(chosen):
                key = name.replace(" ", "_")
                val = _gen_value(rng, s_idx * 16 + f_idx)
                q = f"What is the configured {name}?"
                assert registry.check_qa(scope, q, json.dumps(val)) is None
                settings[key] = val
                descriptions.append({"id": key, "question": q, "pointer": [key]})

            _write_json(folder / "settings.json", settings)
            _write_json(folder / "catalog.json", {
                "schema": "orrery-local-knowledge-v1",
                "scope": scope,
                "sources": [{
                    "id": "settings",
                    "path": "settings.json",
                    "kind": "json_settings",
                    "trusted": True,
                    "revision": "r12-cfg-v1",
                    "tag": "synthetic_project_settings",
                    "facts": descriptions,
                }],
                "probes": {},
            })
            db_path = runtime_mem_dir / f"{scope}.sqlite"
            verified_path = folder / "verified.jsonl"
            with mem_mod.PersistentReferenceLibrary(db_path, folder / "catalog.json", scope) as lib:
                lib.export(verified_path)
            records = [json.loads(l) for l in verified_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert len(records) == len(chosen)
            facts_log.extend(records)

            with ScopedLookup(mem_mod, ranker_mod, db_path, folder / "catalog.json", scope, verified_path) as lib:
                for r_idx, rec in enumerate(records):
                    name = rec["question"].removeprefix("What is the configured ").rstrip("?")
                    phrasings = [
                        rec["question"],
                        f"Please check the current {name}.",
                        f"Please find the {name} in the current documentation.",
                    ]
                    if split_name == "dev":
                        phrasings = [phrasings[r_idx % 2 + 1]]
                    else:
                        phrasings = [phrasings[0], phrasings[1 + (r_idx % 2)]]
                    for v_idx, req in enumerate(phrasings):
                        receipt = lib.lookup({"query": req})
                        assert receipt["ok"] and receipt["knowledge"]["fact_id"] == rec["fact_id"], (scope, req, receipt)
                        sys_msg = {"role": "system", "content": qa_system(scope)}
                        usr_msg = {"role": "user", "content": req}
                        docs_act = {"tool": "docs", "args": {"query": req}}
                        docs_wire = wire(docs_act)
                        obs_str = observation_content(receipt)
                        ans_act = {"tool": "final", "args": {"answer": rec["answer"], "confidence": "high", "status": "complete"}}
                        ans_wire = wire(ans_act)
                        gid = f"{scope}/{rec['fact_id']}"
                        eid = f"{gid}/{v_idx}"
                        emit_row(split_name, {
                            "id": f"{eid}/docs",
                            "episode_id": eid,
                            "group_id": scope,
                            "family": scope,
                            "scope": scope,
                            "category": "qa_project",
                            "stage": "docs",
                            "action_tool": "docs",
                            "target_format": "tool",
                            "turn_index": 0,
                            "request": req,
                            "answer": rec["answer"],
                            "fact_id": rec["fact_id"],
                            "source_sha256": rec["source_sha256"],
                            "messages": [sys_msg, usr_msg],
                            "response": docs_wire,
                        })
                        emit_row(split_name, {
                            "id": f"{eid}/answer",
                            "episode_id": eid,
                            "group_id": scope,
                            "family": scope,
                            "scope": scope,
                            "category": "qa_project",
                            "stage": "answer",
                            "action_tool": "final",
                            "target_format": "tool",
                            "turn_index": 1,
                            "request": req,
                            "answer": rec["answer"],
                            "fact_id": rec["fact_id"],
                            "source_sha256": rec["source_sha256"],
                            "messages": [sys_msg, usr_msg, {"role": "assistant", "content": docs_wire}, {"role": "tool", "content": obs_str}],
                            "response": ans_wire,
                        })

                        # Schema-retry recovery on ~20% of train facts
                        if split_name == "train" and v_idx == 0 and r_idx % 5 == 0:
                            bad_args = {"query": req, "confidence": rng.choice(["low", "medium", "high"]), "status": "complete"}
                            bad_wire = wire({"tool": "docs", "args": bad_args})
                            rejected = lib.lookup(bad_args)
                            assert not rejected["ok"] and rejected["status"] == "rejected"
                            retry_msgs = [sys_msg, usr_msg, {"role": "assistant", "content": bad_wire}, {"role": "tool", "content": observation_content(rejected)}]
                            emit_row(split_name, {
                                "id": f"{eid}/schema-retry",
                                "episode_id": f"{eid}/retry",
                                "group_id": scope,
                                "family": scope,
                                "scope": scope,
                                "category": "qa_schema_retry",
                                "stage": "docs",
                                "action_tool": "docs",
                                "target_format": "tool",
                                "turn_index": 1,
                                "request": req,
                                "answer": rec["answer"],
                                "fact_id": rec["fact_id"],
                                "messages": retry_msgs,
                                "response": docs_wire,
                            })
                            emit_row(split_name, {
                                "id": f"{eid}/schema-recovered-answer",
                                "episode_id": f"{eid}/retry",
                                "group_id": scope,
                                "family": scope,
                                "scope": scope,
                                "category": "qa_schema_retry",
                                "stage": "answer",
                                "action_tool": "final",
                                "target_format": "tool",
                                "turn_index": 2,
                                "request": req,
                                "answer": rec["answer"],
                                "fact_id": rec["fact_id"],
                                "messages": retry_msgs + [{"role": "assistant", "content": docs_wire}, {"role": "tool", "content": obs_str}],
                                "response": ans_wire,
                            })

                        # Curious verify-before-store dialogues (updated/stale vs confirmed claim!)
                        if r_idx % 4 == 0 and v_idx == 0:
                            stale_v = mem_mod.short_answer(_stale_variant(settings[rec["logical_key"] if "logical_key" in rec else name.replace(" ", "_")], rng))
                            is_stale = (r_idx % 8 == 0)
                            claimed = stale_v if is_stale else rec["answer"]
                            curious_req = (
                                f"A cached note claims the {name} is {claimed}, but project sources may have changed. "
                                f"Verify against current project docs before storing or reporting the value."
                                if is_stale else
                                f"Before recording {name} = {claimed} into verified memory, verify it against the current registered docs."
                            )
                            c_receipt = lib.lookup({"query": rec["question"]})
                            assert c_receipt["ok"]
                            c_docs = wire({"tool": "docs", "args": {"query": rec["question"]}})
                            c_final = wire({"tool": "final", "args": {"answer": rec["answer"], "confidence": "high", "status": "complete"}})
                            c_id = f"{eid}/curious-verify"
                            c_msgs = [{"role": "system", "content": qa_system(scope)}, {"role": "user", "content": curious_req}]
                            emit_row(split_name, {
                                "id": f"{c_id}/docs",
                                "episode_id": c_id,
                                "group_id": scope,
                                "family": scope,
                                "scope": scope,
                                "category": "qa_curious",
                                "stage": "docs",
                                "action_tool": "docs",
                                "target_format": "tool",
                                "turn_index": 0,
                                "request": curious_req,
                                "answer": rec["answer"],
                                "fact_id": rec["fact_id"],
                                "messages": c_msgs,
                                "response": c_docs,
                            })
                            emit_row(split_name, {
                                "id": f"{c_id}/final",
                                "episode_id": c_id,
                                "group_id": scope,
                                "family": scope,
                                "scope": scope,
                                "category": "qa_curious",
                                "stage": "answer",
                                "action_tool": "final",
                                "target_format": "tool",
                                "turn_index": 1,
                                "request": curious_req,
                                "answer": rec["answer"],
                                "fact_id": rec["fact_id"],
                                "messages": c_msgs + [{"role": "assistant", "content": c_docs}, {"role": "tool", "content": observation_content(c_receipt)}],
                                "response": c_final,
                            })

                # Missing-fact abstention (4 per train scope, 3 per dev scope) + curious unverified claim refusal!
                absent_choices = rng.sample([n for n in absent_pool if n not in chosen], 4 if split_name == "train" else 3)
                for a_idx, a_name in enumerate(absent_choices):
                    req = f"What is the configured {a_name}?" if a_idx % 2 == 0 else f"Please check the current {a_name}."
                    assert registry.check_qa(scope, req) is None
                    receipt = lib.lookup({"query": req})
                    assert not receipt["ok"], (scope, req, receipt)
                    sys_msg = {"role": "system", "content": qa_system(scope)}
                    usr_msg = {"role": "user", "content": req}
                    docs_wire = wire({"tool": "docs", "args": {"query": req}})
                    obs_str = observation_content(receipt)
                    abstain_wire = wire({"tool": "final", "args": {"answer": "unknown", "confidence": "low", "status": "blocked"}})
                    aid = f"{scope}/absent/{a_idx}"
                    emit_row(split_name, {
                        "id": f"{aid}/docs",
                        "episode_id": aid,
                        "group_id": scope,
                        "family": scope,
                        "scope": scope,
                        "category": "qa_absent",
                        "stage": "docs",
                        "action_tool": "docs",
                        "target_format": "tool",
                        "turn_index": 0,
                        "request": req,
                        "answer": "unknown",
                        "messages": [sys_msg, usr_msg],
                        "response": docs_wire,
                    })
                    emit_row(split_name, {
                        "id": f"{aid}/abstain",
                        "episode_id": aid,
                        "group_id": scope,
                        "family": scope,
                        "scope": scope,
                        "category": "qa_absent",
                        "stage": "abstain",
                        "action_tool": "final",
                        "target_format": "tool",
                        "turn_index": 1,
                        "request": req,
                        "answer": "unknown",
                        "messages": [sys_msg, usr_msg, {"role": "assistant", "content": docs_wire}, {"role": "tool", "content": obs_str}],
                        "response": abstain_wire,
                    })

                    # Curious verify-before-store refusal on unverified claim!
                    if a_idx == 0:
                        bogus_val = mem_mod.short_answer(_gen_value(rng, s_idx * 100 + 7))
                        c_req = f"A draft memo says the {a_name} is {bogus_val}. Verify against current project docs before storing this fact."
                        c_query = f"What is the configured {a_name}?"
                        c_rec = lib.lookup({"query": c_query})
                        assert not c_rec["ok"]
                        c_docs = wire({"tool": "docs", "args": {"query": c_query}})
                        cid = f"{scope}/curious-refuse/{a_idx}"
                        c_msgs = [sys_msg, {"role": "user", "content": c_req}]
                        emit_row(split_name, {
                            "id": f"{cid}/docs",
                            "episode_id": cid,
                            "group_id": scope,
                            "family": scope,
                            "scope": scope,
                            "category": "qa_curious",
                            "stage": "docs",
                            "action_tool": "docs",
                            "target_format": "tool",
                            "turn_index": 0,
                            "request": c_req,
                            "answer": "unknown",
                            "messages": c_msgs,
                            "response": c_docs,
                        })
                        emit_row(split_name, {
                            "id": f"{cid}/abstain",
                            "episode_id": cid,
                            "group_id": scope,
                            "family": scope,
                            "scope": scope,
                            "category": "qa_curious",
                            "stage": "abstain",
                            "action_tool": "final",
                            "target_format": "tool",
                            "turn_index": 1,
                            "request": c_req,
                            "answer": "unknown",
                            "messages": c_msgs + [{"role": "assistant", "content": c_docs}, {"role": "tool", "content": observation_content(c_rec)}],
                            "response": abstain_wire,
                        })

            for p in folder.iterdir():
                bindings[str(p.relative_to(out_dir))] = _sha256_file(p)

    # 1b. Diverse natural-phrasing technical project facts (trains verbatim query copying into docs.args.query!)
    natural_train = [
        ("How many worker threads does the ingest scheduler allocate?", 12),
        ("Which compression codec does the archive snapshot pipeline use?", "zstd-level-3"),
        ("What maximum payload kilobytes does the frame validator accept?", 512),
        ("How many health checks must pass before promoting a canary node?", 4),
        ("Which fallback mode applies when the primary relay times out?", "readonly"),
        ("What minimum batch rows trigger a background manifest flush?", 64),
        ("How many days are audit snapshots retained in local storage?", 30),
        ("Which hash algorithm verifies bundle integrity during restore?", "sha256"),
        ("What default polling milliseconds govern the queue watcher?", 250),
        ("How many concurrent readers can share one memory database?", 8),
        ("Which protocol version is required by the internal proxy handshake?", "v3-strict"),
        ("What maximum retries are allowed after a transient socket reset?", 3),
        ("How many warmup calls run before recording latency percentiles?", 16),
        ("Which separator joins multi-part labels in audit exports?", "/"),
        ("What maximum queue depth pauses upstream spool ingestion?", 4096),
        ("How many decimal digits are kept when rounding gauge readings?", 2),
        ("Which isolation flag prevents child workers from inheriting env?", "clean-env"),
        ("What minimum free gigabytes are required before starting a batch?", 6),
        ("How many seconds before an idle session handle is closed?", 45),
        ("Which target precision format is saved in checkpoint shards?", "fp32"),
        ("How many parameters does the widened model checkpoint contain after expansion?", 1009856512),
        ("What rank value is configured for the all-linear adapter layers in stage one?", 32),
        ("Which linear projection layers receive low-rank adapters across every transformer block?", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"),
        ("What output logit softcap constant is enforced during forward evaluation?", 30.0),
        ("How many WASI worker processes run concurrently during corpus verification?", 4),
        ("Which environment flag enables offline local model loading during airgapped runs?", "HF_HUB_OFFLINE=1"),
        ("What maximum sequence token length is supported by the training data loader?", 1536),
        ("Which JSON argument field is permitted by the strict documentation lookup schema?", "query"),
    ]
    natural_dev = [
        ("How many standby replicas remain warm in the backup cluster?", 2),
        ("Which verification check runs before sealing a bundle export?", "digest-match"),
        ("What maximum line length triggers truncation in log receipts?", 2400),
        ("How many warmup rounds run before measuring steady throughput?", 5),
        ("Which dtype is used for master optimizer weights during workstation training?", "fp32"),
        ("How many fuel units bound each pinned CPython WASI assertion execution?", 3000000000),
    ]
    # Group natural facts into shared scopes (4 train scopes, 1 dev scope) for fast lookup
    for split_name, n_items in [("train", natural_train), ("dev", natural_dev)]:
        chunk_size = 7 if split_name == "train" else 6
        for b_idx in range(0, len(n_items), chunk_size):
            batch = n_items[b_idx : b_idx + chunk_size]
            scope = f"wksp-nat-{split_name}-{b_idx // chunk_size:02d}"
            folder = projects_dir / scope
            folder.mkdir(parents=True, exist_ok=True)
            facts_list = []
            fact_ids = []
            for f_i, (nq, nval) in enumerate(batch):
                assert registry.check_qa(scope, nq, str(nval)) is None, (scope, nq)
                fid = f"nat_{f_i:02d}"
                fact_ids.append(fid)
                facts_list.append({
                    "id": fid,
                    "question": nq,
                    "value": nval,
                    "excerpt": "Technical project specification note.",
                })
            _write_json(folder / "notes.json", {"facts": facts_list})
            _write_json(folder / "catalog.json", {
                "schema": "orrery-local-knowledge-v1",
                "scope": scope,
                "sources": [{
                    "id": "project-notes",
                    "path": "notes.json",
                    "kind": "fact_notes",
                    "trusted": True,
                    "revision": "r12-nat-v1",
                    "tag": "synthetic_project_note",
                    "fact_ids": fact_ids,
                }],
                "probes": {},
            })
            db_path = runtime_mem_dir / f"{scope}.sqlite"
            verified_path = folder / "verified.jsonl"
            with mem_mod.PersistentReferenceLibrary(db_path, folder / "catalog.json", scope) as lib:
                lib.export(verified_path)
            records = [json.loads(l) for l in verified_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert len(records) == len(batch)
            facts_log.extend(records)
            with ScopedLookup(mem_mod, ranker_mod, db_path, folder / "catalog.json", scope, verified_path) as lib:
                for rec in records:
                    nq = rec["question"]
                    receipt = lib.lookup({"query": nq})
                    assert receipt["ok"] and receipt["knowledge"]["fact_id"] == rec["fact_id"], (scope, nq, receipt)
                    sys_msg = {"role": "system", "content": qa_system(scope)}
                    usr_msg = {"role": "user", "content": nq}
                    docs_wire = wire({"tool": "docs", "args": {"query": nq}})
                    ans_wire = wire({"tool": "final", "args": {"answer": rec["answer"], "confidence": "high", "status": "complete"}})
                    eid = f"{scope}/{rec['fact_id']}"
                    emit_row(split_name, {
                        "id": f"{eid}/docs",
                        "episode_id": eid,
                        "group_id": scope,
                        "family": scope,
                        "scope": scope,
                        "category": "qa_natural",
                        "stage": "docs",
                        "action_tool": "docs",
                        "target_format": "tool",
                        "turn_index": 0,
                        "request": nq,
                        "answer": rec["answer"],
                        "fact_id": rec["fact_id"],
                        "source_sha256": rec["source_sha256"],
                        "messages": [sys_msg, usr_msg],
                        "response": docs_wire,
                    })
                    emit_row(split_name, {
                        "id": f"{eid}/answer",
                        "episode_id": eid,
                        "group_id": scope,
                        "family": scope,
                        "scope": scope,
                        "category": "qa_natural",
                        "stage": "answer",
                        "action_tool": "final",
                        "target_format": "tool",
                        "turn_index": 1,
                        "request": nq,
                        "answer": rec["answer"],
                        "fact_id": rec["fact_id"],
                        "source_sha256": rec["source_sha256"],
                        "messages": [sys_msg, usr_msg, {"role": "assistant", "content": docs_wire}, {"role": "tool", "content": observation_content(receipt)}],
                        "response": ans_wire,
                    })
            for p in folder.iterdir():
                bindings[str(p.relative_to(out_dir))] = _sha256_file(p)

    # 2. Fresh WASI-verified Python behavior facts (grouped into 6 scopes so WASI spawns once per scope!)
    py_train = [
        (f"pow({a}, 3, {m})", pow(a, 3, m)) for a, m in [(3, 17), (5, 19), (7, 23), (9, 29), (4, 13), (6, 11)]
    ] + [
        (f"int.bit_length({n})", n.bit_length()) for n in (7, 15, 31, 64, 127, 255)
    ] + [
        (f"sorted({xs!r})", sorted(xs)) for xs in ([9, 2, 7, 1], [14, -3, 8, 0], [5, 5, 1, 9], [-12, -4, -19, 3])
    ] + [
        (f"'{s}'.rsplit('{sep}', 1)", s.rsplit(sep, 1))
        for s, sep in [("a/b/c", "/"), ("x:y:z", ":"), ("one_two_three", "_"), ("plain", ",")]
    ] + [
        (f"list('{s}'.partition('{sep}'))", list(s.partition(sep)))
        for s, sep in [("key=val=2", "="), ("m:n:p", ":"), ("prefix-item", "-"), ("no_sep", "/")]
    ] + [
        (f"'{s}'.removeprefix('{pre}')", s.removeprefix(pre))
        for s, pre in [("tag_alpha", "tag_"), ("core_api", "core_"), ("plain_v1", "pre_"), ("v2_item", "v2_")]
    ] + [
        ("sum(x * x for x in [1, 2, 3])", 14),
        ("sum(x * x for x in [4, 5])", 41),
        ("any(x > 4 for x in [1, 5, 3])", True),
        ("any(x > 9 for x in [2, 6, 8])", False),
        ("all(x >= 1 for x in [1, 4, 7])", True),
        ("all(x >= 5 for x in [6, 3, 9])", False),
        ("len(set([10, 20, 10, 30]))", 3),
        ("'cfg-north-01'.startswith('cfg-')", True),
        ("'beta.lock'.endswith('.json')", False),
        ("[12, 19, 12, 5].count(12)", 2),
        ("round(7.625, 1)", 7.6),
        ("max([3, 14, 8], default=0)", 14),
    ]
    py_dev = [
        ("pow(4, 3, 15)", pow(4, 3, 15)),
        ("int.bit_length(42)", (42).bit_length()),
        ("sorted([11, 3, 8, 2])", [2, 3, 8, 11]),
        ("list('host:8080'.partition(':'))", ["host", ":", "8080"]),
        ("'mod_init'.removeprefix('mod_')", "init"),
        ("any(x < 0 for x in [3, -2, 7])", True),
    ]

    for split_name, pairs in [("train", py_train), ("dev", py_dev)]:
        chunk_size = 10 if split_name == "train" else 6
        for b_idx in range(0, len(pairs), chunk_size):
            batch = pairs[b_idx : b_idx + chunk_size]
            scope = f"wksp-py-{split_name}-{b_idx // chunk_size:02d}"
            folder = projects_dir / scope
            folder.mkdir(parents=True, exist_ok=True)
            facts_list = []
            fact_ids = []
            probes = {}
            expr_by_q = {}
            for p_i, (expr, expected_val) in enumerate(batch):
                q = f"What does {expr} return?"
                assert registry.check_qa(scope, q, expr) is None, (scope, q)
                ident = f"py_expr_{p_i:02d}"
                fact_ids.append(ident)
                facts_list.append({
                    "id": ident,
                    "question": q,
                    "value": expected_val,
                    "excerpt": "Pure Python expression behavior verified in pinned CPython 3.12 WASI.",
                    "probe_id": ident,
                })
                probes[ident] = {"kind": "wasi_expression", "expression": expr}
                expr_by_q[q] = (expr, expected_val)
            _write_json(folder / "notes.json", {"facts": facts_list})
            _write_json(folder / "catalog.json", {
                "schema": "orrery-local-knowledge-v1",
                "scope": scope,
                "sources": [{
                    "id": "python-behavior",
                    "path": "notes.json",
                    "kind": "fact_notes",
                    "trusted": True,
                    "revision": "r12-py-v1",
                    "tag": "WASI_verified_python_behavior",
                    "fact_ids": fact_ids,
                }],
                "probes": probes,
            })
            db_path = runtime_mem_dir / f"{scope}.sqlite"
            verified_path = folder / "verified.jsonl"
            with mem_mod.PersistentReferenceLibrary(db_path, folder / "catalog.json", scope) as lib:
                lib.export(verified_path)
            records = [json.loads(l) for l in verified_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            assert len(records) == len(batch), (scope, len(records), len(batch))
            facts_log.extend(records)
            with ScopedLookup(mem_mod, ranker_mod, db_path, folder / "catalog.json", scope, verified_path) as lib:
                for rec_idx, rec in enumerate(records):
                    req = rec["question"] if split_name == "train" else f"Please check {rec['question'][0].lower()}{rec['question'][1:]}"
                    receipt = lib.lookup({"query": req})
                    assert receipt["ok"] and receipt["knowledge"]["fact_id"] == rec["fact_id"], (scope, req, receipt)
                    sys_msg = {"role": "system", "content": qa_system(scope)}
                    usr_msg = {"role": "user", "content": req}
                    docs_wire = wire({"tool": "docs", "args": {"query": req}})
                    ans_wire = wire({"tool": "final", "args": {"answer": rec["answer"], "confidence": "high", "status": "complete"}})
                    eid = f"{scope}/{rec['fact_id']}"
                    emit_row(split_name, {
                        "id": f"{eid}/docs",
                        "episode_id": eid,
                        "group_id": scope,
                        "family": scope,
                        "scope": scope,
                        "category": "qa_python",
                        "stage": "docs",
                        "action_tool": "docs",
                        "target_format": "tool",
                        "turn_index": 0,
                        "request": req,
                        "answer": rec["answer"],
                        "fact_id": rec["fact_id"],
                        "source_sha256": rec["source_sha256"],
                        "messages": [sys_msg, usr_msg],
                        "response": docs_wire,
                    })
                    emit_row(split_name, {
                        "id": f"{eid}/answer",
                        "episode_id": eid,
                        "group_id": scope,
                        "family": scope,
                        "scope": scope,
                        "category": "qa_python",
                        "stage": "answer",
                        "action_tool": "final",
                        "target_format": "tool",
                        "turn_index": 1,
                        "request": req,
                        "answer": rec["answer"],
                        "fact_id": rec["fact_id"],
                        "source_sha256": rec["source_sha256"],
                        "messages": [sys_msg, usr_msg, {"role": "assistant", "content": docs_wire}, {"role": "tool", "content": observation_content(receipt)}],
                        "response": ans_wire,
                    })

                    # Curious verify-before-store for Python expression
                    if rec_idx % 3 == 0:
                        expr, expected_val = expr_by_q[rec["question"]]
                        claimed = mem_mod.short_answer(_stale_variant(expected_val, rng))
                        c_req = f"An unverified note claims {expr} returns {claimed}. Verify in WASI-backed docs before storing."
                        c_rec = lib.lookup({"query": rec["question"]})
                        assert c_rec["ok"]
                        c_docs = wire({"tool": "docs", "args": {"query": rec["question"]}})
                        cid = f"{eid}/curious-py"
                        c_msgs = [sys_msg, {"role": "user", "content": c_req}]
                        emit_row(split_name, {
                            "id": f"{cid}/docs",
                            "episode_id": cid,
                            "group_id": scope,
                            "family": scope,
                            "scope": scope,
                            "category": "qa_curious",
                            "stage": "docs",
                            "action_tool": "docs",
                            "target_format": "tool",
                            "turn_index": 0,
                            "request": c_req,
                            "answer": rec["answer"],
                            "fact_id": rec["fact_id"],
                            "messages": c_msgs,
                            "response": c_docs,
                        })
                        emit_row(split_name, {
                            "id": f"{cid}/answer",
                            "episode_id": cid,
                            "group_id": scope,
                            "family": scope,
                            "scope": scope,
                            "category": "qa_curious",
                            "stage": "answer",
                            "action_tool": "final",
                            "target_format": "tool",
                            "turn_index": 1,
                            "request": c_req,
                            "answer": rec["answer"],
                            "fact_id": rec["fact_id"],
                            "messages": c_msgs + [{"role": "assistant", "content": c_docs}, {"role": "tool", "content": observation_content(c_rec)}],
                            "response": ans_wire,
                        })
            for p in folder.iterdir():
                bindings[str(p.relative_to(out_dir))] = _sha256_file(p)

    # 3. Diverse Direct Explicitly-Supplied Answer Extraction (280 train, 20 dev)
    seen_direct_prompts: set[str] = set()
    seen_train_direct_scalars: set[str] = set()
    for split_name, count, scopes_pool in [("train", 280, train_scopes), ("dev", 20, dev_scopes)]:
        for d_idx in range(count):
            if split_name == "dev":
                dev_modes = [
                    100000 + d_idx * 17 + 3,
                    f"dev-token-{d_idx:03d}-tag",
                    [d_idx + 11, d_idx + 22, d_idx + 33],
                    round(205.125 + d_idx * 0.375, 3),
                    {"slot": d_idx + 1, "tier": f"d{d_idx}"},
                ]
                val = dev_modes[d_idx % len(dev_modes)]
            else:
                val = _gen_value(rng, d_idx + 17)
                if isinstance(val, bool) or (d_idx + 17) % 8 == 7:
                    sval = mem_mod.short_answer(val)
                    if sval in seen_train_direct_scalars:
                        val = f"{sval}-{d_idx:03d}"
                    else:
                        seen_train_direct_scalars.add(sval)
            ans = mem_mod.short_answer(val)
            scope = scopes_pool[d_idx % len(scopes_pool)]
            req = _direct_request(rng, d_idx, ans)
            pk = " ".join(req.casefold().split())
            if pk in seen_direct_prompts:
                ans = f"{ans}-u{d_idx:03d}"
                req = _direct_request(rng, d_idx, ans)
                pk = " ".join(req.casefold().split())
            seen_direct_prompts.add(pk)
            assert registry.check_qa(scope, req, ans) is None
            eid = f"{split_name}/direct/{d_idx:03d}"
            emit_row(split_name, {
                "id": eid,
                "episode_id": eid,
                "group_id": f"{split_name}-direct-{d_idx:03d}",
                "family": f"{split_name}-direct-{d_idx:03d}",
                "scope": scope,
                "category": "qa_direct",
                "stage": "direct",
                "action_tool": "final",
                "target_format": "tool",
                "turn_index": 0,
                "request": req,
                "answer": ans,
                "messages": [{"role": "system", "content": qa_system(scope)}, {"role": "user", "content": req}],
                "response": wire({"tool": "final", "args": {"answer": ans, "confidence": "high", "status": "complete"}}),
            })

    return {
        "train_rows": train_rows,
        "dev_rows": dev_rows,
        "facts": facts_log,
        "source_bindings": bindings,
        "train_fields_count": len(train_fields),
        "dev_fields_count": len(dev_fields),
    }


if __name__ == "__main__":
    import tempfile
    reg = ExclusionRegistry()
    with tempfile.TemporaryDirectory(prefix="r12-qa-smoke-") as tmp:
        res = build_qa_and_curious_rows(Path(tmp), reg)
        print("QA smoke:", len(res["train_rows"]), "train,", len(res["dev_rows"]), "dev,", len(res["facts"]), "facts")
