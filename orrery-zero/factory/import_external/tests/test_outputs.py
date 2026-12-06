from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from import_external import cli, reuse
from import_external.mixcap import MixCapError, check_plan, plan_budgets, select_docs
from import_external.notices import NoticeError, write_notices
from import_external.pipeline import CONFIG_DIR, GateConfig
from import_external.provenance import text_sha256
from import_external.runner import Job, RunOptions, run_import
from import_external.tokens import build_shards, token_report

from .helpers import ListAdapter, REV, body, make_spec, mk_row, read_jsonl, tiny_tokenizer, write_v4_fixture

CFG = GateConfig.load(disabled={"decon"})
CAPS = json.loads((CONFIG_DIR / "mix_caps.json").read_text())


def _run(tmp_path: Path, n: int = 6, spec=None, extra_rows=()):
    spec = spec or make_spec()
    rows = [mk_row(body(i), rid=f"{spec.name}:{i}", path=f"p{i}/a.py", repo=f"r{i}", source=spec.name) for i in range(n)] + list(extra_rows)
    res = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path)], CFG, RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    assert res.exit_code == 0, res.message
    fam = res.published[0]
    return fam, fam / json.loads((fam / "FAMILY-MANIFEST.json").read_text())["generation"]


def test_every_kept_row_has_provenance_and_matching_text_sha256(tmp_path):
    fam, gen = _run(tmp_path)
    text = read_jsonl(gen / "text" / "python.jsonl")
    prov = {p["prov_id"]: p for p in read_jsonl(gen / "provenance" / "python.jsonl")}
    assert len(text) == 6 and len(prov) == 6
    for t in text:
        p = prov[t["prov_id"]]
        assert p["text_sha256"] == text_sha256(t["text"]) and p["verdict"] == "keep"
        assert p["schema"] == "orrery-import-prov-v1" and p["gate_version"] and p["gates_evaluated"].startswith("0x")
        assert int(p["pass_bits"], 16) & int(p["gates_evaluated"], 16) == int(p["pass_bits"], 16)


def test_kept_rows_are_v4_compatible(tmp_path):
    fam, gen = _run(tmp_path)
    tok = tiny_tokenizer(tmp_path / "tok")
    bms = reuse.build_multilang_shards()
    res = bms.tokenize_language({"lang": "python", "train_path": str(gen / "text" / "python.jsonl"), "tokenizer_dir": str(tok),
                                 "sample_fraction": 1.0, "cache_dir": str(tmp_path / "cache")})
    assert res["docs"] == 6 and res["tokens"] > 0
    for k in ("text", "lang", "repo", "path", "license", "source", "revision", "sha1"):
        assert k in read_jsonl(gen / "text" / "python.jsonl")[0]


def test_shard_manifest_verifies_with_verify_manifest(tmp_path):
    from orrery.data_pipeline import PinnedShardLoader, verify_manifest
    fam, gen = _run(tmp_path, n=8)
    tok = tiny_tokenizer(tmp_path / "tok")
    m = build_shards(fam, tok, val_frac=0.2, shard_tokens=200)
    verify_manifest(fam / "shards", tok)
    files = [fam / "shards" / s["filename"] for s in m["shards"]["train_shards"]]
    assert len(files) >= 2 and all(f.name.startswith(gen.name) for f in files)
    loader = PinnedShardLoader(files, seq_len=16, batch_size=2, pin_memory=False, known_sha256=[s["sha256"] for s in m["shards"]["train_shards"]])
    try:
        x, y = loader.next_batch("cpu")
        assert tuple(x.shape) == (2, 16)
    finally:
        loader.close()


def test_token_report_counts_match_shard_tokens(tmp_path):
    fam, gen = _run(tmp_path, n=8)
    tok = tiny_tokenizer(tmp_path / "tok")
    rep = token_report(fam, tok)
    m = build_shards(fam, tok, val_frac=0.2, shard_tokens=200)
    assert rep["kept_tokens_total"] == m["token_counts"]["train"] + m["token_counts"]["val"] and rep["measured"] is True


def test_token_report_records_tokenizer_sha(tmp_path):
    fam, _ = _run(tmp_path)
    tok = tiny_tokenizer(tmp_path / "tok")
    rep = token_report(fam, tok)
    assert rep["tokenizer_json_sha256"] == hashlib.sha256((tok / "tokenizer.json").read_bytes()).hexdigest()
    assert (fam / "TOKEN-REPORT.json").is_file()


def test_quarantine_tokens_measured_not_admitted(tmp_path):
    undated = mk_row(body(99), rid="stack_edu:99", path="q/a.py", dated=False)
    fam, gen = _run(tmp_path, n=4, extra_rows=[undated])
    tok = tiny_tokenizer(tmp_path / "tok")
    rep = token_report(fam, tok)
    assert rep["quarantine_tokens_total"] > 0
    m = build_shards(fam, tok, val_frac=0.2, shard_tokens=200)
    assert rep["kept_tokens_total"] == m["token_counts"]["train"] + m["token_counts"]["val"]
    assert len(read_jsonl(gen / "text" / "python.jsonl")) == 4


def test_family_removable_without_touching_v4(tmp_path):
    raw, held = write_v4_fixture(tmp_path / "v4", {"python": [{"text": body(500)}]})
    def digest():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.iterdir())}
    before = digest()
    from import_external.dedup import build_v4_index, V4Index
    build_v4_index(raw, tmp_path / "idx")
    opts = RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9, v4_index=V4Index(tmp_path / "idx"))
    spec = make_spec()
    rows = [mk_row(body(i), rid=f"stack_edu:{i}", path=f"p{i}/a.py") for i in range(3)]
    res = run_import([Job(spec, ListAdapter({"u": rows}), tmp_path / "imp")], CFG, opts)
    assert res.exit_code == 0 and digest() == before
    shutil.rmtree(res.published[0])
    assert digest() == before and not res.published[0].exists()
    plan = {"v4_tokens": {"python": 1000}, "budgets": {}}
    assert check_plan(plan, CAPS) == []


def _plan(hms, v4=1000, **kw):
    return {"v4_tokens": {"python": v4}, "budgets": {"stack_edu": {"family": "human_model_selected", "tokens": {"python": hms}}}, **kw}


def test_mixcap_per_language_cap_violation_rejected():
    assert check_plan(_plan(333), CAPS) == []
    errs = check_plan(_plan(400), CAPS)
    assert errs and "human_model_selected python" in errs[0]


def test_mixcap_model_generated_total_cap():
    plan = {"v4_tokens": {"python": 1000}, "budgets": {"gen": {"family": "model_generated", "tokens": {"python": 100}}}}
    assert any("model_generated" in e for e in check_plan(plan, CAPS))
    plan["budgets"]["gen"]["tokens"]["python"] = 20
    assert check_plan(plan, CAPS) == []
    plan["phases"] = {"gen": "anneal"}
    assert any("excluded phase" in e for e in check_plan(plan, CAPS))


def test_mixcap_docs_config_share():
    plan = _plan(300, docs_config_tokens={"stack_edu": 30})
    assert any("docs/config" in e for e in check_plan(plan, CAPS))
    plan["docs_config_tokens"]["stack_edu"] = 10
    assert check_plan(plan, CAPS) == []


def test_mixcap_plan_refuses_estimates_and_budgets_nest():
    est = {"source": "stack_edu", "family": "human_model_selected", "measured": False, "tokenizer_json_sha256": None, "per_language": {}}
    with pytest.raises(MixCapError):
        plan_budgets([est], CAPS, {"python": 1000}, {})
    rep = {"source": "stack_edu", "family": "human_model_selected", "measured": True, "tokenizer_json_sha256": "ab" * 32,
           "per_language": {"python": {"kept": {"tokens": 5000}}}, "docs_config_tokens": 0}
    plan = plan_budgets([rep], CAPS, {"python": 1000}, {"stack_edu": 20})
    assert plan["budgets"]["stack_edu"]["tokens"]["python"] == 333 and plan["violations"] == []
    assert plan["hms_planned_total"] < plan["hms_requested_total"]
    docs = [(hashlib.sha1(str(i).encode()).hexdigest(), 10 + i % 7) for i in range(200)]
    small, big = select_docs(docs, 300), select_docs(docs, 900)
    assert small and set(small) < set(big)


def _publish_two(tmp_path, spec_over=None):
    fam, gen = _run(tmp_path, spec=make_spec(**(spec_over or {})))
    return fam.parents[2]


def test_every_source_writes_credits_entry(tmp_path):
    root = _publish_two(tmp_path)
    write_notices(root, tmp_path / "notices")
    credits = json.loads((tmp_path / "notices" / "CREDITS.json").read_text())["sources"]
    e = credits[0]
    assert e["source"] == "stack_edu" and e["revision"] == REV and e["licence"] == "odc-by-1.0" and e["licence_url"].startswith("https://")
    assert e["files_kept"] == 6 and (tmp_path / "notices" / "stack_edu.md").is_file() and (tmp_path / "notices" / "stack_edu-LICENSE.txt").is_file()
    # a missing revision is a hard error and maps to exit 2
    mp = next(root.rglob("FAMILY-MANIFEST.json"))
    m = json.loads(mp.read_text())
    m["revision"] = "main"
    mp.write_text(json.dumps(m))
    with pytest.raises(NoticeError):
        write_notices(root, tmp_path / "n2")
    assert cli.main(["notices", "--imports", str(root), "--out", str(tmp_path / "n3")]) == 2


def test_cc_by_attribution_has_tasl_fields(tmp_path):
    root = _publish_two(tmp_path, {"dataset_licence": "CC-BY-4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
                                   "title": "Some Pages", "author": "The Authors"})
    write_notices(root, tmp_path / "notices")
    e = json.loads((tmp_path / "notices" / "CREDITS.json").read_text())["sources"][0]
    assert e["title"] == "Some Pages" and e["author"] == "The Authors" and e["dataset_id"] and e["licence"] == "CC-BY-4.0"
    root2 = _publish_two(tmp_path / "x", {"dataset_licence": "CC-BY-4.0", "author": "unverified"})
    with pytest.raises(NoticeError):
        write_notices(root2, tmp_path / "bad")


def test_model_card_fragment_lists_all_sources(tmp_path):
    root = tmp_path / "imp"
    for name in ("stack_edu", "ultradata_stack_v3_l2"):
        spec = make_spec(name)
        rows = [mk_row(body(i), rid=f"{name}:{i}", path=f"p{i}/a.py", source=name) for i in range(3)]
        assert run_import([Job(spec, ListAdapter({"u": rows}), root)], CFG, RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9)).exit_code == 0
    write_notices(root, tmp_path / "notices")
    card = (tmp_path / "notices" / "MODEL-CARD-DATA.md").read_text()
    for name in ("stack_edu", "ultradata_stack_v3_l2"):
        assert name in card
    assert card.count(REV) == 2 and "odc-by-1.0" in card


def test_unverified_spec_fields_block_notices(tmp_path):
    root = _publish_two(tmp_path, {"unverified_fields": ["dataset_id: org prefix not verified"]})
    with pytest.raises(NoticeError, match="UNVERIFIED"):
        write_notices(root, tmp_path / "n")
    write_notices(root, tmp_path / "n", allow_unverified=True)
