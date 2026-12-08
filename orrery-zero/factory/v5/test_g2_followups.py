"""Tests for T5 G2 follow-ups: (a) ~3% deterministic SE/GitHub SFT reserve; (c) ShIO train/eval disjointness."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v5 import shard_writer as sw  # noqa: E402
from v5 import stream_source as ss  # noqa: E402
from v5 import sft_reserve as sr  # noqa: E402
from v5.test_shard_writer import GATE, sep_tok  # noqa: E402,F401
from v5.test_stream_source import FakeHub, base  # noqa: E402


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    monkeypatch.setattr(sw, "_free_bytes", lambda _p: 1 << 50)


# --------------------------------------------------------------------------- T5(a): SFT ~3% hash reserve

def test_sft_reserve_is_deterministic_and_approximately_three_percent():
    n = 10_000
    se_keys = [sr.stackexchange_reserve_key(url=f"https://stackoverflow.com/questions/{i}/some-slug") for i in range(n)]
    gh_keys = [sr.github_reserve_key(url=f"https://github.com/org{i % 100}/repo-{i}") for i in range(n)]
    assert all(k is not None for k in se_keys)
    assert all(k is not None for k in gh_keys)

    se_reserved_1 = [k for k in se_keys if sr.is_sft_reserved(k)]
    se_reserved_2 = [k for k in se_keys if sr.is_sft_reserved(k)]
    assert se_reserved_1 == se_reserved_2  # deterministic
    # 3% of 10,000 = 300; +/- 50 is > 2.9 sigma, tight enough to catch wrong modulus/threshold
    assert 240 <= len(se_reserved_1) <= 360, len(se_reserved_1)

    gh_reserved = [k for k in gh_keys if sr.is_sft_reserved(k)]
    assert 240 <= len(gh_reserved) <= 360, len(gh_reserved)


def test_sft_reserve_key_matches_across_pretrain_and_sft_representations():
    # Stack Exchange: Common Pile pretraining doc vs H4 SFT row for the same question
    k_pre = sr.extract_reserve_key(
        {"doc_id": "cp_stackexchange/123456", "source_id": "cp_stackexchange",
         "url": "https://stackoverflow.com/questions/123456/how-to-sort-a-list"},
        dataset_id="common-pile/stackexchange_filtered",
    )
    k_sft = sr.extract_reserve_key(
        {"doc_id": "h4_se/123456", "source_id": "stack_exchange_preferences",
         "url": "https://www.stackoverflow.com/questions/123456"},
        dataset_id="HuggingFaceH4/stack-exchange-preferences",
    )
    k_fields = sr.stackexchange_reserve_key(site="StackOverflow.com", question_id="123456")
    # Real HuggingFaceH4/stack-exchange-preferences schema (metadata is a list of URLs)
    k_h4 = sr.extract_reserve_key(
        {"qid": 123456, "question": "How to sort?",
         "metadata": ["https://stackoverflow.com/questions/123456", "https://stackoverflow.com"]},
        dataset_id="HuggingFaceH4/stack-exchange-preferences",
    )
    # Raw Common Pile stackexchange_filtered row (url nested inside metadata dict)
    k_raw_cp = sr.extract_reserve_key(
        {"id": "123456", "text": "Q & A",
         "metadata": {"url": "https://stackoverflow.com/questions/123456/how-to-sort-a-list"}},
        dataset_id="common-pile/stackexchange_filtered",
    )
    # Short site slug from G2 §3.1 A1
    k_slug = sr.stackexchange_reserve_key(site="stackoverflow", question_id=123456)
    assert k_pre == k_sft == k_fields == k_h4 == k_raw_cp == k_slug == "se:stackoverflow.com/123456"

    # Short non-apex slugs & SE subdomains
    assert sr.stackexchange_reserve_key(site="unix", question_id=42) == "se:unix.stackexchange.com/42"
    assert sr.stackexchange_reserve_key(site="tex", question_id=42) == "se:tex.stackexchange.com/42"
    assert sr.stackexchange_reserve_key(site="superuser", question_id=42) == "se:superuser.com/42"
    assert sr.stackexchange_reserve_key(url="https://pt.stackoverflow.com/questions/999/foo") == "se:pt.stackoverflow.com/999"
    assert sr.stackexchange_reserve_key(url="https://meta.stackoverflow.com/questions/999/foo") == "se:meta.stackoverflow.com/999"

    # GitHub: pretraining code file vs SFT CommitPack/issue row vs raw Common Pile github_archive
    g_pre = sr.extract_reserve_key(
        {"doc_id": "stack/a/b", "source_id": "stack_v3",
         "url": "https://github.com/Owner-One/My_Repo/blob/main/src/app.py"},
        dataset_id="bigcode/the-stack-v2",
    )
    g_sft = sr.extract_reserve_key(
        {"doc_id": "cpft/99", "source_id": "commitpackft", "repo": "owner-one/my_repo.git"},
        dataset_id="bigcode/commitpackft",
    )
    g_issue = sr.extract_reserve_key(
        {"doc_id": "gh/7", "source_id": "github_archive",
         "url": "https://github.com/OWNER-ONE/MY_REPO/issues/42"},
        dataset_id="common-pile/github_archive",
    )
    g_raw_cp = sr.extract_reserve_key(
        {"id": "issue-42", "text": "Bug",
         "metadata": {"url": "https://github.com/Owner-One/My_Repo/issues/42"}},
        dataset_id="common-pile/github_archive",
    )
    assert g_pre == g_sft == g_issue == g_raw_cp == "gh:owner-one/my_repo"


def test_sft_reserve_fails_closed_on_missing_canonical_se_or_github_keys():
    # Hostless qid alone must not emit bare se:<qid>
    assert sr.stackexchange_reserve_key(question_id=123456) is None
    with pytest.raises(sr.SftReserveKeyError):
        sr.extract_reserve_key({"qid": 123456, "question": "no host"})
    # Opaque GitHub doc_id must not fabricate gh:python/000123
    with pytest.raises(sr.SftReserveKeyError):
        sr.extract_reserve_key(
            {"doc_id": "stack_v3/python/000123", "source_id": "stack_v3"},
            dataset_id="bigcode/the-stack-v2",
        )
    # Known SE source lacking SE URL / (site, qid) fails closed
    with pytest.raises(sr.SftReserveKeyError):
        sr.extract_reserve_key(
            {"doc_id": "cp_stackexchange/123456", "source_id": "cp_stackexchange", "url": "https://example.org/1"},
            dataset_id="common-pile/stackexchange_filtered",
        )


def test_partition_sft_records_is_strictly_disjoint_and_deterministic():
    records = [
        {"doc_id": f"cp_stackexchange/{i}", "source_id": "cp_stackexchange",
         "url": f"https://stackoverflow.com/questions/{i}/q"}
        for i in range(500)
    ]
    pool1, holdout1 = sr.partition_sft_records(records, dataset_id="common-pile/stackexchange_filtered")
    pool2, holdout2 = sr.partition_sft_records(records, dataset_id="common-pile/stackexchange_filtered")
    assert pool1 == pool2 and holdout1 == holdout2
    assert len(pool1) + len(holdout1) == 500
    assert len(holdout1) > 0
    pool_keys = {sr.extract_reserve_key(r, dataset_id="common-pile/stackexchange_filtered") for r in pool1}
    hold_keys = {sr.extract_reserve_key(r, dataset_id="common-pile/stackexchange_filtered") for r in holdout1}
    assert pool_keys.isdisjoint(hold_keys)


def test_non_se_non_github_records_are_not_reserved():
    wiki = {"doc_id": "cp_wikimedia/1", "source_id": "cp_wikimedia", "url": "https://en.wikipedia.org/wiki/Python"}
    assert sr.extract_reserve_key(wiki, dataset_id="common-pile/wikimedia_filtered") is None
    assert sr.record_is_sft_reserved(wiki, dataset_id="common-pile/wikimedia_filtered") is False


def test_sft_reserve_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        sr.is_sft_reserved("")
    with pytest.raises(ValueError):
        sr.is_sft_reserved("se:stackoverflow.com/1", reserve_pct=-1)
    with pytest.raises(ValueError):
        sr.is_sft_reserved("se:stackoverflow.com/1", reserve_pct=100)
    with pytest.raises(ValueError):
        sr.is_sft_reserved("se:stackoverflow.com/1", reserve_pct=True)  # type: ignore[arg-type]


def test_shard_writer_holds_out_sft_reserved_se_and_github_docs(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    se_source = {
        "name": "cp_stackexchange",
        "dataset_id": "common-pile/stackexchange_filtered",
        "revision": "c" * 40,
        "family": "qa",
        "licence": None,
        "licence_field": "metadata.license",
        "licence_url": "https://huggingface.co/datasets/common-pile/stackexchange_filtered",
        "attribution_text": "SE credit.",
    }
    docs = [
        {"doc_id": f"cp_stackexchange/{i}", "text": f"Question {i}: how do I sort items in Python? Answer {i}.\n",
         "source_id": "cp_stackexchange", "licence": "cc-by-sa-3.0", "family": "qa",
         "url": f"https://stackoverflow.com/questions/{i}/q-{i}"}
        for i in range(400)
    ]
    expected_reserved_ids = {
        d["doc_id"] for d in docs
        if sr.record_is_sft_reserved(d, dataset_id=se_source["dataset_id"])
    }
    assert expected_reserved_ids  # ~12 of 400 docs

    captured: list[tuple[str, str]] = []
    fam = tmp_path / "qa"
    with sw.FamilyShardWriter(
        fam, tok, tok_dir, "qa", sources=[se_source], gate_config_sha256=GATE,
        shard_tokens=600, val_frac=0.2,
        on_sft_reserved=lambda rec, key: captured.append((rec["doc_id"], key)),
    ) as w:
        bodies = sw.encode_bodies(tok, "qa", [(None, d["text"]) for d in docs])
        for b, d in zip(bodies, docs):
            w.add_document(b, d)
        man = w.close()
        assert w.sft_reserved_docs == len(expected_reserved_ids)

    gen = sw.current_generation(fam)
    written_ids: set[str] = set()
    for info in [man["shards"]["val"], *man["shards"]["train_shards"]]:
        meta = pq.read_table(gen / info["doc_meta"]["filename"]).to_pylist()
        written_ids.update(r["id"] for r in meta)

    assert written_ids.isdisjoint(expected_reserved_ids)
    assert len(written_ids) + len(expected_reserved_ids) == len(docs)
    assert {doc_id for doc_id, _ in captured} == expected_reserved_ids
    assert man["sft_reserve"]["pct"] == sr.DEFAULT_RESERVE_PCT
    assert man["sft_reserve"]["reserved_docs"] == len(expected_reserved_ids)


def test_shard_writer_sft_reserve_can_be_disabled_and_validates_pct(sep_tok, tmp_path):
    tok_dir, tok = sep_tok
    gh_source = {
        "name": "github_archive", "dataset_id": "common-pile/github_archive", "revision": "d" * 40,
        "family": "code", "licence": "mit", "licence_url": "https://opensource.org/licenses/MIT",
        "attribution_text": "MIT",
    }
    with pytest.raises(sw.ShardWriterError, match="sft_reserve_pct"):
        sw.FamilyShardWriter(tmp_path / "bad", tok, tok_dir, "code", sources=[gh_source],
                             gate_config_sha256=GATE, sft_reserve_pct=100)
    docs = [
        {"doc_id": f"gh/{i}", "text": f"def f{i}():\n    return {i}\n", "source_id": "github_archive",
         "licence": "mit", "family": "code", "path": f"o{i}/r{i}/a.py",
         "url": f"https://github.com/org{i}/repo{i}/blob/main/a.py"}
        for i in range(120)
    ]
    fam = tmp_path / "code_off"
    with sw.FamilyShardWriter(fam, tok, tok_dir, "code", sources=[gh_source], gate_config_sha256=GATE,
                              shard_tokens=500, val_frac=0.2, sft_reserve_pct=0) as w:
        bodies = sw.encode_bodies(tok, "code", [(d["path"], d["text"]) for d in docs])
        for b, d in zip(bodies, docs):
            w.add_document(b, d)
        man = w.close()
    assert man["total_documents"] == len(docs)


# --------------------------------------------------------------------------- T5(c): ShIO train vs eval disjointness

def test_shio_train_configs_accept_gcs_and_ucs_only():
    sr.check_shio_train_configs(["GCS", "UCS"], file_globs=["data/gcs/*.ndjson", "data/ucs/*.ndjson"],
                                planned_files=["data/gcs/train-000.ndjson", "data/ucs/train-000.ndjson"])


@pytest.mark.parametrize("bad_configs", [
    [],
    ["eval"],
    ["GCS", "eval"],
    ["UCS", "NL2CMD"],
    ["test"],
    ["unknown_cfg"],
])
def test_shio_train_configs_refuse_eval_nl2cmd_or_unknown(bad_configs):
    with pytest.raises(sr.ShioDisjointError):
        sr.check_shio_train_configs(bad_configs)


@pytest.mark.parametrize("bad_glob", [
    "data/eval/*.ndjson",
    "data/eval/single.ndjson",
    "data/*/*.ndjson",
    "*.ndjson",
    "data/nl2cmd/*.ndjson",
    "*/*_gcs_*.ndjson",
    "data/gcs/../eval/single.ndjson",
    "/data/gcs/*.ndjson",
])
def test_shio_stream_spec_refuses_eval_nl2cmd_or_broad_globs(bad_glob):
    raw = base(name="shio_train", dataset_id="jragsdale1/ShIO-bash-26.1",
               revision="874dab0b804daaf4334fc56f1062ad52338347d9",
               file_globs=[bad_glob], family="code")
    with pytest.raises(ss.SpecError, match="(?i)shio"):
        ss.parse_spec(raw)


def test_shio_stream_spec_allows_explicit_gcs_ucs_globs_and_blocks_eval_planned_files():
    raw = base(name="shio_train", dataset_id="jragsdale1/ShIO-bash-26.1",
               revision="874dab0b804daaf4334fc56f1062ad52338347d9",
               file_globs=["data/gcs/*.ndjson", "data/ucs/*.ndjson"], family="code")
    spec = ss.parse_spec(raw)
    files = ss.plan_files(spec, lambda _s: ss.Listing((
        "data/eval/single.ndjson", "data/gcs/part0.ndjson", "data/ucs/part0.ndjson", "data/nl2cmd/part0.ndjson",
    )))
    assert files == ["data/gcs/part0.ndjson", "data/ucs/part0.ndjson"]


def test_shio_rows_disjoint_detects_overlap_and_metadata_leaks(tmp_path):
    eval_rows = [
        {"input": "ls temp_files -laR", "output": "temp_files:\ntotal 24\n", "exit_code": 0},
        {"input": "find .. -name update_notes.txt.2 -executable", "output": "", "exit_code": 0},
    ]
    clean_train = [
        {"input": "echo hello_world", "output": "hello_world\n", "exit_code": 0, "config": "GCS"},
        {"input": "ls temp_files -laR", "output": "different_dir_output\n", "exit_code": 0, "config": "UCS"},
    ]
    res = sr.check_shio_rows_disjoint(clean_train, eval_rows=eval_rows)
    assert res["disjoint"] is True and res["pair_overlaps"] == 0 and res["train_rows"] == 2

    # Exact (input, output) overlap must fail closed
    leaked_pair = [*clean_train, {"input": "ls temp_files -laR", "output": "temp_files:\ntotal 24\n", "config": "GCS"}]
    with pytest.raises(sr.ShioDisjointError, match="overlap"):
        sr.check_shio_rows_disjoint(leaked_pair, eval_rows=eval_rows)

    # Empty-output eval command overlap must fail closed
    leaked_empty = [{"input": "find .. -name update_notes.txt.2 -executable", "output": "", "config": "UCS"}]
    with pytest.raises(sr.ShioDisjointError, match="overlap"):
        sr.check_shio_rows_disjoint(leaked_empty, eval_rows=eval_rows)

    # Row tagged with eval or nl2cmd config must fail closed even without content overlap
    for bad_cfg in ("eval", "NL2CMD"):
        with pytest.raises(sr.ShioDisjointError):
            sr.check_shio_rows_disjoint([{"input": "pwd", "output": "/tmp", "config": bad_cfg}], eval_rows=eval_rows)

    # Empty train_rows or rows with no extractable command must fail closed (never fabricate disjoint=True)
    with pytest.raises(sr.ShioDisjointError, match="empty"):
        sr.check_shio_rows_disjoint([], eval_rows=eval_rows)
    with pytest.raises(sr.ShioDisjointError, match="extractable command"):
        sr.check_shio_rows_disjoint([{"foo": "bar"}], eval_rows=eval_rows)
    with pytest.raises(sr.ShioDisjointError, match="extractable command"):
        sr.check_shio_rows_disjoint([{"messages": [{"role": "user", "content": "hello"}]}], eval_rows=eval_rows)

    # ChatML SFT messages schema (G2 §3.1 C4 / §4.1): leaked eval command must fail closed, clean passes
    leaked_chatml = {
        "messages": [
            {"role": "user", "content": "List temp_files recursively."},
            {"role": "assistant", "content": '<tool_call>{"name":"run","arguments":{"cmd":"ls temp_files -laR"}}</tool_call>'},
            {"role": "user", "content": "<tool_response>temp_files:\ntotal 24\n</tool_response>"},
        ]
    }
    with pytest.raises(sr.ShioDisjointError, match="overlap"):
        sr.check_shio_rows_disjoint([leaked_chatml], eval_rows=eval_rows)
    clean_chatml = {
        "messages": [
            {"role": "user", "content": "Print greeting."},
            {"role": "assistant", "content": '<tool_call>{"name":"run","arguments":{"cmd":"echo unique_chatml_ok"}}</tool_call>'},
            {"role": "user", "content": "<tool_response>unique_chatml_ok\n</tool_response>"},
        ]
    }
    assert sr.check_shio_rows_disjoint([clean_chatml], eval_rows=eval_rows)["disjoint"] is True

    # Tampered eval file sha must fail closed when verify_manifest_sha=True
    fake_eval = tmp_path / "problems.jsonl"
    fake_eval.write_text(json.dumps(eval_rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(sr.ShioDisjointError, match="sha256"):
        sr.check_shio_rows_disjoint(clean_train, eval_path=fake_eval, verify_manifest_sha=True)

    # Real local shio evalset check when ORRERY_PUBLIC_EVAL_ROOT is configured
    eval_root = os.environ.get("ORRERY_PUBLIC_EVAL_ROOT")
    real_shio = (Path(eval_root) / "shio" / "problems.jsonl") if eval_root else None
    if real_shio is not None and real_shio.is_file():
        res_real = sr.check_shio_rows_disjoint(
            [{"input": "echo unique_gcs_command_98765", "output": "unique_gcs_command_98765\n", "config": "GCS"}],
            eval_path=real_shio, verify_manifest_sha=True,
        )
        assert res_real["disjoint"] is True and res_real["eval_rows"] == 347
        first_eval = json.loads(real_shio.read_text(encoding="utf-8").splitlines()[0])
        with pytest.raises(sr.ShioDisjointError, match="overlap"):
            sr.check_shio_rows_disjoint([first_eval], eval_path=real_shio, verify_manifest_sha=True)
