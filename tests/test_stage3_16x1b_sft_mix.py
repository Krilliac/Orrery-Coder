"""CPU-only regression tests. All example text is a test fixture, never a training pack."""
import json
import re
import shutil
from decimal import Decimal
from uuid import uuid4

import pytest

from tools.corpus import build_stage3_16x1b_sft_mix as mix


@pytest.fixture
def scratch():
    directory = mix.HERE / f".test-stage3-{uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        assert directory.resolve().parent == mix.HERE
        shutil.rmtree(directory)


@pytest.mark.parametrize("kind,limit", [("sft", 16384), ("dpo", 8192)])
def test_delivered_json(kind, limit):
    raw = (mix.DEFAULT_OUT_DIR / f"stage3_{kind}_16x1b.json").read_bytes()
    assert raw == mix.render_mix(kind).encode("utf-8")
    assert re.findall(rb'"weight": ([^,\s}]+)', raw) == [b"0.062500"] * 16
    rows = json.loads(raw, parse_float=Decimal)
    assert [r["expert"] for r in rows] == [f"E{i}" for i in range(16)]
    assert len({r["name"] for r in rows}) == len({r["domain"] for r in rows}) == 16
    assert sum(r["weight"] for r in rows) == Decimal("1.000000")
    for r in rows:
        assert r["stage"] == 3 and r["model"] == "Orrery-MoE-16x1B"
        assert r["objective"] == kind and r["context_length"] == limit
        assert r["reasoning_tags"] == ["<think>", "</think>"]
        assert r["name"].startswith(r["expert"].lower() + "_")
        base = f"data/stage3/{kind}/{r['name']}/"
        if kind == "sft":
            assert r["manifest"] == base + "manifest.json"
            assert r["loss_mask"] == {"system": 0, "user": 0, "assistant": 1, "tool": 0}
            assert r["loss_mask_sidecar"] == "lossmask" and r["fim_rate"] == 0
            assert r["task"] and r["require_think"] == (r["expert"] == "E6")
            assert r["min_tool_rounds"] == (2 if r["expert"] == "E2" else 0)
        else:
            assert r["prefer"] and r["pair_fields"] == ["prompt", "chosen", "rejected"]
            assert r["score_mask"] == {"prompt": 0, "chosen": 1, "rejected": 1}
            assert (r["train"], r["validation"]) == (base + "train.jsonl", base + "val.jsonl")


def test_matching_rosters():
    sft, dpo = (mix.build_mix(k) for k in ("sft", "dpo"))
    assert [(r["expert"], r["domain"]) for r in sft] == [(r["expert"], r["domain"]) for r in dpo]
    assert [r["name"] for r in sft] == [
        "e0_systems", "e1_py_ts_web", "e2_agents", "e3_prose_docs", "e4_swe_cli",
        "e5_sql_data", "e6_math_logic", "e7_review", "e8_appsec", "e9_devops",
        "e10_graphics", "e11_ml_compute", "e12_mobile_ui", "e13_science",
        "e14_creative", "e15_format_rag",
    ]


@pytest.mark.parametrize("old,new", [
    ("0.062500", "0.0625"), ("0.062500", "62500e-6"), ("0.062500", '"0.062500"'),
    ("0.062500", "NaN"), ("0.062500", "0.000000"), ('"E15"', '"E1"'),
    ('"E1"', '"E1", "expert": "E1"'), ("16384", "16385"), ("lossmask", ""),
    ('"tool": 0', '"tool": 1'), ("</think>", "<think>"), ("manifest.json", "../other.json"),
])
def test_mutated_sft_recipe_fails(old, new):
    text = mix.render_mix("sft")
    assert old in text
    with pytest.raises(ValueError):
        mix.validate_mix("sft", text.replace(old, new, 1))


def test_same_sum_unequal_shares_fail():
    text = mix.render_mix("dpo").replace("0.062500", "0.062501", 1).replace("0.062500", "0.062499", 1)
    assert sum(r["weight"] for r in json.loads(text, parse_float=Decimal)) == Decimal(1)
    with pytest.raises(ValueError, match="weight"):
        mix.validate_mix("dpo", text)


def test_cli_roundtrip_check_is_read_only(scratch, capsys):
    args = ["--out-dir", str(scratch)]
    assert mix.main(args + ["--check"]) == 1
    assert mix.main(args) == 0
    original = {p: p.read_bytes() for p in scratch.iterdir()}
    assert len(original) == 2 and mix.main(args) == 0
    assert {p: p.read_bytes() for p in scratch.iterdir()} == original
    assert mix.main(args + ["--check"]) == 0
    target = scratch / "stage3_dpo_16x1b.json"
    changed = original[target].replace(b"rejected", b"person@example.org")
    target.write_bytes(changed)
    assert mix.main(args + ["--check"]) == 1 and target.read_bytes() == changed
    err = capsys.readouterr().err
    assert "email" in err and "person" not in err


def test_reject_paths_outside_lane():
    with pytest.raises(ValueError, match="inside"):
        mix.lane_path(mix.HERE / ".." / "elsewhere")


def test_bad_second_target_preserves_first(scratch):
    sft = scratch / "stage3_sft_16x1b.json"
    sft.write_bytes(b"original")
    dpo = scratch / "stage3_dpo_16x1b.json"
    dpo.mkdir()
    try:
        assert mix.main(["--out-dir", str(scratch)]) == 1
        assert sft.read_bytes() == b"original"
    finally:
        dpo.rmdir()


def user(text="question"):
    return {"role": "user", "content": text}


def reply(text="answer"):
    return {"role": "assistant", "content": text}


def calls(*keys):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": key, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for key in keys
    ]}


def result(key):
    return {"role": "tool", "tool_call_id": key, "content": "observation"}


def test_tool_rounds_parallel_results_headers_followup_and_padding():
    messages = [
        {"role": "system", "content": "policy"}, user(), calls("a", "b"),
        result("b"), result("a"), calls("c"), result("c"),
        reply("<think>check</think>\nanswer"), user("follow-up"), reply(),
    ]
    # One header gap and two payload tokens per message plus final padding.
    spans = [[3 * i + 1, 3 * i + 3] for i in range(10)]
    mask = mix.sft_loss_mask("E2", messages, spans, 32)
    assert len(mask) == 32
    assert [i for i, bit in enumerate(mask) if bit] == [7, 8, 16, 17, 22, 23, 28, 29]
    assert set(mask) == {0, 1}


@pytest.mark.parametrize("messages", [
    [], [reply()], [user()], [user(), user(), reply()], [user(), result("a"), reply()],
    [user(), calls("a")], [user(), calls("a"), result("a")],
    [user(), calls("a"), result("b"), reply()],
    [user(), calls("a", "a"), result("a"), reply()],
    [user(), calls("a", "b"), result("a"), reply()],
    [user(), calls("a"), result("a"), calls("a"), result("a"), reply()],
    [user(), {"role": "system", "content": "misplaced"}, reply()],
    [user(), {"role": "unknown", "content": "x"}, reply()],
    [user(), dict(reply(), tool_calls=[])],
    [user(), dict(reply(), tool_calls=[{"id": "x"}]), result("x"), reply()],
])
def test_reject_bad_conversations(messages):
    with pytest.raises(ValueError):
        mix.sft_loss_mask("E0", messages, [[i, i + 1] for i in range(len(messages))], 32)


def test_two_parallel_calls_are_one_tool_round():
    conversation = [user(), calls("a", "b"), result("a"), result("b"), reply()]
    with pytest.raises(ValueError, match="too few"):
        mix.sft_loss_mask("E2", conversation, [[i, i + 1] for i in range(5)], 5)


@pytest.mark.parametrize("bad", [
    "missing", "<think>x", "</think>x", "<think></think>x", "<think>x</think>",
    "<think>x<think>y</think>z</think>a", "answer <think>x</think>",
    "<think>x</think><think>y</think>z", "<THINK>x</THINK>z",
])
def test_bad_reasoning(bad):
    with pytest.raises(ValueError):
        mix.sft_loss_mask("E6", [user(), reply(bad)], [[0, 1], [1, 3]], 3)


def test_sft_inclusive_context_limit_and_reasoning():
    mask = mix.sft_loss_mask("E6", [user(), reply("<think>\nx\n</think>y")],
                             [[0, 16380], [16380, 16384]], 16384)
    assert mask == bytes(16380) + b"\x01" * 4


@pytest.mark.parametrize("spans,size", [
    ([[0, 1], [1, 2]], 16385), ([[0, 1]], 2), ([[0, 2], [1, 3]], 3),
    ([[0, 1], [2, 2]], 2), ([[0, 1], [1, 3]], 2), ([[False, 1], [1, 2]], 2),
    ([[-1, 1], [1, 2]], 2), ([[0, 1], [1.0, 2]], 2),
])
def test_bad_token_spans(spans, size):
    with pytest.raises(ValueError):
        mix.sft_loss_mask("E0", [user(), reply()], spans, size)


PAIR = {"prompt": "question", "chosen": "answer", "rejected": "other"}


def test_dpo_masks_shared_prompt_branch_limit():
    chosen, rejected = mix.dpo_loss_masks(dict(PAIR, chosen="<think>x</think>y"), 2, 8190, 1)
    assert chosen == b"\0\0" + b"\x01" * 8190 and rejected == b"\0\0\x01"


@pytest.mark.parametrize("delta", [
    {"chosen": " other "}, {"prompt": "  "}, {"rejected": None}, {"source": "extra"},
    {"chosen": "<think>x</think>"}, {"rejected": "unclosed <think>"},
])
def test_invalid_preference_pairs(delta):
    with pytest.raises(ValueError):
        mix.dpo_loss_masks(PAIR | delta, 1, 2, 3)


@pytest.mark.parametrize("lengths", [(1, 0, 1), (1, 1, -1), (1, True, 1), (1, 8192, 1), (1, 1, 8192)])
def test_invalid_dpo_lengths(lengths):
    with pytest.raises(ValueError):
        mix.dpo_loss_masks(PAIR, *lengths)


@pytest.mark.parametrize("value,reason", [
    ("\\".join(("Z" + ":", "Users", "fixture", "file")), "local_path"),
    ("/".join(("", "home", "fixture", "a")), "local_path"),
    ("person@example.org", "email"), ("ghp_" + "x" * 20, "credential"),
    ("Bearer " + "a" * 18, "credential"), ("-----BEGIN PRIVATE KEY-----", "credential"),
    ("ported_chats", "private_source"), ("HumanEval/17", "benchmark"),
])
def test_leak_detection_is_redacted(value, reason):
    with pytest.raises(ValueError, match=reason) as caught:
        mix.dpo_loss_masks(dict(PAIR, rejected=value), 1, 1, 1)
    assert value not in str(caught.value)


def test_leaks_in_escaped_keys_and_nested_tool_arguments():
    with pytest.raises(ValueError, match="email"):
        mix.checked_json(r'{"person\u0040example.org": "x"}')
    call = calls("a")
    call["tool_calls"][0]["function"]["arguments"] = r'{"q":"person\u0040example.org"}'
    with pytest.raises(ValueError, match="email"):
        mix.sft_loss_mask("E3", [user(), call, result("a"), reply()], [[i, i + 1] for i in range(4)], 4)
    assert mix.checked_json('"https://example.org/docs"') == "https://example.org/docs"


def sft_record():
    return dict(split="train", expert="E3", messages=[user(), reply()], spans=[[0, 1], [1, 2]], num_tokens=2)


def dpo_record(prompt="second", split="val"):
    return dict(split=split, expert="E15", pair=dict(PAIR, prompt=prompt),
                prompt_tokens=1, chosen_tokens=2, rejected_tokens=2)


def test_streamed_audit_checks_across_objectives_and_splits(scratch, capsys):
    audit = scratch / "audit.jsonl"
    args = ["--out-dir", str(scratch), "--records", str(audit)]
    audit.write_text(json.dumps(sft_record()) + "\n" + json.dumps(dpo_record(" ＱuEsTiOn \n")), encoding="utf-8")
    assert mix.main(args) == 1 and list(scratch.iterdir()) == [audit]
    assert "record 2: train/val prompt overlap" in capsys.readouterr().err
    audit.write_text(json.dumps(sft_record()) + "\n" + json.dumps(dpo_record()), encoding="utf-8")
    assert mix.main(args) == 0 and mix.main(args + ["--check"]) == 0


@pytest.mark.parametrize("lines", [
    [], ["{"], ["{}"], ['{"split": "train", "split": "val"}'],
    [json.dumps(dpo_record()), json.dumps(dpo_record(" SECOND "))],
    [json.dumps(dpo_record(split="test"))], [json.dumps(dict(sft_record(), expert="E16"))],
])
def test_invalid_audits(lines):
    with pytest.raises(ValueError):
        mix.validate_records(lines)


@pytest.mark.parametrize("bad,reason", [
    (b'{"value":1e999999999999999999999}', "out-of-range"),
    (br'{"value":"\ud800"}', "unpaired Unicode"),
    (b'{"value":"\xff"}', "invalid JSON or encoding"),
    (b" " * (mix.MAX_RECORD_BYTES + 1), "oversized record"),
], ids=["exponent", "surrogate", "invalid-utf8", "oversized"])
def test_binary_stream_errors_identify_line_without_payload(bad, reason):
    with pytest.raises(ValueError, match=f"record 2: {reason}"):
        mix.validate_records([json.dumps(sft_record()).encode(), bad])


def test_audit_rejects_leak_in_masked_tool_output():
    record = sft_record()
    record["messages"] = [user(), calls("a"), dict(result("a"), content="HumanEval/10"), reply()]
    record.update(spans=[[i, i + 1] for i in range(4)], num_tokens=4)
    with pytest.raises(ValueError, match="benchmark"):
        mix.validate_records([json.dumps(record)])
