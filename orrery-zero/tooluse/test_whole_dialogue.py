"""C4-6: whole-dialogue SFT encoding (``--whole-dialogue``, default off).

The targets of one whole-dialogue sequence must be exactly the union of the per-turn rows' targets, a masked turn (a
deliberately wrong call) must stay masked, and the per-token cross entropy of every target must equal the per-turn
value within 1e-6 (checked with a small causal model, so the shared prefix is what makes them equal).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent), str(_HERE.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from transformers import PreTrainedTokenizerFast  # noqa: E402

from orrery import code_tokenizer as ct  # noqa: E402
from orrery import posttrain_code as pc  # noqa: E402
from tooluse import build_sft as B  # noqa: E402
from tooluse import protocol  # noqa: E402
from tooluse import sandbox as sb  # noqa: E402
from tooluse import tasks as T  # noqa: E402


@pytest.fixture(autouse=True)
def _tooluse_schema():
    with protocol.posttrain_shim():
        yield


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    root = tmp_path_factory.mktemp("whole_dialogue") / "tok"
    corpus = [f"def f{i}(x):\n    return x + {i}  # <not special> {{\"k\": {i}}}\n" for i in range(300)]
    ct.train_code_tokenizer(root, corpus, vocab_size=512, pretokenizer="llama3")
    return pc.configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(str(root), local_files_only=True), True, legacy=False)


def _dialogue():
    """system, user, [call, obs], [wrong call (masked), obs], [call, obs] and the final answer."""
    call = lambda script: protocol.render_call("run", {"shell": "bash", "script": script})  # noqa: E731
    obs = lambda out, code=0: protocol.tool_message("run", {"stdout": out, "stderr": "", "exit": code})  # noqa: E731
    messages = [
        {"role": "system", "content": protocol.SYSTEM_PROMPT},
        {"role": "user", "content": "count the lines in a.txt"},
        {"role": "assistant", "content": call("ls")}, obs("a.txt\n"),
        {"role": "assistant", "content": call("wc -q a.txt")}, obs("", 1),   # wrong call: not a target
        {"role": "assistant", "content": call("wc -l a.txt")}, obs("3 a.txt\n"),
    ]
    supervised = [2, 6]
    return messages, supervised, protocol.final_call("a.txt has 3 lines.")


def _per_turn(tok, messages, supervised, response):
    out = []
    for index in [*supervised, len(messages)]:
        content = response if index == len(messages) else messages[index]["content"]
        out.append(pc.encode_conversation(tok, messages[:index], content, 1 << 16, tool_mode=True))
    return out


def test_targets_are_the_union_of_the_per_turn_targets_and_the_masked_turn_stays_masked(tok):
    messages, supervised, response = _dialogue()
    whole = pc.encode_dialogue(tok, messages, response, supervised, 1 << 16)
    rows = _per_turn(tok, messages, supervised, response)
    assert len(whole["spans"]) == 3 == len(rows)
    for (start, end), row in zip(whole["spans"], rows, strict=True):
        assert whole["input_ids"][:end] == row["input_ids"]                       # same prefix, same target
        assert whole["labels"][start:end] == row["labels"][-(end - start):] == whole["input_ids"][start:end]
    targets = Counter(t for t in whole["labels"] if t != -100)
    union = Counter(t for row in rows for t in row["labels"] if t != -100)
    assert targets == union and whole["target_tokens"] == sum(r["target_tokens"] for r in rows)
    bad_start = len(pc.conversation_token_ids(tok, messages[:4], True))
    bad_end = bad_start + len(tok.encode(pc.validate_messages(messages[:4] + [messages[4]] + [messages[5]], True, tok)[4]["content"], add_special_tokens=False)) + 1
    assert all(t == -100 for t in whole["labels"][bad_start:bad_end])               # the wrong call is not supervised
    assert len(whole["input_ids"]) < sum(len(r["input_ids"]) for r in rows)         # the token saving the plan wants measured


class _ToyCausalLM(torch.nn.Module):
    """logits_t depend on ids[:t+1] only (embedding plus a running mean), so equal prefixes give equal losses."""

    def __init__(self, vocab):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(vocab, 16).double()
        self.out = torch.nn.Linear(16, vocab).double()

    def forward(self, ids):
        e = self.emb(ids)
        mean = e.cumsum(0) / torch.arange(1, len(ids) + 1, dtype=e.dtype).unsqueeze(1)
        return self.out(torch.tanh(e + mean))


def _target_ce(model, item):
    ids = torch.tensor(item["input_ids"])
    labels = torch.tensor(item["labels"])
    ce = torch.nn.functional.cross_entropy(model(ids)[:-1], ids[1:], reduction="none")
    mask = labels[1:] != -100
    return ce[mask]


def test_per_token_cross_entropy_matches_the_per_turn_rows(tok):
    messages, supervised, response = _dialogue()
    model = _ToyCausalLM(len(tok))
    whole = pc.encode_dialogue(tok, messages, response, supervised, 1 << 16)
    rows = _per_turn(tok, messages, supervised, response)
    expected = torch.cat([_target_ce(model, row) for row in rows])
    assert torch.allclose(_target_ce(model, whole), expected, atol=1e-6, rtol=0)
    assert expected.numel() == whole["target_tokens"]


def test_too_long_returns_none_and_bad_indices_are_refused(tok):
    messages, supervised, response = _dialogue()
    assert pc.encode_dialogue(tok, messages, response, supervised, 16) is None
    with pytest.raises(ValueError, match="assistant turn"):
        pc.encode_dialogue(tok, messages, response, [1], 1 << 16)     # index 1 is the user turn
    with pytest.raises(ValueError, match="tool dialogues"):
        pc.encode_dialogue(tok, messages, response, supervised, 1 << 16, tool_mode=False)


def _row(messages, supervised, response):
    return {"messages": messages, "response": response, "target_format": "tool", "whole_dialogue": True, "supervised": supervised}


def test_read_examples_and_collate_use_the_spans_and_the_flag_is_required_both_ways(tok, tmp_path):
    messages, supervised, response = _dialogue()
    path = tmp_path / "whole.jsonl"
    path.write_text(json.dumps(_row(messages, supervised, response)) + "\n", encoding="utf-8")
    items, _, _, counts = pc.read_examples(path, tok, 4096, 10, False, True, whole_dialogue=True)
    assert counts["used"] == 1 and len(items[0]["spans"]) == 3
    reference = pc.encode_dialogue(tok, messages, response, supervised, 4096)
    batch = pc.collate_examples(items, tok.pad_token_id, torch.device("cpu"))
    n = len(reference["input_ids"])
    assert batch["labels"][0, :n].tolist() == reference["labels"]
    assert (batch["labels"][0, n:] == -100).all()
    with pytest.raises(ValueError, match="go together"):
        pc.read_examples(path, tok, 4096, 10, False, True)                       # a whole row without the flag
    per_turn = tmp_path / "turns.jsonl"
    per_turn.write_text(json.dumps({"messages": messages[:2], "response": messages[2]["content"], "target_format": "tool"}) + "\n",
                        encoding="utf-8")
    with pytest.raises(ValueError, match="go together"):
        pc.read_examples(per_turn, tok, 4096, 10, False, True, whole_dialogue=True)   # a per-turn row with the flag


def test_default_per_turn_reading_is_unchanged(tok, tmp_path):
    messages, supervised, response = _dialogue()
    path = tmp_path / "turns.jsonl"
    row = {"messages": messages[:2], "response": messages[2]["content"], "target_format": "tool"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    items, _, _, _ = pc.read_examples(path, tok, 4096, 10, False, True)
    assert "answer_start" in items[0] and "spans" not in items[0]


@pytest.mark.skipif(sb.find_shell("bash") is None, reason="no bash")
@pytest.mark.commit_heavy
def test_build_sft_whole_dialogue_row_carries_exactly_the_per_turn_targets(tok):
    task = T.generate("notes_lookup", 3, injected=True)
    trajectory = B.build_trajectory(task, "bash", execution_backend=None)
    row = B.whole_dialogue_row(trajectory)
    assert row["whole_dialogue"] is True and row["turns"] == len(trajectory["rows"])
    with protocol.posttrain_shim():
        assert B.validate_rows([row], tok) == []
        whole = pc.encode_dialogue(tok, row["messages"], row["response"], row["supervised"], 1 << 16)
        per_turn = [pc.encode_conversation(tok, r["messages"], r["response"], 1 << 16, tool_mode=True) for r in trajectory["rows"]]
    assert Counter(t for t in whole["labels"] if t != -100) == Counter(t for p in per_turn for t in p["labels"] if t != -100)
    assert len(per_turn) == len(whole["spans"])
