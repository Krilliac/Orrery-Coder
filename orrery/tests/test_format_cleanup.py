"""Orrery runtime-format v1 follow-ups: export role, example validation, legacy eos, correction text,
special-token guard, canonical tool-call JSON and the jinja template's portable subset."""
from __future__ import annotations

import json
from pathlib import Path

import jinja2
import jinja2.meta
import pytest
from jinja2 import nodes
from transformers import AutoTokenizer

import orrery.coder_chat as chat
from orrery import formats, tool_protocol
from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import (LEGACY_CHAT_TEMPLATE, LEGACY_TOOL_CHAT_TEMPLATE, TOOL_CHAT_TEMPLATE, configure_chat_tokenizer,
                                   read_examples, validate_messages)
from orrery.tests.test_export_hf_qwen3 import _save_model, _save_v1_template, tok_dir  # noqa: F401  (fixture)
from orrery.tests.test_posttrain_code import fixture_model
from orrery.tests.test_tool_dialogue_training import tool_fixture
from orrery.tool_agent import run_episode
from orrery.coder_references import ReferenceLibrary
from orrery.workspace_tools import WorkspaceTools


# --- 1. HF export role -------------------------------------------------------------------------------------------

def test_hf_export_auto_role_follows_saved_chat_template(tmp_path, tok_dir):  # noqa: F811
    _save_model(tmp_path / "plain", tok_dir)
    info = export_orrery_to_hf_qwen3(tmp_path / "plain", tmp_path / "hf_plain", dtype="float32")
    assert info["role"] == "base"
    gen = json.loads((tmp_path / "hf_plain" / "generation_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == [formats.EOS_ID]

    _save_model(tmp_path / "chat", tok_dir)
    _save_v1_template(tmp_path / "chat")
    info = export_orrery_to_hf_qwen3(tmp_path / "chat", tmp_path / "hf_chat", dtype="float32")
    assert info["role"] == "chat"
    cfg = json.loads((tmp_path / "hf_chat" / "config.json").read_text(encoding="utf-8"))
    assert cfg["eos_token_id"] == formats.IM_END_ID


def test_hf_export_refuses_explicit_chat_without_template(tmp_path, tok_dir):  # noqa: F811
    _save_model(tmp_path / "plain", tok_dir)
    with pytest.raises(ValueError, match="chat template"):
        export_orrery_to_hf_qwen3(tmp_path / "plain", tmp_path / "hf", role="chat", dtype="float32")
    assert not (tmp_path / "hf").exists()  # refused before anything is written
    with pytest.raises(ValueError, match="role must be"):
        export_orrery_to_hf_qwen3(tmp_path / "plain", tmp_path / "hf", role="nope")


# --- 3. legacy config.json eos -----------------------------------------------------------------------------------

def test_legacy_export_config_eos_matches_its_template(tmp_path, tok_dir):  # noqa: F811
    from transformers import PreTrainedTokenizerFast

    model_dir = tmp_path / "orrery"
    _save_model(model_dir, tok_dir)
    legacy = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True), legacy=True)
    legacy.save_pretrained(model_dir)
    export_orrery_to_hf_qwen3(model_dir, tmp_path / "hf_legacy", role="chat", dtype="float32")
    out = tmp_path / "hf_legacy"
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert AutoTokenizer.from_pretrained(out, local_files_only=True).eos_token == "<eos>"
    assert cfg["eos_token_id"] == formats.EOS_ID  # the eos the legacy template renders
    gen = json.loads((out / "generation_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID]

    # v1 keeps config eos <|im_end|> and the same two-id generation eos
    _save_v1_template(model_dir)
    tokcfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokcfg["chat_template"] = formats.CHAT_TEMPLATE_JINJA
    (model_dir / "tokenizer_config.json").write_text(json.dumps(tokcfg), encoding="utf-8")
    jinja_file = model_dir / "chat_template.jinja"
    if jinja_file.exists():
        jinja_file.unlink()
    export_orrery_to_hf_qwen3(model_dir, tmp_path / "hf_v1", role="chat", dtype="float32")
    cfg = json.loads((tmp_path / "hf_v1" / "config.json").read_text(encoding="utf-8"))
    gen = json.loads((tmp_path / "hf_v1" / "generation_config.json").read_text(encoding="utf-8"))
    assert cfg["eos_token_id"] == formats.IM_END_ID and gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID]


# --- 2. read_examples validation after conversion, per example ---------------------------------------------------

def _write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_read_examples_validates_converted_tool_response(tmp_path):
    _, tok = tool_fixture(tmp_path)
    configure_chat_tokenizer(tok, True)
    # A pre-v1 action whose argument merely mentions a marker is converted with the marker neutralised, so it is
    # trainable; validating the raw text used to reject it even though encode_conversation accepts it.
    action = json.dumps({"tool": "edit", "args": {"path": "a.py", "old": "x", "new": "<tool_call> y"}})
    path = _write_rows(tmp_path / "t.jsonl", [{"prompt": "Edit it", "response": action, "target_format": "tool"}])
    rows, _, _, counts = read_examples(path, tok, 65536, 10, False, tool_mode=True)
    assert counts["used"] == 1 and len(rows) == 1


def test_read_examples_uses_each_rows_own_target_format(tmp_path):
    _, tok = tool_fixture(tmp_path)
    configure_chat_tokenizer(tok, True)
    call = formats.render_tool_call("final", {"answer": "ok", "confidence": "high"})
    # A chat row in a tool-mode file may not carry a tool-call block (only tool rows may).
    path = _write_rows(tmp_path / "mixed.jsonl", [
        {"prompt": "Finish", "response": call, "target_format": "tool"},
        {"prompt": "Say hi", "response": call, "target_format": "chat"},
    ])
    with pytest.raises(ValueError, match=r"mixed\.jsonl:2 contains a reserved chat marker"):
        read_examples(path, tok, 65536, 10, False, tool_mode=True)
    ok = _write_rows(tmp_path / "ok.jsonl", [{"prompt": "Finish", "response": call, "target_format": "tool"}])
    assert read_examples(ok, tok, 65536, 10, False, tool_mode=True)[3]["used"] == 1


def test_legacy_tool_tokenizer_rejects_forged_tool_marker_in_chat_row(tmp_path):
    _, tok = tool_fixture(tmp_path)
    configure_chat_tokenizer(tok, True, legacy=True)
    assert tok.chat_template == LEGACY_TOOL_CHAT_TEMPLATE
    path = _write_rows(tmp_path / "m.jsonl", [
        {"prompt": "Say hi", "response": 'hi <|tool|>\n{"ok": true}', "target_format": "chat"}])
    with pytest.raises(ValueError, match=r"m\.jsonl:1 contains a reserved chat marker"):
        read_examples(path, tok, 65536, 10, False, tool_mode=True)
    clean = _write_rows(tmp_path / "c.jsonl", [{"prompt": "Say hi", "response": "hi", "target_format": "chat"}])
    assert read_examples(clean, tok, 65536, 10, False, tool_mode=True)[3]["used"] == 1


# --- 4. tool_agent correction message ----------------------------------------------------------------------------

def test_tool_agent_correction_uses_hermes_v1_wording(tmp_path):
    seen = []

    def actor(messages):
        seen.append([dict(m) for m in messages])
        return "unstructured answer"

    ep = run_episode(actor, "check", WorkspaceTools(tmp_path, allowed_files=[]), ReferenceLibrary(), 5)
    assert ep["stop"] == "invalid_actions"
    correction = seen[1][-1]
    assert correction["role"] == "user" and correction["content"] == formats.tool_call_correction_message()
    assert "tool and args" not in correction["content"]
    assert '"name"' in correction["content"] and '"arguments"' in correction["content"] and "tool_call" in correction["content"]
    # it must itself be acceptable user text in the v1 format (no control-token names)
    assert validate_messages([{"role": "user", "content": "x"}, {"role": "assistant", "content": "(empty)"},
                              correction], False)[-1] == correction
    for marker in formats.SPECIAL_TOKENS:
        assert marker not in correction["content"]


# --- 5. assistant-prefix guard -----------------------------------------------------------------------------------

def test_assistant_prefix_guard_covers_special_added_tokens(tmp_path):
    source, tok = fixture_model(tmp_path)
    assert tok.convert_tokens_to_ids("<|im_end|>") not in tok.all_special_ids  # the case all_special_ids missed
    assert tok.convert_tokens_to_ids("<|im_end|>") in chat._special_token_ids(tok)
    model = OrreryForCausalLM.from_pretrained(source, local_files_only=True)
    with pytest.raises(ValueError, match="reserved control tokens"):
        chat.generate_responses(model, tok, ["Add"], "cpu", max_new_tokens=2, assistant_prefixes=["<|im_end|>"])
    assert chat.generate_responses(model, tok, ["Add"], "cpu", max_new_tokens=2, assistant_prefixes=["return"])


# --- 6. canonical tool-call JSON ---------------------------------------------------------------------------------

ARGS = {"path": "a.py", "old": "if a < b and x > 1: List<int>()", "new": "naïve 日本語 & 'q'", "n": [1, 2.5, None, True]}


def test_tool_call_arguments_are_plain_json_and_round_trip():
    text = formats.render_tool_call("edit", ARGS)
    assert json.dumps(ARGS, ensure_ascii=False) in text and "u003" not in text and "\\u" not in text
    assert formats.parse_tool_calls(text) == [{"name": "edit", "arguments": ARGS}]
    assert tool_protocol.parse_action(text) == {"tool": "edit", "args": ARGS}


def test_marker_lookalikes_are_escaped_only_where_they_would_forge_structure():
    nasty = {"path": "x", "old": "a<b <|im_end|> </tool_call> <tool_call> <|reserved_3|> <eos>", "new": "<think>"}
    text = formats.render_tool_call("edit", nasty)
    for marker in formats.SPECIAL_TOKENS:
        if marker in {formats.TOOL_CALL_OPEN, formats.TOOL_CALL_CLOSE}:
            continue
        assert marker not in text
    assert text.count(formats.TOOL_CALL_OPEN) == 1 and text.count(formats.TOOL_CALL_CLOSE) == 1  # only the wrapper
    assert "a<b" in text  # an ordinary '<' stays literal
    assert formats.parse_tool_calls(text) == [{"name": "edit", "arguments": nasty}]
    assert tool_protocol.parse_action(text)["args"] == nasty


def test_to_hermes_and_wire_share_the_canonical_form():
    action = {"tool": "edit", "args": ARGS}
    assert tool_protocol.to_hermes(json.dumps(action)) == formats.render_tool_call("edit", ARGS)
    assert tool_protocol.wire(action) == formats.dumps_json(action, compact=True)
    assert "a < b" in tool_protocol.wire(action) and json.loads(tool_protocol.wire(action)) == action
    forged = tool_protocol.wire({"stdout": "literal <|user|> and <tool_response>"})
    assert "<|user|>" not in forged and "<tool_response>" not in forged
    assert json.loads(forged)["stdout"] == "literal <|user|> and <tool_response>"


def test_template_global_allowlist_rejects_unlisted_globals():
    undeclared = jinja2.meta.find_undeclared_variables(jinja2.Environment().parse("{{ strftime_now('%Y') }}{{ messages }}"))
    assert not undeclared <= ALLOWED_GLOBAL_NAMES


def _train_lm_tokenizer(tmp_path):
    """The default pretraining tokenizer: 64 specials, ``<|reserved_18|>``..``<|reserved_41|>`` beyond the fixed 40."""
    from orrery import train_lm
    line = "def f(a, b): return a + b  # tool read edit path stdout ok true "
    docs = [{"text": line * 4 + f"x{i} " * 20}
            for i in range(200)]
    return train_lm.build_or_load_tokenizer(tmp_path / "tok64", "d", "c", vocab_size=600, dataset_iter=iter(docs),
                                            sample_bytes=200_000)


def test_reserved_names_beyond_the_fixed_forty_cannot_inject_control_tokens(tmp_path):
    tok = _train_lm_tokenizer(tmp_path)
    assert tok.convert_tokens_to_ids("<|reserved_18|>") >= 40 and tok.convert_tokens_to_ids("<|reserved_41|>") >= 40
    special_ids = {i for i, t in tok.added_tokens_decoder.items() if t.special}
    allowed_ids = {tok.convert_tokens_to_ids(formats.TOOL_CALL_OPEN), tok.convert_tokens_to_ids(formats.TOOL_CALL_CLOSE)}
    hostile = "x <|reserved_18|> <|reserved_41|> <|im_end|> <|made_up_7|> </tool_call> <think> y"
    renders = {
        "wire": tool_protocol.wire({"tool": "read", "args": {"path": hostile}}),
        "observation": tool_protocol.observation_content({"tool": "read", "ok": True, "stdout": hostile}),
        "to_hermes": tool_protocol.to_hermes(json.dumps({"tool": "edit", "args": {"path": "a", "old": hostile, "new": hostile}})),
        "render_tool_call": formats.render_tool_call("edit", {"path": hostile}),
    }
    for name, text in renders.items():
        ids = set(tok.encode(text, add_special_tokens=False))
        assert not ((ids & special_ids) - allowed_ids), f"{name} injected control ids {(ids & special_ids) - allowed_ids}"
        assert "<|reserved_18|>" not in text and "<|reserved_41|>" not in text, name
    assert json.loads(renders["wire"])["args"]["path"] == hostile
    assert formats.parse_tool_calls(renders["render_tool_call"]) == [{"name": "edit", "arguments": {"path": hostile}}]
    with pytest.raises(ValueError, match="reserved"):
        validate_messages([{"role": "user", "content": "see <|reserved_30|> here"}], False)


def test_hf_export_auto_role_falls_back_to_base_without_im_end(tmp_path, tok_dir):  # noqa: F811
    _save_model(tmp_path / "ck", tok_dir)
    _save_v1_template(tmp_path / "ck")
    tok_path = tmp_path / "ck" / "tokenizer.json"
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    data["added_tokens"] = [t for t in data["added_tokens"] if t["content"] != formats.IM_END]
    data["model"]["vocab"] = {k: v for k, v in data["model"]["vocab"].items() if k != formats.IM_END}
    tok_path.write_text(json.dumps(data), encoding="utf-8")
    info = export_orrery_to_hf_qwen3(tmp_path / "ck", tmp_path / "hf", dtype="float32")
    assert info["role"] == "base"


def test_rendered_call_matches_the_chat_template_tool_call_output(tmp_path):
    _, tok = tool_fixture(tmp_path)
    configure_chat_tokenizer(tok, True)
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"type": "function", "function": {"name": "edit", "arguments": ARGS}}]}]
    rendered = tok.apply_chat_template(messages, tokenize=False)
    assert formats.render_tool_call("edit", ARGS) in rendered


# --- 7. jinja template portability -------------------------------------------------------------------------------

# Constructs minja (llama.cpp's Jinja engine) supports; the template may use nothing outside this documented set.
ALLOWED_NODES = {
    "Template", "Output", "TemplateData", "Name", "Const", "Getitem", "Getattr", "Add", "And", "Or", "Not", "Compare",
    "Operand", "CondExpr", "Filter", "Test", "Call", "Dict", "Assign", "If", "For", "Neg", "Sub", "Tuple",
}
ALLOWED_FILTERS = {"length", "tojson"}
ALLOWED_TESTS = {"string", "defined"}
ALLOWED_CALLS = {"raise_exception"}
ALLOWED_OPS = {"eq", "ne", "lt", "gt"}
ALLOWED_GLOBAL_NAMES = {
    "messages", "tools", "add_generation_prompt", "enable_thinking", "raise_exception", "loop", "system_content",
}  # system_content: template-local {% set %} that find_undeclared_variables reports


def _walk(template: str):
    env = jinja2.Environment()
    tree = env.parse(template)
    for node in [tree, *tree.find_all(nodes.Node)]:
        yield node


@pytest.mark.parametrize("template", [formats.CHAT_TEMPLATE_JINJA, formats.CHAT_TEMPLATE_JINJA_EMPTY_THINK, TOOL_CHAT_TEMPLATE])
def test_chat_template_uses_only_the_minja_compatible_subset(template):
    for node in _walk(template):
        kind = type(node).__name__
        assert kind in ALLOWED_NODES, f"template uses {kind}, which is not in the documented minja-compatible set"
        if isinstance(node, nodes.Filter):
            assert node.name in ALLOWED_FILTERS
        if isinstance(node, nodes.Test):
            assert node.name in ALLOWED_TESTS
        if isinstance(node, nodes.Call):
            assert isinstance(node.node, nodes.Name) and node.node.name in ALLOWED_CALLS
        if isinstance(node, nodes.Operand):
            assert node.op in ALLOWED_OPS
    assert "bos_token" not in template and "eos_token" not in template
    undeclared = jinja2.meta.find_undeclared_variables(jinja2.Environment().parse(template))
    assert undeclared <= ALLOWED_GLOBAL_NAMES, f"template uses unlisted globals {sorted(undeclared - ALLOWED_GLOBAL_NAMES)}"
    # no Python-only constructs: method calls, slices, comprehensions, f-strings, `namespace`
    for forbidden in (".items(", ".keys(", ".get(", ".startswith(", ".strip(", "namespace(", "[:", " is none"):
        assert forbidden not in template


def _hf_env(trim: bool, lstrip: bool) -> jinja2.Environment:
    env = jinja2.Environment(trim_blocks=trim, lstrip_blocks=lstrip)
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
    return env


CONVERSATIONS = [
    dict(messages=[{"role": "user", "content": "hi"}], add_generation_prompt=True),
    dict(messages=[{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=True),
    dict(messages=[{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=False),
    dict(messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "u"},
                   {"role": "assistant", "reasoning_content": "plan", "content": "a"}, {"role": "user", "content": "v"}],
         add_generation_prompt=True),
    dict(messages=[{"role": "user", "content": "go"},
                   {"role": "assistant", "reasoning_content": "read first", "content": "", "tool_calls": [
                       {"function": {"name": "read", "arguments": {"path": "a<b.py"}}},
                       {"function": {"name": "tests", "arguments": {}}}]},
                   {"role": "tool", "content": "{\"ok\": true}"}, {"role": "tool", "content": "{\"ok\": false}"},
                   {"role": "assistant", "content": "done"}], add_generation_prompt=False,
         tools=[{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]),
]


@pytest.mark.parametrize("trim,lstrip", [(False, False), (True, False), (False, True), (True, True)])
def test_tool_dialogue_comment_renders_as_nothing_under_any_whitespace_mode(trim, lstrip):
    env = _hf_env(trim, lstrip)
    plain, tooled = env.from_string(formats.CHAT_TEMPLATE_JINJA), env.from_string(TOOL_CHAT_TEMPLATE)
    reference = _hf_env(False, False).from_string(formats.CHAT_TEMPLATE_JINJA)
    for case in CONVERSATIONS:
        out = tooled.render(**case)
        assert out == plain.render(**case) == reference.render(**case)
        assert out.endswith("\n") or out.endswith("assistant\n") or out.endswith("<|im_end|>\n")


def test_tool_dialogue_marker_is_a_pure_trimmed_comment():
    tree = jinja2.Environment().parse(TOOL_CHAT_TEMPLATE)
    assert not any(isinstance(n, nodes.Output) and any(isinstance(c, nodes.TemplateData) and "orrery" in c.data
                                                       for c in n.nodes) for n in tree.find_all(nodes.Output))
    assert TOOL_CHAT_TEMPLATE.endswith("\n{#- orrery:tool-dialogues #}")
    assert TOOL_CHAT_TEMPLATE[: -len("\n{#- orrery:tool-dialogues #}")] == formats.CHAT_TEMPLATE_JINJA
    assert LEGACY_CHAT_TEMPLATE != TOOL_CHAT_TEMPLATE
