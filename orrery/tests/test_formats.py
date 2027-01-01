"""Orrery runtime format v1: special-token table, chat/tool template strings, FIM helpers and tool-call parsing."""
from __future__ import annotations

import json

import jinja2
import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment
from transformers import AutoTokenizer

from orrery import formats
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
TOOL_LINE = (
    '{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", '
    '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}'
)
TOOLS_BLOCK = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    + TOOL_LINE
    + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)


@pytest.fixture(scope="module")
def tok():
    tokenizer = AutoTokenizer.from_pretrained(tiny_tokenizer_dir(), local_files_only=True)
    tokenizer.chat_template = formats.CHAT_TEMPLATE_JINJA
    return tokenizer


def render(tok, messages, **kwargs) -> str:
    return tok.apply_chat_template(messages, tokenize=False, **kwargs)


def test_special_token_table_is_fixed():
    assert len(formats.SPECIAL_TOKENS) == formats.NUM_SPECIAL_TOKENS == 40
    assert formats.SPECIAL_TOKENS[:6] == ("<pad>", "<bos>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>")
    assert formats.SPECIAL_TOKENS[6:10] == ("<|system|>", "<|user|>", "<|assistant|>", "<|tool|>")
    assert formats.SPECIAL_TOKENS[10:16] == (
        "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
    )
    assert formats.SPECIAL_TOKENS[16:22] == (
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>",
    )
    assert formats.SPECIAL_TOKENS[22:] == tuple(f"<|reserved_{i}|>" for i in range(18))
    assert formats.SPECIAL_TOKEN_IDS["<|im_end|>"] == formats.IM_END_ID == 5
    # ids 10/11/12 are the sentinels data_pipeline.apply_fim_row writes: (prefix, suffix, middle)
    assert formats.FIM_IDS == (10, 11, 12)
    assert formats.GENERATION_EOS_TOKEN_IDS == (5, 2) and formats.CHAT_STOP_TOKEN_IDS == (5,)


def test_apply_fim_row_default_ids_match_the_format():
    import inspect

    from orrery.data_pipeline import apply_fim_row

    assert tuple(inspect.signature(apply_fim_row).parameters["fim_ids"].default) == formats.FIM_IDS


def test_plain_chat_and_generation_prompt(tok):
    messages = [{"role": "user", "content": "hi"}]
    assert render(tok, messages) == "<|im_start|>user\nhi<|im_end|>\n"
    assert render(tok, messages, add_generation_prompt=True) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    full = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    ]
    assert render(tok, full, add_generation_prompt=True) == (
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\nhello<|im_end|>\n<|im_start|>user\nbye<|im_end|>\n<|im_start|>assistant\n"
    )
    # no BOS, no default system prompt, reasoning passes through untouched
    thinking = [{"role": "assistant", "content": "<think>\nhmm\n</think>\n\nanswer"}]
    assert render(tok, thinking) == "<|im_start|>assistant\n<think>\nhmm\n</think>\n\nanswer<|im_end|>\n"


def test_enable_thinking_toggle_and_reasoning_content(tok):
    messages = [{"role": "user", "content": "2 + 2?"}]
    base_prompt = "<|im_start|>user\n2 + 2?<|im_end|>\n<|im_start|>assistant\n"
    # Default template keeps add_generation_prompt in-distribution regardless of enable_thinking
    # (prevents untrained empty <think>\n\n</think>\n prefills on checkpoints not SFT'd for them).
    assert render(tok, messages, add_generation_prompt=True) == base_prompt
    assert render(tok, messages, add_generation_prompt=True, enable_thinking=True) == base_prompt
    assert render(tok, messages, add_generation_prompt=True, enable_thinking=None) == base_prompt
    assert render(tok, messages, add_generation_prompt=True, enable_thinking=False) == base_prompt
    assert render(tok, messages, add_generation_prompt=False, enable_thinking=False) == "<|im_start|>user\n2 + 2?<|im_end|>\n"
    # Opt-in empty-think variant prefills closed <think>\n\n</think>\n when enable_thinking=False.
    prev_tpl = tok.chat_template
    try:
        tok.chat_template = formats.CHAT_TEMPLATE_JINJA_EMPTY_THINK
        assert render(tok, messages, add_generation_prompt=True, enable_thinking=False) == base_prompt + "<think>\n\n</think>\n"
        assert render(tok, messages, add_generation_prompt=False, enable_thinking=False) == "<|im_start|>user\n2 + 2?<|im_end|>\n"
        with_tools = render(tok, messages, tools=[TOOL], add_generation_prompt=True, enable_thinking=False)
        assert with_tools.endswith("<|im_start|>assistant\n<think>\n\n</think>\n")
        assert formats.TOOLS_HEADER in with_tools
    finally:
        tok.chat_template = prev_tpl
    # Structured reasoning_content in assistant history turns (plain answer and tool calls).
    history = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "reasoning_content": "Need to call get_weather.",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
        },
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "reasoning_content": "Got sunny.", "content": "It is sunny."},
    ]
    assert render(tok, history) == (
        "<|im_start|>user\nweather?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nNeed to call get_weather.\n</think>\n"
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\nGot sunny.\n</think>\nIt is sunny.<|im_end|>\n"
    )
    # V1 template recognition covers current, empty-think opt-in, and pre-toggle templates (+ tool-dialogues variants).
    assert formats.is_v1_chat_template(formats.CHAT_TEMPLATE_JINJA)
    assert formats.is_v1_chat_template(formats.CHAT_TEMPLATE_JINJA_EMPTY_THINK)
    assert formats.is_v1_chat_template(formats.CHAT_TEMPLATE_JINJA_V1_PLAIN)
    assert formats.is_v1_tool_chat_template(formats.CHAT_TEMPLATE_JINJA + formats.TOOL_DIALOGUES_MARKER)
    assert formats.is_v1_tool_chat_template(formats.CHAT_TEMPLATE_JINJA_EMPTY_THINK + formats.TOOL_DIALOGUES_MARKER)
    assert formats.is_v1_tool_chat_template(formats.CHAT_TEMPLATE_JINJA_V1_PLAIN + formats.TOOL_DIALOGUES_MARKER)
    assert not formats.is_v1_chat_template("{{ bos_token }}{{ messages[0]['content'] }}")
    assert not formats.is_v1_tool_chat_template(formats.CHAT_TEMPLATE_JINJA)


def test_system_and_tools(tok):
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather?"}]
    assert render(tok, messages, tools=[TOOL], add_generation_prompt=True) == (
        "<|im_start|>system\nBe brief.\n\n" + TOOLS_BLOCK + "<|im_end|>\n"
        "<|im_start|>user\nweather?<|im_end|>\n<|im_start|>assistant\n"
    )
    # tools without a system message: the tools block is the whole system turn
    assert render(tok, messages[1:], tools=[TOOL]) == (
        "<|im_start|>system\n" + TOOLS_BLOCK + "<|im_end|>\n<|im_start|>user\nweather?<|im_end|>\n"
    )
    assert formats.TOOLS_HEADER in TOOLS_BLOCK and TOOLS_BLOCK.endswith(formats.TOOLS_FOOTER)
    assert formats.render_tools_block([TOOL]) == TOOLS_BLOCK
    assert formats.render_v1_chat_template(messages, tools=[TOOL], add_generation_prompt=True) == render(
        tok, messages, tools=[TOOL], add_generation_prompt=True
    )


def test_assistant_tool_calls_and_tool_responses(tok):
    messages = [
        {"role": "user", "content": "weather in Paris and Rome?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                {"type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}},
            ],
        },
        {"role": "tool", "content": "sunny"},
        {"role": "tool", "content": "rain"},
        {"role": "assistant", "content": "Paris is sunny, Rome has rain."},
    ]
    assert render(tok, messages) == (
        "<|im_start|>user\nweather in Paris and Rome?<|im_end|>\n"
        '<|im_start|>assistant\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome"}}\n</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\nrain\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nParis is sunny, Rome has rain.<|im_end|>\n"
    )
    with_content = [
        {"role": "assistant", "content": "Checking.", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
    ]
    assert render(tok, with_content) == (
        '<|im_start|>assistant\nChecking.\n<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call><|im_end|>\n'
    )
    # a tool call the template renders is exactly what parse_tool_calls reads back
    assert formats.render_tool_call("get_weather", {"city": "Paris"}) in render(tok, messages)


def test_unknown_role_is_rejected(tok):
    with pytest.raises(Exception, match="Only system, user, assistant and tool roles"):
        render(tok, [{"role": "narrator", "content": "x"}])


def test_template_renders_identically_without_trim_blocks_and_has_no_bos():
    env = ImmutableSandboxedEnvironment(undefined=jinja2.Undefined)  # trim_blocks/lstrip_blocks off, unlike transformers

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]},
        {"role": "tool", "content": "r"},
    ]
    out = env.from_string(formats.CHAT_TEMPLATE_JINJA).render(
        messages=messages, tools=[TOOL], add_generation_prompt=True
    )
    assert out.startswith("<|im_start|>system\nS\n\n# Tools") and out.endswith(
        '<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call><|im_end|>\n'
        "<|im_start|>user\n<tool_response>\nr\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
    )
    no_think = env.from_string(formats.CHAT_TEMPLATE_JINJA).render(
        messages=messages, tools=[TOOL], add_generation_prompt=True, enable_thinking=False
    )
    assert no_think == out
    no_think_empty = env.from_string(formats.CHAT_TEMPLATE_JINJA_EMPTY_THINK).render(
        messages=messages, tools=[TOOL], add_generation_prompt=True, enable_thinking=False
    )
    assert no_think_empty == out + "<think>\n\n</think>\n"
    assert "bos_token" not in formats.CHAT_TEMPLATE_JINJA and "\n\n\n" not in out and "\n\n\n" not in no_think


def test_fim_prompt_and_repo_context():
    assert formats.build_fim_prompt("def f(", "):\n    pass") == (
        "<|fim_prefix|>def f(<|fim_suffix|>):\n    pass<|fim_middle|>"
    )
    files = [("a.py", "x = 1\n"), ("pkg/b.py", "y = 2\n")]
    assert formats.build_repo_context(files, "org/repo") == (
        "<|repo_name|>org/repo\n<|file_sep|>a.py\nx = 1\n<|file_sep|>pkg/b.py\ny = 2\n"
    )
    assert formats.build_repo_context(dict(files)) == "<|file_sep|>a.py\nx = 1\n<|file_sep|>pkg/b.py\ny = 2\n"
    assert formats.build_file_document("a.py", "x = 1\n") == "<|file_sep|>a.py\nx = 1\n"
    assert formats.build_repo_fim_prompt(files[:1], "c.py", "pre", "suf", "org/repo") == (
        "<|repo_name|>org/repo\n<|file_sep|>a.py\nx = 1\n<|fim_prefix|>c.py\npre<|fim_suffix|>suf<|fim_middle|>"
    )
    with pytest.raises(ValueError):
        formats.build_repo_context([("only-a-path",)])


def test_parse_tool_calls_round_trip_and_robustness():
    text = "I will look.\n" + formats.render_tool_call("read", {"path": "a.py"}) + "\n" + formats.render_tool_call(
        "edit", {"path": "a.py", "old": "x", "new": "é"}
    )
    assert formats.parse_tool_calls(text) == [
        {"name": "read", "arguments": {"path": "a.py"}},
        {"name": "edit", "arguments": {"path": "a.py", "old": "x", "new": "é"}},
    ]
    assert formats.parse_tool_calls('<tool_call>   {"name":"t","arguments":{"k":[1,2]}}\n\n  </tool_call>') == [
        {"name": "t", "arguments": {"k": [1, 2]}}
    ]
    assert formats.parse_tool_calls('<tool_call>{"name": "t", "arguments": "{\\"k\\": 1}"}</tool_call>') == [
        {"name": "t", "arguments": {"k": 1}}
    ]
    assert formats.parse_tool_calls('<tool_call>{"name": "t"}</tool_call>') == [{"name": "t", "arguments": {}}]
    assert formats.parse_tool_calls("no calls here") == []

    bad = formats.parse_tool_calls('<tool_call>{not json}</tool_call><tool_call>[1]</tool_call>'
                                   '<tool_call>{"name": "t", "arguments": 3}</tool_call>'
                                   '<tool_call>{"name": "ok", "arguments": {}}</tool_call><tool_call>{"name": "cut"')
    assert [("error" in c) for c in bad] == [True, True, True, False, True]
    assert bad[3] == {"name": "ok", "arguments": {}}
    assert "invalid JSON" in bad[0]["error"] and bad[0]["raw"] == "{not json}"
    assert "unterminated" in bad[4]["error"]
    with pytest.raises(TypeError):
        formats.parse_tool_calls(None)


def test_ollama_modelfile_text():
    text = formats.build_ollama_modelfile("m.gguf", 4096, "chat")
    assert text.startswith("FROM ./m.gguf\nTEMPLATE \"\"\"") and "PARAMETER stop <|im_end|>" in text
    assert text.rstrip().endswith("PARAMETER num_ctx 4096")
    for needle in ("<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>", ".Tools", ".ToolCalls",
                   "<tool_response>", "<|im_start|>assistant"):
        assert needle in text
    base = formats.build_ollama_modelfile("m.gguf", 512, "base")
    assert "{{ .Prompt }}" in base and "stop" not in base
    with pytest.raises(ValueError):
        formats.build_ollama_modelfile("m.gguf", 0)
