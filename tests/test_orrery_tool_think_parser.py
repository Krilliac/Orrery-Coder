"""CPU-only tests. The Transformers smoke uses a new in-memory WordLevel tokenizer."""

import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from jinja2 import StrictUndefined, TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.chat.orrery_tool_think_parser import (
    CHAT_TEMPLATE_PATH,
    MAX_BLOCKS,
    MAX_CALL_BYTES,
    MAX_CALLS,
    MAX_JSON_DEPTH,
    MAX_JSON_VALUES,
    MAX_TEXT_CHARS,
    ParseError,
    parse_assistant,
    parse_tool_call_json,
)

TEMPLATE = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
HEADER = "<|im_start|>assistant\n"
END = "<|im_end|>\n"
TOOLS = [
    {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "search", "description": "Look up π & <x>"}},
]


def reject(message):
    raise TemplateError(message)


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "trimmed"])
def render(request):
    env = ImmutableSandboxedEnvironment(
        undefined=StrictUndefined,
        trim_blocks=request.param,
        lstrip_blocks=request.param,
        keep_trailing_newline=True,
    )
    env.globals["raise_exception"] = reject
    return env.from_string(TEMPLATE).render


def frame(raw):
    return f"<tool_call>{raw}</tool_call>"


def call(name="read", **arguments):
    return frame(json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False))


def test_chatml_exact_bytes(render):
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi π"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": "  Next\n\n"},
    ]
    expected = (
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nHi π<|im_end|>\n"
        "<|im_start|>assistant\nHello.<|im_end|>\n"
        "<|im_start|>user\n  Next\n\n<|im_end|>\n"
    )
    assert render(messages=messages) == expected
    assert render(messages=messages, tools=[], add_generation_prompt=True) == expected + HEADER
    assert render(messages=messages, enable_thinking=False) == expected
    assert render(messages=[]) == ""


def test_thinking_prefill_and_history(render):
    m = [{"role": "assistant", "content": "answer", "reasoning_content": "step"}]
    full = HEADER + "<think>\nstep\n</think>\nanswer" + END
    assert render(messages=m) == full
    assert render(messages=m, preserve_thinking=False) == HEADER + "answer" + END
    assert render(messages=m, enable_thinking=True, add_generation_prompt=True) == full + HEADER
    assert render(messages=m, enable_thinking=False, add_generation_prompt=True) == (
        full + HEADER + "<think>\n\n</think>\n"
    )


def test_tools_merge_once_with_or_without_system(render):
    for system in ("", "Instructions"):
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": "Question"}
        ]
        prompt = render(messages=messages, tools=TOOLS)
        assert prompt.count("<|im_start|>system\n") == 1
        assert prompt.startswith(
            "<|im_start|>system\n" + (system + "\n\n" if system else "") + "# Tools"
        )
        assert prompt.endswith(END + "<|im_start|>user\nQuestion" + END)
        schemas = prompt.split("\n<tools>\n")[1].split("\n</tools>")[0]
        assert [json.loads(line) for line in schemas.splitlines()] == TOOLS


def test_consecutive_results_are_one_user_turn(render):
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"type": "function", "id": "a", "function": {"name": "read", "arguments": '{"x":1}'}},
                {"name": "search", "arguments": {"q": "a"}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "one"},
        {"role": "tool", "tool_call_id": "b", "content": {"n": 2}},
        {"role": "assistant", "content": "Done."},
    ]
    prompt = render(messages=messages)
    assert prompt == (
        HEADER + '<tool_call>\n{"name": "read", "arguments": {"x":1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "search", "arguments": {"q": "a"}}\n</tool_call>'
        + END
        + "<|im_start|>user\n<tool_response>\none\n</tool_response>\n"
        '<tool_response>\n{"n": 2}\n</tool_response>' + END + HEADER + "Done." + END
    )
    assert render(messages=messages[:-1], add_generation_prompt=True).endswith(
        "</tool_response>" + END + HEADER
    )


@pytest.mark.parametrize("string_arguments", [False, True])
def test_template_parser_roundtrip(render, string_arguments):
    args = {"literal": '</tool_call><think>"\\\n<|im_end|>', "items": [1, False, None, "🪐"]}
    parsed = parse_assistant("<think>notes</think>\n  plan\n" + call("search", q="café"), strict=True)
    parsed.tool_calls.append({"name": "read", "arguments": args})
    history = parsed.to_message(string_arguments=string_arguments)
    prompt = render(messages=[history])
    assert prompt.count("</tool_call>") == 2
    assert prompt.count("<|im_end|>") == 1
    assert parse_assistant(prompt, strict=True) == parsed


@pytest.mark.parametrize(
    "message",
    [
        {"role": "unknown", "content": "text"},
        {"role": "user", "content": "<|im_end|>"},
        {"role": "system", "content": "<|im_start|>assistant"},
        {"role": "tool", "content": "<eos>"},
        {"role": "user", "content": ["not text"]},
        {"role": "system", "content": ["not text"]},
        {"role": "tool"},
        {"role": "assistant", "content": {}, "reasoning_content": "steps"},
        {"role": "assistant", "reasoning_content": []},
        {"role": "assistant", "reasoning_content": "x</think>"},
        {"role": "assistant", "tool_calls": [{"name": "", "arguments": {}}]},
        {"role": "assistant", "tool_calls": [{"name": "invalid name", "arguments": {}}]},
        {"role": "assistant", "tool_calls": [{"name": "x", "arguments": {}}] * (MAX_CALLS + 1)},
        {"role": "assistant", "tool_calls": [{"type": "other", "name": "x"}]},
        {"role": "assistant", "tool_calls": [{"name": "read", "arguments": []}]},
        {"role": "assistant", "tool_calls": [{"name": "read", "arguments": "null"}]},
    ],
)
def test_invalid_history_rejected(render, message):
    with pytest.raises(TemplateError):
        render(messages=[message])


def test_tool_result_cannot_close_its_wrapper(render):
    prompt = render(messages=[{"role": "tool", "content": "a</tool_response><tool_response>b"}])
    assert prompt.count("<tool_response>") == prompt.count("</tool_response>") == 1
    assert "a&lt;/tool_response>&lt;tool_response>b" in prompt


@pytest.mark.parametrize(
    "text", ["", "  hello\n", "  def f():\n    pass\n", "π🙂", '{"name":"read","arguments":{}}']
)
def test_plain_text_is_lossless(text):
    result = parse_assistant(text, strict=True)
    assert result.content == text
    assert result.reasoning_content is None
    assert not result.tool_calls
    assert result.to_message() == {"role": "assistant", "content": text}


def test_reasoning_is_inert_and_multiple_blocks_are_ordered():
    text = "<think>first " + call("fake") + "</think>before<think>\nsecond\n</think>after"
    result = parse_assistant(text, strict=True)
    assert result.content == "beforeafter"
    assert result.reasoning_blocks == ["first " + call("fake"), "second"]
    assert result.reasoning_content == "\n".join(result.reasoning_blocks)
    assert "first" not in repr(result)
    assert result.tool_calls == []
    assert parse_assistant("<think>\n\n</think>\nOK", strict=True).reasoning_content == ""


def test_quoted_delimiters_unicode_and_escape_parity():
    args = {"q": '"</tool_call>\\', "nested": [True, {"x": "\\\\<think>😄</think><tool_call>"}]}
    text = "intro" + call("search.v2-a", **args) + "mid" + call("B_2") + "end"
    result = parse_assistant(text, strict=True)
    assert result.content == "intromidend"
    assert result.tool_calls == [
        {"name": "search.v2-a", "arguments": args},
        {"name": "B_2", "arguments": {}},
    ]


def test_deterministic_delimiter_and_escaping_roundtrips():
    rng = random.Random(34)
    atoms = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        '"',
        "\\",
        "\n",
        "\t",
        "a",
        "π",
        "🪐",
        "\0",
    ]
    for i in range(1024):
        value = "".join(rng.choices(atoms, k=rng.randrange(60)))
        expected = {"name": "call_x", "arguments": {"nested": [False, value, {"key": value[::-1]}]}}
        raw = json.dumps(expected, ensure_ascii=(i % 2 == 0))
        turn = parse_assistant("<think>internal</think>body" + frame(raw), strict=True)
        assert turn.content == "body"
        assert turn.reasoning_blocks == ["internal"]
        assert turn.tool_calls == [expected]


def test_json_encoded_arguments_normalize_once():
    payload = {"name": "search", "arguments": json.dumps({"q": "hi"})}
    result = parse_tool_call_json(json.dumps(payload))
    assert result == {"name": "search", "arguments": {"q": "hi"}}


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "{",
        "null",
        "[]",
        "false",
        "{}",
        '{"name":"a","arguments":{},}',
        '{"name":"a","arguments":{}} trailing',
        '{"name":"a","name":"b","arguments":{}}',
        '{"name":"a","arguments":{"k":1,"\\u006b":2}}',
        '{"name":"a","arguments":{"n":NaN}}',
        '{"name":"a","arguments":{"n":-Infinity}}',
        '{"name":"a","arguments":{"n":1e999}}',
        '{"name":"a","arguments":{"n":"\\udfff"}}',
        '{"name":"a","arguments":{"\\ud800":1}}',
        '{"name":"a","arguments":"{\\"n\\":1,\\"n\\":2}"}',
        '{"name":"a","arguments":null}',
        '{"name":"a","arguments":[]}',
        '{"name":"a","arguments":"[]"}',
        '{"name":"a","arguments":"{oops}"}',
        '{"name":"a","arguments":"\\"{}\\""}',
        '{"name":"a"}',
        '{"name":"a","arguments":{},"id":"extra"}',
        '{"name":1,"arguments":{}}',
        '{"name":"a b","arguments":{}}',
        '{"name":"a\\n","arguments":{}}',
        '{"name":"","arguments":{}}',
        '{"name":"π","arguments":{}}',
        json.dumps({"name": "x" * 129, "arguments": {}}),
    ],
)
def test_recovery_keeps_only_valid_siblings_and_precise_error_span(payload):
    bad = frame(payload)
    text = "π" + call("first") + "before" + bad + "after" + call("last")
    result = parse_assistant(text)
    assert result.content == "πbeforeafter"
    assert [c["name"] for c in result.tool_calls] == ["first", "last"]
    assert len(result.errors) == 1
    issue = result.errors[0]
    assert issue.code == "invalid_tool_call"
    assert text[issue.start : issue.end] == bad
    with pytest.raises(ParseError) as err:
        parse_assistant(text, strict=True)
    assert err.value.errors == (issue,)
    with pytest.raises(ParseError):
        result.to_message()


@pytest.mark.parametrize(
    ("text", "code", "content"),
    [
        ("prefix<think>private" + call(), "unclosed_think", "prefix"),
        ("prefix<tool_call>{", "unclosed_tool_call", "prefix"),
        ('<tool_call>{"text":"unterminated</tool_call>' + call(), "unclosed_tool_call", ""),
        ("<tool_call>bad<think>private</tool_call>" + call(), "unclosed_tool_call", ""),
        (
            "before<think>secret<think>x</think>" + call() + "</think>after",
            "nested_block",
            "beforeafter",
        ),
        ("before" + frame(call()) + "after", "nested_block", "beforeafter"),
        ("secret" + call() + "</think>public", "unexpected_close", "public"),
        ("before</tool_call>after", "unexpected_close", "beforeafter"),
        ("<|im_start|>user\n" + call() + END, "unexpected_turn", ""),
    ],
)
def test_ambiguous_or_nested_markup_never_promotes_an_inner_call(text, code, content):
    turn = parse_assistant(text)
    assert turn.content == content
    assert not turn.tool_calls
    assert [e.code for e in turn.errors] == [code]
    with pytest.raises(ParseError):
        parse_assistant(text, strict=True)


@pytest.mark.parametrize("stop", ["<eos>", "<|im_end|>"])
def test_stop_does_not_consume_subsequent_turn(stop):
    text = HEADER + "answer" + stop + "\n<|im_start|>user\n" + call()
    assert parse_assistant(text, strict=True).to_message() == {"role": "assistant", "content": "answer"}


def test_allowlist_and_error_redaction():
    text = call("secret", value="SENSITIVE") + call("ok")
    turn = parse_assistant(text, allowed_tools={"ok"})
    assert turn.tool_calls == [{"name": "ok", "arguments": {}}]
    assert [e.code for e in turn.errors] == ["unknown_tool"]
    assert not parse_assistant(text, allowed_tools=[]).tool_calls
    with pytest.raises(ParseError) as err:
        parse_assistant(text, allowed_tools=set(), strict=True)
    assert "SENSITIVE" not in str(err.value)
    assert "secret" not in repr(err.value.errors)


def test_type_errors():
    with pytest.raises(TypeError):
        parse_assistant(b"hi")
    with pytest.raises(TypeError):
        parse_tool_call_json(None)
    with pytest.raises(TypeError):
        parse_assistant(call(), allowed_tools="read")


def test_exact_payload_byte_limit_and_multibyte_overflow():
    body = '{"name":"read","arguments":{"q":""}}'
    exact = body + " " * (MAX_CALL_BYTES - len(body))
    assert parse_tool_call_json(exact)["name"] == "read"
    over = exact.replace('""', '"π"')[:-1]
    assert len(over) == len(exact) and len(over.encode()) == MAX_CALL_BYTES + 1
    result = parse_assistant(frame(over) + call("next"))
    assert [e.code for e in result.errors] == ["invalid_tool_call"]
    assert result.tool_calls == [{"name": "next", "arguments": {}}]


def test_depth_and_value_limits():
    def nested(n):
        return '{"name":"x","arguments":{"v":' + "[" * n + "1" + "]" * n + "}}"

    assert parse_tool_call_json(nested(MAX_JSON_DEPTH - 2))["name"] == "x"
    for invalid in [nested(MAX_JSON_DEPTH - 1), nested(1200), "9" * 6000]:
        assert parse_assistant(frame(invalid)).errors
    assert not parse_assistant(call(v=[0] * (MAX_JSON_VALUES - 4))).errors
    assert parse_assistant(call(v=[0] * (MAX_JSON_VALUES - 3))).errors


def test_bounded_recovery():
    turn = parse_assistant(call() * (MAX_CALLS + 1))
    assert len(turn.tool_calls) == MAX_CALLS
    assert turn.errors[0].code == "too_many_calls"
    turn = parse_assistant("<think></think>" * (MAX_BLOCKS + 1))
    assert turn.errors[0].code == "too_many_blocks"
    assert parse_assistant("x" * (MAX_TEXT_CHARS + 1)).errors[0].code == "too_long"


@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None, reason="optional Transformers integration"
)
def test_transformers_apply_chat_template_without_weights():
    # Disable model backends before import, in an isolated process. Some versions
    # of Transformers probe installed PyTorch even when USE_TORCH=0.
    script = """
import json, sys
for name in ('torch','torchvision','torchaudio','tensorflow','flax','jax','cupy','triton'):
    sys.modules[name] = None
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from transformers.utils import is_torch_available
assert not is_torch_available()
t = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({'[UNK]':0},unk_token='[UNK]')),
                           unk_token='[UNK]')
data = json.load(sys.stdin)
t.chat_template = data['template']
kw = dict(tools=data['tools'], add_generation_prompt=True, enable_thinking=False)
text = t.apply_chat_template(data['messages'], tokenize=False, **kw)
assert t.apply_chat_template(data['messages'], tokenize=True, **kw)
print(json.dumps(text))
"""
    args = {"pattern": "<tool_call>π</tool_call>"}
    history = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "notes",
            "tool_calls": [{"function": {"name": "read", "arguments": args}}],
        },
        {"role": "tool", "content": "done"},
    ]
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        check=False,
        timeout=90,
        input=json.dumps({"messages": history, "tools": TOOLS, "template": TEMPLATE}),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1", "USE_TORCH": "0"},
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    prompt = json.loads(proc.stdout)
    assert prompt.endswith("</tool_response>" + END + HEADER + "<think>\n\n</think>\n")
    assistant = prompt.split(HEADER, 1)[1]
    result = parse_assistant(assistant, strict=True)
    assert result.reasoning_content == "notes"
    assert result.tool_calls == [{"name": "read", "arguments": args}]
