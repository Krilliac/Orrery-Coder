"""Orrery runtime format, version 1: the single source of truth for special tokens, chat, tools and FIM.

The goal is that an Orrery checkpoint loads and talks with zero custom code in llama.cpp (``--jinja``), Ollama,
vLLM, Hugging Face transformers, LM Studio, editor FIM plugins and Sonder Inference. It gets there by being
byte-compatible with conventions those stacks already parse:

- Chat is ChatML with text role names (``<|im_start|>assistant\\n...<|im_end|>\\n``), Qwen2.5 style.
- Tools are the Hermes / Qwen2.5 convention: ``<tools>`` JSON schemas in the system turn, calls as
  ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``, results as ``<tool_response>`` inside a user turn.
- Fill-in-the-middle is Qwen2.5-Coder PSM with ``<|repo_name|>`` / ``<|file_sep|>`` repository context.

Everything here is pure Python with no heavy imports, so tokenizer builders, the post-trainer and the
exporters can all import it. Nothing in this module may mention a BOS token: chat prompts carry no BOS
(Qwen convention); ``export_gguf`` sets ``add_bos_token`` to match.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

FORMAT_VERSION = 1

# Ids 0..39 are fixed forever. Ids 6-9 are kept for vocabulary stability but the chat template does not use them.
# Ids 10/11/12 keep the sentinels that ``data_pipeline.apply_fim_row`` already writes: (prefix, suffix, middle).
SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",  # 0
    "<bos>",  # 1
    "<eos>",  # 2
    "<unk>",  # 3
    "<|im_start|>",  # 4
    "<|im_end|>",  # 5
    "<|system|>",  # 6 (legacy, unused by the template)
    "<|user|>",  # 7 (legacy, unused by the template)
    "<|assistant|>",  # 8 (legacy, unused by the template)
    "<|tool|>",  # 9 (legacy, unused by the template)
    "<|fim_prefix|>",  # 10
    "<|fim_suffix|>",  # 11
    "<|fim_middle|>",  # 12
    "<|fim_pad|>",  # 13
    "<|repo_name|>",  # 14
    "<|file_sep|>",  # 15
    "<tool_call>",  # 16
    "</tool_call>",  # 17
    "<tool_response>",  # 18
    "</tool_response>",  # 19
    "<think>",  # 20
    "</think>",  # 21
) + tuple(f"<|reserved_{i}|>" for i in range(18))  # 22..39

NUM_SPECIAL_TOKENS = 40
if len(SPECIAL_TOKENS) != NUM_SPECIAL_TOKENS or len(set(SPECIAL_TOKENS)) != NUM_SPECIAL_TOKENS:
    raise RuntimeError("SPECIAL_TOKENS must be 40 distinct names")

SPECIAL_TOKEN_IDS: dict[str, int] = {name: i for i, name in enumerate(SPECIAL_TOKENS)}

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE, FIM_PAD = "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>"
REPO_NAME, FILE_SEP = "<|repo_name|>", "<|file_sep|>"
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"
TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE = "<tool_response>", "</tool_response>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"

PAD_ID, BOS_ID, EOS_ID, UNK_ID = (SPECIAL_TOKEN_IDS[t] for t in (PAD, BOS, EOS, UNK))
IM_START_ID, IM_END_ID = SPECIAL_TOKEN_IDS[IM_START], SPECIAL_TOKEN_IDS[IM_END]
FIM_IDS = (SPECIAL_TOKEN_IDS[FIM_PREFIX], SPECIAL_TOKEN_IDS[FIM_SUFFIX], SPECIAL_TOKEN_IDS[FIM_MIDDLE])  # (10, 11, 12)

# Chat generation stops at <|im_end|>; <eos> also stops a base-style continuation (generation_config.json lists both).
CHAT_STOP_TOKEN_IDS: tuple[int, ...] = (IM_END_ID,)
GENERATION_EOS_TOKEN_IDS: tuple[int, ...] = (IM_END_ID, EOS_ID)

# Qwen3 marks these as ordinary (non-special) added tokens, and llama.cpp tool-call parsing relies on them being
# rendered in output, so exporters give them USER_DEFINED / ``special: false`` instead of CONTROL.
TEXT_VISIBLE_MARKERS: tuple[str, ...] = (
    TOOL_CALL_OPEN, TOOL_CALL_CLOSE, TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE, THINK_OPEN, THINK_CLOSE,
)

# Markers a conversation's own text may not contain (they would forge structure).
RESERVED_CONTENT_MARKERS: tuple[str, ...] = (IM_START, IM_END, BOS, EOS)

TOOLS_HEADER = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
TOOLS_FOOTER = (
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
    "</tool_call>"
)


def chat_template_tojson(value: Any) -> str:
    """JSON text matching transformers ``apply_chat_template`` ``tojson`` (``ensure_ascii=False``, default separators)."""
    return json.dumps(value, ensure_ascii=False)


def render_tools_block(tools: Sequence[Any]) -> str:
    """Canonical ``<tools>`` block exactly as ``CHAT_TEMPLATE_JINJA`` emits it for a non-empty tools list."""
    if not tools:
        return ""
    return TOOLS_HEADER + "".join("\n" + chat_template_tojson(tool) for tool in tools) + TOOLS_FOOTER


def render_v1_chat_template(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Any] | None = None,
    add_generation_prompt: bool = False,
) -> str:
    """Render ``messages`` with ``CHAT_TEMPLATE_JINJA`` the same way the eval / serving template does."""
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(undefined=jinja2.Undefined)

    def raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **_kw: chat_template_tojson(x)
    return env.from_string(CHAT_TEMPLATE_JINJA).render(
        messages=list(messages),
        tools=list(tools) if tools else None,
        add_generation_prompt=add_generation_prompt,
    )

# Every line starts with a ``{%-`` / ``{{-`` tag so all layout whitespace is stripped identically by Jinja
# (transformers, trim_blocks on or off) and llama.cpp's minja. Do not add comments or a BOS reference.
# Supports optional ``message['reasoning_content']`` in assistant history turns (which llama.cpp's differential
# autoparser uses via ``compare_reasoning_presence`` to auto-detect ``<think>``/``</think>`` and split
# ``reasoning_content``). Leaves ``add_generation_prompt`` as clean ``<|im_start|>assistant\n`` so models not
# explicitly SFT'd on empty ``<think>\n\n</think>\n`` prefills stay in-distribution when ``enable_thinking=false``
# is passed (see ``CHAT_TEMPLATE_JINJA_EMPTY_THINK`` for future checkpoints trained on empty-think prefills).
CHAT_TEMPLATE_JINJA = (
    r"""
{%- set first_is_system = messages | length > 0 and messages[0]['role'] == 'system' %}
{%- if first_is_system and messages[0]['content'] %}
    {%- set system_content = messages[0]['content'] %}
{%- else %}
    {%- set system_content = '' %}
{%- endif %}
{%- if tools %}
    {{- '<|im_start|>system' }}
    {%- if system_content %}
        {{- '\n' + system_content }}
    {%- endif %}
    {{- ('\n\n' if system_content else '\n') + "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- '\n' }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- elif system_content %}
    {{- '<|im_start|>system\n' + system_content + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
    {%- if message['role'] == 'system' %}
        {%- if not loop.first %}
            {{- '<|im_start|>system\n' + message['content'] + '<|im_end|>\n' }}
        {%- endif %}
    {%- elif message['role'] == 'user' %}
        {{- '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' }}
    {%- elif message['role'] == 'assistant' %}
        {{- '<|im_start|>assistant\n' }}
        {%- if message['reasoning_content'] is defined and message['reasoning_content'] %}
            {{- '<think>\n' + message['reasoning_content'] + '\n</think>\n' }}
        {%- endif %}
        {%- if message['content'] %}
            {{- message['content'] }}
        {%- endif %}
        {%- if message['tool_calls'] %}
            {%- for tool_call in message['tool_calls'] %}
                {%- set fn = tool_call['function'] if tool_call['function'] is defined else tool_call %}
                {%- set fn_args = fn['arguments'] if fn['arguments'] is defined else {} %}
                {%- if message['content'] or not loop.first %}
                    {{- '\n' }}
                {%- endif %}
                {{- '<tool_call>\n{"name": "' + fn['name'] + '", "arguments": ' }}
                {%- if fn_args is string %}
                    {{- fn_args }}
                {%- else %}
                    {{- fn_args | tojson }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message['role'] == 'tool' %}
        {%- if loop.first or messages[loop.index0 - 1]['role'] != 'tool' %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' + (message['content'] if message['content'] is string else message['content'] | tojson) + '\n</tool_response>' }}
        {%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Only system, user, assistant and tool roles are supported') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"""
).strip()

# Opt-in Qwen3-style empty-think prefill variant for checkpoints explicitly SFT'd on empty ``<think>\n\n</think>\n``
# turns when ``enable_thinking=false`` (e.g., future Option A FlexOlmo MoE SFT).
CHAT_TEMPLATE_JINJA_EMPTY_THINK = CHAT_TEMPLATE_JINJA.replace(
    "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n{%- endif %}",
    "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n"
    "    {%- if enable_thinking is defined and enable_thinking == false %}\n"
    "        {{- '<think>\\n\\n</think>\\n' }}\n"
    "    {%- endif %}\n{%- endif %}",
)

# Earlier v1 checkpoints (before the optional ``reasoning_content`` / ``enable_thinking`` extensions) carry this
# exact template; keep recognizing it so GGUF Modelfile emission and posttrain resume stay backwards compatible.
CHAT_TEMPLATE_JINJA_V1_PLAIN = CHAT_TEMPLATE_JINJA.replace(
    "        {%- if message['reasoning_content'] is defined and message['reasoning_content'] %}\n"
    "            {{- '<think>\\n' + message['reasoning_content'] + '\\n</think>\\n' }}\n"
    "        {%- endif %}\n",
    "",
)

TOOL_DIALOGUES_MARKER = "\n{#- orrery:tool-dialogues #}"
V1_CHAT_TEMPLATES: tuple[str, ...] = (
    CHAT_TEMPLATE_JINJA,
    CHAT_TEMPLATE_JINJA + TOOL_DIALOGUES_MARKER,
    CHAT_TEMPLATE_JINJA_EMPTY_THINK,
    CHAT_TEMPLATE_JINJA_EMPTY_THINK + TOOL_DIALOGUES_MARKER,
    CHAT_TEMPLATE_JINJA_V1_PLAIN,
    CHAT_TEMPLATE_JINJA_V1_PLAIN + TOOL_DIALOGUES_MARKER,
)
V1_TOOL_CHAT_TEMPLATES: tuple[str, ...] = (
    CHAT_TEMPLATE_JINJA + TOOL_DIALOGUES_MARKER,
    CHAT_TEMPLATE_JINJA_EMPTY_THINK + TOOL_DIALOGUES_MARKER,
    CHAT_TEMPLATE_JINJA_V1_PLAIN + TOOL_DIALOGUES_MARKER,
)


def is_v1_chat_template(template: str | None) -> bool:
    """True when ``template`` matches any Orrery runtime format v1 chat template."""
    return isinstance(template, str) and template.strip() in V1_CHAT_TEMPLATES


def is_v1_tool_chat_template(template: str | None) -> bool:
    """True when ``template`` is an Orrery runtime format v1 tool-dialogues chat template."""
    return isinstance(template, str) and template.strip() in V1_TOOL_CHAT_TEMPLATES


assert "bos_token" not in CHAT_TEMPLATE_JINJA and "eos_token" not in CHAT_TEMPLATE_JINJA


# --------------------------------------------------------------------------------------------------------------
# Fill-in-the-middle (Qwen2.5-Coder PSM) and repository context
# --------------------------------------------------------------------------------------------------------------


def build_fim_prompt(prefix: str, suffix: str) -> str:
    """PSM prompt. Pretraining (``apply_fim_row``) does not teach an end-of-middle token: the middle is usually
    followed directly by the next document's ``<bos>``. Callers must bound the completion themselves (a token
    limit or stop sequences such as ``<bos>``, ``<eos>``, ``<|fim_pad|>``, ``<|file_sep|>``)."""
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"


def _file_items(files: Mapping[str, str] | Iterable[Sequence[str]]) -> list[tuple[str, str]]:
    items = list(files.items()) if isinstance(files, Mapping) else [tuple(f) for f in files]
    out: list[tuple[str, str]] = []
    for item in items:
        if len(item) != 2 or not isinstance(item[0], str) or not isinstance(item[1], str):
            raise ValueError("files must be a mapping or a sequence of (path, code) string pairs")
        out.append((item[0], item[1]))
    return out


def build_repo_context(files: Mapping[str, str] | Iterable[Sequence[str]], repo_name: str | None = None) -> str:
    """``<|repo_name|>{name}\\n<|file_sep|>{path}\\n{code}<|file_sep|>{path2}\\n{code2}...``

    ``repo_name`` is optional (the header is omitted without it); the pretraining file header is
    ``<|file_sep|>{path}\\n{code}``.
    """
    parts: list[str] = []
    if repo_name is not None:
        parts.append(f"{REPO_NAME}{repo_name}\n")
    for path, code in _file_items(files):
        parts.append(f"{FILE_SEP}{path}\n{code}")
    return "".join(parts)


def build_repo_fim_prompt(
    files: Mapping[str, str] | Iterable[Sequence[str]],
    target_path: str,
    prefix: str,
    suffix: str,
    repo_name: str | None = None,
) -> str:
    """Repository-level FIM: context files, then the target file as ``<|fim_prefix|>{path}\\n{prefix}...``."""
    context = build_repo_context(files, repo_name)
    return f"{context}{FIM_PREFIX}{target_path}\n{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"


# Llama-3 / llama.cpp ``llama-bpe`` pre-tokenizer split regex (single source of truth for the tokenizer builder and
# the GGUF exporter): contractions, letter runs with one optional leading non-letter, 1-3 digit groups, punctuation
# runs, newline runs and whitespace.
LLAMA3_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def build_file_document(path: str, code: str) -> str:
    """One pretraining file document: ``<|file_sep|>{path}\\n{code}``."""
    return f"{FILE_SEP}{path}\n{code}"


# --------------------------------------------------------------------------------------------------------------
# Tool calls
# --------------------------------------------------------------------------------------------------------------


# train_lm's default tokenizer registers 64 specials (``<|reserved_18|>`` .. ``<|reserved_41|>`` beyond the 40 fixed
# names), and any ``<|name|>`` may be special in some tokenizer, so every ``<|word|>`` plus the fixed non-pipe names
# counts as a control-token start. ``EXTRA_RESERVED_NAMES`` lists the extra reserved names for substring validators.
EXTRA_RESERVED_NAMES: tuple[str, ...] = tuple(f"<|reserved_{i}|>" for i in range(18, 64))
_MARKER_START_RE = re.compile(
    r"<(?=\|\w+\|>|/?(?:" + "|".join(re.escape(t.strip("<>").lstrip("/")) for t in SPECIAL_TOKENS if "|" not in t)
    + r")>)"
)


def dumps_json(value: Any, *, compact: bool = False) -> str:
    """The one canonical JSON text for tool-call arguments and tool observations.

    Plain ``json.dumps(..., ensure_ascii=False)``, which is what ``jinja2``'s ``tojson``-free Hermes renderers,
    llama.cpp ``--jinja`` and Sonder Inference's Hermes parser produce and accept, with a single exception: a ``<``
    that would start a control-token name (``<|im_end|>``, ``<tool_call>``, ...) is written ``\\u003c`` so file
    contents can never forge conversation structure. Every other ``<`` or ``>`` (``a < b``, ``List<int>``) stays
    literal, so training text matches what a stock runtime generates (the template's own ``tojson`` of history arguments writes
    markers literally; that path is guarded by the validators, which reject marker text in messages). ``json.loads`` of the result is lossless.
    ``<`` only occurs inside JSON strings, so the substitution cannot touch structure.
    """
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":") if compact else None)
    return _MARKER_START_RE.sub(lambda _m: "\\u003c", text)


def tool_call_correction_message() -> str:
    """User turn sent after an unparsable tool call. Control-token names may not appear in user text, so the
    ``<tool_call>`` wrapper is described by its tag name rather than written out."""
    tag = TOOL_CALL_OPEN.strip("<>")
    return (
        f"The preceding answer was not a valid tool call. Reply with exactly one call: a JSON object with a "
        f'"name" string and an "arguments" object, wrapped in {tag} tags, as described in the system prompt.'
    )


def render_tool_call(name: str, arguments: Any) -> str:
    """One assistant call exactly as the chat template renders it (arguments via :func:`dumps_json`)."""
    args = arguments if isinstance(arguments, str) else dumps_json(arguments)
    return f'{TOOL_CALL_OPEN}\n{{"name": "{name}", "arguments": {args}}}\n{TOOL_CALL_CLOSE}'


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Every ``<tool_call>`` block in ``text`` as ``{"name", "arguments"}``, in order.

    Whitespace around and inside the block is tolerated. A block that is not valid JSON, is not an object with a
    string ``name``, has non-object ``arguments``, or is never closed yields ``{"error": <message>, "raw": <text>}``
    in its slot instead of raising, so a caller can feed the error back to the model.
    """
    if not isinstance(text, str):
        raise TypeError("parse_tool_calls expects text")
    calls: list[dict[str, Any]] = []
    open_len = len(TOOL_CALL_OPEN)
    close_len = len(TOOL_CALL_CLOSE)
    last_end = 0
    while True:
        open_idx = text.find(TOOL_CALL_OPEN, last_end)
        if open_idx < 0:
            break
        body_start = open_idx + open_len
        close_idx = text.find(TOOL_CALL_CLOSE, body_start)
        if close_idx < 0:
            calls.append({"error": "unterminated <tool_call> block", "raw": text[body_start:].strip()})
            break
        calls.append(_parse_one_call(text[body_start:close_idx].strip()))
        last_end = close_idx + close_len
    return calls


def _parse_one_call(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        return {"error": f"invalid JSON in <tool_call>: {exc}", "raw": raw}
    if not isinstance(value, dict) or not isinstance(value.get("name"), str) or not value["name"]:
        return {"error": "<tool_call> must be a JSON object with a string 'name'", "raw": raw}
    arguments = value.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (json.JSONDecodeError, RecursionError):
            return {"error": "'arguments' must be a JSON object", "raw": raw}
    if not isinstance(arguments, dict):
        return {"error": "'arguments' must be a JSON object", "raw": raw}
    return {"name": value["name"], "arguments": arguments}


# --------------------------------------------------------------------------------------------------------------
# Ollama Modelfile (Go template equivalent of the chat + tools + FIM formats)
# --------------------------------------------------------------------------------------------------------------

# Modelled on the official qwen2.5-coder Ollama template. Every newline that is part of the output is written as
# {{ "\n" }} and every action trims its surrounding source whitespace, so the layout below is cosmetic only.
# A message list renders exactly like CHAT_TEMPLATE_JINJA, except that a trailing assistant message is left open
# (no <|im_end|>) so Ollama can continue it, as the official template does.
OLLAMA_CHAT_TEMPLATE = r'''
{{- if .Suffix -}}
<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>
{{- else if .Messages -}}
{{- if or .System .Tools -}}
<|im_start|>system
{{- if .System }}{{ "\n" }}{{ .System }}{{ end }}
{{- if .Tools }}{{ if .System }}{{ "\n\n" }}{{ else }}{{ "\n" }}{{ end }}# Tools{{ "\n\n" }}You may call one or more functions to assist with the user query.{{ "\n\n" }}You are provided with function signatures within <tools></tools> XML tags:{{ "\n" }}<tools>
{{- range .Tools }}{{ "\n" }}{"type": "function", "function": {{ .Function }}}
{{- end }}{{ "\n" }}</tools>{{ "\n\n" }}For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:{{ "\n" }}<tool_call>{{ "\n" }}{"name": <function-name>, "arguments": <args-json-object>}{{ "\n" }}</tool_call>
{{- end }}<|im_end|>{{ "\n" }}
{{- end }}
{{- $prev := "" }}
{{- range $i, $m := .Messages }}
{{- if and (eq $prev "tool") (ne $m.Role "tool") }}<|im_end|>{{ "\n" }}{{ end }}
{{- if eq $m.Role "user" }}<|im_start|>user{{ "\n" }}{{ $m.Content }}<|im_end|>{{ "\n" }}
{{- else if eq $m.Role "assistant" }}<|im_start|>assistant{{ "\n" }}{{ $m.Content }}
{{- range $j, $c := $m.ToolCalls }}{{ if or $m.Content (gt $j 0) }}{{ "\n" }}{{ end }}<tool_call>{{ "\n" }}{"name": "{{ $c.Function.Name }}", "arguments": {{ $c.Function.Arguments }}}{{ "\n" }}</tool_call>
{{- end }}
{{- if ne (len (slice $.Messages $i)) 1 }}<|im_end|>{{ "\n" }}{{ end }}
{{- else if eq $m.Role "tool" }}{{ if ne $prev "tool" }}<|im_start|>user{{ end }}{{ "\n" }}<tool_response>{{ "\n" }}{{ $m.Content }}{{ "\n" }}</tool_response>
{{- end }}
{{- $prev = $m.Role }}
{{- end }}
{{- if eq $prev "tool" }}<|im_end|>{{ "\n" }}{{ end }}
{{- if ne $prev "assistant" }}<|im_start|>assistant{{ "\n" }}{{ end }}
{{- else -}}
{{- if .System }}<|im_start|>system{{ "\n" }}{{ .System }}<|im_end|>{{ "\n" }}{{ end }}
{{- if .Prompt }}<|im_start|>user{{ "\n" }}{{ .Prompt }}<|im_end|>{{ "\n" }}{{ end }}
{{- "<|im_start|>assistant\n" }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}
{{- end -}}
'''.strip()

OLLAMA_BASE_TEMPLATE = "{{ .Prompt }}"


def build_ollama_modelfile(gguf_name: str, num_ctx: int, role: str = "chat") -> str:
    """Modelfile text for ``ollama create`` placed next to the GGUF (``FROM`` is relative to the Modelfile)."""
    if role not in ("chat", "base"):
        raise ValueError(f"role must be 'chat' or 'base', got {role!r}")
    if '"""' in OLLAMA_CHAT_TEMPLATE:
        raise RuntimeError("the Ollama template may not contain a triple quote")
    if not isinstance(num_ctx, int) or isinstance(num_ctx, bool) or num_ctx < 1:
        raise ValueError(f"num_ctx must be a positive integer, got {num_ctx!r}")
    template = OLLAMA_CHAT_TEMPLATE if role == "chat" else OLLAMA_BASE_TEMPLATE
    lines = [f"FROM ./{gguf_name}", f'TEMPLATE """{template}"""']
    if role == "chat":
        lines.append(f"PARAMETER stop {IM_END}")
    lines.append(f"PARAMETER num_ctx {num_ctx}")
    return "\n".join(lines) + "\n"
