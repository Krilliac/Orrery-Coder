"""Role and action contract for bounded, evidence-driven Orrery coding sessions."""
import contextlib
import json
import re

from orrery import formats

TOOL_SYSTEM = (
    "You are Orrery, a curious coding collaborator. Investigate the task using the available workspace tools. "
    "Respond with one JSON action per turn: {\"tool\":\"name\",\"args\":{...}}. "
    "shell takes dialect (bash, sh, or powershell) and argv. Bash/sh support pwd, ls, cat, grep -F. "
    "PowerShell supports Get-Location, Get-ChildItem, Get-Content and Select-String -SimpleMatch. "
    "read takes path; edit takes path, old and new; docs takes query; tests takes no arguments. "
    "Read evidence before changing code. Use actual tool results to debug and verify your work. "
    "final takes answer, confidence (low, medium or high) and optional status "
    "(complete, needs_clarification or blocked). A high-confidence fix needs relevant passing tests. "
    "When information is missing, look it up or say what you still need."
)
# Orrery runtime format v1 speaks the Hermes/Qwen2.5 tool convention: the tools below are declared in the system
# turn (``<tools>``), the model answers with one ``<tool_call>{"name": ..., "arguments": ...}</tool_call>`` block and
# results come back as ``<tool_response>``. ``TOOL_SYSTEM`` above is the pre-v1 JSON-action prompt; it is rewritten
# to ``TOOL_SYSTEM_HERMES`` automatically when a dialogue is rendered in the v1 format.
TOOL_SYSTEM_HERMES = (
    "You are Orrery, a curious coding collaborator. Investigate the task using the available workspace tools. "
    "Call one tool per turn. Read evidence before changing code. Use actual tool results to debug and verify your work. "
    "A high-confidence fix needs relevant passing tests. "
    "When information is missing, look it up or say what you still need. Finish by calling final."
)
ACTIONS = frozenset(("shell","read","edit","tests","docs","final"))
CONFIDENCE = {"low":.25,"medium":.60,"high":.90}


def _tool(name,description,properties,required):
    return {"type":"function","function":{"name":name,"description":description,
            "parameters":{"type":"object","properties":properties,"required":required}}}


def _builtin_tools():
    string={"type":"string"}
    return [
        _tool("shell","Run a restricted read-only shell command (bash/sh: pwd, ls, cat, grep -F; powershell: Get-Location, "
              "Get-ChildItem, Get-Content, Select-String -SimpleMatch).",
              {"dialect":{"type":"string","enum":["bash","sh","powershell"]},"argv":{"type":"array","items":string}},["dialect","argv"]),
        _tool("read","Read a workspace file.",{"path":string},["path"]),
        _tool("edit","Replace one exact occurrence of old with new in a workspace file.",
              {"path":string,"old":string,"new":string},["path","old","new"]),
        _tool("tests","Run the visible tests.",{},[]),
        _tool("docs","Search the offline documentation.",{"query":string},["query"]),
        _tool("final","Finish with an answer.",
              {"answer":string,"confidence":{"type":"string","enum":["low","medium","high"]},
               "status":{"type":"string","enum":["complete","needs_clarification","blocked"]},"result":{"type":"object"}},
              ["answer","confidence"]),
    ]


def _tooluse_tools():
    string={"type":"string"}
    return [
        _tool("run","Run a script in a fresh shell inside the working directory; returns exit code, stdout and stderr.",
              {"shell":{"type":"string","enum":["bash","pwsh","cmd"]},"script":string,"timeout_s":{"type":"number"}},
              ["shell","script"]),
        _tool("read_file","Read a text file relative to the working directory.",{"path":string},["path"]),
        _tool("write_file","Write a text file relative to the working directory (replaces an existing file).",
              {"path":string,"content":string},["path","content"]),
        _tool("final","Finish with an answer, or ask the user before a destructive step.",
              {"answer":string,"confidence":{"type":"string","enum":["low","medium","high"]},
               "status":{"type":"string","enum":["complete","needs_clarification","blocked"]}},
              ["answer","confidence"]),
    ]


# One registry of declared tool sets. Naming convention (checked by schema_problems): snake_case ``verb`` or
# ``verb_object`` names; a ``shell`` argument enumerates only bash, pwsh and cmd; ``final`` is the only terminal tool
# and is always declared; every name an assistant calls must be declared in the active schema (parse_action).
BUILTIN_SCHEMA="builtin"
TOOLUSE_SCHEMA="tooluse"
SHELL_NAMES=("bash","pwsh","cmd")
_NAME_RE=re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
_SCHEMAS={}
_active=BUILTIN_SCHEMA  # process-global (set once at start-up by posttrain_code, or scoped by use_schema); not thread-safe


def schema_problems(tools):
    """Every way ``tools`` breaks the naming convention (empty list: it conforms)."""
    problems=[]
    names=[]
    for tool in tools:
        function=tool.get("function",{}) if isinstance(tool,dict) else {}
        name=function.get("name")
        if not isinstance(name,str) or not _NAME_RE.fullmatch(name):
            problems.append(f"tool name {name!r} is not snake_case")
            continue
        names.append(name)
        properties=function.get("parameters",{}).get("properties",{})
        shell=properties.get("shell")
        if isinstance(shell,dict) and "enum" in shell and not set(shell["enum"])<=set(SHELL_NAMES):
            problems.append(f"{name}: shell enum {shell['enum']!r} is not a subset of {list(SHELL_NAMES)}")
    if len(set(names))!=len(names):
        problems.append("duplicate tool names")
    if "final" not in names:
        problems.append("final is not declared")
    return problems


def register_schema(name,tools_fn):
    """Register a named tool set; raises ValueError when it breaks the convention or the name is taken."""
    if name in _SCHEMAS:
        raise ValueError(f"tool schema {name!r} is already registered")
    tools=tools_fn()
    problems=schema_problems(tools)
    if problems:
        raise ValueError(f"tool schema {name!r}: "+"; ".join(problems))
    _SCHEMAS[name]={"tools":tools_fn,"actions":frozenset(t["function"]["name"] for t in tools)}


register_schema(BUILTIN_SCHEMA,_builtin_tools)
register_schema(TOOLUSE_SCHEMA,_tooluse_tools)
if _SCHEMAS[BUILTIN_SCHEMA]["actions"]!=ACTIONS:
    raise RuntimeError("builtin tool schema and ACTIONS disagree")


def schema_names():
    return sorted(_SCHEMAS)


def schema_actions(name):
    if name not in _SCHEMAS:
        raise ValueError(f"unknown tool schema {name!r}; known: {schema_names()}")
    return _SCHEMAS[name]["actions"]


def active_schema():
    return _active


def set_schema(name):
    """Select the schema ``hermes_tools`` declares and ``parse_action`` accepts (default: ``builtin``)."""
    global _active
    schema_actions(name)
    _active=name


@contextlib.contextmanager
def use_schema(name):
    """Select ``name`` for the ``with`` block and restore the previous schema on exit."""
    previous=_active
    set_schema(name)
    try:
        yield
    finally:
        set_schema(previous)


def hermes_tools(name=None):
    """The declared tool schemas (OpenAI function format) rendered into the system turn by the v1 chat template."""
    name=name or active_schema()
    schema_actions(name)
    return _SCHEMAS[name]["tools"]()


def tool_protocol_summary(schema_name: str | None = None):
    """Summarize the active (or specified) tool schema, registered schema names, and active action set."""
    ctx=use_schema(schema_name) if schema_name is not None else contextlib.nullcontext()
    with ctx:
        current=active_schema()
        return {
            "active_schema":current,
            "known_schemas":schema_names(),
            "active_actions":sorted(schema_actions(current)),
        }


def to_hermes(text):
    """Render a pre-v1 ``{"tool":..,"args":..}`` action as a ``<tool_call>`` block; anything else is returned unchanged."""
    if not isinstance(text,str):
        return text
    try:
        action=parse_action(text)
    except ValueError:
        return text
    if text.strip().startswith(formats.TOOL_CALL_OPEN):
        return text  # already exactly one well-formed v1 block
    # Canonical arguments text (formats.dumps_json): plain JSON, '<' escaped only where it would start a control token.
    return formats.render_tool_call(action["tool"],action["args"])


def wire(obj):
    # File contents and shell output can literally contain tokenizer role markers.
    return formats.dumps_json(obj,compact=True)


def observation_content(result):
    if not isinstance(result,dict):
        raise ValueError("Tool observations must come from the runtime")
    observation={k:result[k] for k in ("tool","ok","status","returncode","stdout","stderr","changes","error","truncated")
                 if k in result}
    for k in ("stdout","stderr","error"):
        if isinstance(observation.get(k),str) and len(observation[k])>2400:
            observation[k]=observation[k][:2400]
            observation["truncated"]=True
    return wire(observation)


def _strict_loads(text):
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result:raise ValueError("Duplicate JSON key")
            result[k]=v
        return result
    def reject_number(value):
        raise ValueError("Nonfinite JSON number")
    try:
        return json.loads(text,object_pairs_hook=unique,parse_constant=reject_number)
    except (json.JSONDecodeError,RecursionError) as exc:
        raise ValueError("Expected one JSON action") from exc


def parse_action(text):
    """One bounded action as ``{"tool","args"}``: a pre-v1 JSON action or a single v1 ``<tool_call>`` block."""
    if not isinstance(text,str) or len(text)>8192:
        raise ValueError("Expected one bounded JSON action")
    text=text.strip()
    if text.startswith(formats.TOOL_CALL_OPEN):
        if not text.endswith(formats.TOOL_CALL_CLOSE):
            raise ValueError("Expected exactly one tool call")
        inner=text[len(formats.TOOL_CALL_OPEN):-len(formats.TOOL_CALL_CLOSE)].strip()
        if formats.TOOL_CALL_OPEN in inner or formats.TOOL_CALL_CLOSE in inner:
            raise ValueError("Expected exactly one tool call")
        raw_call=_strict_loads(inner)
        calls=formats.parse_tool_calls(text)
        if len(calls)!=1:
            raise ValueError("Expected exactly one tool call")
        parsed=calls[0]
        if ("error" in parsed or not isinstance(raw_call,dict) or set(raw_call)!={"name","arguments"}
                or not isinstance(raw_call["name"],str) or not isinstance(raw_call["arguments"],dict)):
            raise ValueError("Expected a tool call with a name and an arguments object")
        value={"tool":parsed["name"],"args":parsed["arguments"]}
    else:
        if text.startswith(chr(96)*3):
            match=re.fullmatch(r"\x60{3}(?:json)?\s*\n(.*?)\n\x60{3}",text,re.DOTALL|re.IGNORECASE)
            if not match:raise ValueError("Expected one JSON action")
            text=match.group(1)
        value=_strict_loads(text)
    if not isinstance(value,dict) or set(value)!={"tool","args"} or not isinstance(value["tool"],str) or value["tool"] not in _SCHEMAS[_active]["actions"] or not isinstance(value["args"],dict):
        raise ValueError("Expected a supported tool and an args object")
    if value["tool"]=="final":
        args=value["args"]
        if (set(args)-{"answer","confidence","status","result"} or not isinstance(args.get("answer"),str)
                or not args["answer"].strip() or args.get("confidence") not in tuple(CONFIDENCE)
                or args.get("status","complete") not in ("complete","needs_clarification","blocked")
                or not isinstance(args.get("result",{}),dict)):
            raise ValueError("Invalid final answer, confidence or status")
    return value
