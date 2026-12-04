"""Role and action contract for bounded, evidence-driven Orrery coding sessions."""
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


def hermes_tools():
    """The declared tool schemas (OpenAI function format) rendered into the system turn by the v1 chat template."""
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
    # A pre-v1 action whose arguments merely mention a marker is converted below with '<'/'>' escaped.
    # Keep '<' and '>' escaped inside the arguments (as wire() does) so file contents cannot become control-token text.
    escaped=json.dumps(action["args"],ensure_ascii=False).replace("<","\\u003c").replace(">","\\u003e")
    return formats.render_tool_call(action["tool"],escaped)


def wire(obj):
    # File contents and shell output can literally contain tokenizer role markers.
    return json.dumps(obj,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e")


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
        match=re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>",text,re.DOTALL)
        if not match or formats.TOOL_CALL_OPEN in match.group(1) or formats.TOOL_CALL_CLOSE in match.group(1):
            raise ValueError("Expected exactly one tool call")
        call=_strict_loads(match.group(1))
        if (not isinstance(call,dict) or set(call)!={"name","arguments"} or not isinstance(call["name"],str)
                or not isinstance(call["arguments"],dict)):
            raise ValueError("Expected a tool call with a name and an arguments object")
        value={"tool":call["name"],"args":call["arguments"]}
    else:
        if text.startswith(chr(96)*3):
            match=re.fullmatch(r"\x60{3}(?:json)?\s*\n(.*?)\n\x60{3}",text,re.DOTALL|re.IGNORECASE)
            if not match:raise ValueError("Expected one JSON action")
            text=match.group(1)
        value=_strict_loads(text)
    if not isinstance(value,dict) or set(value)!={"tool","args"} or not isinstance(value["tool"],str) or value["tool"] not in ACTIONS or not isinstance(value["args"],dict):
        raise ValueError("Expected a supported tool and an args object")
    if value["tool"]=="final":
        args=value["args"]
        if (set(args)-{"answer","confidence","status","result"} or not isinstance(args.get("answer"),str)
                or not args["answer"].strip() or args.get("confidence") not in tuple(CONFIDENCE)
                or args.get("status","complete") not in ("complete","needs_clarification","blocked")
                or not isinstance(args.get("result",{}),dict)):
            raise ValueError("Invalid final answer, confidence or status")
    return value
