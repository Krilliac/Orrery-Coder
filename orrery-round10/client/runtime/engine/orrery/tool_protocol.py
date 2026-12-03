"""Role and action contract for bounded, evidence-driven Orrery coding sessions."""
import json
import re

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
ACTIONS = frozenset(("shell","read","edit","tests","docs","final"))
CONFIDENCE = {"low":.25,"medium":.60,"high":.90}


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


def parse_action(text):
    if not isinstance(text,str) or len(text)>8192:
        raise ValueError("Expected one bounded JSON action")
    text=text.strip()
    if text.startswith(chr(96)*3):
        match=re.fullmatch(r"\x60{3}(?:json)?\s*\n(.*?)\n\x60{3}",text,re.DOTALL|re.IGNORECASE)
        if not match:raise ValueError("Expected one JSON action")
        text=match.group(1)
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result:raise ValueError("Duplicate JSON key")
            result[k]=v
        return result
    def reject_number(value):
        raise ValueError("Nonfinite JSON number")
    try:
        value=json.loads(text,object_pairs_hook=unique,parse_constant=reject_number)
    except (json.JSONDecodeError,RecursionError) as exc:
        raise ValueError("Expected one JSON action") from exc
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
