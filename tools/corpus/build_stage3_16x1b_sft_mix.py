"""Build or check the Stage-3 family lists. No trainer, tokenizer or weights needed."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = HERE / "configs" / "stage3_16x1b"
FILES = {"sft": "stage3_sft_16x1b.json", "dpo": "stage3_dpo_16x1b.json"}
CONTEXT = {"sft": 16_384, "dpo": 8_192}
PAIR_FIELDS = ("prompt", "chosen", "rejected")
MAX_RECORD_BYTES = 1 << 20
TAGS = ("<think>", "</think>")
ROLE_MASK = {"system": 0, "user": 0, "assistant": 1, "tool": 0}


@dataclass(frozen=True)
class Specialist:
    slug: str
    domain: str
    sft_task: str
    prefer: str
    require_think: bool = False
    min_tool_rounds: int = 0


# Roadmap, section 3, waves 1 and 2. Paths are pack targets, not data attestations.
EXPERTS = {
    "E0": Specialist("systems", "Systems",
                     "Review C, C++ or Rust resource lifetimes and OS interfaces.",
                     "Correct ownership and cleanup across success and error paths."),
    "E1": Specialist("py_ts_web", "Python / TypeScript / Web / Scripting",
                     "Implement and test a typed Python or TypeScript web client.",
                     "Runnable code with correct async, type and error handling."),
    "E2": Specialist("agents", "Code & Agents",
                     "Plan, call tools, inspect observations and verify the result.",
                     "Tool choices and final claims supported by observed results.",
                     min_tool_rounds=2),
    "E3": Specialist("prose_docs", "Prose / General Knowledge / Docs",
                     "Explain a concept or rewrite documentation for a specific audience.",
                     "Accurate claims and a clear explanation at the requested level."),
    "E4": Specialist("swe_cli", "SWE / CLI / Repo-scale Engineering",
                     "Trace a cross-file regression from CLI output and propose a patch.",
                     "A minimal compatible change with a matching regression test."),
    "E5": Specialist("sql_data", "Web / Data / SQL / Analytics",
                     "Derive a SQL query and explain the resulting aggregates.",
                     "Correct join cardinality, grouping and null semantics."),
    "E6": Specialist("math_logic", "Math / Logic / Reasoning",
                     "Solve a constraint problem and check the result against the givens.",
                     "Valid deductions and a final result satisfying all constraints.",
                     require_think=True),
    "E7": Specialist("review", "PRs / Issues / Code Review / Multilingual Repo",
                     "Relate an issue to a multilingual diff and write review comments.",
                     "Specific, actionable findings grounded in changed lines."),
    "E8": Specialist("appsec", "Security & AppSec",
                     "Explain secure defaults and recommend defensive coding practices.",
                     "Least privilege and safe failure behavior with clear assumptions."),
    "E9": Specialist("devops", "DevOps, Cloud & Linux",
                     "Diagnose a deployment from Linux logs and CI configuration.",
                     "Reproducible, reversible remediation with health checks."),
    "E10": Specialist("graphics", "Game Dev, Graphics & Shaders",
                      "Explain a rendering artifact using shader and engine context.",
                      "Consistent coordinate spaces, units and graphics conventions."),
    "E11": Specialist("ml_compute", "ML, AI & GPU Compute",
                      "Interpret a training curve and design a controlled evaluation.",
                      "Sound comparisons with explicit precision and workload assumptions."),
    "E12": Specialist("mobile_ui", "Mobile & Cross-Platform UI",
                      "Adapt a responsive interface to mobile and assistive input.",
                      "Accessible interaction and consistent platform state handling."),
    "E13": Specialist("science", "Hard Sciences & Engineering",
                      "Model a physical system and estimate measurement uncertainty.",
                      "Dimensionally consistent calculations within stated tolerances."),
    "E14": Specialist("creative", "Creative Writing & Dialogue",
                      "Continue dialogue while preserving voice and narrative continuity.",
                      "Character consistency, coherent pacing and requested tone."),
    "E15": Specialist("format_rag", "Strict Formatting & RAG Grounding",
                      "Synthesize long sources into a schema with precise citations.",
                      "Exact schema compliance and support for each cited claim."),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_mix(kind: str) -> list[dict]:
    """One equal sampling share per specialist, expressed in integer millionths."""
    require(kind in FILES, "unknown objective")
    require(list(EXPERTS) == [f"E{i}" for i in range(16)], "wrong specialist roster")
    units, remainder = divmod(1_000_000, len(EXPERTS))
    require(remainder == 0, "equal shares cannot be represented at six places")
    rows = []
    for expert, spec in EXPERTS.items():
        name = f"{expert.lower()}_{spec.slug}"
        root = f"data/stage3/{kind}/{name}"
        row = dict(name=name, expert=expert, domain=spec.domain, stage=3,
                   model="Orrery-MoE-16x1B", objective=kind, context_length=CONTEXT[kind],
                   reasoning_tags=list(TAGS), weight=Decimal(units).scaleb(-6))
        if kind == "sft":
            row.update(task=spec.sft_task, manifest=f"{root}/manifest.json", fim_rate=0,
                       loss_mask_sidecar="lossmask", loss_mask=dict(ROLE_MASK),
                       require_think=spec.require_think, min_tool_rounds=spec.min_tool_rounds)
        else:
            row.update(prefer=spec.prefer, train=f"{root}/train.jsonl", validation=f"{root}/val.jsonl",
                       pair_fields=list(PAIR_FIELDS), score_mask={"prompt": 0, "chosen": 1, "rejected": 1})
        rows.append(row)
    return rows


# Phase 2 privacy categories plus absolute drive/UNC paths and benchmark identifiers.
# Report categories only. Never print matching content or untrusted property names.
LEAKS = {
    "local_path": re.compile(r"(?i)(?:\b[a-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|users|root)/)"),
    "email": re.compile(r"[\w.+-]{1,80}@[\w.-]{1,128}\.[a-z]{2,16}\b", re.I),
    "credential": re.compile(
        r"(?i)(?:hf_|gh[pousr]_|github_pat_|sk-|bearer\s+)[\w.-]{16,}|"
        r"-----BEGIN (?:\w+ )?PRIVATE KEY-----|AKIA[A-Z0-9]{16}"),
    "private_source": re.compile(r"ported[_-](?:chats|dpo)|(?:claude|codex|gemini)_agent_|"
                                 r"ag_gemini_|sonder_(?:local|tech_refs)", re.I),
    "benchmark": re.compile(r"(?<![a-z0-9])(?:human[_-]?eval|mbpp|gsm8k|swe[_-]?bench)(?![a-z0-9])", re.I),
}


def scan_for_leaks(text: str) -> None:
    for category, pattern in LEAKS.items():
        if pattern.search(text):
            raise ValueError(f"leak scan failed ({category})")


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "duplicate JSON key")
        obj[key] = value
    return obj


def _invalid_number(_):
    raise ValueError("non-finite JSON number")


def _scan_fields(value):
    if isinstance(value, str):
        require(not re.search(r"[\ud800-\udfff]", value), "unpaired Unicode surrogate")
        scan_for_leaks(unicodedata.normalize("NFKC", value))
    elif isinstance(value, dict):
        for key, field in value.items():
            _scan_fields(key)
            _scan_fields(field)
    elif isinstance(value, list):
        for field in value:
            _scan_fields(field)


def checked_json(text: str):
    """Scan both wire text and decoded strings, including keys and escaped characters."""
    scan_for_leaks(text)
    try:
        value = json.loads(text, object_pairs_hook=_unique_object, parse_float=Decimal,
                           parse_constant=_invalid_number)
    except InvalidOperation:
        raise ValueError("out-of-range JSON number") from None
    _scan_fields(value)
    return value


def render_mix(kind: str) -> str:
    # Encode the Decimal as a JSON number without a binary-float round trip.
    lines = []
    for row in build_mix(kind):
        weight = row.pop("weight")
        body = json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False)
        lines.append(body[:-2] + f',\n  "weight": {weight:.6f}\n}}')
    return "[\n  " + ",\n  ".join(line.replace("\n", "\n  ") for line in lines) + "\n]\n"


def validate_mix(kind: str, text: str) -> None:
    rows = checked_json(text)
    require(isinstance(rows, list) and len(rows) == 16, "expected 16 families")
    weights = [row.get("weight") for row in rows if isinstance(row, dict)]
    require(len(weights) == 16 and all(isinstance(w, Decimal) and w.as_tuple().exponent == -6
                                       and w == Decimal("0.062500") for w in weights),
            "each family needs weight 0.062500")
    require(sum(weights) == Decimal("1.000000"), "wrong weight total")
    require(rows == build_mix(kind), "family, expert, path or policy mismatch")
    require(text == render_mix(kind), "noncanonical JSON or numeric spelling")


def _nonempty(text) -> bool:
    return isinstance(text, str) and bool(text.strip())


_THINK = re.compile(r"<\s*(?:/\s*)?think\b", re.I)


def _check_reply(text: str, *, required=False, call=False) -> None:
    """Allow a single nonempty reasoning prefix followed by an answer or a call."""
    require(isinstance(text, str), "expected assistant text")
    opening, closing = TAGS
    answer = text.strip()
    if answer.startswith(opening):
        reasoning, sep, answer = answer[len(opening):].partition(closing)
        require(sep and reasoning.strip() and not _THINK.search(reasoning), "malformed reasoning")
    else:
        require(not required, "missing reasoning prefix")
    require(not _THINK.search(answer) and (call or answer.strip()), "malformed or empty reply")


def _assistant_turns(messages: list, spec: Specialist) -> list[int]:
    """Check user/assistant alternation, including parallel calls and repeated tool rounds."""
    require(isinstance(messages, list) and messages, "expected a conversation")
    state = "start"
    pending, seen = set(), set()
    rounds = 0
    supervision = []
    for message in messages:
        require(isinstance(message, dict), "expected a message")
        role, content = message.get("role"), message.get("content")
        require(isinstance(role, str) and role in ROLE_MASK, "unknown role")
        require(role == "assistant" or "tool_calls" not in message, "misplaced tool calls")
        require(role == "tool" or "tool_call_id" not in message, "misplaced tool result")
        if role != "assistant":
            require(_nonempty(content), "missing message text")
        if role == "system":
            require(state == "start", "system must be first")
            state = "user"
        elif role == "user":
            require(state in ("start", "user"), "unexpected user")
            state = "assistant"
        elif role == "tool":
            key = message.get("tool_call_id")
            require(state == "tool" and _nonempty(key) and key in pending, "unmatched tool result")
            pending.remove(key)
            if not pending:
                state = "assistant"
        else:
            require(state == "assistant", "unexpected assistant")
            if "tool_calls" in message:
                calls = message["tool_calls"]
                require(isinstance(calls, list) and calls, "expected tool calls")
                _check_reply("" if content is None else content, call=True)
                for tool in calls:
                    require(isinstance(tool, dict), "invalid call")
                    key, fn = tool.get("id"), tool.get("function")
                    require(_nonempty(key) and key not in seen, "missing or repeated call id")
                    require(tool.get("type") == "function" and isinstance(fn, dict)
                            and _nonempty(fn.get("name")) and _nonempty(fn.get("arguments")),
                            "invalid function call")
                    require(isinstance(checked_json(fn["arguments"]), dict), "expected argument object")
                    seen.add(key)
                    pending.add(key)
                state = "tool"
                rounds += 1
            else:
                _check_reply(content, required=spec.require_think)
                state = "user"
        supervision.append(ROLE_MASK[role])
    require(state == "user" and messages[-1]["role"] == "assistant", "unfinished conversation")
    require(rounds >= spec.min_tool_rounds, "too few tool rounds")
    return supervision


def sft_loss_mask(expert: str, messages: list, spans: list, num_tokens: int) -> bytes:
    """Return uint8 loss bits for tokenizer-supplied half-open message payload spans.

    Include assistant reasoning, answer and serialized calls in their payloads.
    Exclude template headers and padding from spans. All gaps remain zero.
    """
    require(isinstance(expert, str) and expert in EXPERTS, "unknown expert")
    require(type(num_tokens) is int and 0 < num_tokens <= CONTEXT["sft"], "invalid SFT length")
    require(isinstance(spans, list) and isinstance(messages, list) and len(spans) == len(messages),
            "one span per message required")
    _scan_fields(messages)
    bits = _assistant_turns(messages, EXPERTS[expert])
    mask = bytearray(num_tokens)
    cursor = 0
    for span, bit in zip(spans, bits):
        require(isinstance(span, (tuple, list)) and len(span) == 2, "expected span bounds")
        start, end = span
        require(type(start) is int and type(end) is int and cursor <= start < end <= num_tokens,
                "overlapping, empty or out-of-range span")
        if bit:
            mask[start:end] = b"\x01" * (end - start)
        cursor = end
    return bytes(mask)


def dpo_loss_masks(pair: dict, prompt_tokens: int, chosen_tokens: int, rejected_tokens: int) -> tuple[bytes, bytes]:
    """Mask the identical prompt prefix in both branches. Token counts include template overhead."""
    require(isinstance(pair, dict) and set(pair) == set(PAIR_FIELDS)
            and all(_nonempty(value) for value in pair.values()), "invalid preference fields")
    _scan_fields(pair)
    _check_reply(pair["chosen"])
    _check_reply(pair["rejected"])
    require(pair["chosen"].strip() != pair["rejected"].strip(), "identical completions")
    require(all(type(n) is int and n > 0 for n in (prompt_tokens, chosen_tokens, rejected_tokens))
            and prompt_tokens + max(chosen_tokens, rejected_tokens) <= CONTEXT["dpo"],
            "invalid DPO branch length")
    prefix = bytes(prompt_tokens)
    return prefix + b"\x01" * chosen_tokens, prefix + b"\x01" * rejected_tokens


def validate_records(lines) -> int:
    """Audit a stream of pre-pack SFT/DPO examples, retaining only prompt hashes."""
    prompts = {"train": set(), "val": set()}
    dpo_seen = set()
    count = 0
    for count, line in enumerate(lines, 1):
        try:
            if isinstance(line, bytes):
                require(len(line) <= MAX_RECORD_BYTES, "oversized record")
                line = line.decode("utf-8")
            else:
                require(len(line.encode("utf-8")) <= MAX_RECORD_BYTES, "oversized record")
            row = checked_json(line)
            require(isinstance(row, dict), "expected a record")
            split, expert = row.pop("split", None), row.pop("expert", None)
            require(isinstance(split, str) and split in prompts, "expected train or val")
            require(isinstance(expert, str) and expert in EXPERTS, "unknown expert")
            if "messages" in row:
                require(set(row) == {"messages", "spans", "num_tokens"}, "invalid SFT record")
                sft_loss_mask(expert, **row)
                prompt = "\n".join(m["content"] for m in row["messages"] if m["role"] == "user")
            else:
                require(set(row) == {"pair", "prompt_tokens", "chosen_tokens", "rejected_tokens"},
                        "invalid DPO record")
                dpo_loss_masks(**row)
                prompt = row["pair"]["prompt"]
            normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
            key = hashlib.sha256(normalized.encode("utf-8")).digest()
            other = "val" if split == "train" else "train"
            require(key not in prompts[other], "train/val prompt overlap")
            prompts[split].add(key)
            if "pair" in row:
                require(key not in dpo_seen, "duplicate preference prompt")
                dpo_seen.add(key)
        except (ValueError, RecursionError) as exc:
            # JSON decoder exceptions may contain untrusted values. Expose only fixed messages.
            reason = str(exc) if type(exc) is ValueError else "invalid JSON or encoding"
            raise ValueError(f"record {count}: {reason}") from None
    require(count > 0, "empty audit input")
    return count


def lane_path(path: Path) -> Path:
    resolved = path.resolve()
    require(resolved.is_relative_to(HERE), "expected a path inside the builder lane")
    return resolved


def build_or_check(directory: Path, check: bool) -> None:
    """Validate both products before replacing either. A check never repairs drift."""
    directory = lane_path(directory)
    products = {}
    for kind, filename in FILES.items():
        target = directory / filename
        require(not target.is_symlink() and (not target.exists() or target.is_file()), "invalid output target")
        text = target.read_bytes().decode("utf-8") if check else render_mix(kind)
        validate_mix(kind, text)
        products[target] = text.encode("utf-8")
    if not check:
        directory.mkdir(parents=True, exist_ok=True)
        staged = {}
        try:
            for target, data in products.items():
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
                    staged[target] = Path(output.name)
                    output.write(data)
            for target, path in staged.items():
                os.replace(path, target)
        finally:
            for path in staged.values():
                path.unlink(missing_ok=True)
    for kind in FILES:
        print(f"{kind.upper()}  16 specialists  sum=1.000000  context={CONTEXT[kind]}  recipe scan passed")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="output directory within this lane")
    parser.add_argument("--check", action="store_true", help="validate existing recipes without writing")
    parser.add_argument("--records", type=Path, help="also audit lane-local pre-pack JSONL before proceeding")
    args = parser.parse_args(argv)
    try:
        if args.records is not None:
            path = lane_path(args.records)
            require(path.suffix.lower() == ".jsonl" and path.is_file(), "expected a JSONL file")
            with path.open("rb") as stream:
                count = validate_records(iter(lambda: stream.readline(MAX_RECORD_BYTES + 1), b""))
            print(f"Pre-pack audit passed for {count} records")
        build_or_check(args.out_dir, args.check)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        print("Failed to read, parse or write lane files", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
