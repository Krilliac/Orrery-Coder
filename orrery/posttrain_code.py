"""Supervised coding post-training with assistant-only targets and resumable local state."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import random
import re
import secrets
import shutil
import stat
import struct
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from orrery import formats, tool_protocol
from orrery.checkpointing import (
    _default_mmap,
    capture_rng_state,
    extract_clean_model_state_dict,
    extract_router_pi_integrals,
    find_non_finite_tensors,
    load_router_pi_integrals,
    load_state_file,
    restore_rng_state,
)
from orrery.modeling_orrery import (
    OrreryForCausalLM,
    set_attention_backend,
    unwrap_compiled_model,
)
from orrery.release_hygiene import (
    audit_release_json,
    copy_remote_code,
    scrub_release_files,
)
from orrery.sparse_adapters import (
    base_model_identity,
    configure_cplm_head,
    configure_routers_only,
    configure_shared_expert,
    configure_solo_safe_c3,
    configure_sparse_expert_outputs,
    load_sparse_parameter_state,
    promote_trainable_to_fp32,
    restore_param_dtypes,
    sparse_gradient_names,
    sparse_parameter_state,
    sparse_parameters_finite,
)
from orrery.sparse_lowrank import (
    configure_sparse_lowrank,
    export_sparse_lowrank,
    lowrank_base_identity,
)

# Orrery runtime format v1 (see orrery/formats.py): Qwen-style ChatML with text role names, Hermes tool calls.
# ``TOOL_CHAT_TEMPLATE`` renders exactly like ``CHAT_TEMPLATE``; its trailing Jinja comment only records that the
# tokenizer was configured for tool dialogues, so the mode survives save/load (the comment renders as nothing).
CHAT_TEMPLATE = formats.CHAT_TEMPLATE_JINJA
TOOL_CHAT_TEMPLATE = CHAT_TEMPLATE + "\n{#- orrery:tool-dialogues #}"
CHAT_MARKERS = (formats.IM_START, formats.IM_END)
TOOL_CHAT_MARKERS = (
    *CHAT_MARKERS, formats.TOOL_CALL_OPEN, formats.TOOL_CALL_CLOSE, formats.TOOL_RESPONSE_OPEN, formats.TOOL_RESPONSE_CLOSE,
)
AGENT_CONTENT_MARKERS = (
    formats.FIM_PREFIX, formats.FIM_SUFFIX, formats.FIM_MIDDLE,
    formats.REPO_NAME, formats.FILE_SEP,
    formats.TOOL_CALL_OPEN, formats.TOOL_CALL_CLOSE,
    formats.TOOL_RESPONSE_OPEN, formats.TOOL_RESPONSE_CLOSE,
    formats.THINK_OPEN, formats.THINK_CLOSE,
)

# The pre-v1 format (``<|im_start|><|user|>`` role tokens, BOS and EOS inside the template). Old checkpoints were
# trained with it; keep using it with ``--legacy-chat-format`` (it is also inferred from a saved tokenizer).
LEGACY_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] not in ['system', 'user', 'assistant'] %}"
    "{{ raise_exception('Only system, user and assistant roles are supported') }}{% endif %}"
    "{{ '<|im_start|><|' + message['role'] + '|>\\n' + message['content'] + '<|im_end|>' }}"
    "{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}{{ '\\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|><|assistant|>\\n' }}{% endif %}"
)
LEGACY_CHAT_MARKERS = ("<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>")
LEGACY_TOOL_CHAT_TEMPLATE = LEGACY_CHAT_TEMPLATE.replace(
    "['system', 'user', 'assistant']", "['system', 'user', 'assistant', 'tool']"
).replace(
    "Only system, user and assistant roles are supported",
    "Only system, user, assistant and tool roles are supported",
)
LEGACY_TOOL_CHAT_MARKERS = (*LEGACY_CHAT_MARKERS, "<|tool|>")


def is_legacy_tokenizer(tokenizer) -> bool:
    """True when the tokenizer carries one of the pre-v1 chat templates."""
    return tokenizer.chat_template in (LEGACY_CHAT_TEMPLATE, LEGACY_TOOL_CHAT_TEMPLATE)


def is_tool_tokenizer(tokenizer) -> bool:
    return formats.is_v1_tool_chat_template(tokenizer.chat_template) or tokenizer.chat_template == LEGACY_TOOL_CHAT_TEMPLATE


def configure_chat_tokenizer(tokenizer, tool_mode=None, legacy=None):
    """Use existing Orrery special tokens without changing the vocabulary.

    ``legacy`` selects the pre-v1 chat format; ``None`` keeps whatever a saved tokenizer already carries (a
    tokenizer with no chat template gets the current format).
    """
    if tool_mode is None:
        tool_mode = is_tool_tokenizer(tokenizer)
    if legacy is None:
        legacy = is_legacy_tokenizer(tokenizer)
    if legacy:
        markers = LEGACY_TOOL_CHAT_MARKERS if tool_mode else LEGACY_CHAT_MARKERS
    else:
        markers = TOOL_CHAT_MARKERS if tool_mode else CHAT_MARKERS
    for marker in markers:
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != marker:
            raise ValueError(f"Tokenizer must already contain the special token {marker}")
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer needs distinct BOS, EOS and padding tokens")
    if len({tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id}) != 3:
        raise ValueError("BOS, EOS and padding token IDs must be distinct")
    if legacy:
        tokenizer.chat_template = LEGACY_TOOL_CHAT_TEMPLATE if tool_mode else LEGACY_CHAT_TEMPLATE
    else:
        tokenizer.chat_template = TOOL_CHAT_TEMPLATE if tool_mode else CHAT_TEMPLATE
    tokenizer.padding_side = "right"
    return tokenizer


def _forbidden_markers(tokenizer, tool_mode, role=None, allow_agent_markers=False) -> tuple[str, ...]:
    """Markers a message's own text may not contain (they would forge conversation structure)."""
    if is_legacy_tokenizer(tokenizer):
        # The tokenizer's own template decides: a tool-template tokenizer renders <|tool|> turns, so that marker stays
        # forbidden in response text even for a chat-format row of a tool-mode file (and vice versa for prompts).
        tool_markers = tool_mode or is_tool_tokenizer(tokenizer)
        return (*(LEGACY_TOOL_CHAT_MARKERS if tool_markers else LEGACY_CHAT_MARKERS), "<bos>", "<eos>")
    # Every control token is forbidden in message text by default. An assistant tool-call turn legitimately contains
    # <tool_call> blocks (checked structurally by parse_action); when ``allow_agent_markers`` is opted in (e.g., Stage
    # 3B DPO over Hermes tool, <think>, multi-file <|file_sep|>, and FIM preference pairs), those 11 content markers
    # are permitted while turn-forging markers (<|im_start|>, <|im_end|>, <bos>, <eos>, legacy roles, reserved) stay
    # strictly banned.
    if allow_agent_markers:
        allowed = AGENT_CONTENT_MARKERS
    elif tool_mode and role == "assistant":
        allowed = (formats.TOOL_CALL_OPEN, formats.TOOL_CALL_CLOSE)
    else:
        allowed = ()
    return tuple(token for token in (*formats.SPECIAL_TOKENS, *formats.EXTRA_RESERVED_NAMES) if token not in allowed)


def _assistant_text_forbidden(tokenizer, tool_mode, text, allow_agent_markers=False) -> bool:
    """True when assistant text carries a control token that is not allowed in the current mode."""
    if any(marker in text for marker in _forbidden_markers(tokenizer, tool_mode, "assistant", allow_agent_markers=allow_agent_markers)):
        return True
    if tool_mode and not allow_agent_markers and not is_legacy_tokenizer(tokenizer) and (
            formats.TOOL_CALL_OPEN in text or formats.TOOL_CALL_CLOSE in text):
        try:
            tool_protocol.parse_action(text)
        except ValueError:
            return True
        return not text.strip().startswith(formats.TOOL_CALL_OPEN)
    return False


def _tool_kwargs(tokenizer, tool_mode) -> dict:
    """Declared tools passed to the v1 template so tool dialogues render the Hermes ``<tools>`` block."""
    if tool_mode and not is_legacy_tokenizer(tokenizer):
        return {"tools": tool_protocol.hermes_tools()}
    return {}


def validate_messages(messages, tool_mode=False, tokenizer=None, allow_agent_markers=False) -> list[dict[str, str]]:
    """Validate a conversation prefix ending in the user turn to be answered.

    ``tokenizer`` selects the marker set (pre-v1 tokenizers keep their old reserved markers); without it the
    current format applies. In v1 tool mode a legacy JSON action system prompt / assistant action is rewritten
    to the Hermes ``<tool_call>`` form first, so existing tool dialogue data renders in the new format.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty conversation list")
    hermes = tool_mode and not (tokenizer is not None and is_legacy_tokenizer(tokenizer))
    cleaned = []
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError("Each message needs a role and nonempty content string")
        role = message.get("role")
        content = message["content"]
        if hermes:
            if role == "system" and content == tool_protocol.TOOL_SYSTEM:
                content = tool_protocol.TOOL_SYSTEM_HERMES
            elif role == "assistant":
                content = tool_protocol.to_hermes(content)
        if index == 0 and role == "system":
            pass
        elif tool_mode:
            previous = cleaned[-1]["role"] if cleaned else None
            if role == "assistant":
                if previous not in ("user", "tool"):
                    raise ValueError("Assistant actions must follow a user request or tool observation")
            elif role == "tool":
                if previous != "assistant":
                    raise ValueError("Tool observations must follow an assistant action")
                action = tool_protocol.parse_action(cleaned[-1]["content"])
                try:
                    observation = json.loads(content)
                except ValueError as exc:
                    raise ValueError("Tool content must be a JSON observation") from exc
                if action["tool"] == "final" or not isinstance(observation, dict) or observation.get("tool") != action["tool"]:
                    raise ValueError("Tool observation does not match the preceding assistant action")
            elif role != "user" or previous not in (None, "system", "assistant"):
                raise ValueError("Tool dialogues require user requests, assistant actions and tool observations")
        elif role != expected:
            raise ValueError("After an optional initial system message, user and assistant turns must alternate")
        else:
            expected = "assistant" if role == "user" else "user"
        checked = tokenizer if tokenizer is not None else _CURRENT_FORMAT
        if role == "assistant":
            reserved = _assistant_text_forbidden(checked, tool_mode, content, allow_agent_markers=allow_agent_markers)
        else:
            reserved = any(marker in content for marker in _forbidden_markers(checked, tool_mode, role, allow_agent_markers=allow_agent_markers))
        if reserved:
            raise ValueError("Message content contains a reserved chat marker")
        cleaned.append({"role": role, "content": content})
    if cleaned[-1]["role"] not in (("user", "tool") if tool_mode else ("user",)):
        raise ValueError("The conversation prefix must end with a user message or supported tool observation")
    return cleaned


class _CurrentFormat:
    """Stand-in tokenizer for ``validate_messages`` calls that name none: the current (v1) chat format."""
    chat_template = CHAT_TEMPLATE


_CURRENT_FORMAT = _CurrentFormat()


def conversation_token_ids(tokenizer, messages, tool_mode=False, allow_agent_markers=False) -> list[int]:
    return tokenizer.apply_chat_template(
        validate_messages(messages, tool_mode, tokenizer, allow_agent_markers=allow_agent_markers), tokenize=True, add_generation_prompt=True, return_dict=False,
        **_tool_kwargs(tokenizer, tool_mode),
    )


def prompt_token_ids(tokenizer, prompt: str) -> list[int]:
    return conversation_token_ids(tokenizer, [{"role": "user", "content": prompt}])


def encode_pair(tokenizer, prompt: str, response: str, max_length: int, truncate_response: bool = False, tool_mode=False, allow_agent_markers=False):
    return encode_conversation(
        tokenizer, [{"role": "user", "content": prompt}], response, max_length, truncate_response, tool_mode,
        allow_agent_markers=allow_agent_markers,
    )


def encode_conversation(tokenizer, messages, response: str, max_length: int, truncate_response: bool = False, tool_mode=False, allow_agent_markers=False):
    """Mask the full prompt, retain complete answers by default, and supervise the turn-ending tokens.

    Only the final assistant response is a target (``<tool_call>`` blocks included); every earlier turn, the system
    turn, the declared tools and all ``<tool_response>`` content sit in the masked prefix. v1 supervises
    ``<|im_end|>``; the pre-v1 format also supervised ``<eos>``.
    """
    messages = validate_messages(messages, tool_mode, tokenizer, allow_agent_markers=allow_agent_markers)
    legacy = is_legacy_tokenizer(tokenizer)
    if tool_mode:
        if not legacy:
            response = tool_protocol.to_hermes(response)
        tool_protocol.parse_action(response)
    if not legacy and _assistant_text_forbidden(tokenizer, tool_mode, response, allow_agent_markers=allow_agent_markers):
        raise ValueError("Response contains a reserved control token")
    prefix = conversation_token_ids(tokenizer, messages, tool_mode, allow_agent_markers=allow_agent_markers)
    answer = tokenizer.encode(response, add_special_tokens=False)
    tail = [tokenizer.convert_tokens_to_ids("<|im_end|>")]
    if legacy:
        tail.append(tokenizer.eos_token_id)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": response}],
        tokenize=True, add_generation_prompt=False, return_dict=False, **_tool_kwargs(tokenizer, tool_mode),
    )
    # The template's final newline is conversation formatting, outside the assistant target.
    expected = prefix + answer + tail
    if full[:len(expected)] != expected:
        raise ValueError("Chat template and answer tokenization do not have matching boundaries")
    if len(expected) > max_length:
        if not truncate_response or len(prefix) + len(tail) + 1 > max_length:
            return None
        answer = answer[:max_length - len(prefix) - len(tail)]
    ids = prefix + answer + tail
    labels = [-100] * len(prefix) + answer + tail
    return {"input_ids": ids, "labels": labels, "target_tokens": len(answer) + len(tail)}


def encode_dialogue(tokenizer, messages, response: str, supervised, max_length: int, tool_mode=True,
                    allow_agent_markers=False):
    """Whole-dialogue encoding: one sequence, every listed assistant turn is a target (C4-6).

    ``messages`` is the dialogue before the final assistant ``response`` (it ends with a user or tool message);
    ``supervised`` holds the indices into ``messages`` of the assistant turns that are targets (a turn left out, such
    as a deliberately wrong call, stays masked). The final response is always a target. Each target is the same
    ``answer + <|im_end|>`` token run :func:`encode_conversation` would supervise for that turn, at the position it
    has in the full template rendering, and its prefix tokens are verified equal to the per-turn prefix, so the
    per-token loss of every target matches the per-turn row. Nothing is truncated: returns None when too long.
    Returns ``{"input_ids", "labels", "target_tokens", "spans"}`` (``spans``: ``(start, end)`` of each target).
    """
    if not tool_mode:
        raise ValueError("whole-dialogue encoding is for tool dialogues")
    messages = validate_messages(messages, tool_mode, tokenizer, allow_agent_markers=allow_agent_markers)
    legacy = is_legacy_tokenizer(tokenizer)
    if not legacy:
        response = tool_protocol.to_hermes(response)
    tool_protocol.parse_action(response)
    if not legacy and _assistant_text_forbidden(tokenizer, tool_mode, response, allow_agent_markers=allow_agent_markers):
        raise ValueError("Response contains a reserved control token")
    indices = sorted({int(i) for i in supervised} | {len(messages)})
    for index in indices[:-1]:
        if not 0 < index < len(messages) or messages[index]["role"] != "assistant":
            raise ValueError("Supervised index does not name an assistant turn")
    dialogue = messages + [{"role": "assistant", "content": response}]
    full = tokenizer.apply_chat_template(
        dialogue, tokenize=True, add_generation_prompt=False, return_dict=False, **_tool_kwargs(tokenizer, tool_mode))
    tail = [tokenizer.convert_tokens_to_ids("<|im_end|>")]
    if legacy:
        tail.append(tokenizer.eos_token_id)
    spans = []
    for index in indices:
        content = dialogue[index]["content"]
        if index < len(messages):
            tool_protocol.parse_action(content)
        prefix = conversation_token_ids(tokenizer, dialogue[:index], tool_mode, allow_agent_markers=allow_agent_markers)
        expected = prefix + tokenizer.encode(content, add_special_tokens=False) + tail
        if full[:len(prefix)] != prefix or full[len(prefix):len(expected)] != expected[len(prefix):]:
            raise ValueError("Chat template and answer tokenization do not have matching boundaries")
        spans.append((len(prefix), len(expected)))
    if len(full) > max_length:
        return None
    labels = [-100] * len(full)
    for start, end in spans:
        labels[start:end] = full[start:end]
    return {"input_ids": list(full), "labels": labels, "target_tokens": sum(e - s for s, e in spans), "spans": spans}


CONTROL_ROW_IDS = tuple(formats.SPECIAL_TOKEN_IDS[name] for name in (
    formats.IM_START, formats.IM_END, *formats.TEXT_VISIBLE_MARKERS))


@torch.no_grad()
def reinit_control_rows(model, mode: str = "mean", ids=CONTROL_ROW_IDS) -> dict:
    """Set the control-token rows (chat and tool markers, never seen in pretraining) to the mean of the ordinary rows.

    Pretraining shards hold none of these ids, so their rows stay at the initial draw (or drift only through weight
    decay) before the first data that contains them (mid-train / SFT). ``mode="mean"`` replaces each with the mean of
    all ordinary-token rows (id >= ``formats.NUM_SPECIAL_TOKENS``), in the input embedding and, when untied, in the
    output head. ``mode="none"`` does nothing. Returns what was done (for the run log).
    """
    if mode == "none":
        return {"mode": "none", "ids": []}
    if mode != "mean":
        raise ValueError(f"unknown --reinit-control-rows mode {mode!r}")
    weights = [model.get_input_embeddings().weight]
    head = model.get_output_embeddings().weight
    if head.data_ptr() != weights[0].data_ptr():
        weights.append(head)
    rows = list(ids)
    for weight in weights:
        if weight.shape[0] <= formats.NUM_SPECIAL_TOKENS or max(rows) >= weight.shape[0]:
            raise ValueError("Vocabulary is too small for control-row reinitialisation")
        weight[rows] = weight[formats.NUM_SPECIAL_TOKENS:].float().mean(dim=0).to(weight.dtype)
    return {"mode": mode, "ids": rows, "tables": len(weights)}


def _prompt_key(prompt: str) -> str:
    return hashlib.sha256(" ".join(prompt.lower().split()).encode("utf-8")).hexdigest()


def _conversation_key(messages) -> str:
    if len(messages) == 1:
        return _prompt_key(messages[0]["content"])
    canonical = [{"role": row["role"], "content": " ".join(row["content"].split())} for row in messages]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf8")).hexdigest()


def read_examples(path: Path, tokenizer, max_length: int, limit: int, truncate_response: bool, tool_mode=False,
                  whole_dialogue=False, allow_agent_markers=False):
    encoded, keys, seen = [], set(), set()
    counts = {"read": 0, "duplicates": 0, "too_long": 0, "beyond_limit": 0}
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_no, raw in enumerate(source, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            counts["read"] += 1
            row = json.loads(raw)
            if not isinstance(row, dict) or not isinstance(row.get("response"), str) or not row["response"].strip():
                raise ValueError(f"{path}:{line_no} requires a nonempty response string")
            if ("prompt" in row) == ("messages" in row):
                raise ValueError(f"{path}:{line_no} requires exactly one of prompt or messages")
            kind = row.get("target_format", "tool" if tool_mode else "chat")
            if kind not in ("tool", "chat") or (kind == "tool" and not tool_mode):
                raise ValueError(f"{path}:{line_no} has an incompatible target format")
            row_tool_mode = kind == "tool"
            if bool(row.get("whole_dialogue")) != bool(whole_dialogue):
                raise ValueError(f"{path}:{line_no} whole-dialogue rows and --whole-dialogue must go together")
            if whole_dialogue and not (row_tool_mode and "messages" in row and isinstance(row.get("supervised"), list)):
                raise ValueError(f"{path}:{line_no} whole-dialogue rows need tool messages and a supervised index list")
            try:
                messages = validate_messages(
                    row["messages"] if "messages" in row else [{"role": "user", "content": row["prompt"]}], row_tool_mode,
                    tokenizer, allow_agent_markers=allow_agent_markers,
                )
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            # Validate the text the model will actually be trained on: after the pre-v1 -> Hermes conversion, with
            # this example's own target format (a file may mix chat and tool rows).
            response = row["response"]
            if row_tool_mode and not is_legacy_tokenizer(tokenizer):
                response = tool_protocol.to_hermes(response)
            if _assistant_text_forbidden(tokenizer, row_tool_mode, response, allow_agent_markers=allow_agent_markers):
                raise ValueError(f"{path}:{line_no} contains a reserved chat marker")
            key = _conversation_key(messages)
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            keys.add(key)
            # A repair history and its original single-turn task must remain
            # in the same split, even when the repair wording is different.
            first_user = next(message for message in messages if message["role"] == "user")
            keys.add(_prompt_key(first_user["content"]))
            if len(encoded) >= limit:
                counts["beyond_limit"] += 1
                continue
            if whole_dialogue:
                item = encode_dialogue(tokenizer, messages, row["response"], row["supervised"], max_length, row_tool_mode,
                                       allow_agent_markers=allow_agent_markers)
            elif "prompt" in row:
                item = encode_pair(tokenizer, row["prompt"], row["response"], max_length, truncate_response, row_tool_mode,
                                   allow_agent_markers=allow_agent_markers)
            else:
                item = encode_conversation(tokenizer, messages, row["response"], max_length, truncate_response, row_tool_mode,
                                           allow_agent_markers=allow_agent_markers)
            if item is None:
                counts["too_long"] += 1
                continue
            # Keep one compact token vector in memory. Labels are derived only
            # for the current batch instead of duplicating Python integer lists.
            example = {"input_ids": array("I", item["input_ids"]), "target_tokens": item["target_tokens"]}
            if "spans" in item:
                example["spans"] = tuple(item["spans"])
            else:
                example["answer_start"] = len(item["input_ids"]) - item["target_tokens"]
            encoded.append(example)
    if not encoded:
        raise ValueError(f"No usable examples in {path}")
    counts["used"] = len(encoded)
    return encoded, keys, digest.hexdigest(), counts


def collate_examples(examples, pad_id: int, device: torch.device, causal_right_padding: bool = False, padding_multiple: int = 8):
    max_len = max(len(row["input_ids"]) for row in examples)
    width = math.ceil(max_len / padding_multiple) * padding_multiple
    all_unpadded = all(len(row["input_ids"]) == width for row in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = None if (causal_right_padding or all_unpadded) else torch.zeros_like(ids)
    for i, example in enumerate(examples):
        n = len(example["input_ids"])
        tokens = example["input_ids"]
        if isinstance(tokens, array):
            tokens = torch.from_numpy(np.frombuffer(tokens, dtype=np.uint32).astype(np.int64))
        else:
            tokens = torch.tensor(tokens, dtype=torch.long)
        ids[i, :n] = tokens
        if "spans" in example:
            for start, end in example["spans"]:
                labels[i, start:end] = tokens[start:end]
        elif "answer_start" in example:
            answer_start = example["answer_start"]
            labels[i, answer_start:n] = tokens[answer_start:]
        else:
            labels[i, :n] = torch.tensor(example["labels"])
        if mask is not None:
            mask[i, :n] = 1
    result = {"input_ids": ids.to(device), "labels": labels.to(device)}
    if mask is not None:
        result["attention_mask"] = mask.to(device)
    return result


def group_update_examples(microbatches, physical_size):
    """Group by length only within one optimizer update; the sampler has already advanced."""
    if physical_size is None:
        return microbatches
    rows = sorted((row for batch in microbatches for row in batch), key=lambda row: len(row["input_ids"]))
    return [rows[i:i + physical_size] for i in range(0, len(rows), physical_size)]


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def _unpacked_chat_fwd_kwargs(raw_model) -> dict:
    """Disable packed-row document boundary splitting on single-conversation SFT/preference batches."""
    if bool(getattr(getattr(raw_model, "config", None), "intra_doc_mask", False)):
        return {"packed_doc_mask": False}
    return {}


def compile_posttrain_blocks(model) -> int:
    """Compile active routed MoE experts and transformer blocks with dynamic shapes, raising Dynamo's cache limit."""
    from orrery.train_lm import _block_call_count, _compile_routed_experts, raise_dynamo_recompile_limit

    raw = model
    while hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    routed_expert_count = _compile_routed_experts(raw)
    compiled_blocks = 0
    for group in (raw.model.prelude, raw.model.trunk, raw.model.coda):
        for i in range(len(group)):
            if not hasattr(group[i], "_orig_mod"):
                group[i] = torch.compile(group[i], dynamic=True)
            compiled_blocks += 1
    raise_dynamo_recompile_limit(max(2 * _block_call_count(raw), 2 * routed_expert_count))
    return compiled_blocks


def run_sft_microbatches(
    model,
    microbatches,
    pad_id: int,
    device: torch.device,
    *,
    causal_right_padding: bool = False,
    padding_multiple: int = 8,
) -> tuple[torch.Tensor, int, int]:
    """Run forward+backward across length-grouped sub-batches with exact token-weighted CE and MoE aux scaling.

    Returns ``(loss_total_detached_fp32, step_input_tokens, step_supervised_tokens)``.
    """
    raw_model = model
    while hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod
    extra_fwd_kw = _unpacked_chat_fwd_kwargs(raw_model)
    use_router_aux_loss = (
        raw_model.model.router_requires_grad()
        and float(getattr(raw_model.config, "router_aux_loss_coef", 0.0)) > 0.0
    )
    step_input_tokens = sum(len(row["input_ids"]) for rows in microbatches for row in rows)
    supervised = sum(row["target_tokens"] for rows in microbatches for row in rows)
    loss_total = torch.zeros((), device=device)
    for selected in microbatches:
        chunk_input_tokens = sum(len(row["input_ids"]) for row in selected)
        chunk_supervised = sum(row["target_tokens"] for row in selected)
        batch = collate_examples(selected, pad_id, device, causal_right_padding, padding_multiple)
        # collate_examples always builds strictly right-padded prefixes with -100 pad labels,
        # so native causal SDPA skips quadratic [B, 1, T, T] boolean masks while keeping the 2D
        # [B, T] attention_mask intact for router load stats, CPLM state, and recurrent layers.
        call_fwd_kw = {**extra_fwd_kw, "causal_right_padding": True} if "attention_mask" in batch else extra_fwd_kw
        with _autocast(device):
            out = model(**batch, use_cache=False, return_pure_ce=not use_router_aux_loss, **call_fwd_kw)
            if (
                use_router_aux_loss
                and getattr(out, "aux_loss", None) is not None
                and getattr(out, "ce_loss", None) is not None
            ):
                if len(microbatches) == 1 and chunk_supervised > 0:
                    weighted = out.loss
                else:
                    ce_weight = chunk_supervised / max(1, supervised)
                    aux_weight = chunk_input_tokens / max(1, step_input_tokens)
                    ce_term = out.ce_loss * ce_weight
                    if getattr(out, "z_loss", None) is not None:
                        z_coef = float(getattr(raw_model, "z_loss_coef", 0.0))
                        ce_term = ce_term + (z_coef * out.z_loss) * ce_weight
                    weighted = ce_term + out.aux_loss * aux_weight
            else:
                weighted = out.loss * (chunk_supervised / max(1, supervised))
        weighted.backward()
        loss_total.add_(weighted.detach().float())
    return loss_total, step_input_tokens, supervised


@torch.no_grad()
def evaluate(model, rows, batch_size, tokenizer, device, causal_right_padding=False):
    was_training = model.training
    raw_model = model
    while hasattr(raw_model, "_orig_mod"):
        raw_model = raw_model._orig_mod
    extra_fwd_kw = _unpacked_chat_fwd_kwargs(raw_model)
    loss_sum = torch.zeros((), device=device)
    count = 0
    try:
        model.eval()
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start + batch_size]
            targets = sum(row["target_tokens"] for row in selected)
            batch = collate_examples(selected, tokenizer.pad_token_id, device, causal_right_padding)
            call_fwd_kw = {**extra_fwd_kw, "causal_right_padding": True} if "attention_mask" in batch else extra_fwd_kw
            with _autocast(device):
                loss = model(**batch, use_cache=False, return_pure_ce=True, **call_fwd_kw).loss
            loss_sum.add_(loss.detach().float() * targets)
            count += targets
    finally:
        model.train(was_training)
    if count <= 0:
        raise ValueError("Validation requires at least one supervised target token")
    result = float((loss_sum / count).cpu())
    if not math.isfinite(result):
        raise ValueError("Validation produced a nonfinite loss")
    return result


def _code_dev_tasks():
    from orrery.eval_coder import load_tasks
    tasks = [task for task in load_tasks() if task.get("split") == "dev"]
    if len(tasks) != 8 or any(not task["id"].startswith("dev-") for task in tasks):
        raise ValueError("Code selection requires exactly the eight explicit development tasks")
    return tasks


@torch.no_grad()
def evaluate_code_dev(model, tokenizer, device, tasks):
    """Score greedy answers on development tasks without changing training or RNG state."""
    from orrery.coder_chat import generate_responses
    from orrery.eval_coder import score_one
    was_training = model.training
    rng = capture_rng_state()
    results = []
    try:
        model.eval()
        for start in range(0, len(tasks), 2):
            selected = tasks[start:start + 2]
            answers = generate_responses(
                model, tokenizer, [task["prompt"] for task in selected], device,
                max_new_tokens=192, temperature=0.0,
            )
            results.extend(score_one(task, answer) for task, answer in zip(selected, answers, strict=True))
    finally:
        model.train(was_training)
        restore_rng_state(rng)
    return {"passed": sum(row["status"] == "passed" for row in results), "total": len(tasks), "results": results}


def _atomic_torch_save(payload, path: Path):
    tmp = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    try:
        with tmp.open("xb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_json_save(payload, path: Path):
    """Publish a completed clock segment only after its native exports seal."""
    tmp = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    try:
        with tmp.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_best_blob(weights, out, step):
    path = Path(out) / f"best.step-{step:09d}-{secrets.token_hex(6)}.pt"
    _atomic_torch_save(weights, path)
    return {"file": path.name, "sha256": file_sha256(path)}


def best_blob_path(out, reference):
    name = reference.get("file")
    if not isinstance(name, str) or Path(name).name != name or not name.startswith("best.step-") or not name.endswith(".pt"):
        raise ValueError("Invalid versioned best-weight reference")
    path = Path(out) / name
    if not path.is_file() or file_sha256(path) != reference.get("sha256"):
        raise ValueError("Best-weight blob is missing or its integrity hash changed")
    return path


def source_weight_identity(directory):
    """Stream source config and weight hashes without loading a second model."""
    files = [Path(directory) / "config.json"] + sorted(Path(directory).glob("*.safetensors"))
    if len(files) < 2:
        raise ValueError("Source model needs a config and safetensors weights")
    return {path.name: file_sha256(path) for path in files}


def _export_identity(model, tokenizer, metadata):
    state = extract_clean_model_state_dict(model, to_cpu=False)
    weights = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        weights.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode("utf8"))
        weights.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()).cast("B"))
    stable_metadata = {key: value for key, value in metadata.items() if key not in ("initial", "initial_validation_loss")}
    identity = {
        "weights_sha256": weights.hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode("utf8")).hexdigest(),
        "chat_template": tokenizer.chat_template,
        "metadata": stable_metadata,
    }
    return json.loads(json.dumps(identity))


_ALLOWED_LEX_RECEIPT_KEYS = (
    "schema",
    "io_mode",
    "chunk_bytes",
    "lexical_dir_name",
    "max_tokens",
    "skip_tokens",
    "min_count",
    "top_k",
    "bos_token_id",
    "score_encoding",
    "use_skip_bigram",
    "total_tokens_read",
    "total_bytes_read",
    "uni_contexts",
    "bi_contexts",
    "skip_contexts",
    "stored_entries",
    "slices",
    "disjointness",
    "lexical_table_sha256",
    "receipt_sha256",
)


def _extract_live_lexical_buffers(model: object) -> dict[str, torch.Tensor]:
    """Collect live ``cplm_head.lex_{uni,bi,skip}_{keys,ids,cnts}`` tensors from an unwrapped model."""
    out: dict[str, torch.Tensor] = {}
    if model is None or not hasattr(model, "state_dict"):
        return out
    sd = model.state_dict()
    for raw_k, t in sd.items():
        clean_k = ".".join(p for p in str(raw_k).split(".") if p != "_orig_mod")
        for grp in ("uni", "bi", "skip"):
            for sfx in ("keys", "ids", "cnts"):
                target = f"cplm_head.lex_{grp}_{sfx}"
                if clean_k == target and isinstance(t, torch.Tensor):
                    out[target] = t
    return out


def _copy_cplm_lexical_receipt_if_present(
    pending: Path,
    *,
    preferred_sources: tuple[Path, ...] = (),
    model: object | None = None,
) -> None:
    """Copy a verified, sanitized ``cplm_lexical_receipt.json`` into a release dir (zero-mmap, symlink-safe)."""
    from orrery.cplm_lexical import (
        _assert_no_symlink_or_reparse_chain,
        compute_lexical_receipt_body_sha256,
        compute_lexical_table_sha256,
        read_json_file_bounded,
    )

    _assert_no_symlink_or_reparse_chain(pending, label="export staging directory")
    pending_base = os.path.normcase(os.path.realpath(str(pending)))
    pending_prefix = pending_base if pending_base.endswith(os.sep) else pending_base + os.sep
    for src_dir in preferred_sources:
        src_root = Path(src_dir)
        _assert_no_symlink_or_reparse_chain(src_root, label="lexical receipt source directory")
        candidate = src_root / "cplm_lexical_receipt.json"
        if not os.path.lexists(candidate):
            continue
        receipt_obj = read_json_file_bounded(
            candidate,
            max_bytes=1_048_576,
            allowed_root=src_root,
            label="cplm_lexical_receipt.json",
        )
        if not isinstance(receipt_obj, dict) or receipt_obj.get("schema") != "orrery_cplm_lexical_receipt_v1":
            raise ValueError(f"Invalid CPLM lexical receipt schema in {candidate}")
        disjoint = receipt_obj.get("disjointness")
        if not isinstance(disjoint, dict) or disjoint.get("overlap_detected") is not False:
            raise ValueError(f"CPLM lexical receipt missing overlap_detected=False in {candidate}")
        tok_read = receipt_obj.get("total_tokens_read")
        if isinstance(tok_read, bool) or not isinstance(tok_read, int) or tok_read <= 0:
            raise ValueError(f"CPLM lexical receipt has invalid total_tokens_read={tok_read!r} in {candidate}")
        rc_sha = receipt_obj.get("receipt_sha256")
        expected_sha = compute_lexical_receipt_body_sha256(receipt_obj)
        if not isinstance(rc_sha, str) or rc_sha != expected_sha:
            raise ValueError(f"CPLM lexical receipt SHA-256 mismatch in {candidate}")
        if "lexical_table_sha256" in receipt_obj and model is not None:
            rc_tbl_sha = receipt_obj.get("lexical_table_sha256")
            if not isinstance(rc_tbl_sha, str) or not _EXPORT_SHA256_RE.fullmatch(rc_tbl_sha):
                raise ValueError(f"CPLM lexical receipt has invalid lexical_table_sha256 in {candidate}")
            live_lex = _extract_live_lexical_buffers(model)
            has_core_lex = all(
                f"cplm_head.lex_{grp}_{sfx}" in live_lex
                for grp in ("uni", "bi")
                for sfx in ("keys", "ids", "cnts")
            )
            if live_lex and not has_core_lex:
                raise ValueError(f"Partial CPLM lexical buffers on model when verifying {candidate}")
            if not live_lex:
                model_cfg = getattr(model, "config", None)
                expects_lex = bool(
                    getattr(model_cfg, "cplm_use_novel_lexical_mem", False)
                    or getattr(model_cfg, "use_cplm_novel_lexical_mem", False)
                )
                if expects_lex:
                    raise ValueError(f"Missing expected CPLM lexical buffers on model when verifying {candidate}")
                return
            if any(t.is_meta for t in live_lex.values()):
                raise ValueError(f"Cannot verify lexical_table_sha256 against meta tensors for {candidate}")
            live_tbl_sha = compute_lexical_table_sha256(live_lex)
            if rc_tbl_sha != live_tbl_sha:
                raise ValueError(
                    f"CPLM lexical receipt table digest mismatch in {candidate}: "
                    f"receipt={rc_tbl_sha}, model={live_tbl_sha}"
                )
        sanitized = {k: receipt_obj[k] for k in _ALLOWED_LEX_RECEIPT_KEYS if k in receipt_obj}
        sanitized["receipt_sha256"] = compute_lexical_receipt_body_sha256(sanitized)
        out_path = pending / "cplm_lexical_receipt.json"
        if os.path.lexists(out_path):
            _assert_no_symlink_or_reparse_chain(out_path, label="destination cplm_lexical_receipt.json")
        out_real = os.path.normcase(os.path.realpath(str(out_path)))
        if not out_real.startswith(pending_prefix) or os.path.dirname(out_real) != pending_base:
            raise ValueError(f"Receipt destination path resolves outside {pending_base}: {out_path}")
        tmp_path = pending / f".cplm_lexical_receipt.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        tmp_real = os.path.normcase(os.path.realpath(str(tmp_path)))
        if not tmp_real.startswith(pending_prefix) or os.path.dirname(tmp_real) != pending_base:
            raise ValueError(f"Receipt staging path resolves outside {pending_base}: {tmp_path}")
        payload_bytes = (json.dumps(sanitized, indent=2) + "\n").encode("utf-8")
        wr_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        wr_fd = os.open(tmp_real, wr_flags, 0o644)
        replaced = False
        try:
            try:
                with os.fdopen(wr_fd, "wb", closefd=False) as fh:
                    fh.write(payload_bytes)
            finally:
                os.close(wr_fd)
            os.replace(tmp_real, out_real)
            replaced = True
        finally:
            if not replaced:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_real)
        return


_EXPORT_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_export_receipt_files(receipt: object, directory: Path) -> dict[str, str]:
    """Validate ``export_integrity.json`` root and ``files`` string-to-SHA256 map."""
    if not isinstance(receipt, dict):
        raise ValueError(f"Existing export integrity receipt is not a JSON object: {directory}")
    files = receipt.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"Existing export integrity receipt 'files' must be a dict: {directory}")
    out: dict[str, str] = {}
    for name, digest in files.items():
        if (
            not isinstance(name, str)
            or not name
            or "\x00" in name
            or "/" in name
            or "\\" in name
            or ":" in name
            or name in (".", "..", "export_integrity.json")
        ):
            raise ValueError(f"Invalid filename in export integrity receipt: {name!r}")
        if not isinstance(digest, str) or not _EXPORT_SHA256_RE.fullmatch(digest):
            raise ValueError(f"Invalid SHA-256 digest for {name!r} in export integrity receipt")
        out[name] = digest
    return out


def _verify_exported_weights_match_model(directory: Path, model: object, receipt_files: dict[str, str]) -> None:
    """Authenticate on-disk safetensors weights against the live model (zero-``mmap``, streaming)."""
    from orrery.cplm_lexical import _assert_no_symlink_or_reparse_chain
    from orrery.modeling_orrery import _ST_DTYPE_TO_TORCH_MAP, unfuse_projection_state_dict

    if model is None or not hasattr(model, "state_dict"):
        raise ValueError(f"Cannot authenticate existing export weights without live model state: {directory}")
    dir_real = os.path.normcase(os.path.realpath(str(directory)))
    dir_prefix = dir_real if dir_real.endswith(os.sep) else dir_real + os.sep

    def _confine(name: str) -> str:
        raw_p = directory / name
        _assert_no_symlink_or_reparse_chain(raw_p, label="export artifact")
        real_p = os.path.normcase(os.path.realpath(str(raw_p)))
        if not real_p.startswith(dir_prefix) or os.path.dirname(real_p) != dir_real:
            raise ValueError(f"Export artifact {name!r} resolves outside {dir_real}")
        return real_p

    if "model.safetensors.index.json" in receipt_files:
        idx_real = _confine("model.safetensors.index.json")
        idx_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        idx_fd = os.open(idx_real, idx_flags)
        try:
            if not stat.S_ISREG(os.fstat(idx_fd).st_mode):
                raise ValueError("Export shard index is not a regular file")
            with os.fdopen(idx_fd, "rb", closefd=False) as fh:
                raw_idx = fh.read(16 * 1024 * 1024 + 1)
        finally:
            os.close(idx_fd)
        if len(raw_idx) > 16 * 1024 * 1024:
            raise ValueError("Export shard index exceeds 16 MiB cap")
        idx_obj = json.loads(raw_idx.decode("utf-8"))
        wm = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
        if not isinstance(wm, dict) or not wm:
            raise ValueError("Invalid or empty weight_map in export shard index")
        shard_names: set[str] = set()
        for k_wm, v_wm in wm.items():
            if not isinstance(k_wm, str) or not isinstance(v_wm, str) or v_wm not in receipt_files:
                raise ValueError(f"Invalid or missing shard entry in export weight_map: {k_wm!r} -> {v_wm!r}")
            shard_names.add(v_wm)
        shards = [(sn, _confine(sn)) for sn in sorted(shard_names)]
    elif "model.safetensors" in receipt_files:
        wm = None
        shards = [("model.safetensors", _confine("model.safetensors"))]
    else:
        raise ValueError(f"Existing export lacks safetensors weights to verify: {directory}")

    raw_model = unwrap_compiled_model(model)
    live_state = extract_clean_model_state_dict(model, to_cpu=False)
    raw_cfg = getattr(raw_model, "config", None)
    if raw_cfg is not None and any(
        k.endswith(".mixer.qkv_proj.weight") or k.endswith(".gate_up_proj.weight")
        for k in live_state
    ):
        live_state = unfuse_projection_state_dict(live_state, raw_cfg)
    tied_lm_head = False
    if (
        getattr(getattr(raw_model, "config", None), "tie_word_embeddings", True)
        and "lm_head.weight" in live_state
        and "model.embed_tokens.weight" in live_state
        and live_state["lm_head.weight"].data_ptr() == live_state["model.embed_tokens.weight"].data_ptr()
    ):
        tied_lm_head = True

    seen_keys: set[str] = set()
    rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    for shard_name, shard_real in shards:
        # Inline realpath confinement barrier directly before os.open for CodeQL taint hygiene.
        confined_shard = os.path.normcase(os.path.realpath(shard_real))
        if not confined_shard.startswith(dir_prefix) or os.path.dirname(confined_shard) != dir_real:
            raise ValueError(f"Export shard {shard_name!r} resolves outside {dir_real}")
        fd = os.open(confined_shard, rd_flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Export shard is not a regular file: {shard_name}")
            fsize = int(st.st_size)
            with os.fdopen(fd, "rb", closefd=False) as fh:
                hlen_b = fh.read(8)
                if len(hlen_b) != 8:
                    raise ValueError(f"Truncated safetensors header in export shard {shard_name}")
                hlen = int(struct.unpack("<Q", hlen_b)[0])
                if hlen <= 0 or hlen > 100 * 1024 * 1024 or 8 + hlen > fsize:
                    raise ValueError(f"Invalid safetensors header length in export shard {shard_name}")
                hdr = json.loads(fh.read(hlen).decode("utf-8"))
                if not isinstance(hdr, dict):
                    raise ValueError(f"Invalid safetensors header root in export shard {shard_name}")
                data_start = 8 + hlen
                for tkey, tmeta in hdr.items():
                    if tkey == "__metadata__":
                        continue
                    if wm is not None and (tkey not in wm or os.path.normcase(wm[tkey]) != os.path.normcase(shard_name)):
                        continue
                    if not isinstance(tmeta, dict):
                        raise ValueError(f"Invalid tensor metadata for {tkey!r} in export shard {shard_name}")
                    dt_name = tmeta.get("dtype")
                    if not isinstance(dt_name, str) or dt_name not in _ST_DTYPE_TO_TORCH_MAP:
                        raise ValueError(f"Unsupported dtype {dt_name!r} for {tkey!r} in export shard {shard_name}")
                    raw_shape = tmeta.get("shape")
                    if not isinstance(raw_shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in raw_shape):
                        raise ValueError(f"Invalid shape for {tkey!r} in export shard {shard_name}")
                    raw_offs = tmeta.get("data_offsets")
                    if not isinstance(raw_offs, list) or len(raw_offs) != 2 or not all(isinstance(o, int) and not isinstance(o, bool) for o in raw_offs):
                        raise ValueError(f"Invalid data_offsets for {tkey!r} in export shard {shard_name}")
                    begin, end = raw_offs
                    if begin < 0 or end < begin or data_start + end > fsize:
                        raise ValueError(f"Out-of-bounds data_offsets for {tkey!r} in export shard {shard_name}")
                    if tkey not in live_state:
                        raise ValueError(f"Existing export contains unexpected tensor {tkey!r}: {directory}")
                    if live_state[tkey].is_meta:
                        raise ValueError(f"Cannot verify export tensor {tkey!r} against meta live tensor: {directory}")
                    live_t = live_state[tkey].detach().cpu().contiguous()
                    disk_dt = _ST_DTYPE_TO_TORCH_MAP[dt_name]
                    if live_t.dtype != disk_dt or list(live_t.shape) != raw_shape:
                        raise ValueError(f"Existing export tensor {tkey!r} shape/dtype mismatch: {directory}")
                    nbytes = end - begin
                    live_bytes = live_t.numel() * live_t.element_size()
                    if nbytes != live_bytes:
                        raise ValueError(f"Existing export tensor {tkey!r} byte length mismatch: {directory}")
                    disk_h = hashlib.sha256()
                    if nbytes > 0:
                        fh.seek(data_start + begin)
                        rem = nbytes
                        while rem > 0:
                            chunk = fh.read(min(4 * 1024 * 1024, rem))
                            if not chunk:
                                raise ValueError(f"Unexpected EOF reading {tkey!r} from export shard {shard_name}")
                            disk_h.update(chunk)
                            rem -= len(chunk)
                    live_h = hashlib.sha256(memoryview(live_t.reshape(-1).view(torch.uint8).numpy()).cast("B"))
                    if disk_h.hexdigest() != live_h.hexdigest():
                        raise ValueError(f"Existing export tensor {tkey!r} content does not match live model: {directory}")
                    seen_keys.add(tkey)
        finally:
            os.close(fd)

    expected_keys = set(live_state)
    if tied_lm_head and "lm_head.weight" not in seen_keys:
        expected_keys.discard("lm_head.weight")
    if seen_keys != expected_keys:
        raise ValueError(f"Existing export tensor set mismatch against live model: {directory}")


def export_model(model, tokenizer, directory: Path, metadata: dict, *, lexical_receipt_sources: tuple[Path, ...] = ()):
    """Publish once, or verify and adopt the same durable export after interruption."""
    from orrery.cplm_lexical import _assert_no_symlink_or_reparse_chain, read_json_file_bounded

    identity = _export_identity(model, tokenizer, metadata)
    if directory.exists():
        _assert_no_symlink_or_reparse_chain(directory, label="existing export directory")
        dir_real = os.path.normcase(os.path.realpath(str(directory)))
        dir_prefix = dir_real if dir_real.endswith(os.sep) else dir_real + os.sep
        receipt_path = directory / "export_integrity.json"
        if not receipt_path.is_file():
            raise ValueError(f"Existing export lacks an integrity receipt: {directory}")
        receipt = read_json_file_bounded(
            receipt_path,
            max_bytes=1_048_576,
            allowed_root=directory,
            label="export_integrity.json",
        )
        receipt_files = _validate_export_receipt_files(receipt, directory)
        actual_files = {
            path.name
            for path in directory.iterdir()
            if not path.is_symlink() and path.is_file() and path.name != receipt_path.name
        }
        if receipt.get("identity") != identity or actual_files != set(receipt_files):
            raise ValueError(f"Existing export belongs to different weights or training state: {directory}")
        rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        for name, digest in receipt_files.items():
            cand = directory / name
            _assert_no_symlink_or_reparse_chain(cand, label="export artifact")
            real_target = os.path.normcase(os.path.realpath(str(cand)))
            if not real_target.startswith(dir_prefix) or os.path.dirname(real_target) != dir_real:
                raise ValueError(f"Export artifact {name!r} resolves outside {dir_real}")
            fd = os.open(real_target, rd_flags)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError(f"Export artifact is not a regular file: {name}")
                h = hashlib.sha256()
                with os.fdopen(fd, "rb", closefd=False) as fh:
                    while chunk := fh.read(1024 * 1024):
                        h.update(chunk)
            finally:
                os.close(fd)
            if h.hexdigest() != digest:
                raise ValueError(f"Existing export failed integrity verification: {directory}")
        _verify_exported_weights_match_model(directory, model, receipt_files)
        return
    if find_non_finite_tensors(model):
        raise ValueError("Refusing to export nonfinite model weights")
    pending = directory.with_name(directory.name + "." + secrets.token_hex(5) + ".tmp")
    pending.mkdir()
    try:
        raw = unwrap_compiled_model(model)
        raw.save_pretrained(pending, safe_serialization=True)
        tokenizer.save_pretrained(pending)
        if lexical_receipt_sources:
            _copy_cplm_lexical_receipt_if_present(pending, preferred_sources=lexical_receipt_sources, model=raw)
        copy_remote_code(pending)
        scrub_release_files(pending)
        problems = audit_release_json(pending)
        if problems:
            raise ValueError("; ".join(problems))
        (pending / "posttraining.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        card = (
            "# Orrery coding post-training checkpoint\n\n"
            "Supervised coding post-training with assistant-only targets. "
            "Post-training loss and data fingerprints are recorded in posttraining.json. "
            "Coding task success is measured separately.\n"
        )
        if metadata.get("method") == "DPO":
            card = (
                "# Orrery coding preference checkpoint\n\n"
                "DPO against a fixed local SFT reference with assistant response log probabilities. "
                "Preference metrics and source fingerprints are recorded in posttraining.json. "
                "Downstream coding success is evaluated separately.\n"
            )
        elif metadata.get("method") == "SimPO":
            card = (
                "# Orrery coding preference checkpoint\n\n"
                "Reference-free SimPO with length-normalized assistant response log probabilities. "
                "Preference metrics and source fingerprints are recorded in posttraining.json. "
                "Downstream coding success is evaluated separately.\n"
            )
        (pending / "README.md").write_text(card, encoding="utf8")
        receipt = {"identity": identity, "files": {
            path.name: file_sha256(path) for path in pending.iterdir() if path.is_file()
        }}
        (pending / "export_integrity.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
        os.replace(pending, directory)
    finally:
        if pending.exists():
            shutil.rmtree(pending)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--validation", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--max-records", type=int, default=100000)
    p.add_argument("--max-validation-examples", type=int,
                   help="Evaluate the first N usable validation examples; still hash and check every prompt")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--select-on-code-dev", action="store_true",
                   help="Select by passing eight custom development tasks, breaking ties by validation CE")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--attn-backend", choices=("auto", "cudnn", "efficient", "math"), default="cudnn")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--truncate-response", action="store_true")
    p.add_argument("--tool-dialogues", action="store_true",
                   help="Train assistant JSON actions with native tool observation roles")
    p.add_argument("--whole-dialogue", action="store_true",
                   help="With --tool-dialogues: rows are whole dialogues (build_sft --whole-dialogue) and every supervised "
                        "assistant turn in one sequence is a target, instead of one row per turn. Default off.")
    p.add_argument("--reinit-control-rows", choices=("none", "mean"), default="none",
                   help="Before training, set the chat/tool control-token rows (ids never seen in pretraining) to the mean of "
                        "the ordinary rows (--tune full only; ignored on --resume, whose state already holds the rows). Default none.")
    p.add_argument("--tool-schema", choices=tool_protocol.schema_names(), default=tool_protocol.BUILTIN_SCHEMA,
                   help="Declared tool set for --tool-dialogues (orrery.tool_protocol registry); the default is the built-in "
                        "six-tool set, so existing runs are unchanged")
    p.add_argument("--legacy-chat-format", action=argparse.BooleanOptionalAction, default=None,
                   help="Train with the pre-v1 chat template (<|im_start|><|user|> role tokens, BOS/EOS in the template) "
                        "so older checkpoints keep their format; the default detects the format from the saved tokenizer "
                        "(no chat template: Orrery runtime format v1, ChatML + Hermes tools); --no-legacy-chat-format converts explicitly")
    p.add_argument("--causal-right-padding", action="store_true",
                   help="Use implicit causal attention for dense GQA with masked right-padding targets")
    p.add_argument("--compute-microbatch", type=int, help="Group the same logical update into length-sorted chunks of this size")
    p.add_argument("--padding-multiple", type=int, default=8, help="Round physical training widths to this multiple")
    p.add_argument("--allow-agent-markers", action="store_true",
                   help="Allow Orrery agent/coding content markers (<think>, <tool_call>, <tool_response>, <|file_sep|>, FIM) in SFT examples while banning turn-forging/reserved tokens (note: --tool-dialogues still validates assistant actions with tool_protocol.parse_action; chat-mode SFT accepts <think>...</think> + <tool_call>).")
    p.add_argument("--tune", choices=("full", "sparse-expert-outputs", "sparse-low-rank", "shared-expert", "shared-expert-outputs", "routers-only", "cplm-head", "solo-safe-c3"), default="full",
                   help="Tune the full model, routed output matrices, routed low-rank factors plus routers, MoE shared_expert (SEAL), MoE routers only, CPLM pointer head only, or solo-safe C3 ordinary-dispatch params.")
    p.add_argument("--use-cplm-head", action="store_true",
                   help="Attach or enable opt-in <|file_sep|>-isolated CPLM / Bifocal ICPLM pointer output head.")
    p.add_argument("--cplm-dim", type=int, default=64,
                   help="Pointer projection dimension when attaching --use-cplm-head.")
    p.add_argument("--no-cplm-induction", action="store_true",
                   help="Use symbol-only CPLM+RoPE instead of Bifocal Symbol+Induction ICPLM when attaching --use-cplm-head.")
    p.add_argument("--use-cplm-pmi-prior", action="store_true",
                   help="Enable Output Embedding Centering + unigram log-prior buffer when attaching --use-cplm-head.")
    p.add_argument("--use-cplm-uncertainty-gate", action="store_true",
                   help="Enable Wave-7 10-feature stop-grad uncertainty + match-margin CPLM mixture gate when attaching --use-cplm-head.")
    p.add_argument("--use-cplm-support-tilt", action="store_true",
                   help="Enable 12-feature zero-init active-support log-odds partition tilt (+13 params) inside CPLM head.")
    p.add_argument("--use-cplm-novel-lexical-mem", action="store_true",
                   help="Enable exclusive novel-token 1/2-gram train-only lexical memory branch inside CPLM head.")
    p.add_argument("--use-cplm-dirichlet-backoff", action="store_true",
                   help="Enable empirical-Bayes Dirichlet-smoothed lexical backoff inside CPLM head (mutually exclusive with MKN).")
    p.add_argument("--use-cplm-mkn-backoff", action="store_true",
                   help="Enable Modified Kneser-Ney U16 lexical backoff inside CPLM head (mutually exclusive with Dirichlet).")
    p.add_argument("--use-cplm-skip-bigram", action="store_true",
                   help="Enable skip-bigram (t-2 -> t) lexical memory branch inside CPLM head.")
    p.add_argument("--use-cplm-rich-lex-gate", action="store_true",
                   help="Enable zero-byte runtime lexical confidence features in CPLM novel_lex_gate_proj.")
    p.add_argument("--use-cplm-subword-morphology", action="store_true",
                   help="Enable static ByteLevel subword morphology stem CSR transfer inside CPLM head.")
    p.add_argument("--cplm-morphology-tokenizer-json", type=Path, default=None,
                   help="Path to tokenizer.json used to build the static subword morphology stem CSR graph.")
    p.add_argument("--cplm-lexical-data-dir", type=Path, default=None,
                   help="Directory of disjoint uint16 .bin shard(s) (or manifest.json) for CPLM novel lexical memory (zero-mmap streaming).")
    p.add_argument("--cplm-lexical-max-tokens", type=int, default=6_000_000,
                   help="Maximum tokens streamed from --cplm-lexical-data-dir for CPLM novel lexical memory.")
    p.add_argument("--cplm-lexical-top-k", type=int, default=32,
                   help="Top-K successors kept per 1-gram/2-gram context in CPLM novel lexical memory.")
    p.add_argument("--cplm-lexical-min-count", type=int, default=2,
                   help="Minimum occurrence count required to retain a successor entry in CPLM novel lexical memory.")
    p.add_argument("--cplm-lexical-disjoint-skip-tokens", type=int, default=0,
                   help="Leading tokens skipped in --cplm-lexical-data-dir to keep lexical counts disjoint from train.")
    p.add_argument("--use-aux-loss-free-router", action="store_true",
                   help="Enable DeepSeek-V3 / GLM-4.5 aux-loss-free router bias balancing (`exp_probs_b`)")
    p.add_argument("--router-bias-update-speed", type=float, default=None,
                   help="Step size for aux-loss-free router bias updates (implies --use-aux-loss-free-router)")
    p.add_argument("--router-bias-mode", choices=("sign", "pi"), default=None,
                   help="Feedback controller for aux-loss-free MoE router bias updates ('sign' or 'pi'; implies --use-aux-loss-free-router)")
    p.add_argument("--router-aux-loss-coef", type=float, default=None,
                   help="Override router_aux_loss_coef on the loaded MoE model (e.g. 0.0 with --use-aux-loss-free-router)")
    p.add_argument("--low-rank-rank",type=int,choices=(8,16),default=8,
                   help="Rank of each routed down-projection adapter in sparse-low-rank mode")
    p.add_argument("--low-rank-engram-val-proj",action="store_true",
                   help="Also train the Engram value projection; its lookup table remains frozen on CPU")
    p.add_argument("--resume", type=Path)
    stop = p.add_mutually_exclusive_group()
    stop.add_argument("--stop-after-step", type=int, help="Save and stop at this update while retaining the planned schedule")
    stop.add_argument("--max-train-seconds",type=float,
                      help="Positive training-segment wall-time cap; stop at an optimizer boundary, then validate/checkpoint/export. Setup and sealing are outside the cap.")
    return p


def _export_model_with_receipts(export_fn, *args, lexical_receipt_sources=(), **kwargs):
    params = inspect.signature(export_fn).parameters
    if "lexical_receipt_sources" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return export_fn(*args, lexical_receipt_sources=lexical_receipt_sources, **kwargs)
    return export_fn(*args, **kwargs)


def main(argv=None):
    args = build_parser().parse_args(argv)
    for name in ("steps", "batch_size", "grad_accum", "max_length", "max_records", "eval_every", "save_every", "log_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.max_length < 8 or args.max_length % 8:
        raise ValueError("--max-length must be a multiple of eight")
    if args.tool_dialogues and args.truncate_response:
        raise ValueError("--tool-dialogues requires complete assistant JSON actions")
    if args.whole_dialogue and not args.tool_dialogues:
        raise ValueError("--whole-dialogue requires --tool-dialogues")
    if args.reinit_control_rows != "none" and args.tune != "full":
        raise ValueError("--reinit-control-rows requires --tune full (sparse tuning freezes the embeddings)")
    tool_protocol.set_schema(args.tool_schema)
    if args.padding_multiple < 8 or args.padding_multiple % 8 or args.max_length % args.padding_multiple:
        raise ValueError("--padding-multiple must be divisible by eight and divide --max-length")
    if args.compute_microbatch is not None and not 1 <= args.compute_microbatch <= args.batch_size * args.grad_accum:
        raise ValueError("Invalid physical microbatch size")
    if args.max_validation_examples is not None and args.max_validation_examples < 1:
        raise ValueError("--max-validation-examples must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.warmup < 0 or not 0 <= args.weight_decay < 1:
        raise ValueError("Learning rate, warmup or weight decay is invalid")
    if args.stop_after_step is not None and not 0 < args.stop_after_step <= args.steps:
        raise ValueError("--stop-after-step must lie inside the planned training run")
    if args.max_train_seconds is not None and (not math.isfinite(args.max_train_seconds) or args.max_train_seconds <= 0):
        raise ValueError("--max-train-seconds must be positive and finite")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requires an available CUDA GPU")
    if args.compile and device.type != "cuda":
        raise ValueError("--compile requires CUDA")
    if args.out.exists() and any(args.out.iterdir()) and args.resume is None:
        raise ValueError("--out already contains files. Resume its state or choose a new directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = configure_chat_tokenizer(
        PreTrainedTokenizerFast.from_pretrained(args.tokenizer or args.model, local_files_only=True),
        tool_mode=args.tool_dialogues,
        legacy=args.legacy_chat_format,
    )
    train, train_keys, train_sha, train_counts = read_examples(
        args.train, tokenizer, args.max_length, args.max_records, args.truncate_response, args.tool_dialogues,
        args.whole_dialogue, allow_agent_markers=args.allow_agent_markers
    )
    val, val_keys, val_sha, val_counts = read_examples(
        args.validation, tokenizer, args.max_length,
        min(args.max_records, args.max_validation_examples or args.max_records), args.truncate_response, args.tool_dialogues,
        args.whole_dialogue, allow_agent_markers=args.allow_agent_markers
    )
    if train_keys & val_keys:
        raise ValueError("Training and validation share at least one normalized prompt")
    low_rank_tuning = args.tune == "sparse-low-rank"
    shared_expert_tuning = args.tune in ("shared-expert", "shared-expert-outputs")
    routers_only_tuning = args.tune == "routers-only"
    cplm_head_tuning = args.tune == "cplm-head"
    solo_safe_c3_tuning = args.tune == "solo-safe-c3"
    use_native_dtype = low_rank_tuning or ((shared_expert_tuning or routers_only_tuning or cplm_head_tuning or solo_safe_c3_tuning) and device.type == "cuda")
    model = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True,
                                             **({"dtype": "auto"} if use_native_dtype else {"dtype": torch.float32}))
    if getattr(args, "use_cplm_mkn_backoff", False) and getattr(args, "use_cplm_dirichlet_backoff", False):
        raise ValueError("--use-cplm-mkn-backoff is mutually exclusive with --use-cplm-dirichlet-backoff")
    if (
        getattr(args, "use_cplm_uncertainty_gate", False)
        or getattr(args, "use_cplm_support_tilt", False)
        or getattr(args, "use_cplm_novel_lexical_mem", False)
        or getattr(args, "use_cplm_dirichlet_backoff", False)
        or getattr(args, "use_cplm_mkn_backoff", False)
        or getattr(args, "use_cplm_skip_bigram", False)
        or getattr(args, "use_cplm_rich_lex_gate", False)
        or getattr(args, "use_cplm_subword_morphology", False)
    ) and bool(getattr(args, "no_cplm_induction", False)):
        raise ValueError("CPLM gating/lexical/morphology flags cannot be combined with --no-cplm-induction")
    if getattr(args, "use_cplm_novel_lexical_mem", False):
        if int(getattr(args, "cplm_lexical_max_tokens", 6_000_000)) < 1:
            raise ValueError(f"--cplm-lexical-max-tokens must be >= 1, got {args.cplm_lexical_max_tokens}")
        if not (1 <= int(getattr(args, "cplm_lexical_top_k", 32)) <= 256):
            raise ValueError(f"--cplm-lexical-top-k must be in [1, 256], got {args.cplm_lexical_top_k}")
        if int(getattr(args, "cplm_lexical_min_count", 2)) < 1:
            raise ValueError(f"--cplm-lexical-min-count must be >= 1, got {args.cplm_lexical_min_count}")
        if int(getattr(args, "cplm_lexical_disjoint_skip_tokens", 0)) < 0:
            raise ValueError(f"--cplm-lexical-disjoint-skip-tokens must be >= 0, got {args.cplm_lexical_disjoint_skip_tokens}")
        if args.cplm_lexical_data_dir is not None and not Path(args.cplm_lexical_data_dir).is_dir():
            raise ValueError(f"--cplm-lexical-data-dir does not exist or is not a directory: {args.cplm_lexical_data_dir}")
        if not getattr(args, "use_cplm_head", False) and model.cplm_head is None:
            raise ValueError("--use-cplm-novel-lexical-mem requires --use-cplm-head or a checkpoint with use_cplm_head=True")
    elif getattr(args, "cplm_lexical_data_dir", None) is not None:
        raise ValueError("--cplm-lexical-data-dir requires --use-cplm-novel-lexical-mem")
    if (
        getattr(args, "use_cplm_dirichlet_backoff", False)
        or getattr(args, "use_cplm_mkn_backoff", False)
        or getattr(args, "use_cplm_skip_bigram", False)
        or getattr(args, "use_cplm_rich_lex_gate", False)
    ) and not (
        getattr(args, "use_cplm_novel_lexical_mem", False)
        or bool(getattr(model.config, "cplm_use_novel_lexical_mem", False))
    ):
        raise ValueError(
            "Dirichlet/MKN/skip-bigram/rich-lex-gate require --use-cplm-novel-lexical-mem "
            "or a checkpoint with cplm_use_novel_lexical_mem=True"
        )
    _cli_args = sys.argv[1:] if argv is None else list(argv)
    _wants_any_cplm = bool(
        getattr(args, "use_cplm_head", False)
        or getattr(args, "use_cplm_pmi_prior", False)
        or getattr(args, "use_cplm_uncertainty_gate", False)
        or getattr(args, "use_cplm_support_tilt", False)
        or getattr(args, "use_cplm_novel_lexical_mem", False)
        or getattr(args, "use_cplm_dirichlet_backoff", False)
        or getattr(args, "use_cplm_mkn_backoff", False)
        or getattr(args, "use_cplm_skip_bigram", False)
        or getattr(args, "use_cplm_rich_lex_gate", False)
        or getattr(args, "use_cplm_subword_morphology", False)
    )
    if _wants_any_cplm:
        had_cplm = model.cplm_head is not None
        explicit_cplm_dim = any(a == "--cplm-dim" or a.startswith("--cplm-dim=") for a in _cli_args)
        explicit_lex_k = any(a == "--cplm-lexical-top-k" or a.startswith("--cplm-lexical-top-k=") for a in _cli_args)
        model.enable_cplm_head(
            cplm_dim=int(getattr(args, "cplm_dim", 64)) if (not had_cplm or explicit_cplm_dim) else None,
            use_induction=False if bool(getattr(args, "no_cplm_induction", False)) else (True if not had_cplm else None),
            use_pmi_prior=True if bool(getattr(args, "use_cplm_pmi_prior", False)) else None,
            use_uncertainty_gate=(
                True
                if (
                    getattr(args, "use_cplm_uncertainty_gate", False)
                    or getattr(args, "use_cplm_support_tilt", False)
                    or getattr(args, "use_cplm_novel_lexical_mem", False)
                    or getattr(args, "use_cplm_dirichlet_backoff", False)
                    or getattr(args, "use_cplm_mkn_backoff", False)
                    or getattr(args, "use_cplm_skip_bigram", False)
                    or getattr(args, "use_cplm_rich_lex_gate", False)
                    or getattr(args, "use_cplm_subword_morphology", False)
                )
                else None
            ),
            use_support_tilt=True if getattr(args, "use_cplm_support_tilt", False) else None,
            use_novel_lexical_mem=True if getattr(args, "use_cplm_novel_lexical_mem", False) else None,
            use_dirichlet_backoff=True if getattr(args, "use_cplm_dirichlet_backoff", False) else None,
            use_mkn_backoff=True if getattr(args, "use_cplm_mkn_backoff", False) else None,
            use_skip_bigram=True if getattr(args, "use_cplm_skip_bigram", False) else None,
            use_rich_lex_gate=True if getattr(args, "use_cplm_rich_lex_gate", False) else None,
            use_subword_morphology=True if getattr(args, "use_cplm_subword_morphology", False) else None,
            lexical_top_k=(
                int(getattr(args, "cplm_lexical_top_k", 32))
                if (getattr(args, "use_cplm_novel_lexical_mem", False) and (not had_cplm or explicit_lex_k))
                else None
            ),
        )
    if (
        model.cplm_head is not None
        and model.cplm_head.use_subword_morphology
        and int(model.cplm_head.morph_indptr.numel()) <= 1
    ):
        from orrery.cplm_lexical import build_subword_morphology_csr

        tok_json_path: Path | None = getattr(args, "cplm_morphology_tokenizer_json", None)
        tok_allowed_root: Path | None = None
        if tok_json_path is None:
            for cand_dir in (args.tokenizer, args.model):
                if cand_dir is not None and (Path(cand_dir) / "tokenizer.json").is_file():
                    tok_allowed_root = Path(cand_dir)
                    tok_json_path = tok_allowed_root / "tokenizer.json"
                    break
        if tok_json_path is None:
            raise ValueError(
                "--use-cplm-subword-morphology requires --cplm-morphology-tokenizer-json or a tokenizer.json "
                "under --tokenizer / --model"
            )
        morph_stem, morph_indptr, morph_members = build_subword_morphology_csr(
            tok_json_path,
            vocab_size=int(model.config.vocab_size),
            sep_token_id=getattr(model.config, "bos_token_id", None),
            allowed_root=tok_allowed_root,
        )
        model.cplm_head.set_subword_morphology_csr(
            stem_of_tok=morph_stem, indptr=morph_indptr, members=morph_members
        )
        print(
            json.dumps(
                {
                    "event": "cplm_morphology_built",
                    "num_classes": int(morph_indptr.numel()) - 1,
                    "eligible_tokens": int(morph_members.numel()),
                    "total_bytes": int((morph_stem.numel() + morph_indptr.numel() + morph_members.numel()) * 2),
                }
            ),
            flush=True,
        )
    _needs_post_resume_lex = False
    if model.cplm_head is not None and model.cplm_head.use_novel_lexical_mem:
        had_populated_lex = bool(
            model.cplm_head.lex_uni_keys.numel() > 0 or model.cplm_head.lex_bi_keys.numel() > 0
        )
        if not had_populated_lex and args.cplm_lexical_data_dir is None:
            raise ValueError(
                "CPLM novel lexical memory is enabled with empty buffers; pass --cplm-lexical-data-dir "
                "pointing to a disjoint uint16 .bin shard directory."
            )
        if args.cplm_lexical_data_dir is not None and (not had_populated_lex or args.resume is None):
            if args.resume is not None and args.tune == "full":
                # Defer until after resume state_dict is loaded so we never write a stale receipt before overwrite.
                _needs_post_resume_lex = True
            else:
                from orrery.cplm_lexical import build_cplm_lexical_memory_from_dir

                lex_receipt = build_cplm_lexical_memory_from_dir(
                    model.cplm_head,
                    lexical_data_dir=args.cplm_lexical_data_dir,
                    max_tokens=int(args.cplm_lexical_max_tokens),
                    min_count=int(args.cplm_lexical_min_count),
                    skip_tokens=int(args.cplm_lexical_disjoint_skip_tokens),
                    bos_token_id=getattr(model.config, "bos_token_id", None),
                    train_source_paths=[args.train],
                    val_source_paths=[args.validation],
                    receipt_path=args.out / "cplm_lexical_receipt.json",
                )
                print(
                    json.dumps(
                        {
                            "event": "cplm_lexical_built",
                            "total_tokens_read": lex_receipt["total_tokens_read"],
                            "uni_contexts": lex_receipt["uni_contexts"],
                            "bi_contexts": lex_receipt["bi_contexts"],
                            "stored_entries": lex_receipt["stored_entries"],
                            "overlap_detected": lex_receipt["disjointness"]["overlap_detected"],
                            "receipt_sha256": lex_receipt["receipt_sha256"],
                        }
                    ),
                    flush=True,
                )
    if (
        getattr(args, "use_aux_loss_free_router", False)
        or getattr(args, "router_bias_update_speed", None) is not None
        or getattr(args, "router_bias_mode", None) is not None
    ):
        model.enable_aux_loss_free_router(
            speed=getattr(args, "router_bias_update_speed", None),
            router_aux_loss_coef=getattr(args, "router_aux_loss_coef", None),
            mode=getattr(args, "router_bias_mode", None),
        )
    elif getattr(args, "router_aux_loss_coef", None) is not None:
        coef = float(args.router_aux_loss_coef)
        if not math.isfinite(coef) or coef < 0.0:
            raise ValueError(f"--router-aux-loss-coef must be finite and >= 0, got {args.router_aux_loss_coef!r}")
        model.config.router_aux_loss_coef = coef
        for mod in model.modules():
            if hasattr(mod, "router_aux_loss_coef"):
                mod.router_aux_loss_coef = coef
    if int(model.config.vocab_size) != len(tokenizer):
        raise ValueError("Model vocabulary and tokenizer length differ")
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("--max-length exceeds the model context")
    sparse_tuning = args.tune in (
        "sparse-expert-outputs",
        "sparse-low-rank",
        "shared-expert",
        "shared-expert-outputs",
        "routers-only",
        "cplm-head",
        "solo-safe-c3",
    )
    if low_rank_tuning and device.type == "cuda" and next(model.parameters()).dtype != torch.bfloat16:
        raise ValueError("Sparse low-rank CUDA training requires a BF16 source export")
    if model.config.use_engram and not sparse_tuning:
        raise ValueError("Coding post-training currently expects the dense core")
    if args.causal_right_padding:
        layer_types = [*model.config.prelude_layer_types, *model.config.trunk_layer_types, *model.config.coda_layer_types]
        if any(kind != "gqa" for kind in layer_types) or model.config.num_experts != 1 or model.config.kv_short_conv:
            raise ValueError("--causal-right-padding requires dense GQA without temporal convolutions")
    model.config.mtp_steps = 0
    model.mtp_heads = None
    tuning_counts = None
    promoted_dtypes: dict[str, torch.dtype] = {}
    if sparse_tuning:
        if low_rank_tuning:
            tuning_counts = configure_sparse_lowrank(model, args.low_rank_rank, args.low_rank_engram_val_proj)
        elif shared_expert_tuning:
            tuning_counts = configure_shared_expert(model, outputs_only=(args.tune == "shared-expert-outputs"))
        elif routers_only_tuning:
            tuning_counts = configure_routers_only(model)
        elif cplm_head_tuning:
            tuning_counts = configure_cplm_head(model)
        elif solo_safe_c3_tuning:
            tuning_counts = configure_solo_safe_c3(model)
        else:
            tuning_counts = configure_sparse_expert_outputs(model)
        # This transfer temporarily detaches the CPU lookup table so it never
        # allocates a GPU copy. Every routed expert participates in this mode.
        from orrery.train_lm import place_model_on_device
        place_model_on_device(model, device, "cpu" if model.model.engram is not None else "off")
        if (shared_expert_tuning or routers_only_tuning or cplm_head_tuning or solo_safe_c3_tuning) and device.type == "cuda":
            promoted_dtypes = promote_trainable_to_fp32(model)
    else:
        model.to(device)
    model.tie_weights()
    model.reset_aux_loss_free_router_accumulators()
    if args.resume is None:
        reinit_control_rows(model, args.reinit_control_rows)
    set_attention_backend(model, args.attn_backend)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, weight_decay=args.weight_decay, fused=device.type == "cuda", foreach=False
    )
    config = {
        key: value for key, value in vars(args).items()
        if key not in ("model", "tokenizer", "train", "validation", "out", "resume", "stop_after_step",
                       "compute_microbatch", "padding_multiple", "low_rank_rank", "low_rank_engram_val_proj",
                       "max_train_seconds", "allow_agent_markers")
    }
    if args.allow_agent_markers:  # absent at default so existing checkpoints still resume cleanly
        config["allow_agent_markers"] = True
    config["legacy_chat_format"] = is_legacy_tokenizer(tokenizer)  # the resolved format, not the tri-state flag
    config.update(train_sha256=train_sha, validation_sha256=val_sha, chat_template=tokenizer.chat_template,
                  tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode("utf8")).hexdigest(),
                  model_config=model.config.to_dict())
    source_identity = source_weight_identity(args.model) if not sparse_tuning else None
    if source_identity is not None:
        config["base_model_weights"] = source_identity
    source_provenance = {"verification": "source_weights_hashed", "files": source_identity} if source_identity else None
    code_tasks = _code_dev_tasks() if args.select_on_code_dev else None
    if code_tasks:
        config["code_dev_sha256"] = hashlib.sha256(
            json.dumps(code_tasks, sort_keys=True).encode("utf8")
        ).hexdigest()
    if sparse_tuning:
        objective = (
            "assistant_token_cross_entropy"
            if (shared_expert_tuning or cplm_head_tuning or solo_safe_c3_tuning)
            else "assistant_token_cross_entropy_plus_router_load_balance"
        )
        config.update(base_model=(lowrank_base_identity(args.model) if low_rank_tuning else base_model_identity(args.model)), trainable_parameters=tuning_counts,
                      training_paths={key: str(getattr(args, key).resolve()) for key in ("train", "validation", "tokenizer", "out")
                                      if getattr(args, key) is not None},
                      objective=objective)
    if low_rank_tuning:
        config.update(low_rank_rank=args.low_rank_rank,low_rank_engram_val_proj=args.low_rank_engram_val_proj,
                      low_rank_scale=1.0,low_rank_trainable_dtype="float32",low_rank_native_dtype=str(next(model.parameters()).dtype))
    step, epoch, cursor, best_step, best_loss = 0, 0, 0, 0, math.inf
    current_code = best_code = None
    current_validation_loss = None
    gradient_coverage = {}
    best_path, state_path = args.out / "best_weights.pt", args.out / "state.pt"
    best_reference = None
    best_pi_integrals: dict[str, torch.Tensor] | None = None
    legacy_best = None
    resume_weights = None
    resume_pi_integrals: dict[str, torch.Tensor] | None = None
    clock_reporting = args.max_train_seconds is not None
    use_mmap = _default_mmap()
    if args.resume:
        saved = load_state_file(args.resume, map_location="cpu", mmap=use_mmap)
        previous_config = dict(saved.get("run_config") or {})
        clock_reporting = clock_reporting or bool(saved.get("clock_controlled"))
        previous_config.setdefault("max_validation_examples", None)
        previous_config.setdefault("causal_right_padding", False)
        previous_config.setdefault("tune", "full")
        previous_config.setdefault("select_on_code_dev", False)
        previous_config.setdefault("tool_dialogues", False)
        previous_config.setdefault("whole_dialogue", False)
        previous_config.setdefault("reinit_control_rows", "none")
        previous_config.setdefault("tool_schema", tool_protocol.BUILTIN_SCHEMA)
        previous_config.setdefault("legacy_chat_format", True)  # states written before the flag used the pre-v1 format
        previous_config.setdefault("use_aux_loss_free_router", False)
        previous_config.setdefault("router_bias_update_speed", None)
        previous_config.setdefault("router_bias_mode", None)
        previous_config.setdefault("router_aux_loss_coef", None)
        if isinstance(previous_config.get("model_config"), dict):
            previous_config["model_config"] = dict(previous_config["model_config"])
            previous_config["model_config"].setdefault("router_bias_mode", "sign")
        if args.allow_agent_markers:
            previous_config.setdefault("allow_agent_markers", False)
        if source_identity is not None and "base_model_weights" not in previous_config:
            config.pop("base_model_weights")
            source_provenance = {"verification": "legacy_state_source_unverified", "observed_source_files": source_identity}
        if previous_config != config:
            raise ValueError("Resume configuration, tokenizer or data fingerprints changed")
        if sparse_tuning:
            if saved.get("model_state_kind") != args.tune:
                raise ValueError("Sparse tuning requires an adapter checkpoint from the same mode")
            load_sparse_parameter_state(model, saved["model"])
        else:
            from orrery.cplm_lexical import sync_dynamic_lexical_buffers

            sync_dynamic_lexical_buffers(model, saved["model"])
            model.load_state_dict(saved["model"], strict=True)
            load_router_pi_integrals(model, saved.get("router_pi_integrals"))
            if _needs_post_resume_lex and model.cplm_head is not None and (
                model.cplm_head.lex_uni_keys.numel() == 0 and model.cplm_head.lex_bi_keys.numel() == 0
            ):
                from orrery.cplm_lexical import build_cplm_lexical_memory_from_dir

                lex_receipt = build_cplm_lexical_memory_from_dir(
                    model.cplm_head,
                    lexical_data_dir=args.cplm_lexical_data_dir,
                    max_tokens=int(args.cplm_lexical_max_tokens),
                    min_count=int(args.cplm_lexical_min_count),
                    skip_tokens=int(args.cplm_lexical_disjoint_skip_tokens),
                    bos_token_id=getattr(model.config, "bos_token_id", None),
                    train_source_paths=[args.train],
                    val_source_paths=[args.validation],
                    receipt_path=args.out / "cplm_lexical_receipt.json",
                )
                print(
                    json.dumps(
                        {
                            "event": "cplm_lexical_built",
                            "total_tokens_read": lex_receipt["total_tokens_read"],
                            "uni_contexts": lex_receipt["uni_contexts"],
                            "bi_contexts": lex_receipt["bi_contexts"],
                            "stored_entries": lex_receipt["stored_entries"],
                            "overlap_detected": lex_receipt["disjointness"]["overlap_detected"],
                            "receipt_sha256": lex_receipt["receipt_sha256"],
                        }
                    ),
                    flush=True,
                )
        optimizer.load_state_dict(saved["optimizer"])
        step, epoch, cursor, best_loss = saved["step"], saved["epoch"], saved["cursor"], saved["best_loss"]
        best_step = saved.get("best_step")
        best_code = saved.get("best_code_dev")
        current_code = saved.get("current_code_dev")
        current_validation_loss = saved.get("current_validation_loss")
        best_reference = saved.get("best_reference")
        best_pi_integrals = saved.get("best_router_pi_integrals")
        if best_reference is not None:
            best_path = best_blob_path(args.out, best_reference)
        else:
            if not best_path.is_file():
                raise ValueError("Legacy resume needs best_weights.pt in --out")
            legacy_best = best_path
            resume_weights = saved["model"]
            resume_pi_integrals = saved.get("router_pi_integrals")
        restore_rng_state(saved["rng"])
        gradient_coverage = dict(saved.get("sparse_gradient_steps") or {})
        del saved
    saved_step = None
    def save_state():
        nonlocal saved_step
        raw = model
        while hasattr(raw, "_orig_mod"):
            raw = raw._orig_mod
        finite = sparse_parameters_finite(raw) if sparse_tuning else not find_non_finite_tensors(raw)
        if not finite:
            raise ValueError("Refusing to checkpoint nonfinite model weights")
        weights = sparse_parameter_state(raw) if sparse_tuning else extract_clean_model_state_dict(raw)
        payload = {"format_version": 1, "model": weights, "optimizer": optimizer.state_dict(),
                       "step": step, "epoch": epoch, "cursor": cursor, "best_step": best_step, "best_loss": best_loss, "run_config": config,
                       "best_code_dev": best_code, "current_code_dev": current_code,
                       "current_validation_loss": current_validation_loss,
                       "best_reference": best_reference,
                       "rng": capture_rng_state()}
        if sparse_tuning:
            payload["model_state_kind"] = args.tune
            payload["sparse_gradient_steps"] = gradient_coverage
        else:
            pi_integrals = extract_router_pi_integrals(raw)
            if pi_integrals:
                payload["router_pi_integrals"] = pi_integrals
            if best_pi_integrals:
                payload["best_router_pi_integrals"] = best_pi_integrals
        if clock_reporting:
            payload["clock_controlled"] = True
        _atomic_torch_save(payload, state_path)
        saved_step = step
    eval_batch_size = (
        min(args.batch_size, args.compute_microbatch)
        if args.compute_microbatch is not None
        else args.batch_size
    )
    validated_step = None
    def validation_record():
        nonlocal best_loss, best_step, best_code, current_code, current_validation_loss, best_path, best_reference, best_pi_integrals, validated_step
        value = evaluate(model, val, eval_batch_size, tokenizer, device, args.causal_right_padding)
        current_validation_loss = value
        current_code = evaluate_code_dev(model, tokenizer, device, code_tasks) if code_tasks else None
        better = value < best_loss
        if current_code is not None:
            better = best_code is None or (current_code["passed"], -value) > (best_code["passed"], -best_loss)
        if better:
            best_loss = value
            best_step = step
            best_code = current_code
            best_weights = sparse_parameter_state(model) if sparse_tuning else extract_clean_model_state_dict(model)
            if not sparse_tuning:
                best_pi_integrals = extract_router_pi_integrals(model) or None
            best_reference = write_best_blob(best_weights, args.out, step)
            best_path = best_blob_path(args.out, best_reference)
        validated_step = step
        return value
    if legacy_best is not None:
        legacy_weights = load_state_file(legacy_best, mmap=use_mmap)
        rng = capture_rng_state()
        try:
            if sparse_tuning:
                load_sparse_parameter_state(model, legacy_weights)
            else:
                model.load_state_dict(legacy_weights, strict=True)
            checked_loss = evaluate(model, val, eval_batch_size, tokenizer, device, args.causal_right_padding)
            checked_code = evaluate_code_dev(model, tokenizer, device, code_tasks) if code_tasks else None
            if not math.isclose(checked_loss, best_loss, rel_tol=1e-5, abs_tol=1e-4) or (
                checked_code is not None and checked_code["passed"] != (best_code or {}).get("passed")
            ):
                raise ValueError("Legacy best weights do not reproduce the checkpoint's selected scores")
            best_reference = write_best_blob(legacy_weights, args.out, best_step or 0)
            best_path = best_blob_path(args.out, best_reference)
        finally:
            if sparse_tuning:
                load_sparse_parameter_state(model, resume_weights)
            else:
                model.load_state_dict(resume_weights, strict=True)
                load_router_pi_integrals(model, resume_pi_integrals)
            restore_rng_state(rng)
        del legacy_weights, resume_weights, resume_pi_integrals
        save_state()
    if args.compile:
        compile_posttrain_blocks(model)
    initial = validation_record() if step == 0 else None
    log = args.out / "metrics.jsonl"
    def record(item):
        with log.open("a", encoding="utf8") as handle:
            handle.write(json.dumps(item) + "\n")
        print(json.dumps(item), flush=True)
    record({"event": "start", "step": step, "initial_validation_loss": initial,
                "physical_microbatch": args.compute_microbatch, "padding_multiple": args.padding_multiple,
                "current_code_dev": current_code, "best_code_dev": best_code,
                "train_examples": train_counts, "validation_examples": val_counts,
                "tune": args.tune, "trainable_parameters": tuning_counts})
    start = time.monotonic()
    stopped_by_clock = False
    def clock_expired():
        if args.max_train_seconds is None:
            return False
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.monotonic() - start >= args.max_train_seconds
    segment_start_step = step
    segment_input_tokens = segment_supervised_tokens = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    order = list(range(len(train)))
    random.Random(args.seed + epoch).shuffle(order)
    def next_examples():
        nonlocal epoch, cursor, order
        if cursor >= len(train):
            epoch += 1
            cursor = 0
            order = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(order)
        selected = [train[i] for i in order[cursor:cursor + args.batch_size]]
        cursor += len(selected)
        return selected
    def _top_model(m):
        while hasattr(m, "_orig_mod"):
            m = m._orig_mod
        return m
    _top_model(model).reset_aux_loss_free_router_accumulators()
    while step < args.steps:
        if clock_expired():
            needs_validation = validated_step != step
            if needs_validation:
                validation_record()
            if needs_validation or saved_step != step:
                save_state()
            stopped_by_clock = True
            break
        microbatches = group_update_examples([next_examples() for _ in range(args.grad_accum)], args.compute_microbatch)
        optimizer.zero_grad(set_to_none=True)
        fraction = min(1.0, (step + 1) / max(1, args.warmup))
        if step >= args.warmup:
            fraction = 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * fraction
        loss_total, step_input_tokens, supervised = run_sft_microbatches(
            model,
            microbatches,
            tokenizer.pad_token_id,
            device,
            causal_right_padding=args.causal_right_padding,
            padding_multiple=args.padding_multiple,
        )
        segment_input_tokens += step_input_tokens
        segment_supervised_tokens += supervised
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        loss_value, norm_value = torch.stack([loss_total, norm.float()]).detach().cpu().tolist()
        if not math.isfinite(loss_value) or not math.isfinite(norm_value):
            _top_model(model).reset_aux_loss_free_router_accumulators()
            raise ValueError(f"Nonfinite loss or gradient at step {step + 1}; weights were not updated")
        if sparse_tuning:
            for name in sparse_gradient_names(model):
                gradient_coverage[name] = gradient_coverage.get(name, 0) + 1
        optimizer.step()
        _raw_step_model = _top_model(model)
        if getattr(_raw_step_model.config, "use_aux_loss_free_router", False):
            if _raw_step_model.model.router_requires_grad():
                _raw_step_model.update_aux_loss_free_router_biases()
            else:
                _raw_step_model.reset_aux_loss_free_router_accumulators()
        step += 1
        due_eval = step % args.eval_every == 0 or step == args.steps
        stop = args.stop_after_step is not None and step >= args.stop_after_step
        clock_stop = step < args.steps and clock_expired()
        value = validation_record() if due_eval or stop or clock_stop else None
        if step % args.log_every == 0 or due_eval or stop or clock_stop:
            record({"event": "train", "step": step, "loss": loss_value, "validation_loss": value,
                        "current_code_dev": current_code if value is not None else None, "best_code_dev": best_code,
                        "best_validation_loss": best_loss, "lr": optimizer.param_groups[0]["lr"],
                        "supervised_tokens": supervised, "seconds": round(time.monotonic() - start, 3),
                        "segment_start_step": segment_start_step, "segment_input_tokens": segment_input_tokens,
                        "segment_supervised_tokens": segment_supervised_tokens,
                        "peak_device_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                        "sparse_gradient_steps": gradient_coverage if sparse_tuning else None})
        if step % args.save_every == 0 or due_eval or stop or clock_stop:
            save_state()
        if stop and step < args.steps:
            return {"step": step, "stopped": True, "state": str(state_path), "best_validation_loss": best_loss}
        if clock_stop:
            stopped_by_clock = True
            break
    raw = unwrap_compiled_model(model)
    metadata = {"step": step, "best_step": best_step, "best_validation_loss": best_loss, "initial_validation_loss": initial,
                    "selection": "code_dev_passes_then_ce" if args.select_on_code_dev else "validation_ce",
                    "best_code_dev": best_code, "current_code_dev": current_code,
                    "current_validation_loss": current_validation_loss,
                    "source_provenance": source_provenance,
                    "train_examples": train_counts, "validation_examples": val_counts, "run_config": config}
    if sparse_tuning:
        metadata["sparse_gradient_steps"] = gradient_coverage
    export_root = args.out / "clock_snapshots" / f"step-{step:06d}" if stopped_by_clock else args.out
    export_root.mkdir(parents=True, exist_ok=True)
    if low_rank_tuning:
        export_sparse_lowrank(raw,tokenizer,export_root / "last",metadata,role="last")
    else:
        if promoted_dtypes:
            restore_param_dtypes(raw, promoted_dtypes)
        _export_model_with_receipts(
            export_model,
            raw,
            tokenizer,
            export_root / "last",
            metadata,
            lexical_receipt_sources=(args.out, args.model),
        )
    if sparse_tuning:
        if promoted_dtypes:
            promote_trainable_to_fp32(raw)
        load_sparse_parameter_state(raw, load_state_file(best_path, mmap=use_mmap))
    else:
        raw.load_state_dict(load_state_file(best_path, mmap=use_mmap), strict=True)
        load_router_pi_integrals(raw, best_pi_integrals)
    if low_rank_tuning:
        export_sparse_lowrank(raw,tokenizer,export_root / "best",metadata,role="best")
    else:
        if promoted_dtypes:
            restore_param_dtypes(raw, promoted_dtypes)
        _export_model_with_receipts(
            export_model,
            raw,
            tokenizer,
            export_root / "best",
            metadata,
            lexical_receipt_sources=(args.out, args.model),
        )
    if clock_reporting:
        clock_result = {"step": step,"current_step": step,"planned_steps": args.steps,
                            "export_root": str(export_root.resolve()),"stopped_by_clock": stopped_by_clock,
                            "state": str(state_path.resolve()),"best_step": best_step}
        _atomic_json_save(clock_result, args.out / "clock-result.json")
    record({"event": "clock_snapshot" if stopped_by_clock else "complete", "step": step,
                "best_validation_loss": best_loss, "export": str(export_root / "best")})
    if clock_reporting:
        return {**metadata, **clock_result, "stopped":stopped_by_clock}
    return metadata


if __name__ == "__main__":
    main()
