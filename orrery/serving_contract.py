"""Persist the Orrery chat serving contract onto a native export folder.

Training tokenizers keep BOS post-processing and ``eos_token_id=2``. Chat
generation ends a turn at ``<|im_end|>`` (id 5). Native ``save_pretrained``
copies the training generation config, so a standard consumer that honors only
EOS 2 will not stop at the true turn end. This helper writes the serving
metadata after export without changing packed-training BOS or model config
document-start IDs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from orrery import formats
from orrery.export_gguf import read_chat_template


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _token_id(tokenizer_json: dict[str, Any], name: str) -> int | None:
    for entry in tokenizer_json.get("added_tokens") or []:
        if entry.get("content") == name and _is_strict_int(entry.get("id")):
            return int(entry["id"])
    vocab = (tokenizer_json.get("model") or {}).get("vocab") or {}
    value = vocab.get(name)
    return int(value) if _is_strict_int(value) else None


def _token_name(tokenizer_json: dict[str, Any], token_id: int) -> str | None:
    for entry in tokenizer_json.get("added_tokens") or []:
        eid = entry.get("id")
        if _is_strict_int(eid) and eid == token_id and isinstance(entry.get("content"), str):
            return str(entry["content"])
    vocab = (tokenizer_json.get("model") or {}).get("vocab") or {}
    for tok, tid in vocab.items():
        if _is_strict_int(tid) and tid == token_id:
            return str(tok)
    return None


def persist_chat_serving_contract(
    directory: Path | str,
    *,
    chat_template: str | None = None,
) -> dict[str, Any]:
    """Write chat template, stop IDs, and text-visible marker flags into ``directory``.

    No-ops when the folder has no saved chat template and the caller did not
    supply one: that is a base/pretrain export. Packed-training BOS on the
    source tokenizer builder and ``config.json`` BOS/EOS IDs are left unchanged.
    """
    root = Path(directory)
    tok_json_path = root / "tokenizer.json"
    tok_cfg_path = root / "tokenizer_config.json"
    template_hint = chat_template if isinstance(chat_template, str) and chat_template.strip() else None
    if not tok_json_path.is_file() or not tok_cfg_path.is_file():
        if template_hint:
            raise FileNotFoundError(
                "Chat serving contract needs tokenizer.json and tokenizer_config.json "
                "when a chat template is being exported."
            )
        return {"role": "base", "persisted": False}

    tok_cfg = _read_json(tok_cfg_path)
    template = template_hint
    if template is None:
        template = read_chat_template(root, tok_cfg)
    if not template:
        return {"role": "base", "persisted": False}

    tokenizer_json = _read_json(tok_json_path)
    im_end_id = _token_id(tokenizer_json, formats.IM_END)
    eos_id = _token_id(tokenizer_json, formats.EOS)
    bos_id = _token_id(tokenizer_json, formats.BOS)
    pad_id = _token_id(tokenizer_json, formats.PAD)
    im_start_id = _token_id(tokenizer_json, formats.IM_START)
    if None in (im_end_id, eos_id, bos_id, pad_id, im_start_id):
        raise ValueError("Chat serving contract needs distinct BOS, EOS, pad, <|im_start|> and <|im_end|> tokens")
    if len({im_end_id, eos_id, bos_id, pad_id, im_start_id}) != 5:
        raise ValueError("Chat serving contract special token IDs collided")

    # Keep the saved template byte-for-byte; do not rewrite a legacy BOS-bearing template into v1 ChatML.
    # Resume and export tests compare the loaded template to the in-memory string, so do not append a newline.
    jinja_path = root / "chat_template.jinja"
    # Write UTF-8 bytes so Windows text mode cannot turn template newlines into CRLF.
    jinja_path.write_bytes(template.encode("utf-8"))
    tok_cfg["chat_template"] = template

    v1_chatml = formats.is_v1_chat_template(template) or (
        "bos_token" not in template and "{{ bos_token }}" not in template and formats.IM_END in template
    )
    if v1_chatml:
        # Chat prompts are fully rendered by the template. Serving must not prepend BOS.
        # Training tokenizer builders keep their BOS post-processor; only this export is rewritten.
        tokenizer_json["post_processor"] = None
        tok_cfg["add_bos_token"] = False

    for entry in tokenizer_json.get("added_tokens") or []:
        if entry.get("content") in formats.TEXT_VISIBLE_MARKERS:
            entry["special"] = False

    cfg_bos_id: int | None = None
    cfg_bos_name: str | None = None
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        cfg = _read_json(cfg_path)
        raw_cfg_bos = cfg.get("bos_token_id")
        if _is_strict_int(raw_cfg_bos):
            resolved_name = _token_name(tokenizer_json, int(raw_cfg_bos))
            if resolved_name is not None:
                cfg_bos_id = int(raw_cfg_bos)
                cfg_bos_name = resolved_name
                if isinstance(tok_cfg.get("bos_token"), dict):
                    tok_cfg["bos_token"] = {**tok_cfg["bos_token"], "content": cfg_bos_name}
                else:
                    tok_cfg["bos_token"] = cfg_bos_name
                if tok_cfg.get("bos_token_id") is not None:
                    tok_cfg["bos_token_id"] = cfg_bos_id

    _write_json(tok_json_path, tokenizer_json)
    _write_json(tok_cfg_path, tok_cfg)

    stm_path = root / "special_tokens_map.json"
    if cfg_bos_name is not None and stm_path.is_file():
        stm = _read_json(stm_path)
        if "bos_token" in stm:
            if isinstance(stm.get("bos_token"), dict):
                stm["bos_token"] = {**stm["bos_token"], "content": cfg_bos_name}
            else:
                stm["bos_token"] = cfg_bos_name
            _write_json(stm_path, stm)

    gen_path = root / "generation_config.json"
    generation = _read_json(gen_path) if gen_path.is_file() else {}
    if cfg_bos_id is not None:
        generation["bos_token_id"] = int(cfg_bos_id)
    else:
        raw_gen_bos = generation.get("bos_token_id")
        generation["bos_token_id"] = int(raw_gen_bos if _is_strict_int(raw_gen_bos) else bos_id)
    raw_gen_pad = generation.get("pad_token_id")
    generation["pad_token_id"] = int(raw_gen_pad if _is_strict_int(raw_gen_pad) else pad_id)
    generation["eos_token_id"] = [int(im_end_id), int(eos_id)]
    _write_json(gen_path, generation)

    return {
        "role": "chat",
        "persisted": True,
        "chat_template": template,
        "eos_token_id": [int(im_end_id), int(eos_id)],
        "im_end_id": int(im_end_id),
        "v1_chatml": bool(v1_chatml),
    }
