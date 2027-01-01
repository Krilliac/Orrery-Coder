"""Keep remote-code pointers of a source checkpoint out of a release.

A checkpoint directory can carry ``auto_map`` / ``custom_pipelines`` entries (in ``config.json``,
``tokenizer_config.json``) that point at code in another Hub repository (``owner/repo--module.Class``). Copying such a
file into a release would make ``trust_remote_code=True`` load an attacker's module. Every release written by this
package therefore goes through these helpers, and ``push_to_hf`` audits the folder again before uploading.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

# The only modules a release may name; both are copied into the release itself.
CANONICAL_AUTO_MAP = {
    "AutoConfig": "configuration_orrery.OrreryConfig",
    "AutoModel": "modeling_orrery.OrreryModel",
    "AutoModelForCausalLM": "modeling_orrery.OrreryForCausalLM",
}
ALLOWED_REMOTE_MODULES = frozenset({"configuration_orrery", "modeling_orrery"})
ALLOWED_TOKENIZER_CLASSES = ("PreTrainedTokenizerFast", "TokenizersBackend")
REMOTE_POINTER_KEYS = ("auto_map", "custom_pipelines")

# Code every release must carry. modeling_orrery.py statically imports the three siblings, which is what lets
# transformers resolve them next to it under an explicit trust_remote_code=True; the loader refuses a bundle in
# which one is missing. fused_deltanet_hip.py is the optional ROCm kernel that fused_deltanet.py loads by name.
REMOTE_CODE_FILES = (
    "configuration_orrery.py",
    "modeling_orrery.py",
    "delta_core.py",
    "fused_deltanet.py",
    "v3_core.py",
    "fused_deltanet_hip.py",
)


def copy_remote_code(dst: Path) -> None:
    """Copy the in-package modules a release needs for trust_remote_code loading into ``dst``."""
    pkg = Path(__file__).resolve().parent
    for name in REMOTE_CODE_FILES:
        shutil.copy2(pkg / name, Path(dst) / name)


def sanitize_config_dict(cfg: dict[str, Any]) -> dict[str, Any]:
    """A copy of a ``config.json`` dict with the canonical local ``auto_map`` and no ``custom_pipelines``."""
    out = dict(cfg)
    out["auto_map"] = dict(CANONICAL_AUTO_MAP)
    out.pop("custom_pipelines", None)
    return out


def sanitize_tokenizer_config_dict(cfg: dict[str, Any]) -> dict[str, Any]:
    """A copy of a ``tokenizer_config.json`` dict without remote pointers and with a built-in tokenizer class."""
    out = {k: v for k, v in cfg.items() if k not in REMOTE_POINTER_KEYS}
    if "tokenizer_class" in out and out["tokenizer_class"] not in ALLOWED_TOKENIZER_CLASSES:
        out["tokenizer_class"] = "PreTrainedTokenizerFast"
    return out


def write_clean_json(src: Path, dst: Path, *, kind: str = "other") -> None:
    """Copy a JSON metadata file, scrubbed. ``kind``: ``config``, ``tokenizer_config`` or anything else."""
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if kind == "config":
            data = sanitize_config_dict(data)
        elif kind == "tokenizer_config":
            data = sanitize_tokenizer_config_dict(data)
        else:
            data = {k: v for k, v in data.items() if k not in REMOTE_POINTER_KEYS}
    Path(dst).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def scrub_release_files(release_dir: Path) -> None:
    """Rewrite ``config.json`` and ``tokenizer_config.json`` of a release directory in scrubbed form."""
    cfg = Path(release_dir) / "config.json"
    if cfg.is_file():
        write_clean_json(cfg, cfg, kind="config")
    tok = Path(release_dir) / "tokenizer_config.json"
    if tok.is_file():
        write_clean_json(tok, tok, kind="tokenizer_config")


def write_derived_card(dst: Path, *, how: str, config: dict[str, Any]) -> None:
    """A fresh minimal model card (the source README is never copied: it is untrusted text)."""
    tags = ["orrery", "custom_code"]
    if int(config.get("num_experts", 1) or 1) > 1:
        tags.append("flexolmo")
    if bool(config.get("use_engram", False)):
        tags.append("engram")
    layer_types: list[str] = []
    for key in ("prelude_layer_types", "trunk_layer_types", "coda_layer_types"):
        layer_types.extend(str(t) for t in (config.get(key) or []))
    if "deltanet" in layer_types:
        tags.append("gated-deltanet")
    front = "\n".join(f"- {t}" for t in tags)
    text = (
        f"---\nlibrary_name: transformers\nlicense: mit\ntags:\n{front}\n---\n\n# Orrery checkpoint\n\n"
        f"{how}\n\nThe configuration and modeling code in this folder (`configuration_orrery.py`, "
        f"`modeling_orrery.py`) is loaded with `trust_remote_code=True`; read it before running it.\n\n"
        f"The implementation and these released model weights are covered by the MIT License "
        f"(see `LICENSE` when that file is shipped with the checkpoint).\n"
    )
    Path(dst).write_text(text, encoding="utf-8")


def _module_of(value: str) -> str:
    return value.rsplit(".", 1)[0]


def _audit_pointer_value(where: str, value: Any, problems: list[str]) -> None:
    if isinstance(value, dict):
        for v in value.values():
            _audit_pointer_value(where, v, problems)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _audit_pointer_value(where, v, problems)
    elif isinstance(value, str):
        if "--" in value:
            problems.append(f"{where}: {value!r} points at another repository")
        elif _module_of(value) not in ALLOWED_REMOTE_MODULES:
            problems.append(f"{where}: {value!r} names a module that is not part of this release")
    elif value is not None:
        problems.append(f"{where}: unexpected value {value!r}")


def audit_release_json(release_dir: Path) -> list[str]:
    """Problems found in a release folder's JSON files (empty list: clean). Read-only.

    Any ``auto_map`` / ``custom_pipelines`` value that contains ``--`` or names a module other than
    ``configuration_orrery`` / ``modeling_orrery`` is a problem, ``custom_pipelines`` must be empty, and
    ``tokenizer_config.json`` must have no ``auto_map`` at all.
    """
    problems: list[str] = []
    for path in sorted(Path(release_dir).glob("*.json")):
        try:
            raw = path.read_bytes()
        except OSError as exc:
            # An unreadable file was not audited, so it cannot be called clean.
            problems.append(f"{path.name}: unreadable, so not audited ({type(exc).__name__}: {exc})")
            continue
        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError:  # UnicodeDecodeError is a ValueError
            # Not parseable JSON: transformers cannot read a pointer from it either, unless it carries one.
            if b"auto_map" in raw or b"custom_pipelines" in raw:
                problems.append(f"{path.name}: unparseable but mentions auto_map/custom_pipelines, so not audited")
            continue
        if not isinstance(data, dict):
            continue
        if path.name == "tokenizer_config.json" and data.get("auto_map"):
            problems.append(f"{path.name}: has an auto_map (a tokenizer must not load remote code)")
        if data.get("custom_pipelines"):
            problems.append(f"{path.name}: has custom_pipelines")
        if "auto_map" in data and path.name != "tokenizer_config.json":
            _audit_pointer_value(f"{path.name} auto_map", data["auto_map"], problems)
    return problems
