"""Upload a packaged Orrery Hugging Face directory cleanly to the Hugging Face Hub.

Never runs automatically; requires explicit `--repo-id` and `HF_TOKEN` (or `hf auth login`).

Before uploading a model release:
  - Required self-contained files (plus `delta_core.py` / `v3_core.py` when Delta or v3 pillars are enabled)
    are verified present, and `fused_deltanet.py` / `fused_deltanet_hip.py` are included when present.
  - Release JSON files are audited against external remote-code pointers.
  - `LICENSE` and a `NOTICE.md` / `ATTRIBUTION.md` (the training-data attribution) must be present and non-empty.
  - The model card is checked against the checkpoint's own `config.json`: a card whose tags claim a
    feature the checkpoint does not have (`engram`, `flexolmo`, `gated-deltanet`, `orrery-v3`,
    `span-delta`, `boundary-deliberation`, `line-critic`, `key-ridge-vault`) is refused.

Upload safety:
  - A linked or reparse-point release folder, and any linked, hardlinked, outside-folder or swapped
    file (including `--include-gguf`), is refused before any network call; dry runs check the same.
  - A real upload sends verified copies, and the content checks above are re-run on those copies.
    The copies need about the release's size in free disk space next to `--dir` (next to the .gguf
    for the artifact), or in `--snapshot-dir` (a new, nonexistent directory); they are removed afterwards.
  - The snapshot location must support private (owner-only) access lists; if the default is refused as
    not private (for example on NTFS under an inheriting parent), pass `--snapshot-dir`.
  - A quantized `--include-gguf` (any 2-D tensor outside F32/F16/BF16) is refused unless a PASS `quant_gate.json`
    written by `orrery-zero/eval/quant_release_gate.py` names that exact file by sha256 (default: `quant_gate.json`
    beside the GGUF, or `--quant-gate PATH`). The receipt must record exactly the release protocol of
    `orrery/quant_gate_protocol.py`, its own counts must re-derive a PASS, and it must name the checkpoint in `--dir`
    (config and weights sha256). A missing, stale, void, reduced, unsandboxed, vacuous, ambiguous or REFUSE receipt
    refuses the upload; the upload copy is hashed again so the bytes sent are the bytes the gate judged. The receipt is
    unauthenticated JSON: this stops stale, reduced or mistaken receipts, not a deliberate forger.
  - Dataset mode: a different in-folder file named like the proof or manifest refuses the publish, and
    excluded directories are listed as `name/`.

Usage:
  python orrery/push_to_hf.py --dir orrery/hf_release/orrery-tiny --repo-id YOUR_USER/orrery-tiny
  python orrery/push_to_hf.py --dir WORK/orrery-zero/data --repo-id YOUR_USER/orrery-zero-data --repo-type dataset --dry-run
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orrery import quant_gate_protocol, safe_upload
from orrery.release_hygiene import audit_release_json
from orrery.release_notice import NOTICE_SCHEMA_LINE, check_notice_structure, has_visible  # noqa: F401 (re-export)

# Feature tags a card may carry only when the checkpoint really has the feature.
CONFIG_FEATURE_TAGS = (
    "flexolmo",
    "engram",
    "gated-deltanet",
    "orrery-v3",
    "span-delta",
    "boundary-deliberation",
    "line-critic",
    "key-ridge-vault",
)
# Feature tags that depend on how the checkpoint was trained (recorded in training_metrics.json).
TRAINING_FEATURE_TAGS = ("muon", "sparseloco")
TRANSFORMERS_REQUIREMENT = "transformers>=5.25.0"

DELTA_PILLAR_KEYS = (
    "use_adaptive_loop",
    "use_delta_head",
    "use_pkm_memory",
    "use_mental_compiler",
)
V3_PILLAR_KEYS = (
    "use_span_delta",
    "use_boundary_deliberation",
    "use_line_critic",
    "use_key_ridge_vault",
)
GGUF_MAGIC = b"GGUF"
# ggml tensor types that are not weight quantization (F32, F16, I8..I64, F64, BF16); anything else on a 2-D+ tensor is a quant.
_GGML_UNQUANTIZED_TYPES = frozenset({0, 1, 24, 25, 26, 27, 28, 30})
QUANT_GATE_SCHEMA = quant_gate_protocol.SCHEMA
QUANT_GATE_FILENAME = quant_gate_protocol.FILENAME
QUANT_GATE_REQUIRED_SUITES = quant_gate_protocol.REQUIRED_SUITES
QUANT_GATE_APPROVED_ISOLATION = quant_gate_protocol.SELECTABLE_ISOLATION


def _cfg_bool(config: Any, key: str) -> bool:
    if isinstance(config, dict):
        return bool(config.get(key, False))
    return bool(getattr(config, key, False))


def has_any_delta_pillar(config: Any) -> bool:
    """Return True when any Orrery-Delta pillar flag is enabled in `config`."""
    return any(_cfg_bool(config, key) for key in DELTA_PILLAR_KEYS)


def has_any_v3_pillar(config: Any) -> bool:
    """Return True when any Orrery-v3 pillar flag is enabled in `config`."""
    return any(_cfg_bool(config, key) for key in V3_PILLAR_KEYS)


def required_sibling_files(config: dict[str, Any]) -> list[str]:
    """Return required remote-code sibling files implied by enabled config pillars."""
    required: list[str] = []
    v3_enabled = has_any_v3_pillar(config)
    if has_any_delta_pillar(config) or v3_enabled:
        required.append("delta_core.py")
    if v3_enabled:
        required.append("v3_core.py")
    return required


def config_layer_types(config: dict[str, Any]) -> list[str]:
    """All mixer layer types of a checkpoint config (prelude + trunk + coda)."""
    types: list[str] = []
    for key in ("prelude_layer_types", "trunk_layer_types", "coda_layer_types"):
        types.extend(str(t) for t in (config.get(key) or []))
    return types


def card_feature_tags(config: dict[str, Any], optimizer: str | None, sparseloco: bool) -> list[str]:
    """Feature tags that are true for this checkpoint, in a fixed order.

    - ``muon``: trained with the Muon optimizer.
    - ``flexolmo``: more than one FlexOlmo expert in the config.
    - ``engram``: the Engram memory is enabled in the config.
    - ``gated-deltanet``: at least one DeltaNet mixer layer in the config.
    - ``orrery-v3``: any explicit Orrery-v3 pillar boolean is enabled.
    - ``span-delta``: ``use_span_delta`` is ``True``.
    - ``boundary-deliberation``: ``use_boundary_deliberation`` is ``True``.
    - ``line-critic``: ``use_line_critic`` is ``True``.
    - ``key-ridge-vault``: ``use_key_ridge_vault`` is ``True``.
    - ``sparseloco``: trained against a SparseLoCo coordinator.
    """
    tags: list[str] = []
    if optimizer == "muon":
        tags.append("muon")
    if int(config.get("num_experts", 1) or 1) > 1:
        tags.append("flexolmo")
    if bool(config.get("use_engram", False)):
        tags.append("engram")
    if "deltanet" in config_layer_types(config):
        tags.append("gated-deltanet")

    use_span_delta = bool(config.get("use_span_delta", False))
    use_boundary_deliberation = bool(config.get("use_boundary_deliberation", False))
    use_line_critic = bool(config.get("use_line_critic", False))
    use_key_ridge_vault = bool(config.get("use_key_ridge_vault", False))
    if use_span_delta or use_boundary_deliberation or use_line_critic or use_key_ridge_vault:
        tags.append("orrery-v3")
    if use_span_delta:
        tags.append("span-delta")
    if use_boundary_deliberation:
        tags.append("boundary-deliberation")
    if use_line_critic:
        tags.append("line-critic")
    if use_key_ridge_vault:
        tags.append("key-ridge-vault")

    if sparseloco:
        tags.append("sparseloco")
    return tags


def read_card_tags(readme_text: str) -> list[str]:
    """Tags listed in the YAML front matter of a model card (empty when there is none).

    Supports both block lists (``tags:\n- foo``) and inline YAML sequences (``tags: [foo, bar]``).
    """
    text = readme_text.lstrip("\ufeff")
    if not text.startswith("---"):
        return []
    parts = text.split("---", 2)
    if len(parts) < 3:
        return []
    tags: list[str] = []
    in_tags = False
    for raw_line in parts[1].splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if not line.startswith((" ", "\t")) and stripped.startswith("tags:"):
            rest = stripped[len("tags:") :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                inner = rest[1:-1].strip()
                if inner:
                    tags.extend(item.strip().strip("'\"") for item in inner.split(",") if item.strip().strip("'\""))
                in_tags = False
            else:
                in_tags = True
        elif in_tags and stripped.startswith("- "):
            item = stripped[2:].strip().strip("'\"")
            if item:
                tags.append(item)
        elif not line.startswith((" ", "\t")):
            in_tags = False
    return tags


def check_model_card(release_dir: Path) -> list[str]:
    """Raise ``ValueError`` if the card's tags claim features this checkpoint does not have.

    Config-backed tags are checked against ``config.json``; ``muon`` / ``sparseloco`` are checked against
    ``training_metrics.json`` when that file is present. Returns the card's tags.
    """
    config = json.loads((release_dir / "config.json").read_text(encoding="utf-8"))
    tags = read_card_tags((release_dir / "README.md").read_text(encoding="utf-8"))

    optimizer: str | None = None
    sparseloco = False
    metrics_path = release_dir / "training_metrics.json"
    have_metrics = metrics_path.is_file()
    if have_metrics:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        optimizer = metrics.get("optimizer")
        sparseloco = bool(metrics.get("sparseloco", False))

    allowed = set(card_feature_tags(config, optimizer=optimizer, sparseloco=sparseloco))
    checked = set(CONFIG_FEATURE_TAGS) | (set(TRAINING_FEATURE_TAGS) if have_metrics else set())
    overclaimed = sorted({t.lower() for t in tags if t.lower() in checked and t.lower() not in allowed})
    if overclaimed:
        raise ValueError(
            f"Model card {release_dir / 'README.md'} claims features this checkpoint does not have: "
            f"{overclaimed}. Regenerate the card (train_lm.build_model_card) or remove those tags."
        )
    return tags


def _verify_safetensors_weights(release_dir: Path) -> list[str]:
    """Return missing weight files for either single-file or sharded safetensors checkpoints."""
    single = release_dir / "model.safetensors"
    if single.is_file():
        return []
    index_path = release_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return ["model.safetensors (or model.safetensors.index.json + shards)"]
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid or empty weight_map in {index_path}")
    shards = sorted({str(fname) for fname in weight_map.values()})
    return [s for s in shards if not (release_dir / s).is_file()]


# Files a packaged release may publish. Nothing else in the folder is uploaded (no training states, logs,
# local exports or stray files); sharded weights are added from the index.
UPLOAD_ALLOWLIST = (
    "config.json",
    "generation_config.json",
    "configuration_orrery.py",
    "modeling_orrery.py",
    "delta_core.py",
    "v3_core.py",
    "fused_deltanet.py",
    "fused_deltanet_hip.py",
    "LICENSE",
    "NOTICE.md",
    "ATTRIBUTION.md",
    "episodic_vault.pt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "README.md",
    "training_metrics.json",
    "model.safetensors",
    "model.safetensors.index.json",
)


# A model release carries the training-data attribution compiled by orrery-zero/factory/v5/attribution.py under one of
# these names (share-alike and attribution-required text is in the data; the weights are MIT but the credit must ship).
NOTICE_FILENAMES = ("NOTICE.md", "ATTRIBUTION.md")
# The notice format (title, ``NOTICE_SCHEMA_LINE``, totals line, sections) and the visible-text test live in
# orrery/release_notice.py, shared with the compiler orrery-zero/factory/v5/attribution.py, so the gate checks exactly
# the structure the compiler writes. ``NOTICE_SCHEMA_LINE`` is re-exported here for callers of this module.


def check_release_notice(release_dir: Path) -> list[str]:
    """Refuse a model release without a LICENSE that shows text and a compiled NOTICE.md / ATTRIBUTION.md.

    A file counts as empty when it shows no visible character (``release_notice.has_visible``: whitespace, a BOM, a
    zero-width or other format character, a Hangul filler or a blank Braille pattern is not content). A notice must
    pass ``release_notice.check_notice_structure`` (the title, the ``Schema: orrery-v5-notice-v1`` line, the totals
    line and the family/source/licence sections the compiler writes); files are decoded as UTF-8 with an optional BOM
    and CRLF line ends are accepted. Returns the notice file names found. A notice file that is present must pass even
    when the other exists."""
    release_dir = Path(release_dir)

    def _body(name: str) -> str:
        return (release_dir / name).read_text(encoding="utf-8-sig", errors="replace")

    if not (release_dir / "LICENSE").is_file():
        raise FileNotFoundError(f"Release dir {release_dir} has no LICENSE file; refusing to upload")
    if not has_visible(_body("LICENSE")):
        raise ValueError(f"Release dir {release_dir}: LICENSE is empty; refusing to upload")
    found = [n for n in NOTICE_FILENAMES if (release_dir / n).is_file()]
    if not found:
        raise FileNotFoundError(
            f"Release dir {release_dir} has no NOTICE.md or ATTRIBUTION.md; refusing to upload. Compile it from the "
            f"training-data manifests with orrery-zero/factory/v5/attribution.py")
    for name in found:
        body = _body(name)
        if not has_visible(body):
            raise ValueError(f"Release dir {release_dir}: {name} is empty; refusing to upload")
        findings = check_notice_structure(body)
        if findings:
            raise ValueError(f"Release dir {release_dir}: {name} is not a compiled notice ({'; '.join(findings)}); "
                             f"refusing to upload. Compile it with orrery-zero/factory/v5/attribution.py")
    return found


_GGUF_INT_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}


# GGUF ``general.architecture`` values a release config.json may legitimately be converted to.
# ``orrery`` releases are exported by export_gguf.py: num_experts == 1 -> qwen3, num_experts > 1 -> glm4moe.
_CONFIG_MODEL_TYPE_TO_GGUF_ARCH = {
    "qwen3": frozenset({"qwen3"}),
    "qwen3_moe": frozenset({"qwen3moe"}),
    "glm4_moe": frozenset({"glm4moe"}),
}
_CONFIG_ARCHITECTURE_TO_GGUF_ARCH = {
    "Qwen3ForCausalLM": frozenset({"qwen3"}),
    "Qwen3MoeForCausalLM": frozenset({"qwen3moe"}),
    "Glm4MoeForCausalLM": frozenset({"glm4moe"}),
}
_GGUF_MAX_KEY_BYTES = 64 * 1024


def _allowed_gguf_architectures(config: dict[str, Any], config_path: Path) -> list[frozenset[str]]:
    """Architecture sets (all must contain the GGUF's) implied by model_type / architectures / num_experts."""
    allowed: list[frozenset[str]] = []
    model_type = config.get("model_type")
    if model_type == "orrery" or (model_type is None and "num_experts" in config):
        experts = config.get("num_experts")
        if isinstance(experts, bool) or not isinstance(experts, int) or experts < 1:
            allowed.append(frozenset({"qwen3", "glm4moe"}))
        else:
            allowed.append(frozenset({"qwen3"}) if experts == 1 else frozenset({"glm4moe"}))
    elif model_type is not None:
        mapped = _CONFIG_MODEL_TYPE_TO_GGUF_ARCH.get(model_type) if isinstance(model_type, str) else None
        if mapped is None:
            raise ValueError(f"{config_path} model_type {model_type!r} has no known GGUF architecture mapping")
        allowed.append(mapped)
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        for name in architectures:
            mapped = _CONFIG_ARCHITECTURE_TO_GGUF_ARCH.get(name) if isinstance(name, str) else None
            if mapped is not None:
                allowed.append(mapped)
    if not allowed:
        raise ValueError(f"{config_path} has no model_type or architectures to check the GGUF architecture against")
    return allowed


def _bind_gguf_to_config(path: Path, config_path: Path, arch: Any, dims: dict[str, int]) -> None:
    """Refuse a GGUF whose architecture, width, depth or vocabulary differ from the release's config.json."""
    try:
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {config_path} to check the GGUF {path.name} against it: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must be a JSON object to check the GGUF against it")
    if not isinstance(arch, str) or not arch:
        raise ValueError(f"GGUF {path.name} records no general.architecture, so it cannot be tied to {config_path}")
    for allowed in _allowed_gguf_architectures(config, config_path):
        if arch not in allowed:
            raise ValueError(
                f"GGUF {path.name} general.architecture={arch!r} does not match {config_path} "
                f"(expected one of {sorted(allowed)}): it belongs to a different model"
            )
    expected = {"hidden_size": "embedding_length", "num_hidden_layers": "block_count", "vocab_size": "vocab_size"}
    for cfg_key, gguf_key in expected.items():
        want = config.get(cfg_key)
        if isinstance(want, bool) or not isinstance(want, int):
            raise ValueError(f"{config_path} has no integer {cfg_key}, so GGUF {path.name} cannot be checked against it")
        have = dims.get(gguf_key)
        if have is None:
            raise ValueError(f"GGUF {path.name} records no {gguf_key}, so it cannot be tied to {config_path}")
        if have != want:
            raise ValueError(
                f"GGUF {path.name} {gguf_key}={have} does not match {config_path} {cfg_key}={want}: "
                "it belongs to a different model"
            )


def verify_gguf_artifact(gguf_path: Path, config_path: Path | None = None) -> dict[str, Any]:
    """Validate that `gguf_path` is an existing, non-truncated GGUF v2/v3 file.

    With `config_path` (the release's config.json) the GGUF's architecture, embedding length, block count
    and vocabulary size must also match that config's hidden_size, num_hidden_layers and vocab_size; a
    GGUF that records none of them cannot be tied to the release and is refused.
    """
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF artifact does not exist: {path}")
    if path.suffix.lower() != ".gguf":
        raise ValueError(f"Expected a .gguf artifact path, got {path.name!r}")
    size = path.stat().st_size
    if size < 24:
        raise ValueError(f"Invalid or truncated GGUF artifact ({size} bytes): {path}")

    scalar_sizes = {
        0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
    }

    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path} (expected 2 or 3)")

        def _read_exact(n: int) -> bytes:
            data = f.read(n)
            if len(data) != n:
                raise ValueError(f"Truncated GGUF metadata in {path}")
            return data

        def _skip_str() -> None:
            (slen,) = struct.unpack("<Q", _read_exact(8))
            if slen > size or f.tell() + slen > size:
                raise ValueError(f"Corrupt GGUF string length ({slen}) in {path}")
            f.seek(slen, 1)

        def _read_str() -> bytes:
            (slen,) = struct.unpack("<Q", _read_exact(8))
            if slen > _GGUF_MAX_KEY_BYTES:
                raise ValueError(f"GGUF key or name of {slen} bytes exceeds {_GGUF_MAX_KEY_BYTES} in {path}")
            if slen > size or f.tell() + slen > size:
                raise ValueError(f"Corrupt GGUF string length ({slen}) in {path}")
            return _read_exact(slen)

        def _skip_value(vt: int) -> int | None:
            """Skip one value; return an array's item count so the caller can use it."""
            if vt == 8:
                _skip_str()
            elif vt == 9:
                item_vt, count = struct.unpack("<IQ", _read_exact(12))
                if item_vt == 8:
                    for _ in range(count):
                        _skip_str()
                elif item_vt in scalar_sizes:
                    step = scalar_sizes[item_vt] * count
                    if f.tell() + step > size:
                        raise ValueError(f"Truncated GGUF array in {path}")
                    f.seek(step, 1)
                else:
                    raise ValueError(f"Unsupported GGUF array item type {item_vt} in {path}")
                return count
            elif vt in scalar_sizes:
                step = scalar_sizes[vt]
                if f.tell() + step > size:
                    raise ValueError(f"Truncated GGUF scalar in {path}")
                f.seek(step, 1)
            else:
                raise ValueError(f"Unsupported GGUF value type {vt} in {path}")

        arch: Any = None
        dims: dict[str, int] = {}
        tokens_count: int | None = None
        for _ in range(n_kv):
            key = _read_str().decode("utf-8", "replace")
            (vt,) = struct.unpack("<I", _read_exact(4))
            if key == "general.architecture" and vt == 8:
                arch = _read_str().decode("utf-8", "replace")
            elif vt in _GGUF_INT_FORMATS and key.rsplit(".", 1)[-1] in {"embedding_length", "block_count", "vocab_size"}:
                fmt = _GGUF_INT_FORMATS[vt]
                (value,) = struct.unpack(fmt, _read_exact(struct.calcsize(fmt)))
                if arch and key.startswith(f"{arch}."):
                    dims.setdefault(key.rsplit(".", 1)[-1], int(value))
            else:
                count = _skip_value(vt)
                if key == "tokenizer.ggml.tokens" and vt == 9:
                    tokens_count = count

        quantized = False
        weight_types: set[int] = set()
        for _ in range(n_tensors):
            _skip_str()
            (n_dims,) = struct.unpack("<I", _read_exact(4))
            if n_dims > 8:
                raise ValueError(f"Suspicious GGUF tensor rank {n_dims} in {path}")
            _read_exact(8 * n_dims)
            (ggml_type,) = struct.unpack("<I", _read_exact(4))
            _read_exact(8)  # offset
            if n_dims >= 2:
                weight_types.add(ggml_type)
                if ggml_type not in _GGML_UNQUANTIZED_TYPES:
                    quantized = True

    if config_path is not None:
        if "vocab_size" not in dims and tokens_count is not None:
            dims["vocab_size"] = tokens_count
        _bind_gguf_to_config(path, config_path, arch, dims)

    return {
        "path": str(path),
        "name": path.name,
        "version": version,
        "tensor_count": n_tensors,
        "kv_count": n_kv,
        "bytes": size,
        "quantized": quantized,
        "weight_types": sorted(weight_types),
    }


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def quant_gate_release_shortfalls(protocol: Any) -> list[str]:
    """``quant_gate_protocol.release_shortfalls``: every key whose recorded value differs from the release protocol."""
    return quant_gate_protocol.release_shortfalls(protocol)


def check_quant_gate(gguf_path: Path, gguf_info: dict[str, Any], gate_path: Path | None, *,
                     release_dir: Path) -> dict[str, Any]:
    """Refuse a quantized GGUF unless a quant gate receipt supports publishing it; returns what was checked.

    Checks, in order: schema, ``status == "complete"``, ``dry_run is False``, no protocol shortfall (recomputed here,
    not read from the receipt), the checkpoint fingerprint equals ``release_dir``'s, exactly one quant entry carries
    this file's sha256 and says PASS, and ``receipt_evidence_gaps`` finds nothing (the verdict re-derived from the
    receipt's counts, full item counts, both arms, sanity and numeric checks passed, no void reasons, non-vacuous
    reference). Unquantized GGUFs (the reference) need no receipt.

    This stops a stale, reduced, mismatched or mistakenly edited receipt. It cannot stop a deliberate forger: the
    receipt is unauthenticated JSON that anyone able to write the file can make self-consistent.
    """
    if not gguf_info.get("quantized"):
        return {"required": False}
    path = Path(gate_path) if gate_path is not None else Path(gguf_path).parent / QUANT_GATE_FILENAME
    name = Path(gguf_path).name
    if not path.is_file():
        raise ValueError(
            f"Refusing quantized GGUF {name}: no quant gate receipt at {path}. Run orrery-zero/eval/quant_release_gate.py "
            "and pass its PASS receipt with --quant-gate."
        )
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Refusing quantized GGUF {name}: cannot read quant gate receipt {path}: {exc}") from exc
    if not isinstance(receipt, dict) or receipt.get("schema") != QUANT_GATE_SCHEMA:
        raise ValueError(f"Refusing quantized GGUF {name}: {path} is not a {QUANT_GATE_SCHEMA} receipt")
    if receipt.get("status") != "complete":
        raise ValueError(
            f"Refusing quantized GGUF {name}: the quant gate run was {receipt.get('status')!r}, not complete "
            f"({receipt.get('void_reasons')})"
        )
    shortfalls = quant_gate_release_shortfalls(receipt.get("protocol"))
    if receipt.get("dry_run") is True:
        raise ValueError(f"Refusing quantized GGUF {name}: {path} is a dry-run receipt, not a release gate ({shortfalls})")
    if receipt.get("dry_run") is not False:
        raise ValueError(
            f"Refusing quantized GGUF {name}: {path} has dry_run={receipt.get('dry_run', '<missing>')!r}; only a receipt "
            "with an explicit dry_run=false is a release gate"
        )
    if shortfalls:
        raise ValueError(f"Refusing quantized GGUF {name}: {path} is not a release-grade run: {'; '.join(shortfalls)}")
    expected = quant_gate_protocol.checkpoint_fingerprint(release_dir)
    recorded = receipt.get("checkpoint")
    if expected is None or not isinstance(recorded, dict) or any(
            recorded.get(k) != expected[k] for k in ("config_sha256", "weights_sha256")):
        raise ValueError(
            f"Refusing quantized GGUF {name}: {path} was not run on the checkpoint in {Path(release_dir).name} "
            "(config.json / safetensors sha256 differ or are missing)"
        )
    digest = sha256_file(gguf_path)
    quants = receipt.get("quants")
    entries = ([(k, q) for k, q in quants.items() if isinstance(q, dict) and q.get("gguf_sha256") == digest]
               if isinstance(quants, dict) else [])
    if not entries:
        raise ValueError(
            f"Refusing quantized GGUF {name}: the quant gate receipt {path} does not cover this file "
            f"(sha256 {digest[:16]}...); it is stale or belongs to another quantization"
        )
    if len(entries) > 1:
        raise ValueError(
            f"Refusing quantized GGUF {name}: the quant gate receipt {path} has {len(entries)} entries for this file's "
            f"sha256 {digest[:16]}...; an ambiguous receipt is not a verdict"
        )
    quant_name, entry = entries[0]
    if entry.get("verdict") != "PASS":
        raise ValueError(f"Refusing quantized GGUF {name}: quant gate verdict {entry.get('verdict')!r} ({entry.get('reasons')})")
    gaps = quant_gate_protocol.receipt_evidence_gaps(receipt, quant_name, entry)
    if gaps:
        raise ValueError(f"Refusing quantized GGUF {name}: the receipt {path} does not support its PASS: {'; '.join(gaps)}")
    return {"required": True, "receipt": str(path), "sha256": digest, "verdict": "PASS"}


def release_upload_files(release_dir: Path) -> list[str]:
    """The exact file names to upload: allowlisted files that exist, plus the shards the weight index names."""
    names = [n for n in UPLOAD_ALLOWLIST if (release_dir / n).is_file()]
    index_path = release_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        for shard in sorted({str(f) for f in weight_map.values()}):
            if Path(shard).name != shard:
                raise ValueError(f"Weight index names a shard outside the release folder: {shard!r}")
            if shard not in names:
                names.append(shard)
    return names


def _check_release_folder(release_dir: Path, *, skip_card_check: bool) -> list[str] | None:
    """Required files, release-JSON audit and (unless skipped) card-tag check of a release folder.

    Returns the card tags, or None when the card check is skipped. Run on the source folder and again on
    the verified snapshot copy, so the checks cover the bytes that are uploaded.
    """
    required = [
        "config.json",
        "configuration_orrery.py",
        "modeling_orrery.py",
        "tokenizer.json",
        "README.md",
    ]
    missing = [f for f in required if not (release_dir / f).is_file()]
    config_path = release_dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for sibling in required_sibling_files(config):
            if sibling not in missing and not (release_dir / sibling).is_file():
                missing.append(sibling)
    missing.extend(_verify_safetensors_weights(release_dir))
    if missing:
        raise FileNotFoundError(f"Release dir {release_dir} is missing required HF files: {missing}")
    check_release_notice(release_dir)  # not skippable: --skip-card-check only relaxes the card tags

    problems = audit_release_json(release_dir)
    if problems:
        raise ValueError(
            f"Refusing to upload {release_dir}: remote-code pointers in the release JSON ({'; '.join(problems)}). "
            f"Regenerate the release with train_lm/grow_model/merge_experts, or remove the entries."
        )

    if skip_card_check:
        return None
    return check_model_card(release_dir)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Packaged HF release or dataset directory")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF Hub repo (user/name)")
    parser.add_argument(
        "--repo-type",
        choices=("model", "dataset"),
        default="model",
        help="Target HF Hub repo type (model or dataset)",
    )
    parser.add_argument("--private", action="store_true", help="Create repo as private (default for dataset)")
    parser.add_argument(
        "--public",
        action="store_true",
        help="For --repo-type dataset, override private default and target a public dataset repo",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify files without uploading")
    parser.add_argument("--skip-card-check", action="store_true", help="Upload even if the card tags over-claim")
    parser.add_argument(
        "--include-gguf",
        type=Path,
        default=None,
        help="Optional verified .gguf artifact to bundle in a model release commit",
    )
    parser.add_argument(
        "--quant-gate",
        type=Path,
        default=None,
        help=f"PASS {QUANT_GATE_FILENAME} for a quantized --include-gguf (default: {QUANT_GATE_FILENAME} beside the GGUF)",
    )
    parser.add_argument(
        "--proof",
        type=Path,
        default=None,
        help="Optional path to DECONTAMINATION-PROOF-ZERO.json when --repo-type dataset",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to FACTORY-MANIFEST.json when --repo-type dataset",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="Fresh, nonexistent directory for verified upload copies (default: a new sibling of --dir, removed afterwards; must be private - pass this if the default is refused)",
    )
    args = parser.parse_args(argv)

    if args.private and args.public:
        raise ValueError("Cannot pass both --private and --public")

    if args.repo_type == "dataset":
        if args.include_gguf is not None:
            raise ValueError("--include-gguf is only supported for --repo-type model")
        from orrery.hf_pro_stream import publish_factory_dataset_to_hf

        result = publish_factory_dataset_to_hf(
            args.dir,
            args.repo_id,
            proof_path=args.proof,
            manifest_path=args.manifest,
            private=not args.public,
            dry_run=args.dry_run,
            snapshot_dir=args.snapshot_dir,
        )
        files = result["files"]
        print(
            f"Verified HF dataset folder ({'private' if result['private'] else 'public'}, "
            f"blocked_hits={result['blocked_hits']}). Will upload exactly {len(files)} files: {files}"
        )
        if result.get("skipped_files"):
            print(f"Not uploaded (not on the dataset allowlist): {result['skipped_files']}")
        if args.dry_run:
            print("Dry run complete; nothing uploaded.")
            return result
        print(f"Uploaded {len(files)} dataset files: {files}")
        print(f"Uploaded successfully: {result.get('commit_url')}")
        return result

    if not args.dir.is_dir():
        raise FileNotFoundError(f"Release directory does not exist: {args.dir}")

    tags = _check_release_folder(args.dir, skip_card_check=args.skip_card_check)
    if tags is not None:
        print(f"Model card tags match the checkpoint config: {tags}")

    files = release_upload_files(args.dir)
    # Refuse links, hardlinks, reparse points and out-of-root files before any network call.
    release_items = {name: (args.dir / name, args.dir) for name in files}
    safe_upload.snapshot_files(release_items, None)
    gguf_item = None
    if args.include_gguf is not None:
        gguf_info = verify_gguf_artifact(args.include_gguf, args.dir / "config.json")
        gguf_name = gguf_info["name"]
        gate_info = check_quant_gate(args.include_gguf, gguf_info, args.quant_gate, release_dir=args.dir)
        # Same containment as the release files; the root is the artifact's own directory.
        gguf_item = {gguf_name: (args.include_gguf, Path(args.include_gguf).parent)}
        safe_upload.snapshot_files(gguf_item, None)
        if gguf_name in files:
            raise ValueError(f"GGUF filename {gguf_name!r} collides with release file in {args.dir}")
        files.append(gguf_name)
        print(
            f"Verified GGUF artifact {gguf_name} "
            f"(v{gguf_info['version']}, tensors={gguf_info['tensor_count']}, bytes={gguf_info['bytes']})"
        )

    skipped = sorted(p.name for p in args.dir.iterdir() if p.name not in files)
    print(f"Verified HF release folder. Will upload exactly {len(files)} files: {files}")
    if skipped:
        print(f"Not uploaded (not on the allowlist): {skipped}")
    if args.dry_run:
        print("Dry run complete; nothing uploaded.")
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    with contextlib.ExitStack() as stack:
        # Upload verified snapshot copies on the source volume; the original paths are never re-opened.
        release_snap = stack.enter_context(safe_upload.snapshot_directory(args.dir, args.snapshot_dir))
        snapshots = safe_upload.snapshot_files(release_items, release_snap, by_name=True)
        if gguf_item is not None:
            gguf_snap = release_snap if args.snapshot_dir is not None else stack.enter_context(
                safe_upload.snapshot_directory(args.include_gguf)
            )
            snapshots.update(safe_upload.snapshot_files(gguf_item, gguf_snap, by_name=True))
            copied = verify_gguf_artifact(snapshots[gguf_name], snapshots["config.json"] if "config.json" in snapshots else args.dir / "config.json")
            if (copied["bytes"], copied["version"], copied["tensor_count"], copied["kv_count"]) != (
                gguf_info["bytes"], gguf_info["version"], gguf_info["tensor_count"], gguf_info["kv_count"],
            ):
                raise ValueError("GGUF artifact changed between verification and snapshot")
            if gate_info["required"] and sha256_file(snapshots[gguf_name]) != gate_info["sha256"]:
                raise ValueError("GGUF artifact changed between the quant gate check and the upload snapshot")
        # Re-run the content checks on the exact bytes about to be uploaded.
        _check_release_folder(release_snap, skip_card_check=args.skip_card_check)
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        operations = [
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(snapshots[name]))
            for name in files
        ]
        info = api.create_commit(
            repo_id=args.repo_id,
            repo_type="model",
            operations=operations,
            commit_message="Upload Orrery release files",
        )
    print(f"Uploaded {len(files)} files: {files}")
    print(f"Uploaded successfully: {getattr(info, 'commit_url', info)}")
