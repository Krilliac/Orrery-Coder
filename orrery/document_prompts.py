"""Training document openers for inference and literal corpus tokenization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from orrery import formats

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast


def metrics_document_start(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """Older trainer releases store the opener in their data telemetry."""
    data = metrics.get("data_manifest") or {}
    kind = data.get("doc_start_kind")
    if kind in ("file_sep", "file_sep-literal", "bos", "none") and "doc_start_id" in data:
        return {"kind": kind, "id": data["doc_start_id"]}
    return None


def restore_release_document_start(config: Any, source: str, *, local_files_only: bool, token: str | None = None) -> None:
    """Recover an older local or Hub release's document format at its loaded revision."""
    if getattr(config, "model_type", None) != "orrery" or getattr(config, "document_start", None) is not None:
        return
    directory = Path(source)
    if directory.is_dir():
        path = directory / "training_metrics.json"
        if not path.is_file():
            return
    else:
        from transformers.utils.hub import cached_file

        revision = getattr(config, "_commit_hash", None)
        if not revision:
            return
        path = cached_file(source, "training_metrics.json", revision=revision, token=token,
                           local_files_only=local_files_only, _raise_exceptions_for_missing_entries=False)
        if path is None:
            return
    record = metrics_document_start(json.loads(Path(path).read_bytes()))
    if record is not None:
        config.document_start = record


def resolve_doc_start(manifest: dict[str, Any], tokenizer: Any) -> tuple[int | None, str]:
    """Return the document opener recorded by the shard build, falling back to tokenizer BOS."""
    fmt = manifest.get("document_format")
    if isinstance(fmt, str) and fmt.startswith(formats.FILE_SEP):
        sep = manifest.get("file_sep_token_id")
        return (int(sep), "file_sep") if sep is not None else (None, "file_sep-literal")
    bos = getattr(tokenizer, "bos_token_id", None)
    return (int(bos), "bos") if bos is not None else (None, "none")


def shuffled_document_id(state: dict[str, Any]) -> int | None:
    loader = state.get("loader_state_dict") or {}
    return loader.get("bos_id") if loader.get("doc_shuffle") else None


def resolve_checkpoint_doc_start(
    tokenizer: Any,
    config: Any = None,
    *,
    manifest: dict[str, Any] | None = None,
    recorded: dict[str, Any] | None = None,
    shuffled_start_id: int | None = None,
) -> tuple[int | None, str] | None:
    """Resolve known formats, allowing callers to preserve legacy behavior for unmarked models."""
    if manifest is not None:
        return resolve_doc_start(manifest, tokenizer)
    record = recorded if recorded is not None else getattr(config, "document_start", None)
    if record is not None:
        return record["id"], record["kind"]
    if shuffled_start_id is not None and tokenizer.get_vocab().get(formats.FILE_SEP) == shuffled_start_id:
        return shuffled_start_id, "file_sep"

    # Older releases do not record the opener explicitly. The multilang tokenizer marks
    # its intended format, and the older intra-document mask sets BOS to the file separator.
    tok_format = getattr(tokenizer, "init_kwargs", {}).get("document_format")
    marked_file = isinstance(tok_format, str) and tok_format.startswith(formats.FILE_SEP)
    if marked_file or getattr(config, "intra_doc_mask", False):
        sep_id = tokenizer.get_vocab().get(formats.FILE_SEP)
        if marked_file or (sep_id is not None and sep_id == getattr(config, "bos_token_id", None)):
            return resolve_doc_start({"document_format": formats.FILE_SEP, "file_sep_token_id": sep_id}, tokenizer)
    return None


def document_prompt_body(text: str, doc_start: tuple[int | None, str], *, path: str = "") -> str:
    """Return the text tokenized after any separately inserted opener ID."""
    start_id, kind = doc_start
    if kind.startswith("file_sep"):
        document = formats.build_file_document(path, text)
        return document[len(formats.FILE_SEP):] if start_id is not None else document
    return text


def encode_document_prompt(
    tokenizer: Any, text: str, doc_start: tuple[int | None, str], *, path: str = ""
) -> list[int]:
    """Tokenize the training document prefix, leaving the end of the document open."""
    start_id, kind = doc_start
    body = document_prompt_body(text, doc_start, path=path)
    if kind.startswith("file_sep"):
        ids = encode_literal_batch(tokenizer, [body])[0]
    else:
        ids = tokenizer.encode(body, add_special_tokens=False)
    return ([int(start_id)] if start_id is not None else []) + [int(t) for t in ids]


def encode_literal_batch(tokenizer: PreTrainedTokenizerFast, texts: Sequence[str]) -> list[list[int]]:
    """Encode document text for training/validation data: no special tokens added, none recognised.

    Text such as ``<eos>`` or ``<|im_start|>`` inside a document is data, not control: it is encoded as
    its bytes, so it can never produce a special-token id (document boundaries are the ``<bos>``/``<eos>``
    ids the caller inserts). Done with the ``tokenizers`` backend's ``encode_special_tokens`` switch, set
    for the duration of the call and restored afterwards (also on error).

    Thread affinity: mutates the shared backend tokenizer while it runs; do not encode prompts with the
    same tokenizer object from another thread at the same time.
    """
    if not texts:
        return []
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_special_tokens"):
        raise TypeError(
            "encode_literal_batch needs a fast tokenizer whose `tokenizers` backend has `encode_special_tokens` "
            f"(got {type(tokenizer).__name__}); refusing to encode documents with special-token matching on."
        )
    previous = bool(backend.encode_special_tokens)
    backend.encode_special_tokens = True
    try:
        return [enc.ids for enc in backend.encode_batch(list(texts), add_special_tokens=False)]
    finally:
        backend.encode_special_tokens = previous
