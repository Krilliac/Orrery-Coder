"""Per-document NLL of one or more Orrery checkpoints over a sample of train documents.

Reducible loss (RHO-LOSS): ``reducible(x) = NLL_learner(x) - NLL_reference(x)``. Give two models plus
``--learner`` / ``--reference`` (and ``--reference-manifest``) and the output gets
``reducible_<learner>_minus_<reference>``.

Documents come from a deterministic sample of whole *train* row groups of the corpus manifest (never the
tokenizer or validation row groups). Each document is tokenized as training data is: ``<bos> ids <eos>``
(``encode_literal_batch`` through ``_iter_encoded_docs``; empty documents are dropped). Token sequences are kept
as numpy ``int32`` arrays.

Window policy (applied identically to every model): a document of ``L`` tokens (``<bos>`` and ``<eos>``
included) that fits in ``seq_len`` is one window. A longer one is scored with half-window overlap: the first
window is tokens ``[0, seq_len)`` (every target in it counts); each later window starts ``seq_len//2`` tokens
before the end of the previous one, so it carries ``seq_len//2`` tokens of real context, and only the tokens
after that context (the new ones) are targets. Every token after ``<bos>`` is therefore predicted exactly once
(``<bos>`` is never a target) and, past the first window, always with at least ``seq_len//2`` tokens of
context. The per-document score is ``sum NLL / (L - 1)``; ``n_windows`` is the number of forward windows.

Batching: windows of all documents are sorted by length (longest first, stable) and packed into batches of at
most ``--max-batch-tokens`` padded tokens. Padding is on the right with ``pad_token_id``; attention is causal
and every layer is causal in time, so right padding cannot reach a real position, and padded targets are
masked out of the loss anyway. Cross entropy runs in float32 on the model's own logits. ``--dtype bfloat16``
keeps the weights in float32 and runs the forward under ``torch.autocast`` (as train_lm does).

Leakage guards (all fail loudly): the manifest must not be a holdout manifest; the parquet files must match the
manifest's ``data_files`` exactly; the manifest's tokenizer row groups must equal ``tokenizer_build.json``'s and
be disjoint from val and train (and are subtracted from the sample again anyway); every state's recorded
``manifest_sha256`` must equal the digest of ``--manifest`` (``--allow-manifest-mismatch`` overrides), except the
reference's, which must equal the digest of ``--reference-manifest``, itself a full (non-subset) holdout built
from exactly ``--manifest``; every state's ``tokenizer_sha256`` must equal the tokenizer directory's.

Learner exposure: each document is located in the main run's token stream (shard, token offset after
prepare_shards' ``(seed, shard index)`` shuffle, global stream position) and checked against the shard bytes.
``seen_by_<model>`` (every non-reference model) is true when the document's first token lies in the part of the
stream the model's run had consumed, taken from the state's loader state (cursor, epoch, epoch offset); a
document straddling the cursor counts as seen. Without a loader state the state's ``tokens_seen`` is used.

Thread affinity: single-threaded; models are scored one after another, never concurrently.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import re
import sys
import time
from bisect import bisect_right
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import PreTrainedTokenizerFast  # noqa: E402

from orrery.build_holdout import (  # noqa: E402
    encode_row_group,
    holdout_row_groups,
    read_row_group_with_meta,
    source_row_group_sets,
)
from orrery.checkpointing import load_clean_model_state_dict, load_state_file  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    _git_head_commit,
    compute_file_sha256,
    compute_tokenizer_sha256,
    describe_data_files,
    list_parquet_row_groups,
    load_manifest,
    manifest_train_shards,
    resolve_data_files,
)
from orrery.modeling_orrery import ATTENTION_BACKENDS, OrreryForCausalLM, set_attention_backend  # noqa: E402

_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
CE_CHUNK_POSITIONS = 4096
WINDOW_POLICY = "half_window_overlap_new_tokens_only"
PROVENANCE_KEY = b"orrery_score_docs"


# --------------------------------------------------------------------------------------------- corpus guards


def check_corpus(
    manifest: dict[str, Any],
    manifest_path: str | Path,
    files: Sequence[str | Path],
    tokenizer_dir: str | Path,
) -> list[tuple[int, int]]:
    """Refuse a manifest or file set that could leak holdout/val data into the sample; return tokenizer groups.

    Raises ``ValueError`` if ``manifest`` is a holdout manifest, if ``files`` differ from its ``data_files``
    (name, bytes, rows, order), if the tokenizer SHA-256 differs, or if the tokenizer row groups (manifest vs
    ``tokenizer_build.json``) disagree or overlap val/train (``holdout_row_groups``).
    """
    if "holdout" in manifest:
        raise ValueError(
            f"{manifest_path} is a holdout manifest (it has a 'holdout' key); --manifest must be the main corpus manifest."
        )
    recorded = [(f["name"], int(f["num_bytes"]), int(f["num_rows"])) for f in manifest.get("data_files", [])]
    actual = [(f["name"], f["num_bytes"], f["num_rows"]) for f in describe_data_files(files)]
    if recorded != actual:
        raise ValueError("The parquet files do not match the manifest's data_files (names, sizes, row counts, order).")
    tok_sha = compute_tokenizer_sha256(tokenizer_dir)
    if tok_sha != manifest.get("tokenizer_json_sha256"):
        raise ValueError(f"Tokenizer SHA-256 {tok_sha} does not match the manifest's {manifest.get('tokenizer_json_sha256')}.")
    return holdout_row_groups(manifest, tokenizer_dir, files)


def check_reference_manifest(
    ref_manifest: dict[str, Any],
    ref_manifest_path: str | Path,
    main_manifest_sha: str,
    tokenizer_groups: Sequence[tuple[int, int]],
    tokenizer_sha: str,
) -> None:
    """The reference's data must be the full tokenizer holdout built from exactly the main manifest."""
    h = ref_manifest.get("holdout")
    if not isinstance(h, dict) or h.get("kind") != "tokenizer_row_groups":
        raise ValueError(f"{ref_manifest_path} is not a holdout manifest (no holdout.kind == 'tokenizer_row_groups').")
    if h.get("source_manifest_sha256") != main_manifest_sha:
        raise ValueError(
            f"{ref_manifest_path} was built from a manifest with SHA-256 {h.get('source_manifest_sha256')}, "
            f"not --manifest ({main_manifest_sha})."
        )
    if h.get("subset"):
        raise ValueError(f"{ref_manifest_path} is a subset holdout ({h.get('num_row_groups_used')} row groups); not a valid reference.")
    used = sorted((int(f), int(g)) for f, g in ref_manifest["row_group_split"].get("train_row_groups", []))
    if used != sorted(tokenizer_groups):
        raise ValueError(f"{ref_manifest_path} train_row_groups differ from the tokenizer row groups of --manifest.")
    if ref_manifest.get("tokenizer_json_sha256") != tokenizer_sha:
        raise ValueError(f"{ref_manifest_path} was built with a different tokenizer.")


def sample_train_row_groups(
    manifest: dict[str, Any],
    files: Sequence[str | Path],
    n: int,
    seed: int,
    exclude: Sequence[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    """``n`` distinct train row groups, chosen with ``numpy.random.default_rng(seed)`` from the sorted train set.

    Train = non-empty groups not in ``excluded_from_train``, minus ``exclude`` (pass the tokenizer build record's
    groups so they can never be sampled even if the manifest's split is odd). Returned in file order.
    """
    train = sorted(source_row_group_sets(manifest, files)["train"] - {(int(f), int(g)) for f, g in exclude})
    if n < 1 or n > len(train):
        raise ValueError(f"--sample-row-groups must be in [1, {len(train)}], got {n}")
    picks = np.random.default_rng(int(seed)).choice(len(train), size=n, replace=False)
    return [train[i] for i in sorted(picks.tolist())]


def read_documents(
    files: Sequence[str | Path],
    groups: Sequence[tuple[int, int]],
    tokenizer: PreTrainedTokenizerFast,
    text_field: str = "text",
    docs_limit: int | None = None,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Token arrays (``<bos> ids <eos>``, int32) and metadata of the non-empty documents of ``groups``, in order."""
    import pyarrow.parquet as pq

    seqs: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    for file_index, group in groups:
        if docs_limit is not None and len(seqs) >= docs_limit:
            break
        pf = pq.ParquetFile(str(files[file_index]))
        try:
            cols = read_row_group_with_meta(pf, group, text_field)
        finally:
            pf.close()
        encoded = encode_row_group(tokenizer, cols["text"])
        for row, ids in enumerate(encoded):
            if not ids:
                continue
            if docs_limit is not None and len(seqs) >= docs_limit:
                break
            url = cols["url"][row]
            host = urlparse(url).hostname if isinstance(url, str) else None
            seqs.append(np.asarray([bos, *ids, eos], dtype=np.int32))
            meta.append(
                {
                    "file_index": file_index,
                    "row_group": group,
                    "row_in_group": row,
                    "id": cols["id"][row],
                    "url_host": host,
                    "score": cols["score"][row],
                    "int_score": cols["int_score"][row],
                    "language_score": cols["language_score"][row],
                    "n_tokens": len(ids) + 2,
                }
            )
    return seqs, meta


def window_spans(length: int, seq_len: int) -> list[tuple[int, int, int]]:
    """``(start, end, first_target)`` windows over a sequence of ``length`` tokens (see the module docstring).

    ``first_target`` is the local index of the first scored token: 1 for the first window, ``seq_len // 2``
    after it. Every global position ``1 .. length-1`` is a scored target in exactly one window.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if length < 2:
        raise ValueError(f"a sequence needs at least 2 tokens to be scored, got {length}")
    half = seq_len // 2
    end = min(length, seq_len)
    spans = [(0, end, 1)]
    while end < length:
        start = end - half
        stop = min(start + seq_len, length)
        spans.append((start, stop, half))
        end = stop
    return spans


# ---------------------------------------------------------------------------------------- state loading


def parse_model_args(items: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not path or not _NAME_RE.match(name):
            raise ValueError(f"--model must be NAME=PATH with NAME of letters, digits, '_', '.', '-': got {item!r}")
        if any(name == n for n, _ in out):
            raise ValueError(f"Duplicate model name {name!r}")
        out.append((name, Path(path)))
    return out


def open_state(path: str | Path) -> dict[str, Any]:
    """``load_state_file`` memory-mapped where the file supports it (zip-format torch.save), else a plain load."""
    try:
        return load_state_file(path, map_location="cpu", mmap=True)
    except (RuntimeError, ValueError) as exc:
        if type(exc).__name__ == "UntrustedStatePickleError":
            raise
        return load_state_file(path, map_location="cpu")


def state_info(name: str, path: str | Path, state: dict[str, Any]) -> dict[str, Any]:
    """Provenance fields of an opened state (no weights are touched)."""
    extra = state.get("extra") if isinstance(state, dict) else None
    run_config = extra.get("run_config") if isinstance(extra, dict) else None
    model_config = run_config.get("model_config") if isinstance(run_config, dict) else None
    if not isinstance(model_config, dict) or not model_config.get("__recorded__"):
        raise ValueError(f"{path} records no run_config.model_config (state written by an older train_lm); cannot rebuild the model.")
    seq_len = run_config.get("seq_len")
    max_pos = model_config.get("max_position_embeddings")
    return {
        "name": name,
        "path": str(Path(path).resolve()),
        "step": int(state.get("step", -1)),
        "tokens_seen": int(state.get("tokens_seen", -1)),
        "manifest_sha256": state.get("manifest_sha256"),
        "tokenizer_sha256": state.get("tokenizer_sha256"),
        "trained_seq_len": int(seq_len) if seq_len is not None else None,
        "max_position_embeddings": int(max_pos) if max_pos is not None else None,
        "seed": run_config.get("seed"),
        "loader_state": state.get("loader_state_dict"),
    }


def read_state_info(name: str, path: str | Path) -> dict[str, Any]:
    """Open a state (mmap), return its provenance fields plus the SHA-256 of the state file."""
    state = open_state(path)
    try:
        info = state_info(name, path, state)
    finally:
        del state
        gc.collect()
    info["state_sha256"] = compute_file_sha256(path)
    return info


def load_scoring_model(
    state_path: str | Path,
    device: str | torch.device = "cpu",
    attn_backend: str = "auto",
    expected_vocab_size: int | None = None,
) -> OrreryForCausalLM:
    """Build an eval-mode float32 ``OrreryForCausalLM`` from a training state (``save_training_state`` output).

    The architecture is the state's ``extra.run_config.model_config`` (every ``OrreryConfig`` constructor field
    that affects the computation, recorded by train_lm); the weights are loaded strictly with
    ``load_clean_model_state_dict`` from a memory-mapped ``load_state_file``. A model with an Engram table is
    refused (its CPU-resident sparse table is not supported by this scorer). Reduced precision is applied at run
    time by autocast in ``score_sequences``, never by casting these weights.
    """
    state = open_state(state_path)
    try:
        state_info("model", state_path, state)  # validates run_config.model_config is present
        mc = state["extra"]["run_config"]["model_config"]
        cfg = OrreryConfig(**{k: v for k, v in mc.items() if k != "__recorded__"})
        if bool(getattr(cfg, "use_engram", False)):
            raise ValueError(f"{state_path} has an Engram module; scoring Engram models is not supported.")
        if expected_vocab_size is not None and int(cfg.vocab_size) != int(expected_vocab_size):
            raise ValueError(f"{state_path} has vocab_size={cfg.vocab_size}, the tokenizer has {expected_vocab_size}.")
        model = OrreryForCausalLM(cfg)
        load_clean_model_state_dict(model, state["model_state_dict"], strict=True)
    finally:
        del state
        gc.collect()
    model.eval()
    model.to(device=torch.device(device), dtype=torch.float32)
    set_attention_backend(model, attn_backend)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def resolve_seq_len(
    requested: int | None, infos: Sequence[dict[str, Any]], learner: str | None, allow_mixed: bool
) -> int:
    """The scoring window: ``requested``, else the learner's trained seq_len; refused above any model's limits."""
    primary = next((i for i in infos if i["name"] == learner), infos[0])
    seq_len = requested if requested is not None else primary["trained_seq_len"]
    if seq_len is None:
        raise ValueError(f"{primary['path']} records no seq_len; pass --seq-len")
    for i in infos:
        for key in ("trained_seq_len", "max_position_embeddings"):
            if i[key] is not None and seq_len > i[key]:
                raise ValueError(f"--seq-len {seq_len} exceeds {key}={i[key]} of model {i['name']!r}")
    trained = {i["trained_seq_len"] for i in infos if i["trained_seq_len"] is not None}
    if len(trained) > 1 and not allow_mixed:
        raise ValueError(f"Models were trained at different sequence lengths {sorted(trained)}; pass --allow-mixed-seq-len to score anyway.")
    return int(seq_len)


def check_provenance(
    infos: Sequence[dict[str, Any]],
    *,
    reference: str | None,
    main_manifest_sha: str,
    ref_manifest_sha: str | None,
    tokenizer_sha: str,
    allow_manifest_mismatch: bool = False,
) -> None:
    """Tie every state to the corpus, tokenizer and (for the reference) holdout manifest it claims."""
    for i in infos:
        if i["tokenizer_sha256"] != tokenizer_sha:
            raise ValueError(f"Model {i['name']!r} was trained with tokenizer {i['tokenizer_sha256']}, not {tokenizer_sha}.")
        if i["name"] == reference:
            expected, what = ref_manifest_sha, "--reference-manifest"
        else:
            expected, what = main_manifest_sha, "--manifest"
        if i["manifest_sha256"] != expected:
            msg = f"Model {i['name']!r} recorded manifest {i['manifest_sha256']}, but {what} has digest {expected}."
            if allow_manifest_mismatch and i["name"] != reference:
                print(f"WARNING: {msg} (--allow-manifest-mismatch)", flush=True)
            else:
                raise ValueError(msg)


# ------------------------------------------------------------------------------------------------- scoring


def _window_nll(
    logits: torch.Tensor, tokens: torch.Tensor, lengths: torch.Tensor, first_target: torch.Tensor | None = None
) -> torch.Tensor:
    """Summed float32 NLL per row over the scored positions; padded and context-only targets are masked out.

    ``logits``/``tokens`` are ``[B, T, V]`` / ``[B, T]``; row ``b`` has ``lengths[b]`` real tokens and scores the
    targets ``tokens[b, first_target[b]:lengths[b]]`` (default ``first_target = 1``: all but the first token).
    Cross entropy is taken in float32 over chunks of positions, so no full-size float32 copy of the logits exists.
    """
    B, T, V = logits.shape
    if first_target is None:
        first_target = torch.ones(B, dtype=torch.long, device=tokens.device)
    pred = logits[:, : T - 1, :].reshape(-1, V)
    target = tokens[:, 1:].reshape(-1)
    idx = torch.arange(1, T, device=tokens.device).unsqueeze(0)
    valid = ((idx < lengths.unsqueeze(1)) & (idx >= first_target.unsqueeze(1))).reshape(-1)
    total = torch.zeros(B * (T - 1), dtype=torch.float32, device=tokens.device)
    for s in range(0, pred.size(0), CE_CHUNK_POSITIONS):
        e = s + CE_CHUNK_POSITIONS
        total[s:e] = F.cross_entropy(pred[s:e].float(), target[s:e], reduction="none")
    total = torch.where(valid, total, torch.zeros_like(total))
    return total.view(B, T - 1).sum(dim=1)


def make_batches(lengths: Sequence[int], max_batch_tokens: int) -> list[list[int]]:
    """Window indices grouped into batches: longest first (stable), at most ``max_batch_tokens`` padded tokens.

    A single window longer than the budget forms its own batch.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])  # sorted() is stable
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        if current and (len(current) + 1) * lengths[current[0]] > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


@torch.inference_mode()
def score_sequences(
    model: OrreryForCausalLM,
    seqs: Sequence[Sequence[int] | np.ndarray],
    *,
    seq_len: int,
    max_batch_tokens: int,
    pad_token_id: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """``(nll_sum, n_targets, stats)`` per sequence (float64 / int64 arrays), see the module docstring.

    ``dtype=torch.bfloat16`` runs the forward under autocast over the model's float32 weights. ``stats`` holds
    ``tokens`` (real input tokens processed), ``seconds``, ``tokens_per_s`` and ``windows``.
    """
    dev = torch.device(device)
    arrays = [np.asarray(s, dtype=np.int64) for s in seqs]
    windows: list[tuple[int, int, int, int]] = []  # (doc, start, end, first_target)
    for d, arr in enumerate(arrays):
        for start, end, first in window_spans(len(arr), seq_len):
            windows.append((d, start, end, first))
    nll = np.zeros(len(arrays), dtype=np.float64)
    count = np.zeros(len(arrays), dtype=np.int64)
    amp = torch.autocast(dev.type, dtype=torch.bfloat16) if dtype == torch.bfloat16 else contextlib.nullcontext()
    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    processed = 0
    for batch in make_batches([w[2] - w[1] for w in windows], max_batch_tokens):
        t_max = windows[batch[0]][2] - windows[batch[0]][1]
        buf = np.full((len(batch), t_max), int(pad_token_id), dtype=np.int64)
        lengths = np.empty(len(batch), dtype=np.int64)
        firsts = np.empty(len(batch), dtype=np.int64)
        for r, wi in enumerate(batch):
            d, start, end, first = windows[wi]
            buf[r, : end - start] = arrays[d][start:end]
            lengths[r], firsts[r] = end - start, first
        tokens = torch.from_numpy(buf).to(dev)
        with amp:
            logits = model(input_ids=tokens, return_logits=True).logits
        sums = _window_nll(logits, tokens, torch.from_numpy(lengths).to(dev), torch.from_numpy(firsts).to(dev))
        sums = sums.double().cpu().numpy()
        for r, wi in enumerate(batch):
            d = windows[wi][0]
            nll[d] += sums[r]
            count[d] += lengths[r] - firsts[r]
        processed += int(lengths.sum())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - t0
    return nll, count, {
        "tokens": float(processed),
        "seconds": seconds,
        "tokens_per_s": processed / max(seconds, 1e-9),
        "windows": float(len(windows)),
    }


def score_documents(
    models: Sequence[tuple[str, Path]],
    seqs: Sequence[np.ndarray],
    meta: Sequence[dict[str, Any]],
    *,
    pad_token_id: int,
    vocab_size: int,
    device: str,
    dtype: torch.dtype,
    seq_len: int,
    max_batch_tokens: int,
    attn_backend: str = "auto",
    learner: str | None = None,
    reference: str | None = None,
) -> tuple[dict[str, list[Any]], dict[str, dict[str, float]]]:
    """Score every model on every sequence; returns (output columns, per-model throughput stats)."""
    columns: dict[str, list[Any]] = {k: [m[k] for m in meta] for k in (meta[0].keys() if meta else [])}
    columns["n_windows"] = [len(window_spans(len(s), seq_len)) for s in seqs]
    stats: dict[str, dict[str, float]] = {}
    for name, path in models:
        model = load_scoring_model(path, device, attn_backend, expected_vocab_size=vocab_size)
        nll, count, st = score_sequences(
            model, seqs, seq_len=seq_len, max_batch_tokens=max_batch_tokens, pad_token_id=pad_token_id,
            device=device, dtype=dtype,
        )
        columns[f"nll_{name}"] = (nll / np.maximum(count, 1)).tolist()
        stats[name] = st
        del model
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    if learner is not None and reference is not None:
        a, b = np.asarray(columns[f"nll_{learner}"]), np.asarray(columns[f"nll_{reference}"])
        columns[f"reducible_{learner}_minus_{reference}"] = (a - b).tolist()
    return columns, stats


# ----------------------------------------------------------------------------------- learner exposure


def train_stream_layout(manifest: dict[str, Any], files: Sequence[str | Path]) -> dict[tuple[int, int], tuple[int, int]]:
    """``{(file, group): (first raw train row index, rows)}`` of the train stream prepare_shards read.

    The stream is every row of every row group not in ``excluded_from_train``, in file then group order.
    """
    excluded = {(int(f), int(g)) for f, g in manifest["row_group_split"]["excluded_from_train"]}
    layout: dict[tuple[int, int], tuple[int, int]] = {}
    start = 0
    for f, g, rows in list_parquet_row_groups(files):
        if (f, g) in excluded:
            continue
        layout[(f, g)] = (start, int(rows))
        start += int(rows)
    return layout


def _empty_flags(
    files: Sequence[str | Path],
    layout: dict[tuple[int, int], tuple[int, int]],
    lo: int,
    hi: int,
    text_field: str,
) -> np.ndarray:
    """Per raw train row in ``[lo, hi)``: True when its text is empty/null (prepare_shards drops those)."""
    import pyarrow.parquet as pq

    flags = np.zeros(hi - lo, dtype=bool)
    open_file: tuple[int, Any] | None = None
    try:
        for (f, g), (start, rows) in layout.items():
            if start + rows <= lo or start >= hi or rows == 0:
                continue
            if open_file is None or open_file[0] != f:
                if open_file is not None:
                    open_file[1].close()
                open_file = (f, pq.ParquetFile(str(files[f])))
            texts = open_file[1].read_row_group(g, columns=[text_field]).column(0).to_pylist()
            for r, t in enumerate(texts):
                raw = start + r
                if lo <= raw < hi:
                    flags[raw - lo] = not (isinstance(t, str) and t)
    finally:
        if open_file is not None:
            open_file[1].close()
    return flags


def locate_in_main_stream(
    manifest: dict[str, Any],
    files: Sequence[str | Path],
    shards_dir: str | Path,
    meta: Sequence[dict[str, Any]],
    seqs: Sequence[np.ndarray],
) -> dict[str, np.ndarray]:
    """Where each scored document sits in the main run's token stream: ``shard``, ``offset``, ``pos`` (int64).

    The document's raw row index in the train stream gives its shard (``doc_range``) and its rank ``k`` among the
    shard's non-empty documents; prepare_shards wrote them permuted by ``default_rng([seed, shard]).permutation``,
    so the file position of document ``k`` is the ``i`` with ``order[i] == k`` and its token offset is the ``i``-th
    ``<bos>`` in the shard file. ``pos = (tokens in earlier shards) + offset``. Every document's tokens are then
    compared with the shard bytes; any difference raises. A document past the end of the written train stream
    (a prep that stopped at its token target) gets ``-1`` in all three.
    """
    layout = train_stream_layout(manifest, files)
    shards = manifest_train_shards(manifest)
    ranges = [tuple(int(x) for x in s["doc_range"]) for s in shards]
    firsts = [r[0] for r in ranges]
    cum = np.concatenate([[0], np.cumsum([int(s["num_tokens"]) for s in shards])]).astype(np.int64)
    seed = (manifest.get("shuffle") or {}).get("seed")
    bos = int(manifest["bos_token_id"])
    text_field = manifest.get("text_field", "text")
    n = len(meta)
    out = {k: np.full(n, -1, dtype=np.int64) for k in ("shard", "offset", "pos")}
    by_shard: dict[int, list[tuple[int, int]]] = {}
    for d, m in enumerate(meta):
        raw = layout[(int(m["file_index"]), int(m["row_group"]))][0] + int(m["row_in_group"])
        if raw >= ranges[-1][1]:
            continue
        by_shard.setdefault(bisect_right(firsts, raw) - 1, []).append((d, raw))
    for si, docs in sorted(by_shard.items()):
        lo, hi = ranges[si]
        info = shards[si]
        arr = np.memmap(Path(shards_dir) / info["filename"], dtype="<u2", mode="r")
        bos_pos = np.flatnonzero(arr == bos)
        nonempty = int(info["nonempty_docs"])
        if len(bos_pos) != nonempty:
            raise ValueError(f"{info['filename']} holds {len(bos_pos)} <bos> tokens, the manifest says {nonempty} documents.")
        order = (
            np.random.default_rng([int(seed), si]).permutation(nonempty) if seed is not None else np.arange(nonempty)
        )
        inverse = np.empty(nonempty, dtype=np.int64)
        inverse[order] = np.arange(nonempty)
        prefix = None
        if int(info["raw_docs"]) != nonempty:
            prefix = np.concatenate([[0], np.cumsum(_empty_flags(files, layout, lo, hi, text_field))])
        for d, raw in docs:
            k = raw - lo - (int(prefix[raw - lo]) if prefix is not None else 0)
            off = int(bos_pos[inverse[k]])
            seq = seqs[d]
            if not np.array_equal(arr[off : off + len(seq)], seq):
                raise ValueError(
                    f"Document {meta[d].get('id')!r} is not at {info['filename']}:{off} (mapping or shard mismatch)."
                )
            out["shard"][d], out["offset"][d], out["pos"][d] = si, off, int(cum[si]) + off
        del arr
    return out


def loader_shard_sha256(manifest: dict[str, Any]) -> str:
    """The loader's own ``shard_sha256`` for this manifest's train shards (data_pipeline.PinnedShardLoader)."""
    shas = [str(x["sha256"]) for x in manifest_train_shards(manifest)]
    return shas[0] if len(shas) == 1 else hashlib.sha256("\n".join(shas).encode("ascii")).hexdigest()


def exposure(
    pos: np.ndarray,
    n_tokens: np.ndarray,
    loader_state: dict[str, Any] | None,
    tokens_seen: int,
    train_tokens: int,
    expected_shard_sha256: str | None,
) -> dict[str, Any]:
    """How much of each document a run had consumed, or ``None`` arrays (with ``reason``) when that is unknown.

    Returns ``{"seen", "fraction", "source", "reason"}``. ``fraction`` is the share of the document's tokens
    before the cursor, ``seen`` is ``fraction > 0`` (a document starting exactly at the cursor is unseen; one
    ending exactly at it is fully seen). Computed only when the loader state proves it: ``shard_sha256`` equals
    ``expected_shard_sha256``, one worker over the whole stream (``world_size`` 1, rank 0, ``shard_start`` 0,
    ``shard_len`` = train tokens). Then epoch >= 1 means every document was read in full; epoch 0 needs
    ``epoch_offset`` 0 and uses the cursor (a missing cursor falls back to ``tokens_seen``). Anything else,
    including no loader state, gives ``None`` and a reason: positions are never guessed.
    Documents with ``pos < 0`` (not in any shard) are never seen (fraction 0).
    """
    pos = np.asarray(pos, dtype=np.int64)
    n = np.asarray(n_tokens, dtype=np.int64)

    def unknown(why: str) -> dict[str, Any]:
        return {"seen": None, "fraction": None, "source": None, "reason": why}

    ls = loader_state
    if not isinstance(ls, dict):
        return unknown("the state has no loader_state_dict")
    if expected_shard_sha256 is None or ls.get("shard_sha256") != expected_shard_sha256:
        return unknown("loader shard_sha256 does not match the manifest's train shards")
    if (
        int(ls.get("world_size", 1)) != 1
        or int(ls.get("worker_rank", 0)) != 0
        or int(ls.get("shard_start", 0)) != 0
        or int(ls.get("shard_len", -1)) != int(train_tokens)
    ):
        return unknown("loader state is not a single worker over the whole stream")
    epoch = int(ls.get("epoch", 0))
    ok = pos >= 0
    if epoch >= 1:
        frac = ok.astype(np.float64)
        return {"seen": ok, "fraction": frac, "source": "loader_state", "reason": None}
    if int(ls.get("epoch_offset", 0)) != 0:
        return unknown("epoch 0 with a non-zero epoch_offset")
    if "cursor" in ls:
        cursor, source = int(ls["cursor"]), "loader_state"
    else:
        cursor, source = int(tokens_seen), "tokens_seen"
    frac = np.where(ok, np.clip(cursor - pos, 0, n) / np.maximum(n, 1), 0.0)
    return {"seen": frac > 0, "fraction": frac, "source": source, "reason": None}


# --------------------------------------------------------------------------------------------- output


def build_provenance(**fields: Any) -> dict[bytes, bytes]:
    return {PROVENANCE_KEY: json.dumps(fields, sort_keys=True, default=str).encode("utf-8")}


def write_parquet(path: str | Path, columns: dict[str, list[Any]], metadata: dict[bytes, bytes] | None = None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns)
    if metadata:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
    pq.write_table(table, out, compression="zstd")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-files", type=Path, required=True, help="Parquet directory/glob/file of the corpus.")
    p.add_argument("--manifest", type=Path, required=True, help="Corpus manifest.json (defines train/val/tokenizer row groups).")
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--sample-row-groups", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--docs-limit", type=int, default=None, help="Stop after this many documents (debug/smoke).")
    p.add_argument("--model", action="append", required=True, metavar="NAME=STATE.pt", help="Repeatable.")
    p.add_argument("--learner", default=None, help="Model name; with --reference and exactly two models adds the reducible column.")
    p.add_argument("--reference", default=None)
    p.add_argument("--reference-manifest", type=Path, default=None, help="Holdout manifest.json the reference was trained on (required with --reference).")
    p.add_argument("--shards-dir", type=Path, default=None, help="Directory of the main run's train shards (default: the --manifest directory).")
    p.add_argument("--no-exposure", action="store_true", help="Skip the stream-position and seen_by_* columns.")
    p.add_argument("--allow-manifest-mismatch", action="store_true", help="Accept a non-reference state that recorded a different manifest digest.")
    p.add_argument("--allow-mixed-seq-len", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--seq-len", type=int, default=None, help="Window length (default: the learner's trained seq_len).")
    p.add_argument("--max-batch-tokens", type=int, default=16384, help="Padded tokens per batch (B * longest window).")
    p.add_argument("--attn-backend", choices=ATTENTION_BACKENDS, default="auto")
    p.add_argument("--out", type=Path, required=True, help="Output parquet.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    models = parse_model_args(args.model)
    names = [n for n, _ in models]
    if (args.learner is None) != (args.reference is None):
        raise SystemExit("--learner and --reference go together")
    if args.learner is not None:
        if len(models) != 2 or args.learner not in names or args.reference not in names or args.learner == args.reference:
            raise SystemExit("--learner/--reference need exactly two --model entries and must name them")
    elif len(models) == 2:
        raise SystemExit("Two models given: pass --learner and --reference so the sign of the reducible column is explicit")
    if (args.reference is None) != (args.reference_manifest is None):
        raise SystemExit("--reference and --reference-manifest go together")
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but torch.cuda.is_available() is False")

    manifest_path = args.manifest / "manifest.json" if args.manifest.is_dir() else args.manifest
    manifest = load_manifest(manifest_path)
    files = resolve_data_files(args.data_files)
    tok_groups = check_corpus(manifest, manifest_path, files, args.tokenizer_dir)
    tok_sha = compute_tokenizer_sha256(args.tokenizer_dir)
    main_sha = compute_file_sha256(manifest_path)
    ref_sha = None
    if args.reference_manifest is not None:
        ref_path = args.reference_manifest / "manifest.json" if args.reference_manifest.is_dir() else args.reference_manifest
        check_reference_manifest(load_manifest(ref_path), ref_path, main_sha, tok_groups, tok_sha)
        ref_sha = compute_file_sha256(ref_path)

    infos = [read_state_info(n, p) for n, p in models]
    check_provenance(
        infos, reference=args.reference, main_manifest_sha=main_sha, ref_manifest_sha=ref_sha, tokenizer_sha=tok_sha,
        allow_manifest_mismatch=args.allow_manifest_mismatch,
    )
    seq_len = resolve_seq_len(args.seq_len, infos, args.learner, args.allow_mixed_seq_len)
    if args.max_batch_tokens < seq_len:
        raise SystemExit("--max-batch-tokens must be >= the window length")

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir))
    groups = sample_train_row_groups(manifest, files, args.sample_row_groups, args.seed, exclude=tok_groups)
    print(f"Sampled {len(groups)} train row groups (seed {args.seed}); reading and tokenizing...", flush=True)
    seqs, meta = read_documents(files, groups, tokenizer, manifest.get("text_field", "text"), args.docs_limit)
    if not seqs:
        raise SystemExit("No documents to score.")
    print(f"{len(seqs):,} documents, {sum(len(s) for s in seqs):,} tokens; window {seq_len}", flush=True)

    columns, stats = score_documents(
        models, seqs, meta, pad_token_id=int(tokenizer.pad_token_id), vocab_size=len(tokenizer), device=args.device,
        dtype=dtype, seq_len=seq_len, max_batch_tokens=args.max_batch_tokens, attn_backend=args.attn_backend,
        learner=args.learner, reference=args.reference,
    )
    exposure_info: dict[str, Any] = {}
    if not args.no_exposure:
        shards_dir = args.shards_dir if args.shards_dir is not None else manifest_path.parent
        where = locate_in_main_stream(manifest, files, shards_dir, meta, seqs)
        columns["main_shard"], columns["main_shard_offset"], columns["main_stream_pos"] = (
            where["shard"].tolist(), where["offset"].tolist(), where["pos"].tolist(),
        )
        expected_sha = loader_shard_sha256(manifest)
        n_tok = np.array([m["n_tokens"] for m in meta], dtype=np.int64)
        for info in infos:
            if info["name"] == args.reference:
                continue
            if info["manifest_sha256"] != main_sha:
                res = {"seen": None, "fraction": None, "source": None,
                       "reason": "the state recorded a different manifest (--allow-manifest-mismatch): positions do not apply"}
            else:
                res = exposure(where["pos"], n_tok, info["loader_state"], info["tokens_seen"],
                               int(manifest["token_counts"]["train"]), expected_sha)
            nm = info["name"]
            columns[f"seen_by_{nm}"] = res["seen"].tolist() if res["seen"] is not None else [None] * len(meta)
            columns[f"seen_fraction_{nm}"] = res["fraction"].tolist() if res["fraction"] is not None else [None] * len(meta)
            exposure_info[nm] = {"source": res["source"], "reason": res["reason"]}
            if res["reason"]:
                print(f"WARNING: seen_by_{nm} is null: {res['reason']}", flush=True)
    read_groups = [list(g) for g in sorted({(int(m['file_index']), int(m['row_group'])) for m in meta})]
    provenance = build_provenance(
        models=[{k: v for k, v in i.items() if k != "loader_state"} for i in infos],
        learner=args.learner,
        reference=args.reference,
        manifest=str(manifest_path.resolve()),
        manifest_sha256=main_sha,
        reference_manifest_sha256=ref_sha,
        tokenizer_sha256=tok_sha,
        sample_seed=args.seed,
        sample_row_groups=read_groups,
        sampled_row_groups=[list(g) for g in groups],
        docs_limit=args.docs_limit,
        seq_len=seq_len,
        window_policy=WINDOW_POLICY,
        dtype=args.dtype,
        attn_backend=args.attn_backend,
        exposure=exposure_info,
        code_commit=_git_head_commit(),
    )
    write_parquet(args.out, columns, provenance)
    for name, st in stats.items():
        print(f"{name}: {st['tokens_per_s']:,.0f} tokens/s ({int(st['tokens']):,} tokens in {st['seconds']:.1f}s)", flush=True)
    print(f"Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
