"""Zero-shot downstream evaluation for Orrery models, scored only with the model's own log-likelihoods.

Tasks follow lm-evaluation-harness conventions and are scored by the supplied checkpoint:

* ``hellaswag``, ``arc_easy``, ``arc_challenge``, ``piqa``: multiple choice. For each choice the log-likelihood
  of the continuation (a leading space plus the choice text) given the context is computed. ``acc`` picks the
  largest summed log-likelihood, ``acc_norm`` the largest log-likelihood divided by the character count of the
  choice text without the leading space (lm-eval's ``len(choice)``; the delimiter is not counted).
* ``lambada_openai``: the final word of each passage is the target (leading space plus the word). ``acc`` is 1
  when greedy decoding reproduces every token of the target, ``perplexity`` is ``exp(-mean target log-likelihood)``
  over passages (the log-likelihood summed over the target's tokens per passage).

Requests use the checkpoint's BOS or file-document header. A request longer than the model window drops the
oldest context tokens after that header. If the continuation exceeds the space available alongside the header,
the scorer keeps its first targets and counts the clipping separately.

Inputs: a release directory (``OrreryForCausalLM.from_pretrained``, local files only) or a training state ``.pt``
(``orrery.checkpointing.load_state_file``, restricted unpickler), plus a tokenizer directory. For a state file the
architecture comes from ``--config-dir`` (a release directory), else from the complete ``model_config``
recorded in the state's ``extra.run_config`` (legacy ``architecture`` fallback); the strict state-dict load
rejects a wrong shape.

Deterministic: datasets are read in file order (``--limit N`` keeps the first N), no sampling, requests are
batched longest-first with a stable order, and the model runs in ``eval`` mode under ``torch.no_grad``.
Datasets are data only: parquet is read with pyarrow, the files are checked against the SHA-256 recorded in
``MANIFEST.json``, and nothing in them is executed.

Usage::

    CUDA_VISIBLE_DEVICES=-1 python orrery/eval_downstream.py --release OUT/orrery-tiny \\
        --tokenizer-dir data/tok32k_v1 --limit 200 --out eval.json
    python orrery/eval_downstream.py --state OUT/training_state.pt --tokenizer-dir data/tok32k_v1 \\
        --tasks hellaswag,piqa
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

if __package__ in (None, ""):  # run as a script: make `orrery` importable (also works under python -I)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

SCHEMA_VERSION = 1
# Eval datasets: $ORRERY_EVAL_DATA, else <repo>/data/evals.
DEFAULT_DATA_DIR = Path(os.environ.get("ORRERY_EVAL_DATA") or (Path(__file__).resolve().parent.parent / "data" / "evals"))
MC_TASKS = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
ALL_TASKS = MC_TASKS + ("lambada_openai",)
# Chance level of `acc` per task. LAMBADA has no meaningful chance level (open vocabulary).
CHANCE = {"hellaswag": 0.25, "arc_easy": 0.25, "arc_challenge": 0.25, "piqa": 0.5, "lambada_openai": 0.0}
# Dataset file relative to the data dir; the revision and sha256 are read from MANIFEST.json.
DATASET_FILES = {
    "hellaswag": "hellaswag/data/validation-00000-of-00001.parquet",
    "arc_easy": "arc_easy/ARC-Easy/test-00000-of-00001.parquet",
    "arc_challenge": "arc_challenge/ARC-Challenge/test-00000-of-00001.parquet",
    "piqa": "piqa/piqa_validation.parquet",
    "lambada_openai": "lambada_openai/en/test/en.parquet",
}


# --------------------------------------------------------------------------------------------------------------
# Scoring core
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Scored:
    """Result of one (context, continuation) request."""

    loglik: float
    greedy: bool  # every continuation token was the argmax at its position
    ctx_truncated: bool  # context tokens were dropped from the front to fit the window
    cont_clipped: bool  # the continuation alone exceeded the window and was clipped


class NonFiniteScoreError(RuntimeError):
    """A request's log-likelihood was NaN or infinite; every score derived from it would be meaningless."""


@dataclass(frozen=True)
class FileRequest:
    context: list[int]
    continuation: list[int]
    header_tokens: int  # context tokens covering the header, including any merge across the boundary


def build_request_ids(
    ctx: Sequence[int], cont: Sequence[int], bos_id: int | None, max_len: int, *, header_tokens: int = 0,
) -> tuple[list[int], list[int], bool, bool]:
    """Return ``(input_ids, cont_ids, ctx_truncated, cont_clipped)`` with the optional discrete opener.

    ``input_ids`` is the sequence minus its last token (the model input, at most ``max_len`` tokens); the targets
    of the continuation are ``cont_ids`` (possibly clipped) and are predicted by the last ``len(cont_ids)``
    positions of ``input_ids``.
    """
    if max_len < 2:
        raise ValueError(f"max_len must be >= 2, got {max_len}")
    if len(cont) == 0:
        raise ValueError("empty continuation")
    opener = [] if bos_id is None else [bos_id]
    if not opener and len(ctx) == 0:
        raise ValueError("empty context without a discrete document opener")
    min_context = max(header_tokens, int(not opener))
    target_budget = max_len + 1 - len(opener) - min_context
    if target_budget < 1:
        raise ValueError(f"max_len={max_len} cannot fit the {len(opener) + min_context}-token file header and score a target")
    clipped = len(cont) > target_budget
    cont = list(cont[:target_budget])
    budget = max_len + 1 - len(cont) - len(opener)
    ctx = list(ctx)
    truncated = len(ctx) > budget
    if truncated:
        tail = budget - header_tokens
        ctx = ctx[:header_tokens] + (ctx[-tail:] if tail > 0 else [])
    seq = [*opener, *ctx, *cont]
    return seq[:-1], cont, truncated, clipped


class Scorer:
    """Batched log-likelihood scoring of continuations with a causal LM.

    ``model(input_ids=LongTensor[B, T])`` must return an object with ``.logits`` of shape ``[B, T, V]``. Batches
    are right-padded with ``pad_id``; a causal model's earlier positions do not see the padding, so no attention
    mask is passed. Not thread-safe; one instance per model.
    """

    def __init__(
        self,
        model: Callable[..., Any],
        bos_id: int | None,
        pad_id: int,
        max_len: int,
        device: torch.device | str = "cpu",
        batch_size: int = 16,
        max_batch_tokens: int = 4096,
    ) -> None:
        self.model = model
        self.bos_id = int(bos_id) if bos_id is not None else None
        self.pad_id = int(pad_id)
        self.max_len = int(max_len)
        self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        self.max_batch_tokens = max(1, int(max_batch_tokens))

    @torch.no_grad()
    def score(self, requests: Sequence[tuple[Sequence[int], Sequence[int]] | FileRequest]) -> list[Scored]:
        prepared = []
        for request in requests:
            if isinstance(request, FileRequest):
                prepared.append(build_request_ids(
                    request.context, request.continuation, self.bos_id, self.max_len,
                    header_tokens=request.header_tokens,
                ))
            else:
                prepared.append(build_request_ids(*request, self.bos_id, self.max_len))
        order = sorted(range(len(prepared)), key=lambda i: (-len(prepared[i][0]), i))  # longest first, stable
        results: list[Scored | None] = [None] * len(prepared)
        pos = 0
        while pos < len(order):
            longest = len(prepared[order[pos]][0])
            take = max(1, min(self.batch_size, self.max_batch_tokens // max(1, longest)))
            idx = order[pos : pos + take]
            pos += take
            width = longest
            batch = torch.full((len(idx), width), self.pad_id, dtype=torch.long)
            for row, i in enumerate(idx):
                ids = prepared[i][0]
                batch[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            logits = self.model(input_ids=batch.to(self.device)).logits
            for row, i in enumerate(idx):
                ids, cont, trunc, clip = prepared[i]
                start = len(ids) - len(cont)
                logp = F.log_softmax(logits[row, start : len(ids)].float(), dim=-1)
                tgt = torch.tensor(cont, dtype=torch.long, device=logp.device)
                ll = logp.gather(-1, tgt.unsqueeze(-1)).sum().item()
                if not math.isfinite(ll):
                    # NaN would otherwise tie every comparison and silently pick choice 0 (chance-level acc).
                    raise NonFiniteScoreError(
                        f"non-finite log-likelihood ({ll}) for request {i}: the checkpoint diverged or "
                        f"--dtype {logits.dtype} overflowed; refusing to report scores"
                    )
                greedy = bool((logp.argmax(-1) == tgt).all().item())
                results[i] = Scored(float(ll), greedy, trunc, clip)
        if any(r is None for r in results):
            raise RuntimeError("internal error: a request was not scored")
        return results  # type: ignore[return-value]


# --------------------------------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MCDoc:
    context: str
    choices: tuple[str, ...]
    gold: int


@dataclass(frozen=True)
class LambadaDoc:
    context: str
    target: str  # the last word, without the leading space


def hellaswag_preprocess(text: str) -> str:
    """lm-eval's HellaSwag text cleanup: drop ``[...]`` markers, turn `` [title]`` into a sentence break."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag_doc(row: dict[str, Any]) -> MCDoc:
    ctx = row["ctx_a"] + " " + row["ctx_b"].capitalize()
    query = hellaswag_preprocess(row["activity_label"] + ": " + ctx)
    return MCDoc(query, tuple(hellaswag_preprocess(e) for e in row["endings"]), int(row["label"]))


def arc_doc(row: dict[str, Any]) -> MCDoc | None:
    labels = [str(x) for x in row["choices"]["label"]]
    key = str(row["answerKey"])
    if key not in labels:
        return None
    texts = tuple(str(x) for x in row["choices"]["text"])
    return MCDoc("Question: " + row["question"] + "\nAnswer:", texts, labels.index(key))


def piqa_doc(row: dict[str, Any]) -> MCDoc:
    return MCDoc("Question: " + row["goal"] + "\nAnswer:", (row["sol1"], row["sol2"]), int(row["label"]))


def lambada_doc(row: dict[str, Any]) -> LambadaDoc:
    ctx, _, target = row["text"].rpartition(" ")
    return LambadaDoc(ctx, target)


def read_parquet_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.ParquetFile(str(path)).read()
    if limit is not None:
        table = table.slice(0, limit)
    return table.to_pylist()


def load_task_docs(task: str, path: Path, limit: int | None) -> list[Any]:
    # ARC rows may be skipped (answer key not among the labels), so over-read before limiting.
    rows = read_parquet_rows(path, None if task.startswith("arc_") else limit)
    if task == "hellaswag":
        docs: list[Any] = [hellaswag_doc(r) for r in rows]
    elif task in ("arc_easy", "arc_challenge"):
        docs = [d for d in (arc_doc(r) for r in rows) if d is not None]
    elif task == "piqa":
        docs = [piqa_doc(r) for r in rows]
    elif task == "lambada_openai":
        docs = [lambada_doc(r) for r in rows]
    else:
        raise ValueError(f"unknown task {task!r}")
    return docs[:limit] if limit is not None else docs


EncodeFn = Callable[[str], list[int]]


class FilePairEncoder:
    def __init__(self, tokenizer: Any, doc_start: tuple[int | None, str], path: str) -> None:
        from tokenizers import Tokenizer
        from orrery.document_prompts import document_prompt_body

        self.header = document_prompt_body("", doc_start, path=path)
        # Keep the literal-token setting private to this scorer and retain the backend's source offsets.
        self.backend = Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
        self.backend.encode_special_tokens = True
        self.backend.no_padding()
        self.backend.no_truncation()

    def encode_pair(self, context: str, continuation: str) -> FileRequest:
        encoding = self.backend.encode(self.header + context + continuation, add_special_tokens=False)
        header_end = len(self.header)
        context_end = header_end + len(context)
        offsets = encoding.offsets
        header_tokens = sum(start < header_end for start, _ in offsets)
        context_tokens = sum(end <= context_end for _, end in offsets)
        if context_tokens < header_tokens:
            raise ValueError("a continuation token overlaps the mandatory file header")
        return FileRequest(encoding.ids[:context_tokens], encoding.ids[context_tokens:], header_tokens)


def encode_pair(
    encode: EncodeFn | FilePairEncoder, context: str, continuation: str, ctx_ids: list[int] | None = None,
) -> tuple[list[int], list[int]] | FileRequest:
    """Move trailing context whitespace to the targets before finding the token boundary."""
    stripped = context.rstrip()
    if len(stripped) != len(context):
        context, continuation = stripped, context[len(stripped) :] + continuation
        ctx_ids = None
    if isinstance(encode, FilePairEncoder):
        return encode.encode_pair(context, continuation)
    # Preserve the lm-eval split used by earlier BOS checkpoints.
    if ctx_ids is None:
        ctx_ids = encode(context)
    whole = encode(context + continuation)
    return list(ctx_ids), whole[len(ctx_ids) :]


def _stderr(p: float, n: int) -> float:
    return math.sqrt(p * (1.0 - p) / (n - 1)) if n > 1 else 0.0


def run_multiple_choice(task: str, docs: Sequence[MCDoc], encode: EncodeFn | FilePairEncoder, scorer: Scorer) -> dict[str, Any]:
    requests: list[tuple[list[int], list[int]] | FileRequest] = []
    spans: list[tuple[int, int]] = []
    char_lens: list[int] = []
    for doc in docs:
        ctx_ids = None
        if not isinstance(encode, FilePairEncoder) and doc.context == doc.context.rstrip():
            ctx_ids = encode(doc.context)
        start = len(requests)
        for choice in doc.choices:
            requests.append(encode_pair(encode, doc.context, " " + choice, ctx_ids))
            char_lens.append(max(1, len(choice)))  # characters, no delimiter (lm-eval)
        spans.append((start, len(requests)))
    scored = scorer.score(requests)
    correct = correct_norm = 0
    for doc, (a, b) in zip(docs, spans):
        lls = [scored[i].loglik for i in range(a, b)]
        norm = [scored[i].loglik / char_lens[i] for i in range(a, b)]
        correct += int(max(range(len(lls)), key=lls.__getitem__) == doc.gold)  # first maximum wins on ties
        correct_norm += int(max(range(len(norm)), key=norm.__getitem__) == doc.gold)
    n = len(docs)
    acc, acc_norm = (correct / n, correct_norm / n) if n else (float("nan"), float("nan"))
    return {
        "n": n,
        "acc": acc,
        "acc_stderr": _stderr(acc, n) if n else float("nan"),
        "acc_norm": acc_norm,
        "acc_norm_stderr": _stderr(acc_norm, n) if n else float("nan"),
        "chance_acc": CHANCE[task],
        "requests": len(requests),
        "truncated_requests": sum(s.ctx_truncated for s in scored),
        "clipped_continuations": sum(s.cont_clipped for s in scored),
    }


def run_lambada(task: str, docs: Sequence[LambadaDoc], encode: EncodeFn | FilePairEncoder, scorer: Scorer) -> dict[str, Any]:
    requests = [encode_pair(encode, d.context, " " + d.target) for d in docs]
    scored = scorer.score(requests)
    n = len(docs)
    hits = sum(s.greedy for s in scored)
    mean_ll = sum(s.loglik for s in scored) / n if n else float("nan")
    acc = hits / n if n else float("nan")
    return {
        "n": n,
        "acc": acc,
        "acc_stderr": _stderr(acc, n) if n else float("nan"),
        "perplexity": math.exp(-mean_ll) if n else float("nan"),
        "mean_target_loglik": mean_ll,
        "chance_acc": CHANCE[task],
        "requests": len(requests),
        "truncated_requests": sum(s.ctx_truncated for s in scored),
        "clipped_continuations": sum(s.cont_clipped for s in scored),
    }


def run_task(task: str, docs: Sequence[Any], encode: EncodeFn | FilePairEncoder, scorer: Scorer) -> dict[str, Any]:
    if task == "lambada_openai":
        return run_lambada(task, docs, encode, scorer)
    return run_multiple_choice(task, docs, encode, scorer)


# --------------------------------------------------------------------------------------------------------------
# Datasets, models, output
# --------------------------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_datasets(data_dir: Path, tasks: Sequence[str]) -> tuple[dict[str, Path], dict[str, Any]]:
    """Map each requested task to its verified parquet file, and collect revision info for the output.

    A file whose SHA-256 differs from ``MANIFEST.json`` raises; a task whose file is absent is omitted.
    """
    manifest_path = data_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found: set ORRERY_EVAL_DATA or pass --data-dir to the folder holding MANIFEST.json"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths: dict[str, Path] = {}
    info: dict[str, Any] = {}
    for task in tasks:
        path = data_dir / DATASET_FILES[task]
        entry = manifest.get(task)
        if not path.is_file() or entry is None:
            continue
        rel = path.relative_to(data_dir / task).as_posix()
        recorded = {f["file"]: f["sha256"] for f in entry["files"]}
        if recorded.get(rel) != sha256_file(path):
            raise ValueError(f"{path}: sha256 does not match MANIFEST.json for {task}")
        paths[task] = path
        info[task] = {"repo": entry["repo"], "revision": entry["revision"], "file": rel, "sha256": recorded[rel]}
    return paths, info


def load_tokenizer(tokenizer_dir: Path) -> Any:
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)


class TokenizerMismatchError(ValueError):
    """The tokenizer supplied for scoring is not the one the checkpoint was trained with."""


def bind_tokenizer(identity: dict[str, Any], tokenizer: Any, tokenizer_dir: Path, *, allow_mismatch: bool = False) -> None:
    """Compare the checkpoint's recorded tokenizer hash with the tokenizer that will encode the requests.

    A training state records ``tokenizer_sha256`` (SHA-256 of ``tokenizer.json``, ``compute_tokenizer_sha256``; the
    post-training scripts hash the backend's JSON string instead, so either digest is accepted). A release records
    none, so the ``tokenizer.json`` saved beside its weights is the reference. Writes ``tokenizer_json_sha256``,
    ``tokenizer_expected_sha256``, ``tokenizer_expected_source`` and ``tokenizer_match`` (None when the checkpoint
    offers nothing to compare) into ``identity``; a mismatch raises unless ``allow_mismatch``.
    """
    tok_json = tokenizer_dir / "tokenizer.json"
    file_sha = sha256_file(tok_json) if tok_json.is_file() else None
    candidates = {file_sha} if file_sha is not None else set()
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        candidates.add(hashlib.sha256(backend.to_str().encode("utf8")).hexdigest())
    identity["tokenizer_json_sha256"] = file_sha
    expected, source = identity.get("tokenizer_sha256"), "checkpoint tokenizer_sha256"
    accepted = {expected} if expected else set()
    if not expected and identity.get("kind") == "release":
        release_tok = Path(str(identity.get("path"))) / "tokenizer.json"
        if release_tok.is_file():
            from tokenizers import Tokenizer

            expected, source = sha256_file(release_tok), "release tokenizer.json"
            # save_pretrained may re-serialise the file, so also accept the same tokenizer by its canonical JSON.
            accepted = {expected, hashlib.sha256(Tokenizer.from_file(str(release_tok)).to_str().encode("utf8")).hexdigest()}
    if not expected:
        identity.update(tokenizer_expected_sha256=None, tokenizer_expected_source=None, tokenizer_match=None)
        return
    if backend is None and tok_json.is_file():
        from tokenizers import Tokenizer

        candidates.add(hashlib.sha256(Tokenizer.from_file(str(tok_json)).to_str().encode("utf8")).hexdigest())
    match = bool(accepted & candidates)
    identity.update(tokenizer_expected_sha256=expected, tokenizer_expected_source=source, tokenizer_match=match)
    if not match and not allow_mismatch:
        raise TokenizerMismatchError(
            f"tokenizer mismatch: {source} is {expected} but {tokenizer_dir} hashes to "
            f"{file_sha or sorted(candidates)}; pass --allow-tokenizer-mismatch to score anyway"
        )


def make_encoder(tokenizer: Any, doc_start: tuple[int | None, str], path: str) -> EncodeFn | FilePairEncoder:
    """Encode text as data: no special tokens added and none recognised in the text (as in training)."""
    from orrery.document_prompts import encode_literal_batch

    if doc_start[1].startswith("file_sep"):
        return FilePairEncoder(tokenizer, doc_start, path)
    return lambda text: encode_literal_batch(tokenizer, [text])[0]


def load_model(release: Path | None, state: Path | None, config_dir: Path | None) -> tuple[Any, dict[str, Any]]:
    """Load the model on CPU in eval mode and describe it. Exactly one of ``release`` / ``state``."""
    from orrery.checkpointing import load_clean_model_state_dict, load_state_file
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    if (release is None) == (state is None):
        raise ValueError("give exactly one of --release / --state")
    if release is not None:
        model = OrreryForCausalLM.from_pretrained(str(release), local_files_only=True, use_safetensors=True)
        identity: dict[str, Any] = {"kind": "release", "path": str(release), "step": None, "tokens": None}
        metrics = release / "training_metrics.json"
        if metrics.is_file():
            from orrery.document_prompts import metrics_document_start

            m = json.loads(metrics.read_text(encoding="utf-8"))
            if getattr(model.config, "document_start", None) is None:
                if (record := metrics_document_start(m)) is not None:
                    identity["document_start"] = record
            identity["step"] = m.get("steps_completed", m.get("step"))
            identity["tokens"] = m.get("tokens_seen")
    else:
        assert state is not None
        # Memory-map the state so the optimizer-bearing payload is paged in only where read (the
        # weights), not copied into host RAM next to the freshly built model.
        try:
            payload = load_state_file(state, mmap=True)
        except RuntimeError:  # legacy (non-zipfile) state files cannot be memory-mapped
            payload = load_state_file(state)
        run_config = (payload.get("extra") or {}).get("run_config") or {}
        current = run_config.get("model_config")
        recorded_complete = isinstance(current, dict) and bool(current) and current.get("__recorded__") is not False
        config_differs: list[str] = []
        if config_dir is not None:
            config = OrreryConfig.from_pretrained(str(config_dir), local_files_only=True)
            config_source = str(config_dir)
            if recorded_complete:
                # The explicit override stays allowed, but fields that do not change parameter shapes (rope,
                # recursion count, ...) must not differ from training unnoticed.
                missing = object()
                config_differs = sorted(
                    k for k, v in current.items()
                    if k != "__recorded__" and getattr(config, k, missing) != v
                )
        else:
            if recorded_complete:
                arch = current
                config_source = "state extra.run_config.model_config"
            else:
                arch = run_config.get("architecture")
                config_source = "state extra.run_config.architecture"
            if not isinstance(arch, dict) or not arch or arch.get("__recorded__") is False:
                raise ValueError(f"{state} records no architecture; pass --config-dir (a release directory)")
            config = OrreryConfig(**arch)
        model = OrreryForCausalLM(config)
        load_clean_model_state_dict(model, payload["model_state_dict"], strict=True)
        identity = {
            "kind": "state",
            "path": str(state),
            "step": int(payload["step"]),
            "tokens": int(payload["tokens_seen"]),
            "config_source": config_source,
            # False: the legacy architecture dict (or a different release) supplied the config, so
            # non-shape fields may have taken defaults instead of the trained values.
            "config_complete": bool(recorded_complete and config_dir is None),
            "tokenizer_sha256": payload.get("tokenizer_sha256"),
        }
        if config_differs:
            identity["config_dir_differs_from_recorded"] = config_differs
        if not identity["config_complete"]:
            warnings.warn(
                f"{state}: config from {config_source} is not the state's full recorded model_config"
                + (f"; fields differing from the recorded config: {config_differs}" if config_differs else ""),
                stacklevel=2,
            )
        if (doc_start := (payload.get("extra") or {}).get("document_start")) is not None:
            identity["document_start"] = doc_start
        else:
            from orrery.document_prompts import shuffled_document_id
            if (start_id := shuffled_document_id(payload)) is not None:
                identity["shuffled_start_id"] = start_id
        del payload  # drop the (mapped) training state before the model is cast and moved
    model.eval()
    return model, identity


def git_revision() -> str | None:
    """``git rev-parse HEAD`` of the repository holding this module (``-dirty`` appended when the module's folder has
    uncommitted changes), or None when git or the repo is unavailable."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rev = out.stdout.strip()
    if not rev:
        return None
    try:
        dirty = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "status", "--porcelain", "--", "."],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return rev
    return rev + ("-dirty" if dirty else "")


def format_table(result: dict[str, Any]) -> str:
    rows = [("task", "n", "acc", "acc_norm", "ppl", "chance", "trunc")]
    for task, r in result["tasks"].items():
        rows.append(
            (
                task,
                str(r["n"]),
                f"{r['acc']:.4f}",
                f"{r['acc_norm']:.4f}" if "acc_norm" in r else "-",
                f"{r['perplexity']:.2f}" if "perplexity" in r else "-",
                f"{r['chance_acc']:.2f}" if r["chance_acc"] else "~0",
                str(r["truncated_requests"]),
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(row, widths))) for row in rows)


def evaluate(
    model: Any,
    identity: dict[str, Any],
    tokenizer: Any,
    tasks: Sequence[str],
    data_dir: Path,
    *,
    limit: int | None = None,
    batch_size: int = 16,
    max_batch_tokens: int = 4096,
    max_seq_len: int | None = None,
    device: str = "cpu",
    dtype: str = "float32",
    encode: EncodeFn | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paths, dataset_info = resolve_datasets(data_dir, tasks)
    missing = [t for t in tasks if t not in paths]
    if missing:
        raise FileNotFoundError(f"no dataset files for {missing} under {data_dir} (see MANIFEST.json)")
    dev = torch.device(device)
    from orrery.document_prompts import resolve_checkpoint_doc_start, resolve_doc_start
    from orrery.train_lm import place_model_on_device

    # Cast in place before device movement, then use the current trainer's
    # placement contract so a CPU Engram table never takes a GPU round-trip.
    model.to(dtype={"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype])
    place_model_on_device(model, dev, "cpu" if getattr(model.config, "use_engram", False) else "off")
    window = int(max_seq_len or model.config.max_position_embeddings)
    doc_start = resolve_checkpoint_doc_start(
        tokenizer, model.config, manifest=manifest, recorded=identity.get("document_start"),
        shuffled_start_id=identity.get("shuffled_start_id"),
    ) or resolve_doc_start({}, tokenizer)
    start_id, start_kind = doc_start
    if start_kind == "none":
        raise ValueError("tokenizer has no <bos> token")
    file_format = start_kind.startswith("file_sep")
    if file_format and encode is not None:
        raise ValueError("file-format scoring requires the tokenizer's joint encoding offsets")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = start_id if start_id is not None else tokenizer.eos_token_id
    scorer = Scorer(model, start_id, pad_id if pad_id is not None else 0, window, dev, batch_size, max_batch_tokens)
    out_tasks = {
        t: run_task(t, load_task_docs(t, paths[t], limit), encode or make_encoder(tokenizer, doc_start, f"{t}.txt"), scorer)
        for t in tasks
    }
    result = {
        "schema_version": SCHEMA_VERSION,
        "model": identity,
        "eval": {
            "limit": limit,
            "max_seq_len": window,
            "device": str(dev),
            "dtype": dtype,
            "batch_size": batch_size,
            "max_batch_tokens": max_batch_tokens,
            "bos_prepended": start_kind == "bos",
            "truncation_keeps_bos": start_kind == "bos",
            "truncation_keeps_file_header": file_format,
            "doc_start_id": start_id,
            "doc_start_kind": start_kind,
            "acc_norm_rule": "chars_no_delimiter (lm-eval)",
            "num_recursions": getattr(model.config, "num_recursions", None),
            "harness_git_revision": git_revision(),
        },
        "datasets": dataset_info,
        "tasks": out_tasks,
    }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Zero-shot downstream evaluation of an Orrery model.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--release", type=Path, help="HF-style release directory (local files only)")
    src.add_argument("--state", type=Path, help="training state .pt (restricted loader)")
    p.add_argument("--config-dir", type=Path, help="release directory whose config.json to use with --state")
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--allow-tokenizer-mismatch", action="store_true",
                   help="score even when --tokenizer-dir differs from the checkpoint's recorded tokenizer (recorded in the result)")
    p.add_argument("--data-manifest", type=Path, help="Training document format for downstream prompts")
    p.add_argument("--tasks", default=",".join(ALL_TASKS), help=f"comma list of {', '.join(ALL_TASKS)}")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help=f"folder with MANIFEST.json and the datasets (default: $ORRERY_EVAL_DATA or {DEFAULT_DATA_DIR})")
    p.add_argument("--limit", type=int, default=None, help="first N documents per task")
    p.add_argument("--batch-size", type=int, default=None, help="requests per forward (default 64 on cuda, 16 on cpu); --max-batch-tokens also caps it")
    p.add_argument("--max-batch-tokens", type=int, default=4096, help="cap on padded tokens per forward batch")
    p.add_argument("--max-seq-len", type=int, default=None, help="window (default: config max_position_embeddings)")
    p.add_argument("--device", default="auto", help="auto (cuda if available), cpu or cuda")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--out", type=Path, default=None, help="write the result JSON here")
    args = p.parse_args(argv)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    bad = [t for t in tasks if t not in ALL_TASKS]
    if bad:
        p.error(f"unknown task(s) {bad}")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    if not (args.data_dir / "MANIFEST.json").is_file():
        p.error(f"no MANIFEST.json under {args.data_dir}: set ORRERY_EVAL_DATA or pass --data-dir")
    batch_size = args.batch_size if args.batch_size is not None else (64 if device == "cuda" else 16)
    model, identity = load_model(args.release, args.state, args.config_dir)
    tokenizer = load_tokenizer(args.tokenizer_dir)
    identity["tokenizer_dir"] = str(args.tokenizer_dir)
    try:
        bind_tokenizer(identity, tokenizer, args.tokenizer_dir, allow_mismatch=args.allow_tokenizer_mismatch)
    except TokenizerMismatchError as exc:
        p.error(str(exc))
    manifest = json.loads(args.data_manifest.read_text(encoding="utf-8")) if args.data_manifest is not None else None
    result = evaluate(
        model, identity, tokenizer, tasks, args.data_dir,
        limit=args.limit, batch_size=batch_size, max_batch_tokens=args.max_batch_tokens,
        max_seq_len=args.max_seq_len, device=device, dtype=args.dtype,
        manifest=manifest,
    )
    print(format_table(result))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
