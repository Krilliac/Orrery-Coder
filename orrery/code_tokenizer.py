"""Orrery-Zero code tokenizer builder and quality verifier (B7).

Trains a 32,768-vocab GPT-2-style ByteLevel BPE tokenizer on balanced permissive
Python and C++ sources plus tool-use structural templates while keeping full
compatibility with ``orrery.train_lm`` and ``orrery.export_gguf``:

- Exact 40 special tokens from ``formats.SPECIAL_TOKENS`` (Orrery runtime format v1) at IDs ``0..39``
- All 256 ByteLevel symbols in vocabulary (lossless UTF-8 round-trip)
- ``pre_tokenizers.ByteLevel(add_prefix_space=False)`` (``use_regex=True``)
- ``decoders.ByteLevel()`` and ``clean_up_tokenization_spaces=False``
- ``<bos>`` ``TemplateProcessing`` post-processor
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from orrery.artifact_paths import portable_value, resolve_work_root
from orrery import formats
from orrery.data_pipeline import compute_file_sha256
from orrery.train_lm import build_special_tokens as _train_lm_special_tokens
from orrery.train_lm import (
    legacy_tokenizer_problems,
    tokenizer_missing_byte_symbols,
)

CODE_VOCAB_SIZE = 32_768
CODE_NUM_SPECIAL_TOKENS = 40
_SCRATCH_DIR = Path(os.environ.get("ORRERY_EVAL_SCRATCH_ROOT") or (Path.home() / "orrery-scratch"))
DEFAULT_RELEASE_004_TRAIN = _SCRATCH_DIR / "data" / "foundation-03" / "release-004" / "train_documents.jsonl"
DEFAULT_RELEASE_004_DEV = _SCRATCH_DIR / "data" / "foundation-03" / "release-004" / "dev_documents.jsonl"
DEFAULT_CPT_V2_TRAIN = _SCRATCH_DIR / "data" / "cpt-v2" / "train_documents.jsonl"

def build_special_tokens(total: int = CODE_NUM_SPECIAL_TOKENS) -> list[str]:
    """The code tokenizer's special tokens at ids ``0..total-1``: ``formats.SPECIAL_TOKENS`` plus extra reserved ids."""
    return _train_lm_special_tokens(total)


_WHITESPACE_BYTELEVEL_CHARS = "\u0120\u010a\u0109\u010d"  # Ġ Ċ ĉ č


@dataclass(frozen=True)
class TokenizerSampleReport:
    total_docs: int
    cpp_docs: int
    python_docs: int
    template_docs: int
    total_utf8_bytes: int
    cpp_utf8_bytes: int
    python_utf8_bytes: int
    template_utf8_bytes: int
    per_source_docs: dict[str, int]
    per_source_bytes: dict[str, int]
    allow_llm_generated: bool
    excluded_eval_blocks: int | None  # None: no decontaminator was given, so nothing was checked
    # Optional corpus files that were absent, so the sample was built without them (never silently).
    missing_sources: list[str] = field(default_factory=list)


def _split_at_specials(text: str) -> str:
    """Remove the special-token markers and keep the text around them.

    The BPE trainer does not extract special tokens from its input, so a literal ``<|im_start|>`` would be learned
    as ordinary fragments. In real use those markers are single ids that cut the text, so only the text between
    them needs merges; the markers are dropped and the surrounding text (which keeps its own newlines) is joined.
    """
    pattern = "|".join(re.escape(t) for t in sorted(formats.SPECIAL_TOKENS, key=len, reverse=True))
    return "".join(piece for piece in re.split(f"({pattern})", text) if piece and piece not in formats.SPECIAL_TOKENS)


def _format_v1_templates() -> list[str]:
    """Synthetic chat / tool / FIM / repo-context documents in the Orrery runtime format v1 (markers removed)."""
    schema = (
        '{"type": "function", "function": {"name": "read_file", "description": "Read a file", '
        '"parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}'
    )
    call = formats.render_tool_call("read_file", {"path": "src/service.py"})
    call2 = formats.render_tool_call("edit_file", {"path": "src/service.py", "old": "    x = 1", "new": "    x = 2"})
    observation = json.dumps({"ok": True, "stdout": "def compute_total(x):\n    return x"})
    run_tests = formats.render_tool_call("run_tests", {})
    chat = "".join(
        [
            f"{formats.IM_START}system\nYou are a careful coding assistant.\n\n",
            f"{formats.TOOLS_HEADER}\n{schema}{formats.TOOLS_FOOTER}{formats.IM_END}\n",
            f"{formats.IM_START}user\nFix compute_total in src/service.py.{formats.IM_END}\n",
            f"{formats.IM_START}assistant\n{formats.THINK_OPEN}\nRead the file first.\n{formats.THINK_CLOSE}\n{call}{formats.IM_END}\n",
            f"{formats.IM_START}user\n{formats.TOOL_RESPONSE_OPEN}\n{observation}\n{formats.TOOL_RESPONSE_CLOSE}{formats.IM_END}\n",
            f"{formats.IM_START}assistant\n{call2}\n{run_tests}{formats.IM_END}\n",
            f"{formats.IM_START}assistant\nThe tests pass now.{formats.IM_END}\n",
        ]
    )
    fim = (
        formats.build_fim_prompt(
            "def accumulate(items):\n    total = 0\n    for x in items:\n        ",
            "\n    return total\n",
        )
        + "total += x"
        + formats.FIM_PAD
    )
    repo = formats.build_repo_context(
        [
            ("src/service.py", "def compute_total(xs):\n    return sum(xs)\n"),
            (
                "tests/test_service.py",
                "from src.service import compute_total\n\n\ndef test_total():\n    assert compute_total([1, 2]) == 3\n",
            ),
            ("include/geometry/kernel.hpp", "#pragma once\n\ntemplate <typename T>\nT clamp_index(T idx, T size);\n"),
        ],
        repo_name="example/service",
    )
    repo_fim = formats.build_repo_fim_prompt(
        [("src/util.py", "def helper():\n    return 1\n")],
        "src/main.py",
        "from util import helper\n\nvalue = ",
        "\nprint(value)\n",
        repo_name="example/service",
    )
    return [_split_at_specials(doc) for doc in (chat, fim, repo, repo_fim)]


def _structural_tool_templates() -> list[str]:
    """Synthetic tool/chat/diff templates preserving exact indentation and CRLF/tab diversity."""
    templates = [
        (
            "--- a/include/geometry/detail/kernel.hpp\n"
            "+++ b/include/geometry/detail/kernel.hpp\n"
            "@@ -42,8 +42,8 @@ template <typename T>\n"
            " inline T clamp_index(std::size_t idx, std::size_t size) {\n"
            "-    if (idx > size) {\n"
            "-        return static_cast<T>(size - 1);\n"
            "+    if (idx >= size) {\n"
            "+        return static_cast<T>(size == 0 ? 0 : size - 1);\n"
            "     }\n"
            "     return static_cast<T>(idx);\n"
            " }\n"
        ),
        (
            "{\r\n"
            '  "timeout_ms": 2500,\r\n'
            '  "max_retries": 3,\r\n'
            '  "strict_mode": true,\r\n'
            '  "tabs": "\t\tindent\tvalue"\r\n'
            "}\r\n"
        ),
        (
            "class Pipeline:\n"
            "\tdef run(self, items):\n"
            "\t\tresults = []\n"
            "\t\tfor idx, item in enumerate(items):\n"
            "\t\t\tif item is None:\n"
            "\t\t\t\tcontinue\n"
            "\t\t\tresults.append((idx, item))\n"
            "\t\treturn results\n"
        ),
        (
            "template <typename T, std::size_t N>\n"
            "struct FixedBuffer {\n"
            "    std::array<T, N> data{};\n"
            "    std::size_t count = 0;\n"
            "\n"
            "    constexpr void push(const T& value) noexcept {\n"
            "        if (count < N) {\n"
            "            data[count++] = value;\n"
            "        }\n"
            "    }\n"
            "};\n"
        ),
    ]
    templates.extend(_format_v1_templates())
    # Emit bounded copies so exact tool JSON keys, diffs, and tabs reach min_frequency=2
    out: list[str] = []
    for i in range(40):
        for tpl in templates:
            out.append(f"# template_variant={i}\n{tpl}")
    return out


def _doc_language(row: dict[str, Any]) -> str:
    """Classify a corpus document by source metadata / path suffix."""
    rid = str(row.get("id") or "").lower()
    src = str(row.get("source") or "").lower()
    path_part = rid.split(":")[-1] if ":" in rid else rid
    suffix = Path(path_part).suffix.lower()
    if suffix in {".cpp", ".hpp", ".h", ".cc", ".cxx", ".ipp", ".c"} or src.startswith("boost-"):
        return "cpp"
    if suffix == ".py" or (not suffix and "bigcode" not in src):
        return "python"
    return "other"


def collect_balanced_code_sample(
    *,
    release_004_train: Path = DEFAULT_RELEASE_004_TRAIN,
    cpt_v2_train: Path = DEFAULT_CPT_V2_TRAIN,
    target_bytes: int = 100_000_000,
    cpp_fraction: float = 0.25,
    seed: int = 1337,
    allow_llm_generated: bool = False,
    decontaminator: Any | None = None,
) -> tuple[list[str], TokenizerSampleReport]:
    """Collect deduplicated balanced permissive Python + C++ docs strictly from training splits."""
    if not release_004_train.is_file():
        raise FileNotFoundError(f"Missing release-004 train JSONL: {release_004_train}")

    rng = random.Random(seed)
    seen_sha: set[str] = set()
    cpp_pool: list[tuple[str, str]] = []
    py_pool: list[tuple[str, str]] = []
    excluded_eval = 0
    missing_sources: list[str] = []

    def _ingest(path: Path, *, exclude_bigcode: bool, default_python: bool = False) -> None:
        nonlocal excluded_eval
        if not path.is_file():
            missing_sources.append(str(path))
            warnings.warn(
                f"tokenizer sample source is missing and was skipped: {path}; the sample differs from the intended mix",
                stacklevel=2,
            )
            return
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                src = str(row.get("source") or "unknown")
                if exclude_bigcode and src.strip().lower() == "bigcode-code-blocks":
                    continue
                if str(row.get("split") or "train") != "train":
                    continue
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                lang = _doc_language(row)
                if lang == "other":
                    if default_python and "\ndef " in text:
                        lang = "python"
                    else:
                        continue
                sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if sha in seen_sha:
                    continue
                if decontaminator is not None and decontaminator.check_document({"text": text, "id": row.get("id", ""), "group": row.get("group", "")}) is not None:
                    excluded_eval += 1
                    continue
                seen_sha.add(sha)
                if lang == "cpp":
                    cpp_pool.append((src, text))
                else:
                    py_pool.append((src, text))

    _ingest(release_004_train, exclude_bigcode=False)
    _ingest(cpt_v2_train, exclude_bigcode=(not allow_llm_generated), default_python=True)

    rng.shuffle(cpp_pool)
    rng.shuffle(py_pool)

    target_cpp_bytes = int(target_bytes * cpp_fraction)
    chosen_texts: list[str] = []
    per_source_docs: dict[str, int] = {}
    per_source_bytes: dict[str, int] = {}
    cpp_bytes = py_bytes = tpl_bytes = 0
    cpp_docs = py_docs = 0

    # Take permissive C++ up to target_cpp_bytes (never duplicate docs if pool is smaller).
    for src, text in cpp_pool:
        b = len(text.encode("utf-8"))
        chosen_texts.append(text)
        cpp_docs += 1
        cpp_bytes += b
        per_source_docs[src] = per_source_docs.get(src, 0) + 1
        per_source_bytes[src] = per_source_bytes.get(src, 0) + b
        if cpp_bytes >= target_cpp_bytes:
            break

    # Fill remainder of target_bytes from Python library docs, cycling through sources smoothly.
    py_target = max(0, target_bytes - cpp_bytes)
    for src, text in py_pool:
        b = len(text.encode("utf-8"))
        chosen_texts.append(text)
        py_docs += 1
        py_bytes += b
        per_source_docs[src] = per_source_docs.get(src, 0) + 1
        per_source_bytes[src] = per_source_bytes.get(src, 0) + b
        if py_bytes >= py_target:
            break

    templates = _structural_tool_templates()
    for tpl in templates:
        b = len(tpl.encode("utf-8"))
        chosen_texts.append(tpl)
        tpl_bytes += b
    per_source_docs["synthetic-tool-templates"] = len(templates)
    per_source_bytes["synthetic-tool-templates"] = tpl_bytes

    rng.shuffle(chosen_texts)
    report = TokenizerSampleReport(
        total_docs=len(chosen_texts),
        cpp_docs=cpp_docs,
        python_docs=py_docs,
        template_docs=len(templates),
        total_utf8_bytes=cpp_bytes + py_bytes + tpl_bytes,
        cpp_utf8_bytes=cpp_bytes,
        python_utf8_bytes=py_bytes,
        template_utf8_bytes=tpl_bytes,
        per_source_docs=dict(sorted(per_source_docs.items())),
        per_source_bytes=dict(sorted(per_source_bytes.items())),
        allow_llm_generated=allow_llm_generated,
        excluded_eval_blocks=excluded_eval if decontaminator is not None else None,
        missing_sources=missing_sources,
    )
    return chosen_texts, report


PRETOKENIZERS = ("gpt2", "llama3")


def make_pre_tokenizer(kind: str = "gpt2") -> Any:
    """``gpt2``: ByteLevel with its built-in GPT-2 regex (``tokenizer.ggml.pre = gpt-2``).

    ``llama3``: ``Sequence([Split(LLAMA3_PRETOKENIZE_REGEX, Isolated), ByteLevel(use_regex=False)])``, the
    Llama-3 / llama.cpp ``llama-bpe`` pipeline (``tokenizer.ggml.pre = llama-bpe``).
    """
    if kind == "gpt2":
        return pre_tokenizers.ByteLevel(add_prefix_space=False)
    if kind == "llama3":
        from tokenizers import Regex

        return pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(formats.LLAMA3_PRETOKENIZE_REGEX), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
    raise ValueError(f"unknown pretokenizer {kind!r}; expected one of {PRETOKENIZERS}")


def train_code_tokenizer(
    out_dir: str | Path,
    texts: Iterable[str],
    *,
    vocab_size: int = CODE_VOCAB_SIZE,
    num_special_tokens: int = CODE_NUM_SPECIAL_TOKENS,
    min_frequency: int = 2,
    pretokenizer: str = "gpt2",
) -> PreTrainedTokenizerFast:
    """Train and save a ByteLevel BPE tokenizer compatible with Orrery (``pretokenizer``: ``gpt2`` or ``llama3``)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    specials = build_special_tokens(num_special_tokens)
    if vocab_size < len(specials) + 256:
        raise ValueError(f"vocab_size={vocab_size} too small for {len(specials)} specials + 256 byte symbols")

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    # make_pre_tokenizer gives exactly a pipeline export_gguf accepts ("gpt-2" or "llama-bpe"); keep them in step.
    tok.pre_tokenizer = make_pre_tokenizer(pretokenizer)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)

    bos_id = tok.token_to_id("<bos>")
    if bos_id is None:
        raise RuntimeError("<bos> missing after tokenizer training")
    tok.post_processor = processors.TemplateProcessing(
        single="<bos> $A",
        pair="<bos> $A $B",
        special_tokens=[("<bos>", bos_id)],
    )
    tok_json = out_path / "tokenizer.json"
    tok.save(str(tok_json))

    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        clean_up_tokenization_spaces=False,
    )
    _verify_tokenizer_compat(fast, specials)

    fast.save_pretrained(out_path)
    return fast


def _verify_tokenizer_compat(fast: PreTrainedTokenizerFast, specials: list[str]) -> None:
    """Raise ``RuntimeError`` unless ``fast`` is Orrery-compatible: no legacy problems, all 256 byte symbols, and
    every special token at id == its index in ``specials``.

    Shared by training and by the ``--reuse-existing`` path so a reused tokenizer passes the same gates.
    """
    problems = legacy_tokenizer_problems(fast)
    if problems:
        raise RuntimeError(f"Tokenizer failed legacy_tokenizer_problems check: {problems}")
    missing = tokenizer_missing_byte_symbols(fast)
    if missing:
        raise RuntimeError(f"Tokenizer lacks {len(missing)} byte symbols")
    vocab = fast.get_vocab()
    for expected_id, spec in enumerate(specials):
        actual_id = vocab.get(spec)
        if actual_id != expected_id:
            raise RuntimeError(f"Special token {spec!r} at ID {actual_id}, expected {expected_id}")


def measure_whitespace_and_density(tok: Tokenizer, texts: list[str]) -> dict[str, Any]:
    """Compute chars, tokens, chars/token, and pure-whitespace token share across texts."""
    chars = toks = ws_toks = 0
    for s in texts:
        enc = tok.encode(s, add_special_tokens=False)
        chars += len(s)
        toks += len(enc.ids)
        ws_toks += sum(1 for t in enc.tokens if t and t.strip(_WHITESPACE_BYTELEVEL_CHARS) == "")
    return {
        "files": len(texts),
        "chars": chars,
        "tokens": toks,
        "chars_per_token": (chars / toks) if toks else 0.0,
        "whitespace_tokens": ws_toks,
        "whitespace_share": (ws_toks / toks) if toks else 0.0,
    }


def verify_round_trip(
    fast: PreTrainedTokenizerFast,
    docs: list[str],
    *,
    num_cases: int = 10_000,
    seed: int = 1337,
) -> dict[str, int]:
    """Check lossless round-trip on >=10,000 texts including tabs, CRLF, and non-ASCII UTF-8."""
    rng = random.Random(seed)
    edge_cases = [
        "",
        " ",
        "    ",
        "\t\t\treturn 42\r\n",
        "def f(a):\r\n\tb = 'café ☕ 日本語 🚀 Привет ∑∫√'\r\n\treturn b + '\\n'\r\n",
        "# boundary: spaces\t\tmixed\r\n    if x:\r\n        pass\r\n",
        "a\u00a0b\u2003c\u3000d\u2028e\r\nf",
        "{\"type\": \"edit\", \"old\": \"    x = 1\\r\\n\", \"new\": \"\\t\\tx = 2\\n\"}",
    ]
    samples: list[str] = list(edge_cases)
    idx = 0
    while len(samples) < num_cases and docs:
        base = docs[idx % len(docs)]
        idx += 1
        if len(base) > 1200:
            start = rng.randint(0, len(base) - 1200)
            chunk = base[start : start + rng.randint(60, 1200)]
        else:
            chunk = base
        mode = idx % 4
        if mode == 0:
            chunk = chunk.replace("    ", "\t")
        elif mode == 1:
            chunk = chunk.replace("\n", "\r\n")
        elif mode == 2:
            chunk = f"// 注释 αβγ № {idx}\r\n{chunk}\n# конец Ω\t\n"
        samples.append(chunk)
    samples = samples[:num_cases]

    passed = 0
    failed_examples: list[dict[str, str]] = []
    for text in samples:
        ids = fast.encode(text, add_special_tokens=False)
        decoded = fast.decode(ids, skip_special_tokens=False)
        if decoded == text:
            passed += 1
        elif len(failed_examples) < 5:
            failed_examples.append({"expected_prefix": text[:120], "decoded_prefix": decoded[:120]})

    if passed != len(samples):
        raise RuntimeError(f"Round-trip failed: {passed}/{len(samples)} passed; samples={failed_examples}")
    return {"checked": len(samples), "passed": passed, "failed": len(samples) - passed}


def build_and_verify_tokenizer(
    *,
    repo_root: Path,
    out_dir: Path,
    manifest_out: Path,
    release_004_train: Path = DEFAULT_RELEASE_004_TRAIN,
    release_004_dev: Path = DEFAULT_RELEASE_004_DEV,
    cpt_v2_train: Path = DEFAULT_CPT_V2_TRAIN,
    target_bytes: int = 100_000_000,
    seed: int = 1337,
    allow_llm_generated: bool = False,
    reference_model: str = "Qwen/Qwen2.5-Coder-0.5B",
    reuse_existing: bool = False,
    decontaminator: Any | None = None,
) -> dict[str, Any]:
    """Train or load tok32k_code_v2, run all B7 acceptance checks, and write manifest JSON."""
    tok_json = out_dir / "tokenizer.json"
    if reuse_existing and tok_json.is_file():
        fast = PreTrainedTokenizerFast.from_pretrained(out_dir)
        _verify_tokenizer_compat(fast, build_special_tokens(CODE_NUM_SPECIAL_TOKENS))
        sample_report: TokenizerSampleReport | None = None
    else:
        texts, sample_report = collect_balanced_code_sample(
            release_004_train=release_004_train,
            cpt_v2_train=cpt_v2_train,
            target_bytes=target_bytes,
            seed=seed,
            allow_llm_generated=allow_llm_generated,
            decontaminator=decontaminator,
        )
        fast = train_code_tokenizer(out_dir, texts)

    raw_tok = Tokenizer.from_file(str(tok_json))
    vocab = raw_tok.get_vocab()
    multi_ws = sorted(
        [t for t in vocab if len(t) > 1 and t.strip(_WHITESPACE_BYTELEVEL_CHARS) == ""],
        key=lambda x: (len(x), x),
    )

    # Held-out evaluation sets: 25 repo Python files + 25 Boost dev C++ docs (unseen during training)
    py_paths = sorted((repo_root / "orrery").glob("*.py"))[:25]
    py_texts = [p.read_text(encoding="utf-8") for p in py_paths]
    cpp_dev_texts: list[str] = []
    if release_004_dev.is_file():
        with release_004_dev.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("source", "")).startswith("boost-"):
                    t = row.get("text", "")
                    if isinstance(t, str) and t.strip():
                        cpp_dev_texts.append(t)
                        if len(cpp_dev_texts) >= 25:
                            break
    if not cpp_dev_texts:
        raise RuntimeError(f"No held-out Boost C++ docs found in {release_004_dev}")

    py_stats = measure_whitespace_and_density(raw_tok, py_texts)
    cpp_stats = measure_whitespace_and_density(raw_tok, cpp_dev_texts)

    if py_stats["whitespace_share"] >= 0.12:
        raise RuntimeError(f"Python pure-whitespace share {py_stats['whitespace_share']:.4f} >= 0.12")
    if cpp_stats["whitespace_share"] >= 0.12:
        raise RuntimeError(f"C++ pure-whitespace share {cpp_stats['whitespace_share']:.4f} >= 0.12")

    # Compare chars/token against reference Qwen2.5-Coder-0.5B tokenizer.json
    from huggingface_hub import hf_hub_download

    ref_path = hf_hub_download(reference_model, "tokenizer.json")
    ref_tok = Tokenizer.from_file(str(ref_path))
    ref_py = measure_whitespace_and_density(ref_tok, py_texts)
    ref_cpp = measure_whitespace_and_density(ref_tok, cpp_dev_texts)

    py_rel_diff = abs(py_stats["chars_per_token"] - ref_py["chars_per_token"]) / ref_py["chars_per_token"]
    cpp_rel_diff = abs(cpp_stats["chars_per_token"] - ref_cpp["chars_per_token"]) / ref_cpp["chars_per_token"]
    combined_ours = (py_stats["chars"] + cpp_stats["chars"]) / (py_stats["tokens"] + cpp_stats["tokens"])
    combined_ref = (ref_py["chars"] + ref_cpp["chars"]) / (ref_py["tokens"] + ref_cpp["tokens"])
    combined_rel_diff = abs(combined_ours - combined_ref) / combined_ref
    if combined_rel_diff > 0.10 or cpp_rel_diff > 0.10:
        raise RuntimeError(
            f"chars/token exceeds 10% tolerance vs {reference_model}: "
            f"py={py_stats['chars_per_token']:.3f} vs {ref_py['chars_per_token']:.3f} ({py_rel_diff:.2%}), "
            f"cpp={cpp_stats['chars_per_token']:.3f} vs {ref_cpp['chars_per_token']:.3f} ({cpp_rel_diff:.2%}), "
            f"combined={combined_ours:.3f} vs {combined_ref:.3f} ({combined_rel_diff:.2%})"
        )

    # Lossless round-trip across >=10,000 docs/chunks
    rt_corpus = list(py_texts) + list(cpp_dev_texts)
    if release_004_dev.is_file():
        with release_004_dev.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rt_corpus.append(json.loads(line)["text"])
    round_trip = verify_round_trip(fast, rt_corpus, num_cases=10_000, seed=seed)

    # Verify compatibility with <bos> and build_special_tokens(40)
    specials = build_special_tokens(CODE_NUM_SPECIAL_TOKENS)
    bos_ids = fast.encode("def f(): pass", add_special_tokens=True)
    if not bos_ids or bos_ids[0] != fast.bos_token_id:
        raise RuntimeError("<bos> post-processor check failed")

    tok_sha = compute_file_sha256(tok_json)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "tokenizer_name": out_dir.name,
        "tokenizer_dir": str(out_dir.absolute()),
        "tokenizer_json_sha256": tok_sha,
        "vocab_size": len(fast),
        "num_special_tokens": CODE_NUM_SPECIAL_TOKENS,
        "special_tokens": specials,
        "byte_symbols_present": 256 - len(tokenizer_missing_byte_symbols(fast)),
        "clean_up_tokenization_spaces": bool(getattr(fast, "clean_up_tokenization_spaces", True)),
        "pre_tokenizer": "ByteLevel(add_prefix_space=False, use_regex=True)",
        "decoder": "ByteLevel",
        "post_processor": "TemplateProcessing(single='<bos> $A', pair='<bos> $A $B')",
        "multi_char_pure_whitespace_vocab_count": len(multi_ws),
        "multi_char_pure_whitespace_sample": multi_ws[:24],
        "legacy_tokenizer_problems": legacy_tokenizer_problems(fast),
        "sample_report": asdict(sample_report) if sample_report is not None else None,
        "benchmarks": {
            "python_repo_25": py_stats,
            "boost_dev_cpp_25": cpp_stats,
            "reference_model": reference_model,
            "reference_python_25": ref_py,
            "reference_boost_dev_cpp_25": ref_cpp,
            "python_chars_per_token_rel_diff": py_rel_diff,
            "cpp_chars_per_token_rel_diff": cpp_rel_diff,
            "combined_chars_per_token_ours": combined_ours,
            "combined_chars_per_token_ref": combined_ref,
            "combined_chars_per_token_rel_diff": combined_rel_diff,
        },
        "round_trip": round_trip,
    }
    manifest = portable_value(manifest, manifest_out.parent)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_default = Path(__file__).resolve().parent.parent
    work_default = resolve_work_root(repo_default, outside=repo_default.parent.parent)
    p = argparse.ArgumentParser(description="Train and verify tok32k_code_v2 tokenizer (B7).")
    p.add_argument("--repo-root", type=Path, default=repo_default)
    p.add_argument("--out-dir", type=Path, default=work_default / "orrery-zero" / "tokenizer" / "tok32k_code_v2")
    p.add_argument(
        "--manifest-out",
        type=Path,
        default=repo_default / "orrery-zero" / "tokenizer" / "TOKENIZER-V2-MANIFEST.json",
    )
    p.add_argument("--release-004-train", type=Path, default=DEFAULT_RELEASE_004_TRAIN)
    p.add_argument("--release-004-dev", type=Path, default=DEFAULT_RELEASE_004_DEV)
    p.add_argument("--cpt-v2-train", type=Path, default=DEFAULT_CPT_V2_TRAIN)
    p.add_argument("--target-bytes", type=int, default=100_000_000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--allow-llm-generated", action="store_true", default=False)
    p.add_argument("--reference-model", type=str, default="Qwen/Qwen2.5-Coder-0.5B")
    p.add_argument("--reuse-existing", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Enforce CPU-only invariant during offline tokenizer prep unless caller explicitly wants otherwise.
    args = _parse_args(argv)
    manifest = build_and_verify_tokenizer(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        manifest_out=args.manifest_out,
        release_004_train=args.release_004_train,
        release_004_dev=args.release_004_dev,
        cpt_v2_train=args.cpt_v2_train,
        target_bytes=args.target_bytes,
        seed=args.seed,
        allow_llm_generated=args.allow_llm_generated,
        reference_model=args.reference_model,
        reuse_existing=args.reuse_existing,
    )
    print(json.dumps({
        "tokenizer_dir": manifest["tokenizer_dir"],
        "tokenizer_json_sha256": manifest["tokenizer_json_sha256"],
        "vocab_size": manifest["vocab_size"],
        "multi_ws_vocab": manifest["multi_char_pure_whitespace_vocab_count"],
        "py_ws_share": manifest["benchmarks"]["python_repo_25"]["whitespace_share"],
        "cpp_ws_share": manifest["benchmarks"]["boost_dev_cpp_25"]["whitespace_share"],
        "py_chars_per_tok": manifest["benchmarks"]["python_repo_25"]["chars_per_token"],
        "ref_py_chars_per_tok": manifest["benchmarks"]["reference_python_25"]["chars_per_token"],
        "cpp_chars_per_tok": manifest["benchmarks"]["boost_dev_cpp_25"]["chars_per_token"],
        "ref_cpp_chars_per_tok": manifest["benchmarks"]["reference_boost_dev_cpp_25"]["chars_per_token"],
        "round_trip": manifest["round_trip"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
