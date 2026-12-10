"""A tiny ByteLevel BPE tokenizer built on demand, so the tests do not need a trained tokenizer on disk.

The same shape as the project's tokenizers: ``<pad> <bos> <eos> <unk>`` at ids 0-3, all 256 byte symbols,
GPT-2 ByteLevel pre-tokenizer and decoder, no ``<bos>`` template. Trained from a fixed in-file corpus, so it
needs no network, no dataset and no untracked files. One directory per process, removed at exit.
"""
from __future__ import annotations

import atexit
import os
from importlib import import_module
import shutil
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from orrery.code_tokenizer import make_pre_tokenizer

TINY_VOCAB_SIZE = 512
_SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
_dirs: dict[str, Path] = {}


def _corpus() -> list[str]:
    topics = ["river", "energy", "light", "mass", "experiment", "observation", "fox", "garden", "engine", "signal"]
    texts = []
    for i in range(400):
        a, b = topics[i % len(topics)], topics[(i * 3 + 1) % len(topics)]
        texts.append(
            f"DOCMARKER_{i:04d} The quick brown fox jumps over the lazy {a} number {i}. "
            f"Scientific observation {i}: {b} equals mass times light squared in experiment {i * 7}. "
            f"Tokens <eos> and <bos> and <|im_start|> inside text are only data, as is ünïcödé and 日本語."
        )
    return texts


def _build(dst: Path, pretokenizer: str = "gpt2") -> None:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = make_pre_tokenizer(pretokenizer)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=TINY_VOCAB_SIZE,
        min_frequency=2,
        special_tokens=_SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(_corpus(), trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(single="$A", pair="$A $B", special_tokens=[])
    dst.mkdir(parents=True, exist_ok=True)
    tok.save(str(dst / "tokenizer.json"))
    PreTrainedTokenizerFast(
        tokenizer_file=str(dst / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(dst)


def tiny_tokenizer_dir(pretokenizer: str = "gpt2") -> Path:
    """Directory holding ``tokenizer.json`` and ``tokenizer_config.json`` (built once per process per pre-tokenizer)."""
    if pretokenizer not in _dirs:
        # realpath: on Windows CI runners TEMP is an 8.3 short name (an 8.3 name such as RUNNER~1) while pytest tmp_path is the
        # long spelling of the same folder, so relative_tokenizer_dir sees no shared parent and refuses an "account path".
        root = Path(os.path.realpath(tempfile.mkdtemp(prefix="orrery_tiny_tok_")))
        atexit.register(shutil.rmtree, root, True)
        _build(root / "tok", pretokenizer)
        _dirs[pretokenizer] = root / "tok"
    return _dirs[pretokenizer]


def shard_prompt_tokens(tokenizer, path: str, text: str, separator: int | None) -> list[int]:
    """Use the factory as the independent reference, dropping only its final EOS."""
    factory = import_module("orrery-zero.factory.build_multilang_shards")
    return factory.encode_documents(tokenizer, [(path, text)], separator)[0][:-1].tolist()
