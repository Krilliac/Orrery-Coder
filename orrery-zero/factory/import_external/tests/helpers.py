"""Shared test builders: specs, rows, an in-memory adapter, a tiny v4 fixture, a tiny tokenizer."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from import_external import reuse
from import_external.dedup import build_v4_index
from import_external.framework import DateEvidence, Row, RunContext
from import_external.pipeline import GateConfig
from import_external.spec import load_source

REV = "a" * 40
PRE = DateEvidence("t_pre", datetime(2020, 1, 1, tzinfo=timezone.utc), True, "test")
POST = DateEvidence("t_post", datetime(2024, 1, 1, tzinfo=timezone.utc), True, "test")


def spec_dict(name: str = "stack_edu", **over: Any) -> dict[str, Any]:
    d = {
        "name": name, "family": "human_model_selected", "provenance": "human_model_selected", "selector": None,
        "generator": "none", "dataset_id": "x/y", "revision": REV, "dataset_licence": "odc-by-1.0",
        "licence_url": "https://example.org/licence", "attribution_text": "x/y, ODC-By 1.0",
        "languages": "canonical_minus_markdown", "excluded_configs": ["Markdown", "Swift"],
        "date_policy": {"cutoff": "2022-06-01", "mode": "require_provable"}, "exercise_profile": "drop",
        "parse_overrides": {}, "priority": 20, "expected_zero_gates": ["oracle", "intake_schema"], "title": "T", "author": "A",
    }
    d.update(over)
    return d


def make_spec(name: str = "stack_edu", **over: Any):
    return load_source(spec_dict(name, **over))


def body(tag: Any, extra: str = "") -> str:
    return (f"def compute_{tag}(values, scale):\n    total = 0\n    for item in values:\n        total += item * scale\n"
            f"    return total\n\n\ndef report_{tag}(values):\n    return compute_{tag}(values, 2) + len(values)\n{extra}")


def mk_row(text: Optional[str], *, lang: str = "python", path: str = "pkg/a.py", repo: str = "o/r", rid: Optional[str] = None,
           source: str = "stack_edu", label: str = "permissive", ids: tuple = (), dated: bool = True, **kw: Any) -> Row:
    r = Row(row_id=rid or f"{source}:{hashlib.sha1((text or path).encode()).hexdigest()[:12]}", source=source, lang=lang,
            path=path, repo=repo, text=text, licence_meta={"license_type": label, "detected_licenses": list(ids)},
            date_evidence=[PRE] if dated else [], utf8_bytes_meta=len(text.encode()) if text else 200, **kw)
    return r


class ListAdapter:
    """Rows grouped in units; no network, no files."""
    name = "list"
    path_blocklist: tuple = ()

    def __init__(self, units: dict[str, list[Row]], fetcher: Any = None, providers: Optional[list] = None):
        self._units = units
        self._fetcher = fetcher
        self._providers = providers or []
        self.fail_after: Optional[str] = None

    def units(self) -> list[str]:
        return sorted(self._units)

    def rows(self, unit_id: str) -> Iterator[Row]:
        for r in self._units[unit_id]:
            yield r

    def date_providers(self) -> list:
        return self._providers

    def fetcher(self) -> Any:
        return self._fetcher


def ctx_for(spec, cfg: Optional[GateConfig] = None, **kw: Any) -> RunContext:
    cfg = cfg or GateConfig.load(disabled={"decon"})
    from import_external.dates import DateResolver
    from import_external.parsing import ParserRegistry
    return RunContext(spec=spec, licence_policy=cfg.licence_policy, language_policy=cfg.language_policy,
                      date_resolver=kw.pop("date_resolver", DateResolver()), parsers=kw.pop("parsers", ParserRegistry()), **kw)


def write_v4_fixture(root: Path, rows_by_lang: dict[str, list[dict[str, Any]]], heldout: Optional[list[str]] = None,
                     *, drop_digest: bool = False, extra_digest: bool = False, bad_length: bool = False) -> tuple[Path, list[Path]]:
    """A v4 raw dir in the real layout: <lang>.jsonl, dedup_sha1.bin (20-byte digests of RAW text), state.json."""
    raw = root / "raw"
    raw.mkdir(parents=True)
    digests: list[bytes] = []
    sizes: dict[str, int] = {}
    for lang, rows in rows_by_lang.items():
        p = raw / f"{lang}.jsonl"
        with open(p, "wb") as fh:
            for r in rows:
                fh.write((json.dumps({"text": r["text"], "lang": lang, "repo": r.get("repo", "v/v"), "path": r.get("path", "a"),
                                      "license": "mit", "source": "v4", "revision": "r", "sha1": "0"}) + "\n").encode())
                digests.append(reuse.dedup_digest(r.get("raw", r["text"])))
        sizes[lang] = p.stat().st_size
    if drop_digest:
        digests = digests[:-1]
    if extra_digest:
        digests.append(b"\x07" * 20)
    blob = b"".join(digests) + (b"\x00" * 3 if bad_length else b"")
    (raw / "dedup_sha1.bin").write_bytes(blob)
    (raw / "state.json").write_text(json.dumps({"version": 1, "processed": [], "committed_sizes": sizes,
                                                "dedup_path": "C:/old/absolute/dedup_sha1.bin", "dedup_committed_bytes": len(blob)}))
    held = []
    if heldout is not None:
        hp = root / "heldout.jsonl"
        hp.write_text("".join(json.dumps({"text": t, "repo": f"Held/Repo{i}"}) + "\n" for i, t in enumerate(heldout)), encoding="utf-8")
        held = [hp]
    return raw, held


def tiny_tokenizer(dir_: Path) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from orrery import formats
    tk = Tokenizer(models.BPE(unk_token=formats.UNK))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=list(formats.SPECIAL_TOKENS),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator([body(i) for i in range(30)] + ["def x():\n    pass\n"], trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token=formats.BOS, eos_token=formats.EOS, pad_token=formats.PAD,
                                   unk_token=formats.UNK)
    dir_.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(dir_))
    return dir_


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_bytes().split(b"\n") if l.strip()]


def tiny_v4_index(root: Path, texts: Optional[list[str]] = None) -> Path:
    """A real (tiny) v4 index built through build_v4_index, for tests that need the protection to be present."""
    # the third row is a PII-redacted v4 row, so the index carries every runtime-canary sample kind
    default = [body("v4a"), body("v4b"), body("v4c", extra="    # contact <EMAIL> for details\n")]
    raw, held = write_v4_fixture(root / "v4", {"python": [{"text": t, "repo": f"v/r{i}", "path": f"p{i}.py"}
                                                          for i, t in enumerate(texts or default)]},
                                 heldout=[body("held")])
    build_v4_index(raw, root / "v4idx", held)
    return root / "v4idx"
