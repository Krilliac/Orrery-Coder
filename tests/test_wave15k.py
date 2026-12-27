"""Wave 15K verification suite: Daybreak O-01..O-04, L7_decl_12f, and Wave-7 AST orphans.

CPU-only, zero-mmap enforced via sys.addaudithook("mmap.__new__").
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

_MMAP_ATTEMPTS = 0
_AUDIT_ACTIVE = False


def _block_mmap(event: str, _args: tuple[Any, ...]) -> None:
    global _MMAP_ATTEMPTS
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_ATTEMPTS += 1
        raise RuntimeError("mmap is strictly forbidden in test_wave15k")


sys.addaudithook(_block_mmap)


@pytest.fixture(autouse=True)
def _scoped_mmap_guard() -> Any:
    global _AUDIT_ACTIVE
    prev = _AUDIT_ACTIVE
    _AUDIT_ACTIVE = True
    try:
        yield
    finally:
        _AUDIT_ACTIVE = prev

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery import (  # noqa: E402
    cplm_lexical,
    eval_stage3f_pentest,
    export_gguf,
    provenance_guard,
    sparseloco,
    stage3c_red_green_miner,
)
from orrery.modeling_orrery import OrreryConfig, OrreryForCausalLM  # noqa: E402


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k, arr in sorted(arrays.items()):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.asarray(arr), allow_pickle=False)
            zf.writestr(f"{k}.npy", member.getvalue())
    return buf.getvalue()


def _write_minimal_tokenizer(out_dir: Path, vocab_size: int) -> None:
    tokens = {f"t{i}": i for i in range(vocab_size)}
    tokens["<|endoftext|>"] = 0
    tokens["<|bos|>"] = 1
    tok = {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": tokens, "merges": []},
        "added_tokens": [
            {"id": 0, "content": "<|endoftext|>", "special": True},
            {"id": 1, "content": "<|bos|>", "special": True},
        ],
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")


# ---------------------------------------------------------------------------
# Pillar A — Wave-23 lane01 Daybreak findings (O-01 .. O-04)
# ---------------------------------------------------------------------------


def test_o02_prefix_cache_parity_rejects_duplicates_and_malformed() -> None:
    good_sha = hashlib.sha256(b"same").hexdigest()
    bad_sha = hashlib.sha256(b"different").hexdigest()
    good = {"probe_id": "probe-a", "passed": True, "response_preview": "same", "response_sha256": good_sha}
    bad = {"probe_id": "probe-a", "passed": False, "response_preview": "different", "response_sha256": bad_sha}

    # Failing duplicate hidden before passing duplicate -> must fail closed.
    r1 = eval_stage3f_pentest.compare_prefix_cache_parity({"results": [bad, good]}, {"results": [good]})
    assert r1["parity_pass"] is False
    assert r1["status_parity_pass"] is False
    assert r1["digest_parity_pass"] is False
    assert r1["duplicate_probe_ids_uncached"] == ["probe-a"]
    assert "duplicate_probe_id_uncached" in r1["failure_reasons"]

    # Failing duplicate placed AFTER passing duplicate -> must also fail closed.
    r2 = eval_stage3f_pentest.compare_prefix_cache_parity({"results": [good]}, {"results": [good, bad]})
    assert r2["parity_pass"] is False
    assert r2["duplicate_probe_ids_cached"] == ["probe-a"]
    assert "duplicate_probe_id_cached" in r2["failure_reasons"]

    # Even identical duplicate rows must fail closed.
    r3 = eval_stage3f_pentest.compare_prefix_cache_parity({"results": [good, good]}, {"results": [good, good]})
    assert r3["parity_pass"] is False
    assert r3["duplicate_probe_ids_uncached"] == ["probe-a"]
    assert r3["duplicate_probe_ids_cached"] == ["probe-a"]

    # Malformed rows and non-list results must fail closed.
    r4 = eval_stage3f_pentest.compare_prefix_cache_parity({"results": "not-a-list"}, {"results": [good]})
    assert r4["parity_pass"] is False
    assert "malformed_uncached_rows" in r4["failure_reasons"]

    r5 = eval_stage3f_pentest.compare_prefix_cache_parity({"results": [{"probe_id": "", "passed": True}]}, {"results": [good]})
    assert r5["parity_pass"] is False
    assert r5["malformed_rows_uncached"]

    # Clean control still passes; unique failing probe still reports pass_fail_flips.
    ok = eval_stage3f_pentest.compare_prefix_cache_parity({"results": [good]}, {"results": [good]})
    assert ok["parity_pass"] is True
    assert ok["compared_probes"] == 1
    assert ok["failure_reasons"] == []

    flip = eval_stage3f_pentest.compare_prefix_cache_parity({"results": [bad]}, {"results": [good]})
    assert flip["parity_pass"] is False
    assert flip["pass_fail_flips"] == ["probe-a"]

    # Mixed missing digest on one probe and sha256 mismatch on another must report BOTH reasons.
    no_dig_u = {"probe_id": "probe-m", "passed": True, "response_preview": "x"}
    no_dig_c = {"probe_id": "probe-m", "passed": True, "response_preview": "x"}
    mixed = eval_stage3f_pentest.compare_prefix_cache_parity(
        {"results": [no_dig_u, good]}, {"results": [no_dig_c, bad]}
    )
    assert mixed["parity_pass"] is False
    assert "missing_or_invalid_response_sha256" in mixed["failure_reasons"]
    assert "response_divergence" in mixed["failure_reasons"]


def test_o01_stage3c_generation_binding(tmp_path: Path) -> None:
    declared = tmp_path / "generations" / "gen-one"
    foreign = tmp_path / "other"
    sibling = tmp_path / "generations" / "gen-two"
    declared.mkdir(parents=True)
    foreign.mkdir(parents=True)
    sibling.mkdir(parents=True)

    payloads = {
        "sft": ("stage3c_red_green_sft.jsonl", b'{"task_id":"a"}\n', True),
        "dpo": ("stage3c_red_green_dpo.jsonl", b'{"task_id":"a"}\n', True),
        "receipt": ("STAGE3C_MINING_RECEIPT.json", b"{}\n", False),
    }

    def _write_manifest(target_dir: Path, rel_gen_dir: str, rel_art_dir: str, run_id: str = "one") -> Path:
        artifacts: dict[str, Any] = {}
        for key, (fname, data, is_jsonl) in payloads.items():
            (target_dir / fname).write_bytes(data)
            entry: dict[str, Any] = {
                "path": f"{rel_art_dir}/{fname}",
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
            if is_jsonl:
                entry["row_count"] = 1
            artifacts[key] = entry
        mpath = tmp_path / f"ptr_{run_id}_{target_dir.name}.manifest.json"
        mpath.write_text(
            json.dumps(
                {
                    "schema": "orrery_stage3c_generation_manifest_v1",
                    "run_id": run_id,
                    "generation_dir": rel_gen_dir,
                    "artifacts": artifacts,
                }
            ),
            encoding="utf-8",
        )
        return mpath

    # Cross-generation manifest pointing outside declared generation_dir -> rejected.
    m_foreign = _write_manifest(foreign, "generations/gen-one", "other")
    with pytest.raises(ValueError, match="not bound to canonical"):
        stage3c_red_green_miner.resolve_stage3c_generation(m_foreign, allowed_root=tmp_path)

    # Sibling generation directory mismatch -> rejected.
    m_sibling = _write_manifest(sibling, "generations/gen-one", "generations/gen-two")
    with pytest.raises(ValueError, match="not bound to canonical"):
        stage3c_red_green_miner.resolve_stage3c_generation(m_sibling, allowed_root=tmp_path)

    # Non-canonical generation_dir name (doesn't match gen-<run_id>) -> rejected.
    m_noncanon = _write_manifest(sibling, "generations/gen-two", "generations/gen-two", run_id="one")
    with pytest.raises(ValueError, match="canonical generations/gen-one"):
        stage3c_red_green_miner.resolve_stage3c_generation(m_noncanon, allowed_root=tmp_path)

    # Valid canonical generation resolves cleanly.
    m_valid = _write_manifest(declared, "generations/gen-one", "generations/gen-one")
    resolved = stage3c_red_green_miner.resolve_stage3c_generation(m_valid, allowed_root=tmp_path)
    assert resolved["run_id"] == "one"
    assert resolved["generation_dir"] == declared.resolve()
    assert all(p.parent == declared.resolve() for p in resolved["paths"].values())

    # Wrong basename inside the canonical generation_dir -> rejected.
    bad_name = declared / "wrong_sft.jsonl"
    bad_bytes = b'{"task_id":"a"}\n'
    bad_name.write_bytes(bad_bytes)
    doc = json.loads(m_valid.read_text(encoding="utf-8"))
    doc["artifacts"]["sft"]["path"] = "generations/gen-one/wrong_sft.jsonl"
    m_badname = tmp_path / "ptr_badname.manifest.json"
    m_badname.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="not bound to canonical"):
        stage3c_red_green_miner.resolve_stage3c_generation(m_badname, allowed_root=tmp_path)

    # Tampered digest -> still rejected.
    (declared / "stage3c_red_green_sft.jsonl").write_bytes(b'{"task_id":"tampered"}\n')
    with pytest.raises(ValueError, match="digest/size mismatch"):
        stage3c_red_green_miner.resolve_stage3c_generation(m_valid, allowed_root=tmp_path)

    # Disallowed run_id characters (space/colon) rejected by strict regex.
    for bad_run_id in ("bad id", "a:b", "..", "."):
        doc_bad = json.loads(m_valid.read_text(encoding="utf-8"))
        doc_bad["run_id"] = bad_run_id
        mp_bad = tmp_path / "ptr_bad_run_id.manifest.json"
        mp_bad.write_text(json.dumps(doc_bad), encoding="utf-8")
        with pytest.raises(ValueError, match="missing valid run_id"):
            stage3c_red_green_miner.resolve_stage3c_generation(mp_bad, allowed_root=tmp_path)


def test_o03_score_lex_running_max_prevents_inf_collapse() -> None:
    groups = {
        "uni": (np.array([1], dtype=np.int64), np.array([0, 2], dtype=np.int64), np.array([2, 3], dtype=np.int64), np.array([1.0, 1.0])),
        "bi": (np.array([(0 << 3) | 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), np.array([2], dtype=np.int64), np.array([1.0])),
    }
    normal = cplm_lexical.score_lex(groups, [1], 2, vocab_size=8, sep_token_id=7, scales=(1.0, 0.0, 0.0))
    huge = cplm_lexical.score_lex(groups, [1], 2, vocab_size=8, sep_token_id=7, scales=(1e308, 0.0, 0.0))
    assert normal == (0.5, 1.0, 0.5)
    assert huge == (0.5, 1.0, 0.5)
    assert all(math.isfinite(x) for x in huge)

    huge_hits = cplm_lexical.score_lex_with_hits(
        groups, [0, 1], 2, vocab_size=8, sep_token_id=7, scales=(1e308, 1e308, 0.0)
    )
    assert huge_hits.has_bigram_hit is True
    assert huge_hits.has_skip_hit is False
    assert math.isclose(huge_hits.probability, 2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(huge_hits.confidence, 1.0 / 3.0, rel_tol=1e-12)


def test_o04_require_float32_compat_rejects_underflow_to_zero() -> None:
    with pytest.raises(ValueError, match="underflows IEEE-754 float32 to zero"):
        cplm_lexical._require_float32_compat(1e-50, label="weight")
    with pytest.raises(ValueError, match="underflows IEEE-754 float32 to zero"):
        cplm_lexical._require_float32_compat(-1e-50, label="mean")
    assert cplm_lexical._require_float32_compat(0.0, label="weight") == 0.0
    assert cplm_lexical._require_float32_compat(1e-20, label="weight") == 1e-20
    with pytest.raises(ValueError, match="exceeds IEEE-754 float32"):
        cplm_lexical._require_float32_compat(1e40, label="weight")

    # End-to-end receipt validation rejects 1e-50 weights and means.
    with pytest.raises(ValueError, match="underflows IEEE-754 float32 to zero"):
        cplm_lexical.ContextualRichgate10FNoc3(
            weights=(1e-50,) + (0.0,) * 9, feature_mean=(0.0,) * 9, feature_std=(1.0,) * 9
        )
    with pytest.raises(ValueError, match="underflows IEEE-754 float32 to zero"):
        cplm_lexical.ContextualRichgate6F(
            weights=(0.0,) * 6, feature_mean=(1e-50,) + (0.0,) * 4, feature_std=(1.0,) * 5
        )


# ---------------------------------------------------------------------------
# Pillar B — DeclarationSymbolRing & contextual_richgate_12f_decl_v1
# ---------------------------------------------------------------------------


def _build_tiny_pieces() -> tuple[list[str], dict[str, int]]:
    # Reserve 1, 2, 14, 15 as special IDs.
    vocab = [
        "<pad>", "<bos>", "<eos>",
        "def", "class", "fn", "function", "interface", "type", "struct",
        "import", "from", "#include", "#", " <repo>", "<|file_sep|>",
        " ", " Foo", "Foo", "Bar", "(", ")", ":", "ine", "include", " ",
        "mod", "/path", ".h", "alpha", "beta", "gamma",
    ]
    # Add unique filler pieces to test 64-entry FIFO eviction.
    for i in range(80):
        vocab.append(f"sym{i}")
    # Ensure distinct pieces for indices 16..25.
    vocab[14] = "<repo>"
    vocab[25] = "\n"
    token_ids = {s: idx for idx, s in enumerate(vocab) if idx not in (1, 2, 14, 15)}
    return vocab, token_ids


def test_declaration_symbol_ring_semantics() -> None:
    pieces, tids = _build_tiny_pieces()
    ring = cplm_lexical.DeclarationSymbolRing(pieces, token_ids=tids)

    # Immediate undelimited word continuation ("def" + "ine") must NOT trigger a declaration.
    ring.consume(tids["def"])
    ring.consume(tids["ine"])
    ring.consume(tids[" "])
    ring.consume(tids["Foo"])
    ring.consume(tids["\n"])
    assert len(ring.entries) == 0

    # Real declaration persists across <|file_sep|> (15) with prior=True.
    ring.consume(tids["def"])
    ring.consume(tids[" Foo"])
    ring.consume(tids["Bar"])
    ring.consume(tids["("])
    ring.consume(15)  # <|file_sep|>
    assert len(ring.entries) == 1
    assert ring.file_index == 1

    branch = ring.fork()
    branch.consume(tids["Foo"])
    sig = branch.query()
    assert sig.hit == 1
    assert sig.prior is True
    assert sig.matched == 1
    assert tids["Bar"] in sig.prob
    assert math.isclose(sum(sig.prob.values()), 1.0, rel_tol=1e-12)
    # Parent ring was not mutated by branch.
    assert ring.tail == ""

    # Split "#" + "include" recognized.
    ring.consume(tids["#"])
    ring.consume(tids["include"])
    ring.consume(tids[" "])
    ring.consume(tids["mod"])
    ring.consume(tids["/path"])
    ring.consume(tids[".h"])
    ring.consume(tids["\n"])
    assert any(e.keyword == "#include" for e in ring.entries)

    # All clear IDs (1, 2, 14) wipe entries and reset file_index.
    for clr_id in (1, 2, 14):
        ring.consume(tids["def"])
        ring.consume(tids[" Foo"])
        ring.consume(tids["\n"])
        assert len(ring.entries) >= 1
        ring.consume(clr_id)
        assert len(ring.entries) == 0
        assert ring.file_index == 0

    # 64-entry FIFO cap.
    for i in range(70):
        ring.consume(tids["fn"])
        ring.consume(tids[" "])
        ring.consume(tids[f"sym{i}"])
        ring.consume(tids["\n"])
    assert len(ring.entries) == 64
    assert ring.entries[0].chain[0] == tids["sym6"]
    assert ring.entries[-1].chain[0] == tids["sym69"]

    # 1/sqrt(rank) newest-rank-1 normalization for repeated keyword votes.
    r2 = cplm_lexical.DeclarationSymbolRing(pieces, token_ids=tids)
    r2.consume(tids["def"])
    r2.consume(tids[" "])
    r2.consume(tids["alpha"])
    r2.consume(tids["\n"])
    r2.consume(tids["def"])
    r2.consume(tids[" "])
    r2.consume(tids["beta"])
    r2.consume(tids["\n"])
    r2.consume(tids["def"])
    s2 = r2.query()
    w_newest = 1.0 / math.sqrt(1.0)
    w_older = 1.0 / math.sqrt(2.0)
    assert math.isclose(s2.prob[tids["beta"]], w_newest / (w_newest + w_older), rel_tol=1e-12)
    assert math.isclose(s2.prob[tids["alpha"]], w_older / (w_newest + w_older), rel_tol=1e-12)

    # Polynomial-ReDoS guard: non-backtracking suffix match on long non-matching string.
    assert cplm_lexical._DECL_WORD_SUFFIX_RE.search("a" * 10000 + "!") is None


def test_richgate_12f_decl_fit_eval_cli_envelope_and_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(123)
    n = 48
    x10 = np.column_stack([np.ones(n), rng.normal(size=(n, 9))])
    cue = (np.arange(n) % 3 == 0).astype(np.float64)
    top = np.where(np.arange(n) % 4 == 0, 0.0, rng.uniform(0.1, 0.9, size=n))
    x12 = cplm_lexical.build_richgate_12f_decl_features(x10, cue, top)
    base_p = rng.uniform(0.05, 0.35, size=n)
    base_out = rng.uniform(0.4, 0.8, size=n)
    lex_p_y = rng.uniform(0.05, 0.5, size=n)
    lex_act = np.ones(n)
    decl_p_y = np.where(cue > 0.5, rng.uniform(0.3, 0.9, size=n), rng.uniform(0.0, 0.2, size=n))
    token_bytes = rng.integers(1, 5, size=n).astype(np.float64)

    gate = cplm_lexical.fit_contextual_richgate_12f_decl(
        x12,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p_y,
        lex_active_mass=lex_act,
        decl_p_y=decl_p_y,
        token_bytes=token_bytes,
    )
    assert gate.schema_version == "contextual_richgate_12f_decl_v1"
    raw160 = gate.to_f32_payload_bytes()
    assert len(raw160) == 160
    assert len(struct.unpack("<40f", raw160)) == 40

    doc = gate.to_receipt_dict()
    assert doc["param_bytes"] == 160
    assert doc["payload_sha256"] == hashlib.sha256(raw160).hexdigest()
    roundtrip = cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(doc)
    assert roundtrip.to_f32_payload_bytes() == raw160

    # Abstention sets alpha == 0.0 and leaves P7 == P6f.
    p6f = np.full(n, 0.25)
    p7, alpha = cplm_lexical.blend_with_contextual_richgate_12f_decl(
        p6f, decl_p_y, gate=gate, features=x12
    )
    abstain_mask = top <= 0.0
    assert bool(abstain_mask.any())
    assert np.all(alpha[abstain_mask] == 0.0)
    assert np.all(p7[abstain_mask] == p6f[abstain_mask])

    # Activation envelope: 12f_decl paired SHA-256, <= 4096 B, and rejects conflicting active versions.
    env_raw = cplm_lexical.build_cplm_lex_activation_envelope("a" * 64, doc)
    assert len(env_raw.encode("utf-8")) <= 4096
    env = json.loads(env_raw)
    assert env["contextual_richgate_12f_decl"]["schema_version"] == "contextual_richgate_12f_decl_v1"
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert env["richgate_12f_decl_sha256"] == hashlib.sha256(canonical).hexdigest()

    rg_10f = cplm_lexical.ContextualRichgate10FNoc3(
        weights=(0.1,) * 10, feature_mean=(0.0,) * 9, feature_std=(1.0,) * 9
    ).to_receipt_dict()
    rg_6f = cplm_lexical.ContextualRichgate6F(
        weights=(0.1,) * 6, feature_mean=(0.0,) * 5, feature_std=(1.0,) * 5
    ).to_receipt_dict()
    with pytest.raises(ValueError, match="Conflicting active richgate schemas"):
        cplm_lexical.build_cplm_lex_activation_envelope("a" * 64, rg_6f, richgate_12f_decl_doc=doc)
    with pytest.raises(ValueError, match="Conflicting active richgate schemas"):
        cplm_lexical.build_cplm_lex_activation_envelope("a" * 64, richgate_10f_noc3_doc=rg_10f, richgate_12f_decl_doc=doc)
    # Wrapped multi-schema conflicts without top-level schema_version must fail closed (BLOCKING 1).
    with pytest.raises(ValueError, match="Conflicting active richgate schemas"):
        cplm_lexical.build_cplm_lex_activation_envelope(
            "a" * 64, {"contextual_richgate_6f": rg_6f, "contextual_richgate_12f_decl": doc}
        )
    with pytest.raises(ValueError, match="Conflicting active richgate schemas"):
        cplm_lexical.build_cplm_lex_activation_envelope(
            "a" * 64, {"contextual_richgate_6f": rg_6f, "contextual_richgate_10f_noc3": rg_10f}
        )
    with pytest.raises(ValueError, match="Conflicting active richgate schemas"):
        cplm_lexical.build_cplm_lex_activation_envelope(
            "a" * 64, {"schema_version": "contextual_richgate_6f_v1", "contextual_richgate_12f_decl": doc}
        )

    # Tampered ring_config in 12f_decl receipt must fail closed (BLOCKING 2).
    bad_rc_entries = json.loads(json.dumps(doc))
    bad_rc_entries["ring_config"]["max_entries"] = 32
    with pytest.raises(ValueError, match="ring_config.max_entries"):
        cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(bad_rc_entries)
    bad_rc_bool = json.loads(json.dumps(doc))
    bad_rc_bool["ring_config"]["file_sep_id"] = True
    with pytest.raises(ValueError, match="ring_config.file_sep_id"):
        cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(bad_rc_bool)
    bad_rc_clear = json.loads(json.dumps(doc))
    bad_rc_clear["ring_config"]["clear_ids"] = [1, 2]
    with pytest.raises(ValueError, match="ring_config.clear_ids"):
        cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(bad_rc_clear)
    bad_rc_kw = json.loads(json.dumps(doc))
    bad_rc_kw["ring_config"]["keywords"] = ["def"]
    with pytest.raises(ValueError, match="ring_config.keywords"):
        cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(bad_rc_kw)
    bad_rc_missing = json.loads(json.dumps(doc))
    del bad_rc_missing["ring_config"]
    with pytest.raises(ValueError, match="missing required ring_config"):
        cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(bad_rc_missing)
    bad_rc_null = json.loads(json.dumps(doc))
    bad_rc_null["ring_config"] = None
    with pytest.raises(ValueError, match="missing required ring_config"):
        cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(bad_rc_null)
    bad_rc_extra = json.loads(json.dumps(doc))
    bad_rc_extra["ring_config"]["unexpected"] = 123
    with pytest.raises(ValueError, match="ring_config keys"):
        cplm_lexical.ContextualRichgate12FDecl.from_receipt_dict(bad_rc_extra)

    # CLI --fit-richgate-6f / --eval-richgate-6f with --gate-arch 12f_decl.
    npz_path = tmp_path / "decl_feats.npz"
    npz_path.write_bytes(
        _make_npz_bytes(
            {
                "features": x12,
                "base_p": base_p,
                "base_outside": base_out,
                "lex_p_y": lex_p_y,
                "lex_active_mass": lex_act,
                "decl_p_y": decl_p_y,
                "token_bytes": token_bytes,
            }
        )
    )
    rg_out = tmp_path / "rg_12f.json"
    rc_fit = cplm_lexical.main(
        [
            "--fit-richgate-6f", str(npz_path),
            "--gate-arch", "12f_decl",
            "--richgate-out", str(rg_out),
            "--allowed-root", str(tmp_path),
        ]
    )
    assert rc_fit == 0
    fit_out = json.loads(capsys.readouterr().out)
    assert fit_out["kind"] == "fit_richgate_12f_decl"
    assert fit_out["contextual_richgate_12f_decl"]["param_bytes"] == 160

    rc_eval = cplm_lexical.main(
        [
            "--eval-richgate-6f", str(npz_path),
            "--gate-arch", "12f_decl",
            "--richgate-in", str(rg_out),
            "--allowed-root", str(tmp_path),
        ]
    )
    assert rc_eval == 0
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["kind"] == "eval_richgate_12f_decl"
    assert ev_out["schema_version"] == "contextual_richgate_12f_decl_v1"
    assert math.isfinite(ev_out["metrics"]["bpb"])

    # export_gguf --richgate-receipt accepts contextual_richgate_12f_decl_v1 and stamps metadata.
    vocab = 32
    cfg = OrreryConfig(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=32,
        num_prelude_layers=0,
        num_trunk_layers=1,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        use_loop_cond=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=0.0,
        mtp_steps=0,
        tie_word_embeddings=True,
        num_attention_heads=2,
        num_key_value_heads=1,
        trunk_layer_types=["gqa"],
        max_position_embeddings=32,
        use_cplm_head=True,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        cplm_use_novel_lexical_mem=True,
        cplm_use_mkn_backoff=True,
        cplm_use_skip_bigram=True,
        cplm_use_rich_lex_gate=True,
        cplm_lexical_top_k=4,
    )
    torch.manual_seed(7)
    model = OrreryForCausalLM(cfg).float().eval()
    with torch.no_grad():
        head = model.cplm_head
        head.lex_uni_keys = torch.tensor([5], dtype=torch.int32)
        head.lex_uni_ids = torch.tensor([[6, 7, 0, 0]], dtype=torch.int32)
        head.lex_uni_cnts = torch.tensor([[1e-3, 5e-4, 0.0, 0.0]], dtype=torch.float32)
        head.lex_bi_keys = torch.tensor([(4 << 32) | 5], dtype=torch.int64)
        head.lex_bi_ids = torch.tensor([[6, 0, 0, 0]], dtype=torch.int32)
        head.lex_bi_cnts = torch.tensor([[2e-3, 0.0, 0.0, 0.0]], dtype=torch.float32)
        head.lex_skip_keys = torch.tensor([(3 << 32) | 5], dtype=torch.int64)
        head.lex_skip_ids = torch.tensor([[7, 0, 0, 0]], dtype=torch.int32)
        head.lex_skip_cnts = torch.tensor([[8e-4, 0.0, 0.0, 0.0]], dtype=torch.float32)
    ckpt = tmp_path / "ckpt_12f"
    model.save_pretrained(ckpt, safe_serialization=True)
    _write_minimal_tokenizer(ckpt, vocab)
    res = export_gguf.export_orrery_to_gguf(
        ckpt,
        tmp_path / "out_12f.gguf",
        outtype="f32",
        write_modelfile=False,
        cplm_lex_format="csr_v1",
        richgate_receipt=rg_out,
        allowed_root=tmp_path,
    )
    assert res["cplm_lex_meta"]["richgate_schema"] == "contextual_richgate_12f_decl_v1"
    assert len(res["cplm_lex_meta"]["richgate_sha256"]) == 64


# ---------------------------------------------------------------------------
# Pillar C — Wave-23 lane07 Wave-7 AST orphans
# ---------------------------------------------------------------------------


def test_orphan_e1_entries_comparable_summary() -> None:
    e1 = _load_module_from_path(
        "orrery_zero_run_e1_harness_15k", REPO_ROOT / "orrery-zero" / "eval" / "run_e1_harness.py"
    )
    m_bos = {
        "model": "m_bos",
        "meta": {"source_kind": "orrery"},
        "tokenizer": {"tag": "v2-bos"},
        "heldout_bpb": {"bpb": 1.25},
        "humaneval": {"pass_at_1": 0.40},
        "mbpp_sanitized": {"pass_at_1": 0.50},
    }
    m_bos2 = {
        "model": "m_bos2",
        "meta": {"source_kind": "orrery"},
        "tokenizer": {"tag": "v2-bos"},
        "heldout_bpb": {"bpb": 1.10},
        "humaneval": {"pass_at_1": 0.45},
        "mbpp_sanitized": {"pass_at_1": 0.52},
    }
    m_v2r1 = {
        "model": "m_v2r1",
        "meta": {"source_kind": "orrery"},
        "tokenizer": {"tag": "v2r1"},
        "heldout_bpb": {"bpb": 1.00},
        "humaneval": {"pass_at_1": 0.60},
        "mbpp_sanitized": {"pass_at_1": 0.70},
    }
    summary = e1.build_e1_comparison_summary([m_bos, m_bos2, m_v2r1])
    assert len(summary["pairs"]) == 2
    p_same = summary["pairs"][0]
    assert p_same["comparable"] is True
    assert p_same["tokenizer_tag_a"] == "v2-bos"
    assert p_same["tokenizer_tag_b"] == "v2-bos"
    assert math.isclose(p_same["metrics"]["heldout_bpb.bpb"]["delta"], -0.15, rel_tol=1e-12)

    p_diff = summary["pairs"][1]
    assert p_diff["comparable"] is False
    assert p_diff["tokenizer_tag_a"] == "v2-bos"
    assert p_diff["tokenizer_tag_b"] == "v2r1"
    assert "v2-bos" in p_diff["reason"] and "v2r1" in p_diff["reason"]
    assert p_diff["metrics"]["heldout_bpb.bpb"]["delta"] is None
    assert p_diff["metrics"]["heldout_bpb.bpb"]["score_a"] == 1.25
    assert p_diff["metrics"]["heldout_bpb.bpb"]["score_b"] == 1.00


def test_orphan_partition_sft_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sft_mod = _load_module_from_path(
        "orrery_zero_sft_reserve_15k", REPO_ROOT / "orrery-zero" / "factory" / "v5" / "sft_reserve.py"
    )
    rows = [
        {"source_id": "github", "repo": f"org/repo_{i % 20}", "idx": i}
        for i in range(60)
    ]
    in_path = tmp_path / "in.jsonl"
    in_rev = tmp_path / "in_rev.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    in_rev.write_text("\n".join(json.dumps(r) for r in reversed(rows)) + "\n", encoding="utf-8")

    tr1, ho1, rc1 = tmp_path / "tr1.jsonl", tmp_path / "ho1.jsonl", tmp_path / "r1.json"
    tr2, ho2 = tmp_path / "tr2.jsonl", tmp_path / "ho2.jsonl"
    assert sft_mod.main([
        "--partition-sft", str(in_path),
        "--train-out", str(tr1),
        "--holdout-out", str(ho1),
        "--allowed-root", str(tmp_path),
        "--reserve-pct", "20",
        "--receipt-out", str(rc1),
    ]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["schema"] == "orrery_sft_partition_receipt_v1"
    assert out1["train_count"] + out1["holdout_count"] == 60
    assert out1["train_count"] > 0 and out1["holdout_count"] > 0
    assert out1["reserve_keys_disjoint"] is True

    # Reorder invariance by canonical repo key.
    assert sft_mod.main([
        "--partition-sft", str(in_rev),
        "--train-out", str(tr2),
        "--holdout-out", str(ho2),
        "--allowed-root", str(tmp_path),
        "--reserve-pct", "20",
    ]) == 0
    _ = capsys.readouterr()
    tr1_keys = {json.loads(l)["repo"] for l in tr1.read_text("utf-8").splitlines() if l.strip()}
    ho1_keys = {json.loads(l)["repo"] for l in ho1.read_text("utf-8").splitlines() if l.strip()}
    tr2_keys = {json.loads(l)["repo"] for l in tr2.read_text("utf-8").splitlines() if l.strip()}
    ho2_keys = {json.loads(l)["repo"] for l in ho2.read_text("utf-8").splitlines() if l.strip()}
    assert tr1_keys == tr2_keys
    assert ho1_keys == ho2_keys
    assert not (tr1_keys & ho1_keys)

    # Missing canonical key fails closed (rc=1).
    bad_in = tmp_path / "bad.jsonl"
    bad_in.write_text(json.dumps({"source_id": "github", "text": "no repo"}) + "\n", encoding="utf-8")
    assert sft_mod.main([
        "--partition-sft", str(bad_in),
        "--train-out", str(tmp_path / "b_tr.jsonl"),
        "--holdout-out", str(tmp_path / "b_ho.jsonl"),
        "--allowed-root", str(tmp_path),
    ]) == 1
    assert json.loads(capsys.readouterr().out)["error_kind"] == "SftReserveKeyError"

    # receipt_out colliding with train_out must be rejected.
    collide_tr = tmp_path / "collide_tr.jsonl"
    assert sft_mod.main([
        "--partition-sft", str(in_path),
        "--train-out", str(collide_tr),
        "--holdout-out", str(tmp_path / "collide_ho.jsonl"),
        "--receipt-out", str(collide_tr),
        "--allowed-root", str(tmp_path),
    ]) == 1
    assert json.loads(capsys.readouterr().out)["error_kind"] == "ValueError"

    # Optional --verify-shio-disjoint blocks overlapping ShIO rows BEFORE writing outputs.
    ev_bytes = (json.dumps({"command": "ls -la", "nl": "list files"}) + "\n").encode("utf-8")
    ev_path = tmp_path / "shio_eval.ndjson"
    ev_path.write_bytes(ev_bytes)
    mf_path = tmp_path / "eval_manifest.json"
    mf_path.write_text(
        json.dumps(
            {
                "sets": {
                    "shio": {
                        "sha256": hashlib.sha256(ev_bytes).hexdigest(),
                        "sources": [{"file": "shio_eval.ndjson"}],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    shio_in = tmp_path / "shio_overlap.jsonl"
    shio_in.write_text(
        json.dumps({"dataset_id": "jragsdale1/ShIO-bash-26.1", "command": "ls -la", "nl": "list files"}) + "\n",
        encoding="utf-8",
    )
    blocked_tr = tmp_path / "blocked_tr.jsonl"
    blocked_ho = tmp_path / "blocked_ho.jsonl"
    assert sft_mod.main([
        "--partition-sft", str(shio_in),
        "--train-out", str(blocked_tr),
        "--holdout-out", str(blocked_ho),
        "--allowed-root", str(tmp_path),
        "--verify-shio-disjoint",
        "--shio-eval-manifest", str(mf_path),
        "--shio-eval-path", str(ev_path),
    ]) == 1
    assert not blocked_tr.exists()
    assert not blocked_ho.exists()


def test_orphan_provenance_guard_preflight_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    deny_path = tmp_path / "deny.json"
    deny_raw = json.dumps({"entries": [{"pattern": "magicoder", "reason": "synthetic"}]}).encode("utf-8")
    deny_path.write_bytes(deny_raw)
    deny_sha = hashlib.sha256(deny_raw).hexdigest()

    snap = tmp_path / "snap"
    (snap / "orrery").mkdir(parents=True)
    (snap / "orrery-zero").mkdir(parents=True)

    # Clean + guarded script -> rc=0 (custom --denylist confined by --allowed-root).
    (snap / "orrery" / "guarded.py").write_text(
        "from orrery.provenance_guard import refuse_model_generated_script\n"
        "refuse_model_generated_script('guarded.py', 'ise-uiuc/Magicoder-OSS-Instruct-75K')\n",
        encoding="utf-8",
    )
    rc_out = snap / "audit.json"
    assert provenance_guard.main([
        "--audit-prep-scripts",
        "--repo-root", str(snap),
        "--denylist", str(deny_path),
        "--allowed-root", str(tmp_path),
        "--receipt-out", str(rc_out),
    ]) == 0
    ok_doc = json.loads(capsys.readouterr().out)
    assert ok_doc["outcome"] == "pass"
    assert ok_doc["denylist_sha256"] == deny_sha
    assert ok_doc["total_findings"] == 0

    # Custom --denylist outside --repo-root without --allowed-root must fail closed.
    assert provenance_guard.main([
        "--audit-prep-scripts",
        "--repo-root", str(snap),
        "--denylist", str(deny_path),
    ]) == 1
    esc_doc = json.loads(capsys.readouterr().out)
    assert esc_doc["outcome"] == "fail"
    assert esc_doc["error_kind"] == "ProvenanceRefusalError"

    # Comment-only guard mention -> rc=1.
    (snap / "orrery-zero" / "unguarded.py").write_text(
        "# refuse_model_generated_script\nDATA = 'ise-uiuc/Magicoder-OSS-Instruct-75K'\n",
        encoding="utf-8",
    )
    assert provenance_guard.main([
        "--audit-prep-scripts",
        "--repo-root", str(snap),
        "--denylist", str(deny_path),
        "--allowed-root", str(tmp_path),
        "--max-findings", "1",
    ]) == 1
    bad_doc = json.loads(capsys.readouterr().out)
    assert bad_doc["outcome"] == "fail"
    assert bad_doc["findings"][0]["path"] == "orrery-zero/unguarded.py"

    # Syntax error -> rc=1 with syntax_error=True.
    (snap / "orrery" / "broken.py").write_text("DATA = 'magicoder'\ndef (broken:\n", encoding="utf-8")
    assert provenance_guard.main([
        "--audit-prep-scripts",
        "--repo-root", str(snap),
        "--denylist", str(deny_path),
        "--allowed-root", str(tmp_path),
    ]) == 1
    syn_doc = json.loads(capsys.readouterr().out)
    assert syn_doc["outcome"] == "fail"
    assert syn_doc["syntax_error"] is True


def test_orphan_diloco_refresh_anchor_on_resume() -> None:
    model = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    coord = sparseloco.AsymmetricDiLoCoCoordinator(model)
    with torch.no_grad():
        model.weight.fill_(3.5)

    receipt = coord.refresh_anchor_on_resume(model, checkpoint_id="ckpt-42")
    assert receipt["ok"] is True
    assert receipt["checkpoint_id"] == "ckpt-42"
    assert receipt["refreshed_tensors"] == 1
    assert receipt["transport_stopped"] is True
    assert torch.allclose(coord.weights["weight"], torch.full((2, 4), 3.5))

    # Running transport must be rejected.
    coord._listener = object()  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="while transport is running"):
            coord.refresh_anchor_on_resume(model, checkpoint_id="ckpt-43")
    finally:
        coord._listener = None

    # Shape mismatch marks resume failed and refuses subsequent start_transport admission.
    bad_model = torch.nn.Linear(5, 2, bias=False)
    with pytest.raises(ValueError, match="shape mismatch"):
        coord.refresh_anchor_on_resume(bad_model, checkpoint_id="ckpt-bad")
    with pytest.raises(RuntimeError, match="admission refused"):
        coord.start_transport("127.0.0.1", 0, None)  # type: ignore[arg-type]

    # Recovery via valid refresh clears the refusal latch.
    ok_again = coord.refresh_anchor_on_resume(model, checkpoint_id="ckpt-ok")
    assert ok_again["ok"] is True
    assert coord._anchor_resume_failed is False


def test_zero_mmap_attempts_recorded() -> None:
    assert _MMAP_ATTEMPTS == 0
