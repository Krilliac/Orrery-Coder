"""CPU tests for the Neural Cathedral prompt mode (``orrery-zero/ops/neural_map/inference.py``).

A small random-init model with the 1B run's structure (GQA with shared KV heads, QK-norm, RoPE, intra-document
mask, value residual, SwiGLU, tied embeddings) is traced and every recorded quantity is checked against an
independent computation: the model's own logits, a manual MLP forward, a manual attention forward and the mask.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PY = REPO_ROOT / "orrery-zero" / "ops" / "neural_map" / "inference.py"

BOS = 5
L, H, KV, HD, D, I, V = 3, 4, 2, 8, 32, 48, 64
#        doc 0 (no document start)   doc 1                 doc 2
IDS = [7, 8, 9, 10, 11,              BOS, 20, 21, 22, 23,  BOS, 30, 31, 32]
DOCS = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2]
POS = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3]


@pytest.fixture(scope="module")
def inf() -> Any:
    name = "neural_map_inference_under_test"
    spec = importlib.util.spec_from_file_location(name, str(INFERENCE_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _model(**kw: Any) -> torch.nn.Module:
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    cfg = dict(
        vocab_size=V, hidden_size=D, intermediate_size=I, num_prelude_layers=0, num_trunk_layers=L,
        num_coda_layers=0, num_recursions=1, max_recursions=1, num_attention_heads=H, num_key_value_heads=KV,
        head_dim=HD, trunk_layer_types=["gqa"] * L, use_loop_cond=False, logit_softcap=0.0,
        max_position_embeddings=64, bos_token_id=BOS, tie_word_embeddings=True,
        intra_doc_mask=True, attn_value_residual=True,
    )
    cfg.update(kw)
    torch.manual_seed(1234)
    model = OrreryForCausalLM(OrreryConfig(**cfg)).eval()
    # Random init leaves the residual-out projections near zero and lambda at its start value; perturb everything so
    # no check passes because a term happens to vanish.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model


@pytest.fixture(scope="module")
def traced(inf: Any) -> tuple[Any, torch.nn.Module, torch.Tensor]:
    model = _model()
    ids = torch.tensor(IDS, dtype=torch.long)
    return inf.trace(model, ids, keep_logits=True), model, ids


def test_shapes_and_dtypes(traced: tuple[Any, Any, Any]) -> None:
    tr, _, _ = traced
    t = len(IDS)
    assert tr.acts.shape == (L, t, I) and tr.acts.dtype == np.float16
    assert tr.attn.shape == (L, H, t, t) and tr.attn.dtype == np.float16
    assert tr.entropy.shape == (L, H, t)
    assert tr.allowed.shape == (t, t) and tr.allowed.dtype == np.bool_
    assert tr.lens_ids.shape == (L + 1, t, 5) and tr.lens_p.shape == (L + 1, t, 5)
    assert tr.final_p.shape == (L + 1, t) and tr.final_rank.shape == (L + 1, t)
    assert tr.logits.shape == (t, V)
    assert np.isfinite(tr.acts.astype(np.float32)).all() and np.isfinite(tr.lens_p).all()
    # every attention row is a distribution; lens probabilities are sorted and bounded
    np.testing.assert_allclose(tr.attn.astype(np.float32).sum(axis=-1), 1.0, atol=2e-3)
    assert (np.diff(tr.lens_p, axis=-1) <= 1e-7).all() and (tr.lens_p.sum(axis=-1) <= 1.0 + 1e-5).all()


def test_trace_leaves_the_model_untouched(inf: Any) -> None:
    model = _model()
    ids = torch.tensor(IDS, dtype=torch.long)
    with torch.no_grad():
        before = model(input_ids=ids.unsqueeze(0), packed_doc_mask=True).logits.clone()
    tr = inf.trace(model, ids, keep_logits=True)
    with torch.no_grad():
        after = model(input_ids=ids.unsqueeze(0), packed_doc_mask=True).logits
    assert torch.equal(before, after)                       # hooks and the _sdpa wrapper are gone
    assert torch.equal(before[0], torch.from_numpy(tr.logits))   # and they never changed the output
    for block in model.model.trunk:
        assert "_sdpa" not in vars(block.mixer)
        assert not block._forward_hooks and not block.ffn.ffn.down_proj._forward_pre_hooks
        assert not block._forward_pre_hooks and not block.ffn_norm._forward_pre_hooks
    assert not model.model.rotary_emb._forward_pre_hooks


def test_logit_lens_last_stream_equals_model_logits(traced: tuple[Any, Any, Any], inf: Any) -> None:
    tr, model, ids = traced
    with torch.no_grad():
        real = model(input_ids=ids.unsqueeze(0), packed_doc_mask=True).logits[0].float()
    p = torch.softmax(real, dim=-1)
    top = torch.topk(p, 5, dim=-1)
    assert np.array_equal(tr.lens_ids[-1], top.indices.numpy())
    np.testing.assert_allclose(tr.lens_p[-1], top.values.numpy(), rtol=1e-5, atol=1e-7)
    # the final answer is by definition top-1 of the last stream, with the model's own probability
    assert (tr.final_rank[-1] == 0).all()
    np.testing.assert_allclose(tr.final_p[-1], p.max(dim=-1).values.numpy(), rtol=1e-5, atol=1e-7)
    # logit_lens on the residual leaving the last block is the model's output path
    captured: dict[str, torch.Tensor] = {}
    h = model.model.trunk[-1].register_forward_hook(lambda _m, _a, out: captured.__setitem__("x", out[0][0]))
    try:
        with torch.no_grad():
            model(input_ids=ids.unsqueeze(0), packed_doc_mask=True)
    finally:
        h.remove()
    with torch.no_grad():
        np.testing.assert_allclose(inf.logit_lens(model, captured["x"]).numpy(), real.numpy(), rtol=1e-5, atol=1e-6)


def test_logit_lens_stream_zero_is_the_embedding_through_the_head(traced: tuple[Any, Any, Any]) -> None:
    tr, model, ids = traced
    with torch.no_grad():
        x0 = model.model.embed_tokens(ids)
        p = torch.softmax(F.linear(model.model.norm(x0), model.model.embed_tokens.weight).float(), dim=-1)
    top = torch.topk(p, 5, dim=-1)
    np.testing.assert_allclose(tr.lens_p[0], top.values.numpy(), rtol=1e-5, atol=1e-7)
    assert np.array_equal(tr.lens_ids[0], top.indices.numpy())


def test_final_answer_rank_and_first_top1(traced: tuple[Any, Any, Any], inf: Any) -> None:
    tr, _, _ = traced
    final = tr.lens_ids[-1, :, 0]
    for s in range(L + 1):
        for i in range(len(IDS)):
            assert (tr.final_rank[s, i] == 0) == (tr.lens_ids[s, i, 0] == final[i]) or tr.lens_p[s, i, 0] == tr.final_p[s, i]
    rank = np.array([[3, 0, 2], [0, 0, 1], [1, 0, 0], [0, 0, 0]])          # [streams, positions]
    first, stable = inf.first_top1(rank)
    assert first.tolist() == [1, 0, 2] and stable.tolist() == [3, 0, 2]


def test_activations_match_a_manual_mlp_forward(traced: tuple[Any, Any, Any]) -> None:
    tr, model, ids = traced
    ffn_in: dict[int, torch.Tensor] = {}
    handles = [
        block.ffn_norm.register_forward_hook(lambda _m, _a, out, i=i: ffn_in.__setitem__(i, out[0]))
        for i, block in enumerate(model.model.trunk)
    ]
    try:
        with torch.no_grad():
            model(input_ids=ids.unsqueeze(0), packed_doc_mask=True)
    finally:
        for h in handles:
            h.remove()
    for i, block in enumerate(model.model.trunk):
        mlp = block.ffn.ffn
        with torch.no_grad():
            x = ffn_in[i]
            manual = F.silu(x @ mlp.gate_proj.weight.T) * (x @ mlp.up_proj.weight.T)        # [T, I]
        for pos in (0, 6, len(IDS) - 1):
            np.testing.assert_allclose(tr.acts[i, pos].astype(np.float32), manual[pos].numpy(), rtol=2e-3, atol=2e-3)
        assert float(manual.abs().max()) > 1e-3                                             # not a vacuous zero match


def test_attention_matches_a_manual_forward(traced: tuple[Any, Any, Any]) -> None:
    """Recorded weights applied to the layer's own values reproduce the layer output (so they are the weights SDPA
    used), including the shared KV heads and the value residual."""
    tr, model, ids = traced
    t = len(IDS)
    seen: dict[int, dict[str, torch.Tensor]] = {}
    patched = []
    for i, block in enumerate(model.model.trunk):
        inner = block.mixer._sdpa

        def sdpa(q, k, v, attn_mask=None, is_causal=False, _i=i, _inner=inner):
            out = _inner(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
            seen[_i] = {"v": v[0].clone(), "out": out[0].clone()}
            return out

        block.mixer._sdpa = sdpa
        patched.append(block.mixer)
    try:
        with torch.no_grad():
            model(input_ids=ids.unsqueeze(0), packed_doc_mask=True)
    finally:
        for m in patched:
            del m._sdpa
    for i in range(L):
        v = seen[i]["v"].repeat_interleave(H // KV, dim=0)                    # [H, T, hd]: query head h uses KV head h // 2
        manual = torch.from_numpy(tr.attn[i].astype(np.float32)) @ v          # [H, T, hd]
        np.testing.assert_allclose(manual.numpy(), seen[i]["out"].numpy(), atol=5e-3)
        assert float(seen[i]["out"].abs().max()) > 1e-2
    ent = -(tr.attn.astype(np.float64) * np.log2(np.clip(tr.attn.astype(np.float64), 1e-30, None))).sum(axis=-1)
    np.testing.assert_allclose(tr.entropy, ent, atol=2e-2)
    assert (tr.entropy <= np.log2(np.arange(1, t + 1))[None, None, :] + 1e-4).all()


def test_doc_mask_blocks_cross_file_attention(traced: tuple[Any, Any, Any]) -> None:
    tr, _, _ = traced
    t = len(IDS)
    assert tr.doc_mask_active and tr.mask_matches_doc_ids
    assert tr.doc_ids.tolist() == DOCS
    assert tr.positions.tolist() == POS                       # RoPE positions restart at each document start
    for i in range(t):
        for j in range(t):
            want = j <= i and DOCS[i] == DOCS[j]
            assert bool(tr.allowed[i, j]) == want
            if not want:
                assert float(np.abs(tr.attn[:, :, i, j]).max()) == 0.0, (i, j)
    # a document's first token can only attend to itself
    for start in (0, 5, 10):
        assert (tr.attn[:, :, start, start] == 1.0).all() and (tr.entropy[:, :, start] == 0.0).all()
    # something inside a document does get weight (the zeros above are the mask, not a dead model)
    assert float(tr.attn[:, :, 9, 5:10].min()) > 0.0


def test_other_document_cannot_change_a_documents_results(inf: Any) -> None:
    """Behavioural proof of the mask: rewriting document 0 leaves document 1's activations, attention and lens alone."""
    model = _model()
    a = inf.trace(model, torch.tensor(IDS, dtype=torch.long))
    changed = [40, 41, 42, 43, 44] + IDS[5:]
    b = inf.trace(model, torch.tensor(changed, dtype=torch.long))
    assert np.array_equal(a.acts[:, 5:], b.acts[:, 5:])
    assert np.array_equal(a.attn[:, :, 5:, :], b.attn[:, :, 5:, :])
    assert np.array_equal(a.lens_ids[:, 5:], b.lens_ids[:, 5:]) and np.array_equal(a.lens_p[:, 5:], b.lens_p[:, 5:])
    assert not np.array_equal(a.acts[:, :5], b.acts[:, :5])


def test_plain_causal_config_has_one_document(inf: Any) -> None:
    model = _model(intra_doc_mask=False)
    tr = inf.trace(model, torch.tensor(IDS, dtype=torch.long))
    assert not tr.doc_mask_active and tr.mask_matches_doc_ids
    assert tr.doc_ids.tolist() == [0] * len(IDS)
    assert tr.positions.tolist() == list(range(len(IDS)))
    assert np.array_equal(tr.allowed, np.tril(np.ones((len(IDS), len(IDS)), dtype=bool)))
    assert float(tr.attn[:, :, 9, 0:5].min()) > 0.0           # BOS ids no longer split anything


def test_trace_rejects_bad_input(inf: Any) -> None:
    model = _model()
    with pytest.raises(inf.PromptError):
        inf.trace(model, torch.zeros((1, 4), dtype=torch.long))
    with pytest.raises(inf.PromptError):
        inf.trace(model.train(), torch.tensor(IDS, dtype=torch.long))


# ---- engine and HTTP glue (a tiny export on disk) --------------------------------------------------------------
@pytest.fixture(scope="module")
def exports(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tokenizers = pytest.importorskip("tokenizers")
    root = tmp_path_factory.mktemp("exports")
    hf = root / "tiny-0.01B" / "hf"
    hf.mkdir(parents=True)
    _model().save_pretrained(str(hf))
    vocab = {f"t{i}": i for i in range(V)}
    vocab["<|file_sep|>"] = BOS
    del vocab[f"t{BOS}"]
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="t3"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|file_sep|>"])
    tok.save(str(hf / "tokenizer.json"))
    (root / "tiny-0.01B" / "stage_receipt.json").write_text(
        json.dumps({"global_tokens": 10_000_000, "step": 7, "safetensors_sha256": "ab" * 32}), encoding="utf-8")
    (root / "not-an-export").mkdir()
    return root


PROMPT = "t7 t8 t9 <|file_sep|> t20 t21 t22 <|file_sep|> t30 t31"


def test_engine_run_and_readers(inf: Any, exports: Path) -> None:
    eng = inf.PromptEngine(exports, precision="fp32", idle_unload_s=0)
    st = eng.status()
    assert [c["name"] for c in st["checkpoints"]] == ["tiny-0.01B"]
    assert st["checkpoints"][0]["snapshot_id"] == "export_tiny-0_01B" and st["loaded"] is None
    assert st["limits"]["max_prompt_tokens"] == 512 and st["limits"]["threads"] <= 4

    meta = eng.run("tiny-0.01B", PROMPT, max_new_tokens=0)
    t = meta["n_tokens"]
    assert t == 10 and not meta["truncated"]
    assert meta["checkpoint"]["name"] == "tiny-0.01B" and meta["checkpoint"]["weights_sha256"] == "ab" * 32
    assert meta["checkpoint"]["arch"]["tied_embeddings"] is True
    assert [tk["doc"] for tk in meta["tokens"]] == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
    assert [tk["pos"] for tk in meta["tokens"]] == [0, 1, 2, 0, 1, 2, 3, 0, 1, 2]
    assert [tk["doc_start"] for tk in meta["tokens"]] == [False, False, False, True, False, False, False, True, False, False]
    assert meta["tokens"][3]["text"] == "<|file_sep|>" and meta["mask"]["doc_start_token"] == "<|file_sep|>"
    assert meta["mask"]["intra_doc_active"] and meta["mask"]["matches_doc_ids"]
    assert [d["pos_last"] for d in meta["docs"]] == [2, 3, 2]
    assert meta["timing"]["threads"] <= 4 and meta["timing"]["device"] == "cpu"
    rid = meta["run_id"]

    tok_acts = np.frombuffer(eng.acts_bytes(rid, "token", 4), dtype="<f2").reshape(L, I)
    peak = np.frombuffer(eng.acts_bytes(rid, "peak"), dtype="<f2").reshape(L, I)
    mean = np.frombuffer(eng.acts_bytes(rid, "mean"), dtype="<f2").reshape(L, I)
    full = np.stack([np.frombuffer(eng.acts_bytes(rid, "token", i), dtype="<f2").reshape(L, I) for i in range(t)], axis=1)
    assert np.array_equal(full[:, 4], tok_acts)
    mag = np.abs(full.astype(np.float32))
    np.testing.assert_allclose(np.abs(peak.astype(np.float32)), mag.max(axis=1), rtol=1e-6)
    np.testing.assert_allclose(mean.astype(np.float32), mag.mean(axis=1), rtol=2e-3, atol=1e-4)

    rows = np.frombuffer(eng.attn_rows_bytes(rid, 5), dtype="<f2").reshape(L, H, t)
    head = np.frombuffer(eng.attn_head_bytes(rid, 1, 2), dtype="<f2").reshape(t, t)
    assert np.array_equal(rows[1, 2], head[5])
    assert float(np.abs(rows[:, :, :3]).max()) == 0.0 and float(np.abs(rows[:, :, 6:]).max()) == 0.0

    info = eng.token_info(rid, 5)
    assert info["allowed_sources"] == 3 and info["entropy_max_bits"] == pytest.approx(math.log2(3), abs=1e-4)
    assert len(info["entropy_bits"]) == L and len(info["entropy_bits"][0]) == H
    assert len(info["lens"]) == L + 1 and len(info["lens"][0]["top"]) == 5
    assert info["lens"][-1]["final_rank"] == 0 and info["final"]["id"] == info["lens"][-1]["top"][0]["id"]
    assert info["lens"][info["final"]["first_top1_stream"]]["final_rank"] == 0
    assert all(s["final_rank"] == 0 for s in info["lens"][info["final"]["stable_top1_stream"]:])

    for bad in (lambda: eng.acts_bytes(rid, "token", t), lambda: eng.acts_bytes(rid, "nope"),
                lambda: eng.attn_head_bytes(rid, L, 0), lambda: eng.token_info(rid, "x")):
        with pytest.raises(inf.PromptError):
            bad()
    with pytest.raises(inf.PromptError) as gone:
        eng.token_info("0" * 16, 0)
    assert gone.value.status == 410
    with pytest.raises(inf.PromptError) as missing:
        eng.run("no-such-export", PROMPT)
    assert missing.value.status == 404
    with pytest.raises(inf.PromptError):
        eng.run("tiny-0.01B", "")
    assert eng.unload() is True and eng.status()["loaded"] is None


def test_engine_truncates_to_the_token_cap(inf: Any, exports: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inf, "MAX_PROMPT_TOKENS", 6)
    eng = inf.PromptEngine(exports, precision="fp32", idle_unload_s=0)
    meta = eng.run("tiny-0.01B", PROMPT)
    assert meta["n_tokens"] == 6 and meta["n_tokens_full"] == 10 and meta["truncated"] is True
    assert len(meta["tokens"]) == 6


def test_engine_refuses_a_concurrent_run(inf: Any, exports: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = inf.PromptEngine(exports, precision="fp32", idle_unload_s=0)
    eng.run("tiny-0.01B", PROMPT)                       # load once, outside the timed part
    entered, release = threading.Event(), threading.Event()
    real_trace = inf.trace

    def slow_trace(*a: Any, **k: Any) -> Any:
        entered.set()
        assert release.wait(30)
        return real_trace(*a, **k)

    monkeypatch.setattr(inf, "trace", slow_trace)
    result: dict[str, Any] = {}
    th = threading.Thread(target=lambda: result.setdefault("meta", eng.run("tiny-0.01B", PROMPT, max_new_tokens=0)))
    th.start()
    try:
        assert entered.wait(30)
        assert eng.status()["busy"] is True
        with pytest.raises(inf.Busy) as busy:
            eng.run("tiny-0.01B", PROMPT)
        assert busy.value.status == 409
        status, _, body = inf.handle_post(eng, "/api/prompt/run", json.dumps({"checkpoint": "tiny-0.01B", "text": PROMPT}).encode())
        assert status == 409 and "one run at a time" in json.loads(body)["error"]
        assert eng.unload() is False                    # never unloads under a running forward
    finally:
        release.set()
        th.join(30)
    assert result["meta"]["n_tokens"] == 10 and eng.status()["busy"] is False


def test_engine_low_ram_refuses_to_load(inf: Any, exports: Path) -> None:
    eng = inf.PromptEngine(exports, precision="fp32", idle_unload_s=0, free_ram_gb=lambda: 0.5)
    with pytest.raises(inf.PromptError) as err:
        eng.run("tiny-0.01B", PROMPT)
    assert err.value.status == 503 and "free RAM" in str(err.value)
    assert eng.status()["loaded"] is None


def test_engine_unloads_after_idle(inf: Any, exports: Path) -> None:
    eng = inf.PromptEngine(exports, precision="fp32", idle_unload_s=0.2)
    meta = eng.run("tiny-0.01B", PROMPT)
    assert eng.status()["loaded"]["name"] == "tiny-0.01B"
    deadline = threading.Event()
    for _ in range(100):
        if eng.status()["loaded"] is None:
            break
        deadline.wait(0.1)
    assert eng.status()["loaded"] is None
    # the finished run stays readable without the model
    assert len(eng.token_info(meta["run_id"], 0)["lens"]) == L + 1


def test_http_glue(inf: Any, exports: Path) -> None:
    eng = inf.PromptEngine(exports, precision="fp32", idle_unload_s=0)
    status, ctype, body = inf.handle_get(eng, "/api/prompt/status", "")
    assert status == 200 and ctype.startswith("application/json") and json.loads(body)["available"] is True
    for raw in (b"\xff", b"[]", b"{}"):
        assert inf.handle_post(eng, "/api/prompt/run", raw)[0] == 400
    assert inf.handle_post(eng, "/api/prompt/other", b"{}")[0] == 404
    status, _, body = inf.handle_post(
        eng, "/api/prompt/run", json.dumps({"checkpoint": "tiny-0.01B", "text": PROMPT, "max_new_tokens": 0}).encode())
    assert status == 200
    rid = json.loads(body)["run_id"]
    status, ctype, body = inf.handle_get(eng, "/api/prompt/acts", f"run={rid}&scope=token&pos=2")
    assert status == 200 and ctype == "application/octet-stream" and len(body) == L * I * 2
    status, _, body = inf.handle_get(eng, "/api/prompt/attn", f"run={rid}&pos=2")
    assert status == 200 and len(body) == L * H * 10 * 2
    status, _, body = inf.handle_get(eng, "/api/prompt/attn_head", f"run={rid}&layer=0&head=3")
    assert status == 200 and len(body) == 10 * 10 * 2
    assert inf.handle_get(eng, "/api/prompt/token", f"run={rid}&pos=99")[0] == 400
    assert inf.handle_get(eng, "/api/prompt/token", "run=nope&pos=0")[0] == 410
    assert inf.handle_get(eng, "/api/prompt/nope", "")[0] == 404


# --------------------------------------------------------------------------------------------------------------
# Frontend (prompt_mode.js) and the server routes around it
# --------------------------------------------------------------------------------------------------------------
MAP_DIR = REPO_ROOT / "orrery-zero" / "ops" / "neural_map"
PROMPT_JS = MAP_DIR / "prompt_mode.js"
INDEX_HTML = MAP_DIR / "index.html"
PROMPT_JS_TEST = Path(__file__).resolve().parent / "js" / "prompt_mode.test.mjs"
PROMPT_PAGE_JS_TEST = Path(__file__).resolve().parent / "js" / "prompt_mode_page.test.mjs"
PROMPT_COMPARE_JS_TEST = Path(__file__).resolve().parent / "js" / "prompt_mode_compare.test.mjs"


def test_prompt_mode_node_unit_tests_pass() -> None:
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.fail("node is not on PATH: the prompt-mode front-end tests cannot run (this is a failure, not a skip)")
    assert PROMPT_JS_TEST.is_file(), PROMPT_JS_TEST
    assert PROMPT_PAGE_JS_TEST.is_file(), PROMPT_PAGE_JS_TEST
    assert PROMPT_COMPARE_JS_TEST.is_file(), PROMPT_COMPARE_JS_TEST
    proc = subprocess.run(
        [node, "--test", "--test-reporter=tap", str(PROMPT_JS_TEST), str(PROMPT_PAGE_JS_TEST), str(PROMPT_COMPARE_JS_TEST)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(REPO_ROOT), timeout=180,
    )
    out = proc.stdout + "\n" + proc.stderr
    counts = {k: int(v) for k, v in re.findall(r"^# (tests|pass|fail|cancelled|skipped|todo) (\d+)$", out, re.M)}
    assert proc.returncode == 0, f"node --test failed (exit {proc.returncode}):\n{out[-6000:]}"
    # exit 0 with nothing run would also look green: require the real suite, fully passing
    assert counts.get("tests", 0) >= 95, f"expected the three node suites to run their tests, got {counts}:\n{out[-2000:]}"
    assert counts.get("pass") == counts.get("tests"), counts
    assert counts.get("fail") == 0 and counts.get("cancelled") == 0 and counts.get("skipped") == 0, counts


def test_index_html_publishes_what_prompt_mode_uses() -> None:
    import re

    html = INDEX_HTML.read_text(encoding="utf-8")
    js = PROMPT_JS.read_text(encoding="utf-8")
    # loaded after the page's own module, from the same origin
    tag = '<script type="module" src="/prompt_mode.js"></script>'
    assert html.count(tag) == 1 and html.index(tag) > html.index("window.__orreryPromptHost = {")
    host = re.search(r"window\.__orreryPromptHost = \{(.*?)\n\};", html, re.S)
    assert host, "index.html must publish window.__orreryPromptHost"
    published = set(re.findall(r"\b([A-Za-z_]\w*)\b", host.group(1)))
    used = re.search(r"const \{([^}]*)\} = host;", js)
    assert used, "prompt_mode.js must destructure its host"
    names = [n.strip() for n in used.group(1).split(",") if n.strip()]
    names += re.findall(r"\bhost\.(\w+)", js) + re.findall(r"\bconsts\.(\w+)", js)
    assert len(names) >= 15, names
    missing = sorted({n for n in names if n not in published})
    assert not missing, f"prompt_mode.js uses host members index.html does not publish: {missing}"
    # the one call site in the page
    assert "promptHeadHook(qBase, kvBase)" in html
    # every page element prompt_mode.js looks up exists in index.html; ids it creates itself start with pm-
    ids = set(re.findall(r"getElementById\('([^']+)'\)", js))
    ids |= set(re.findall(r"QUIET = \[([^\]]+)\]", js) and re.findall(r"'([^']+)'", re.search(r"QUIET = \[([^\]]+)\]", js).group(1)))
    for sel in re.findall(r"document\.querySelector\('([^']+)'\)", js):
        ids |= set(re.findall(r"#([A-Za-z][\w-]*)", sel))
    page_ids = {i for i in ids if not i.startswith("pm-")}
    assert {"chk-neurons", "chk-circuits", "chk-pulses", "topbar", "left-dock"} <= page_ids, page_ids
    for i in sorted(page_ids):
        assert f'id="{i}"' in html, f"prompt_mode.js looks up #{i}, which index.html does not have"
    # and nothing prompt_mode.js creates collides with an id of the page
    for i in set(re.findall(r"id: '([^']+)'", js)):
        assert i.startswith("pm-") and f'id="{i}"' not in html, i


@pytest.fixture()
def live_server(exports: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The real neural-map HTTP handler on an ephemeral loopback port, with the tiny export as its only checkpoint."""
    import threading as _threading
    from http.server import ThreadingHTTPServer

    monkeypatch.syspath_prepend(str(MAP_DIR))
    name = "neural_map_server_under_test"
    spec = importlib.util.spec_from_file_location(name, str(MAP_DIR / "server.py"))
    assert spec is not None and spec.loader is not None
    srv_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, srv_mod)
    spec.loader.exec_module(srv_mod)
    assert srv_mod.inference is not None, srv_mod._PROMPT_IMPORT_ERROR
    srv_mod.configure_paths(tmp_path)
    srv_mod.EXPORTS_DIR = exports
    srv_mod._PROMPT_ENGINE = srv_mod.inference.PromptEngine(exports, precision="fp32", idle_unload_s=0)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.NeuralMapHandler)
    thread = _threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv_mod, f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)


def _http(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, str, bytes]:
    import urllib.error
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with opener.open(req, timeout=60) as res:
            return res.status, res.headers.get("Content-Type", ""), res.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


def test_server_routes_serve_the_frontend_and_guard_the_run(live_server: tuple[Any, str]) -> None:
    srv_mod, base = live_server
    status, ctype, body = _http(base + "/prompt_mode.js")
    assert status == 200 and ctype.startswith("application/javascript") and body == PROMPT_JS.read_bytes()
    status, _, body = _http(base + "/api/prompt/status")
    st = json.loads(body)
    assert status == 200 and [c["name"] for c in st["checkpoints"]] == ["tiny-0.01B"] and st["loaded"] is None
    payload = json.dumps({"checkpoint": "tiny-0.01B", "text": PROMPT, "max_new_tokens": 0}).encode()
    # a run is a POST and needs the page's CSRF token: no token, a wrong token and a GET are all refused
    assert _http(base + "/api/prompt/run", data=payload, headers={"Content-Type": "application/json"})[0] == 403
    assert _http(base + "/api/prompt/run", data=payload, headers={"X-Orrery-Token": "wrong"})[0] == 403
    assert _http(base + "/api/prompt/run")[0] == 404
    assert json.loads(_http(base + "/api/prompt/status")[2])["run_id"] is None      # none of them ran anything
    good = {"Content-Type": "application/json", "X-Orrery-Token": srv_mod.CSRF_TOKEN}
    # An oversized body is refused from its Content-Length alone, before any of it is read. The length is declared
    # and no body is sent: actually sending 256 KB races the server's close and aborts the connection on Windows.
    import http.client
    import urllib.parse

    netloc = urllib.parse.urlsplit(base).netloc
    conn = http.client.HTTPConnection(netloc, timeout=60)
    try:
        conn.putrequest("POST", "/api/prompt/run")
        for key, value in {**good, "Content-Length": str(srv_mod.PROMPT_MAX_BODY + 1)}.items():
            conn.putheader(key, value)
        conn.endheaders()
        assert conn.getresponse().status == 413
    finally:
        conn.close()
    status, _, body = _http(base + "/api/prompt/run", data=payload, headers=good)
    assert status == 200, body
    meta = json.loads(body)
    assert meta["n_tokens"] == 10 and len(meta["docs"]) == 3 and meta["mask"]["matches_doc_ids"] is True
    status, ctype, body = _http(base + f"/api/prompt/acts?run={meta['run_id']}&scope=mean")
    assert status == 200 and ctype == "application/octet-stream" and len(body) == L * I * 2
    info = json.loads(_http(base + f"/api/prompt/token?run={meta['run_id']}&pos=9")[2])
    assert len(info["lens"]) == L + 1 and len(info["entropy_bits"]) == L and len(info["entropy_bits"][0]) == H
    assert info["allowed_sources"] == 3            # document 2 is "<|file_sep|> t30 t31": position 9 sees exactly those
    # the same route with generation settings: output tokens come back in the same token list
    gen_payload = json.dumps({"checkpoint": "tiny-0.01B", "text": PROMPT, "max_new_tokens": 4}).encode()
    status, _, body = _http(base + "/api/prompt/run", data=gen_payload, headers=good)
    assert status == 200, body
    meta = json.loads(body)
    assert meta["prompt_len"] == 10 and meta["output_len"] == 4 and meta["n_tokens"] == 14
    assert [tk.get("output", False) for tk in meta["tokens"]] == [False] * 10 + [True] * 4
    bad_payload = json.dumps({"checkpoint": "tiny-0.01B", "text": PROMPT, "max_new_tokens": 257}).encode()
    assert _http(base + "/api/prompt/run", data=bad_payload, headers=good)[0] == 400


# --------------------------------------------------------------------------------------------------------------
# Review round 2: the mask self-check, unsupported architectures, error text
# --------------------------------------------------------------------------------------------------------------
def test_mask_self_check_catches_a_plain_causal_mask(inf: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """RED proof for the self-check. If the model applied a plain causal mask to a multi-document prompt, the mask is
    still "causal AND same document" for the one document it implies, so comparing the mask with itself passes.
    The check must also compare the document partition with the one the <|file_sep|> ids define."""
    import orrery.modeling_orrery as mo

    model = _model()
    ids = torch.tensor(IDS, dtype=torch.long)
    assert inf.trace(model, ids).mask_matches_doc_ids is True                 # the honest model passes

    def causal_only(self: Any) -> torch.Tensor:
        t = self.doc_ids.shape[1]
        return torch.ones(t, t, dtype=torch.bool).tril().view(1, 1, t, t)

    monkeypatch.setattr(mo._AttnForwardCtx, "dense_mask", causal_only)
    broken = inf.trace(model, ids)
    assert broken.doc_ids.tolist() == [0] * len(IDS)                          # read back from the mask: one document
    idx = np.arange(len(IDS))
    assert bool(((idx[:, None] >= idx[None, :]) == broken.allowed).all())     # ... and self-consistent with it
    assert float(np.abs(broken.attn[:, :, 9, :5]).max()) > 0.0                # attention really crossed the file boundary
    assert broken.mask_matches_doc_ids is False


def test_mask_self_check_units(inf: Any) -> None:
    ids = np.array(IDS, dtype=np.int64)
    docs, pos = np.array(DOCS, dtype=np.int64), np.array(POS, dtype=np.int64)
    idx = np.arange(len(IDS))
    allowed = (idx[:, None] >= idx[None, :]) & (docs[:, None] == docs[None, :])
    assert inf.mask_self_check(allowed, docs, pos, ids, BOS, True) is True
    # a leading document start does not shift the partition
    lead = np.array([BOS, 7, 8, BOS, 9], dtype=np.int64)
    d2, p2, i2 = np.array([0, 0, 0, 1, 1]), np.array([0, 1, 2, 0, 1]), np.arange(5)
    a2 = (i2[:, None] >= i2[None, :]) & (d2[:, None] == d2[None, :])
    assert inf.mask_self_check(a2, d2, p2, lead, BOS, True) is True
    # positions that do not restart per document
    assert inf.mask_self_check(allowed, docs, idx, ids, BOS, True) is False
    # one leaked cell across a boundary
    leak = allowed.copy()
    leak[6, 2] = True
    assert inf.mask_self_check(leak, docs, pos, ids, BOS, True) is False
    # a partition that is self-consistent but split in the wrong place
    wrong = np.array([0] * 4 + [1] * 6 + [2] * 4, dtype=np.int64)
    wrong_allowed = (idx[:, None] >= idx[None, :]) & (wrong[:, None] == wrong[None, :])
    wrong_first = np.r_[True, np.diff(wrong) != 0]
    wrong_pos = idx - np.maximum.accumulate(np.where(wrong_first, idx, 0))
    assert inf.mask_self_check(wrong_allowed, wrong, wrong_pos, ids, BOS, True) is False
    # the plain causal regime: one document, positions 0..T-1, the document-start id means nothing
    causal = idx[:, None] >= idx[None, :]
    assert inf.mask_self_check(causal, np.zeros(len(IDS), dtype=np.int64), idx, ids, BOS, False) is True
    assert inf.mask_self_check(causal, np.zeros(len(IDS), dtype=np.int64), idx, ids, BOS, True) is False


def test_trace_refuses_stacks_that_are_not_one_plain_pass(inf: Any) -> None:
    ids = torch.tensor(IDS, dtype=torch.long)
    assert _model().model.split_blockers() == []                      # the plain model the other tests trace
    for attr, value, word in (("num_recursions", 2, "num_recursions=2"), ("unet_skips", True, "unet_skips")):
        model = _model()
        setattr(model.config, attr, value)
        with pytest.raises(inf.PromptError, match=word) as exc:
            inf.trace(model, ids)
        assert exc.value.status == 422
    # every feature the model itself lists as making the stack non-linear is refused (model.model.split_blockers())
    for attr, word in (("adaptive_loop", "adaptive_loop"), ("pkm", "use_pkm_memory"), ("loop_cond", "use_loop_cond"),
                       ("mor_router", "use_mor_gating"), ("value_res_gate", "use_value_residual"),
                       ("unet_skip_gates", "unet_skips")):
        model = _model()
        setattr(model.model, attr, torch.nn.Identity())
        with pytest.raises(inf.PromptError, match=word) as exc:
            inf.trace(model, ids)
        assert exc.value.status == 422
    # dropout does nothing in eval mode, which is the only mode trace() accepts: not a reason to refuse
    model = _model()
    model.config.resid_dropout = 0.1
    assert inf.trace(model, ids).acts.shape[0] == L


def test_internal_errors_do_not_reach_the_page_with_local_paths(inf: Any, exports: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    eng = inf.PromptEngine(exports, precision="fp32", idle_unload_s=0)
    secret = str(exports / "tiny-0.01B" / "hf" / "model.safetensors")

    def boom(*_a: Any, **_k: Any) -> Any:
        raise OSError(f"cannot read {secret}")

    monkeypatch.setattr(eng, "run", boom)
    status, _, body = inf.handle_post(eng, "/api/prompt/run", json.dumps({"checkpoint": "tiny-0.01B", "text": PROMPT}).encode())
    assert status == 500
    text = json.loads(body)["error"]
    assert text == "internal error (OSError); the details are in the server log"
    assert str(exports) not in body.decode("utf-8") and "safetensors" not in text
    monkeypatch.setattr(eng, "status", boom)
    status, _, body = inf.handle_get(eng, "/api/prompt/status", "")
    assert status == 500 and str(exports) not in body.decode("utf-8")
    assert secret in capsys.readouterr().err                                   # the detail is kept, on the server side


def test_gpu_is_hidden_unconditionally() -> None:
    src = INFERENCE_PY.read_text(encoding="utf-8")
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "-1"' in src and "setdefault(\"CUDA_VISIBLE_DEVICES\"" not in src
    assert src.index('os.environ["CUDA_VISIBLE_DEVICES"] = "-1"') < src.index("import torch")


# --------------------------------------------------------------------------------------------------------------
# Generated output: the continuation, its stop reasons, and where each token's probability comes from
# --------------------------------------------------------------------------------------------------------------
CK = "tiny-0.01B"


def _engine(inf: Any, exports: Path, **kw: Any) -> Any:
    return inf.PromptEngine(exports, precision="fp32", idle_unload_s=kw.pop("idle_unload_s", 0), **kw)


def _out_ids(meta: dict[str, Any]) -> list[int]:
    return [tk["id"] for tk in meta["tokens"][meta["prompt_len"]:]]


def test_greedy_generation_is_deterministic_and_takes_the_top_token(inf: Any, exports: Path) -> None:
    eng = _engine(inf, exports)
    a = eng.run(CK, PROMPT, max_new_tokens=12)
    b = eng.run(CK, PROMPT, max_new_tokens=12)
    assert a["output_len"] == 12 and a["n_tokens"] == 22 and a["prompt_len"] == 10
    assert _out_ids(a) == _out_ids(b) == a["output"]["ids"]
    assert a["stop_reason"] == "max_new_tokens" and a["output"]["start"] == 10
    g = a["generation"]
    assert g["mode"] == "greedy" and g["temperature"] == 0.0 and g["seed"] is None and g["max_new_tokens"] == 12
    assert g["decode"] == "kv_cache" and g["context_start"] == 7        # the last <|file_sep|> of the prompt
    for tk in a["tokens"][10:]:
        assert tk["output"] is True and tk["gen"]["mode"] == "greedy" and tk["gen"]["rank"] == 0
        assert tk["gen"]["top"][0]["id"] == tk["id"] and tk["gen"]["top"][0]["chosen"] is True
        assert tk["gen"]["p"] == tk["gen"]["top"][0]["p"] and tk["gen"]["p_sampling"] is None
        assert len(tk["gen"]["top"]) == 5 and sum(alt["chosen"] for alt in tk["gen"]["top"]) == 1
    assert all("output" not in tk and "gen" not in tk for tk in a["tokens"][:10])
    assert a["output"]["text"] == " ".join(f"t{i}" for i in _out_ids(a))
    # a seed is ignored by a greedy run, and says so
    c = eng.run(CK, PROMPT, max_new_tokens=12, seed=99)
    assert _out_ids(c) == _out_ids(a) and c["generation"]["seed"] is None
    t = a["timing"]
    assert t["generate_s"] > 0 and t["trace_s"] > 0 and t["tokens_per_s"] == pytest.approx(12 / t["generate_s"], rel=0.05)


def test_sampled_run_is_reproducible_with_its_seed(inf: Any, exports: Path) -> None:
    eng = _engine(inf, exports)
    kw = dict(max_new_tokens=24, temperature=1.5, top_p=0.95)
    a = eng.run(CK, PROMPT, seed=1234, **kw)
    b = eng.run(CK, PROMPT, seed=1234, **kw)
    assert _out_ids(a) == _out_ids(b) and a["stop_reason"] == b["stop_reason"]
    assert [tk["gen"] for tk in a["tokens"][10:]] == [tk["gen"] for tk in b["tokens"][10:]]
    g = a["generation"]
    assert g["mode"] == "sampled" and g["seed"] == 1234 and g["temperature"] == 1.5 and g["top_p"] == 0.95
    others = [_out_ids(eng.run(CK, PROMPT, seed=s, **kw)) for s in (1, 2, 3)]
    assert any(o != _out_ids(a) for o in others)                       # the seed really drives the draw
    assert any(tk["gen"]["rank"] > 0 for tk in a["tokens"][10:])       # ... and it is not greedy in disguise
    for tk in a["tokens"][10:]:
        assert tk["gen"]["mode"] == "sampled" and 0.0 < tk["gen"]["p_sampling"] <= 1.0
    # no seed given: the server draws one, reports it, and that seed reproduces the run
    c = eng.run(CK, PROMPT, **kw)
    seed = c["generation"]["seed"]
    assert isinstance(seed, int) and 0 <= seed <= inf.MAX_SEED
    assert _out_ids(eng.run(CK, PROMPT, seed=seed, **kw)) == _out_ids(c)


def test_top_p_truncates_the_sampling_distribution(inf: Any, exports: Path) -> None:
    eng = _engine(inf, exports)
    greedy = eng.run(CK, PROMPT, max_new_tokens=8)
    # a nucleus so small that only the top token is left: sampling must then equal greedy, with p_sampling 1
    tight = eng.run(CK, PROMPT, max_new_tokens=8, temperature=1.0, top_p=1e-6, seed=7)
    assert _out_ids(tight) == _out_ids(greedy)
    assert all(tk["gen"]["p_sampling"] == 1.0 and tk["gen"]["mode"] == "sampled" for tk in tight["tokens"][10:])
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    p = torch.softmax(logits, dim=-1)
    d = inf._sampling_dist(logits, 1.0, float(p[0]) + 0.01)             # needs the second token to reach the mass
    assert d[2] == 0 and d[3] == 0 and float(d.sum()) == pytest.approx(1.0)
    assert float(d[0] / d[1]) == pytest.approx(float(p[0] / p[1]), rel=1e-5)
    np.testing.assert_allclose(inf._sampling_dist(logits, 0.5, 1.0).numpy(), torch.softmax(logits / 0.5, -1).numpy(), rtol=1e-6)


def test_generate_stop_reasons_eos_file_sep_and_cap(inf: Any) -> None:
    model = _model()
    ids = torch.tensor(IDS, dtype=torch.long)
    greedy = inf.generate(model, ids, max_new_tokens=10)
    assert greedy.stop_reason == "max_new_tokens" and len(greedy.ids) == 10 and len(greedy.steps) == 10
    # a seeded sampled run gives a sequence with different tokens in it (the tiny model's greedy output repeats one);
    # the same seed replays it, so a stop id placed at step k must end the run exactly there
    kw: dict[str, Any] = dict(temperature=1.5, seed=3)
    free = inf.generate(model, ids, max_new_tokens=10, **kw)
    assert free.stop_reason == "max_new_tokens" and len(free.ids) == 10
    changes = [k for k in range(1, 10) if free.ids[k] not in free.ids[:k]]
    assert changes, f"the sampled output never changes token: {free.ids}"
    k = changes[0]                                          # the first step whose token has not been produced before
    eos = inf.generate(model, ids, max_new_tokens=10, eos_id=free.ids[k], **kw)
    assert eos.stop_reason == "eos" and eos.ids == free.ids[:k + 1]      # the stop token is the last output token
    sep = inf.generate(model, ids, max_new_tokens=10, file_sep_ids=(free.ids[k],), **kw)
    assert sep.stop_reason == "file_sep" and sep.ids == free.ids[:k + 1]
    # a stop token produced on the very last allowed step is still a stop, not "the cap"
    assert inf.generate(model, ids, max_new_tokens=k + 1, eos_id=free.ids[k], **kw).stop_reason == "eos"
    assert inf.generate(model, ids, max_new_tokens=k, eos_id=free.ids[k], **kw).stop_reason == "max_new_tokens"
    none = inf.generate(model, ids, max_new_tokens=0)
    assert none.ids == [] and none.steps == [] and none.stop_reason is None
    with pytest.raises(inf.PromptError):
        inf.generate(model.train(), ids, max_new_tokens=2)


def test_engine_reaches_each_stop_reason(inf: Any, exports: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(inf, exports)
    assert eng.run(CK, PROMPT, max_new_tokens=12)["stop_reason"] == "max_new_tokens"
    # a seeded sampled run that reaches the cap, replayed below with one of its tokens declared the EOS id
    kw: dict[str, Any] = {}
    for seed in range(64):
        kw = dict(max_new_tokens=12, temperature=1.5, seed=seed)
        cap = eng.run(CK, PROMPT, **kw)
        if cap["stop_reason"] == "max_new_tokens":
            break
    assert cap["stop_reason"] == "max_new_tokens" and cap["output_len"] == 12
    assert cap["output"]["stop_token_included"] is False
    out = _out_ids(cap)
    k = next(i for i in range(1, 12) if out[i] not in out[:i])
    # EOS: the model's own end-of-sequence id, read from its config at run time
    monkeypatch.setattr(eng._model.config, "eos_token_id", out[k])
    eos = eng.run(CK, PROMPT, **kw)
    assert eos["stop_reason"] == "eos" and eos["output_len"] == k + 1 and _out_ids(eos) == out[:k + 1]
    assert eos["output"]["stop_token_included"] is True
    assert eos["output"]["text"] == " ".join(f"t{i}" for i in out[:k])      # the readable text leaves the stop token out
    assert eos["tokens"][-1]["id"] == out[k] and eos["n_tokens"] == 10 + k + 1
    monkeypatch.undo()
    # <|file_sep|> (id 5 here, the document boundary): sampled runs reach it; the first seed that does is checked
    hit = None
    for seed in range(64):
        m = eng.run(CK, PROMPT, max_new_tokens=40, temperature=1.5, seed=seed)
        if m["stop_reason"] == "file_sep":
            hit = m
            break
    assert hit is not None, "no seed in 0..63 produced <|file_sep|>"
    assert hit["tokens"][-1]["id"] == BOS and hit["tokens"][-1]["text"] == "<|file_sep|>" and hit["tokens"][-1]["doc_start"]
    assert BOS not in _out_ids(hit)[:-1] and hit["output"]["stop_token_included"] is True
    assert "<|file_sep|>" not in hit["output"]["text"]
    assert hit["generation"]["file_sep_ids"] == [BOS] and hit["generation"]["eos_id"] == 2
    assert hit["docs"][-1]["start"] == hit["n_tokens"] - 1          # the trace sees it as the start of a new document
    assert hit["mask"]["matches_doc_ids"] is True


def test_window_and_cap_enforcement(inf: Any, exports: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(inf, exports)
    assert eng.status()["limits"]["max_new_tokens"] == 256 and eng.status()["limits"]["default_max_new_tokens"] == 48
    assert eng.status()["limits"]["min_temperature"] == 0.001 and eng.status()["limits"]["max_temperature"] == 5.0
    # default: 48 new tokens when the request does not say
    default = eng.run(CK, PROMPT)
    assert default["generation"]["max_new_tokens"] == 48 and default["output_len"] <= 48
    assert default["output_len"] == 48 or default["stop_reason"] in ("eos", "file_sep")
    with pytest.raises(inf.PromptError) as over:
        eng.run(CK, PROMPT, max_new_tokens=257)
    assert over.value.status == 400 and "0..256" in str(over.value)
    # prompt + output stays inside the token window: 10 prompt tokens in a 13-token window leave room for 3
    monkeypatch.setattr(inf, "MAX_PROMPT_TOKENS", 13)
    m = eng.run(CK, PROMPT, max_new_tokens=12)
    assert m["n_tokens"] == 13 and m["output_len"] == 3 and m["stop_reason"] == "window"
    assert m["generation"]["budget"] == 3 and m["generation"]["max_new_tokens"] == 12
    # the cap is the binding limit when it is the smaller one
    m = eng.run(CK, PROMPT, max_new_tokens=2)
    assert m["output_len"] == 2 and m["stop_reason"] == "max_new_tokens"
    # a prompt that fills (or overflows) the window leaves no room: nothing is generated, and the reason is given
    monkeypatch.setattr(inf, "MAX_PROMPT_TOKENS", 10)
    full = eng.run(CK, PROMPT, max_new_tokens=12)
    assert full["n_tokens"] == 10 and full["output_len"] == 0 and full["stop_reason"] == "window" and not full["truncated"]
    monkeypatch.setattr(inf, "MAX_PROMPT_TOKENS", 6)
    cut = eng.run(CK, PROMPT, max_new_tokens=12)
    assert cut["n_tokens"] == 6 and cut["truncated"] is True and cut["output_len"] == 0 and cut["stop_reason"] == "window"


@pytest.mark.parametrize("field,value", [
    ("max_new_tokens", -1), ("max_new_tokens", 257), ("max_new_tokens", 1.5), ("max_new_tokens", "8"),
    ("max_new_tokens", True), ("max_new_tokens", [8]),
    ("temperature", -0.1), ("temperature", 5.01), ("temperature", "hot"), ("temperature", True),
    ("temperature", float("nan")), ("temperature", float("inf")),
    # an integer too large for a float (OverflowError in float()), and positive temperatures so small that
    # logits / T overflows: all refused up front, never a 500 after the model has loaded
    ("temperature", 10 ** 400), ("temperature", -(10 ** 400)), ("temperature", 1e-39), ("temperature", 1e-300),
    ("temperature", 9.9e-4), ("temperature", 5e-324),
    ("top_p", 0), ("top_p", -0.5), ("top_p", 1.01), ("top_p", "0.9"), ("top_p", float("nan")),
    ("top_p", 10 ** 400), ("max_new_tokens", 10 ** 400), ("seed", 10 ** 400),
    ("seed", -1), ("seed", 2 ** 32), ("seed", 1.5), ("seed", "7"), ("seed", False),
])
def test_bad_generation_params_are_400(inf: Any, exports: Path, field: str, value: Any) -> None:
    eng = _engine(inf, exports)
    body = json.dumps({"checkpoint": CK, "text": PROMPT, field: value}).encode()      # json writes NaN / Infinity as such
    status, _, answer = inf.handle_post(eng, "/api/prompt/run", body)
    assert status == 400, (field, value, answer)
    assert field in json.loads(answer)["error"]
    assert eng.status()["loaded"] is None and eng.status()["run_id"] is None       # refused before any work


def test_generation_params_at_their_limits_are_accepted(inf: Any, exports: Path) -> None:
    eng = _engine(inf, exports)
    for extra in ({"max_new_tokens": 0}, {"max_new_tokens": 3, "temperature": 0, "top_p": 1, "seed": 0},
                  {"max_new_tokens": 3, "temperature": 5.0, "top_p": 0.01, "seed": 2 ** 32 - 1},
                  {"max_new_tokens": 6, "temperature": 0.001, "top_p": 1e-300, "seed": 1},      # the smallest allowed
                  {"max_new_tokens": 6, "temperature": 0.001, "top_p": 1, "seed": 1},
                  {"max_new_tokens": None, "temperature": None, "top_p": None, "seed": None}):
        body = json.dumps({"checkpoint": CK, "text": PROMPT, **extra}).encode()
        status, _, answer = inf.handle_post(eng, "/api/prompt/run", body)
        assert status == 200, (extra, answer)
    assert inf.parse_generation() == inf.GenSettings(48, 0.0, 1.0, None)


def test_max_new_tokens_zero_is_the_run_without_generation(inf: Any, exports: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(inf, exports)

    def no_generation(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("generate() must not be called for max_new_tokens=0")

    monkeypatch.setattr(inf, "generate", no_generation)
    meta = eng.run(CK, PROMPT, max_new_tokens=0)
    rid = meta["run_id"]
    assert meta["n_tokens"] == meta["prompt_len"] == 10 and meta["output_len"] == 0 and meta["stop_reason"] is None
    assert meta["output"] == {"start": 10, "text": "", "ids": [], "stop_token_included": False}
    assert meta["generation"]["decode"] is None and meta["generation"]["trace_check"] is None
    assert meta["timing"]["generate_s"] == 0.0 and meta["timing"]["tokens_per_s"] is None
    # every field a run had before generation existed is there, with the values a plain trace of the prompt gives
    for key in ("schema", "run_id", "utc", "checkpoint", "n_tokens", "n_tokens_full", "truncated", "tokens", "docs",
                "mask", "shapes", "act_scale", "timing"):
        assert key in meta, key
    assert all(set(tk) == {"i", "id", "text", "shown", "doc", "pos", "doc_start"} for tk in meta["tokens"])
    ids = torch.tensor([tk["id"] for tk in meta["tokens"]], dtype=torch.long)
    ref = inf.trace(eng._model, ids)
    full = np.stack([np.frombuffer(eng.acts_bytes(rid, "token", i), dtype="<f2").reshape(L, I) for i in range(10)], axis=1)
    assert np.array_equal(full, ref.acts)
    rows = np.stack([np.frombuffer(eng.attn_rows_bytes(rid, i), dtype="<f2").reshape(L, H, 10) for i in range(10)], axis=2)
    assert np.array_equal(rows, ref.attn)
    for i in (0, 4, 9):
        info = eng.token_info(rid, i)
        assert [t["id"] for t in info["lens"][-1]["top"]] == ref.lens_ids[-1, i].tolist()
    # and a generating run leaves the prompt positions of the trace unchanged (causal: later tokens cannot reach back)
    monkeypatch.undo()
    gen = eng.run(CK, PROMPT, max_new_tokens=6)
    assert gen["tokens"][:10] == meta["tokens"]
    again = np.stack([np.frombuffer(eng.acts_bytes(gen["run_id"], "token", i), dtype="<f2").reshape(L, I) for i in range(10)], axis=1)
    np.testing.assert_allclose(again.astype(np.float32), ref.acts.astype(np.float32), rtol=2e-3, atol=2e-4)


def test_chosen_probability_and_alternatives_come_from_position_t_minus_1(inf: Any, exports: Path) -> None:
    """Independent check of every output token: a fresh packed-row forward of everything before position t gives, at
    its last position (t-1), the probability and the top-5 the run stored for token t. The prompt has two document
    starts, so this is also the proof that generating from the last document alone is the packed-row regime."""
    eng = _engine(inf, exports)
    for kw in ({}, {"temperature": 1.3, "top_p": 0.9, "seed": 5}):
        meta = eng.run(CK, PROMPT, max_new_tokens=9, **kw)
        model = eng._model
        ids = [tk["id"] for tk in meta["tokens"]]
        assert meta["output_len"] >= 3
        for tk in meta["tokens"][meta["prompt_len"]:]:
            t = tk["i"]
            assert tk["gen"]["from_pos"] == t - 1
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids[:t]]), packed_doc_mask=True).logits[0, -1].float()
            p = torch.softmax(logits, dim=-1)
            top = torch.topk(p, 5)
            assert [a["id"] for a in tk["gen"]["top"]] == top.indices.tolist()
            np.testing.assert_allclose([a["p"] for a in tk["gen"]["top"]], top.values.numpy(), atol=2e-6)
            assert tk["gen"]["p"] == pytest.approx(float(p[tk["id"]]), abs=2e-6)
            assert tk["gen"]["rank"] == int((p > p[tk["id"]]).sum())
            if kw:
                want = inf._sampling_dist(logits, kw["temperature"], kw["top_p"])
                assert tk["gen"]["p_sampling"] == pytest.approx(float(want[tk["id"]]), abs=2e-6)
                assert tk["gen"]["p_sampling"] > 0.0
            # the stored step equals what the page reads for position t-1 (last residual stream of the trace),
            # and is not what the trace holds for position t itself
            lens_prev = eng.token_info(meta["run_id"], t - 1)["lens"][-1]["top"]
            assert [a["id"] for a in lens_prev] == [a["id"] for a in tk["gen"]["top"]]
            np.testing.assert_allclose([a["p"] for a in lens_prev], [a["p"] for a in tk["gen"]["top"]], atol=2e-6)
        own = [[a["p"] for a in eng.token_info(meta["run_id"], tk["i"])["lens"][-1]["top"]]
               for tk in meta["tokens"][meta["prompt_len"]:]]
        stored = [[a["p"] for a in tk["gen"]["top"]] for tk in meta["tokens"][meta["prompt_len"]:]]
        assert own != stored                                             # an off-by-one would make these equal
        check = meta["generation"]["trace_check"]
        assert check["top1_match"] is True and check["max_abs_dp"] < 1e-5


def test_kv_cache_and_recompute_generate_the_same(inf: Any) -> None:
    for cfg in ({}, {"intra_doc_mask": False}):
        model = _model(**cfg)
        ids = torch.tensor(IDS, dtype=torch.long)
        for kw in ({}, {"temperature": 1.2, "top_p": 0.9, "seed": 11}):
            fast = inf.generate(model, ids, max_new_tokens=8, kv_cache=True, **kw)
            slow = inf.generate(model, ids, max_new_tokens=8, kv_cache=False, **kw)
            assert fast.decode == "kv_cache" and slow.decode == "recompute"
            assert fast.ids == slow.ids
            np.testing.assert_allclose([s["p"] for s in fast.steps], [s["p"] for s in slow.steps], atol=2e-6)
            assert fast.context_start == (10 if not cfg else 0)        # the last document start, or everything
            if kw and not cfg:
                # this sampled run emits the document-start id mid-way and (with no stop ids given) carries on:
                # both paths must start a new document there
                assert BOS in fast.ids[:-1], fast.ids
    # a model that refuses the cache is generated from by recomputing (kv_cache=None), or refused when it is required
    model = _model()
    real_forward = model.forward
    ids = torch.tensor(IDS, dtype=torch.long)
    want = inf.generate(model, ids, max_new_tokens=5)
    assert want.decode == "kv_cache" and want.decode_reason is None
    assert inf.generate(model, ids, max_new_tokens=5, kv_cache=False).decode_reason == "the caller asked for no cache"

    def not_implemented(*a: Any, **k: Any) -> Any:
        if k.get("use_cache"):
            raise NotImplementedError("no cache here")
        return real_forward(*a, **k)

    def no_cache_params(input_ids: Any = None, packed_doc_mask: Any = None) -> Any:
        return real_forward(input_ids=input_ids, packed_doc_mask=packed_doc_mask)

    def returns_no_cache(*a: Any, **k: Any) -> Any:
        out = real_forward(*a, **k)
        out.past_key_values = None
        return out

    for fake, reason in ((not_implemented, "the model raised NotImplementedError for use_cache"),
                         (no_cache_params, "the model's forward has no use_cache / past_key_values"),
                         (returns_no_cache, "the model returned no cache")):
        model.forward = fake                                  # instance attribute; the class is untouched
        auto = inf.generate(model, ids, max_new_tokens=5)
        assert auto.decode == "recompute" and auto.decode_reason == reason and auto.ids == want.ids
        with pytest.raises(inf.PromptError) as err:
            inf.generate(model, ids, max_new_tokens=5, kv_cache=True)
        assert err.value.status == 422 and reason in str(err.value)
        del model.forward

    # any other failure of the cached forward is a bug: it must surface, not be hidden behind the slow path
    def broken(*a: Any, **k: Any) -> Any:
        if k.get("use_cache"):
            raise ValueError("a real bug")
        return real_forward(*a, **k)

    model.forward = broken
    with pytest.raises(ValueError, match="a real bug"):
        inf.generate(model, ids, max_new_tokens=5)
    del model.forward


def test_engine_reports_the_slow_path_and_its_reason(inf: Any, exports: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(inf, exports)
    fast = eng.run(CK, PROMPT, max_new_tokens=5)
    assert fast["generation"]["decode"] == "kv_cache" and fast["generation"]["decode_reason"] is None
    monkeypatch.setattr(inf, "_cache_refusal", lambda _m: "the model's forward has no use_cache")
    slow = eng.run(CK, PROMPT, max_new_tokens=5)
    assert slow["generation"]["decode"] == "recompute"
    assert slow["generation"]["decode_reason"] == "the model's forward has no use_cache"
    assert _out_ids(slow) == _out_ids(fast) and slow["generation"]["trace_check"]["top1_match"] is True


def test_generation_in_bf16_runs_and_reports_how_it_compares_with_the_trace(inf: Any, exports: Path) -> None:
    """bf16 is the default precision of the server. Rounding there makes near-ties flip between the cached step and
    the full traced pass, so nothing here demands that they agree: the run must complete, every stored number must
    be a probability, and trace_check must report what it found (top-1 agreement and the largest difference)."""
    eng = inf.PromptEngine(exports, precision="bf16", idle_unload_s=0)
    assert eng.status()["limits"]["precision"] == "bf16"
    for kw in ({}, {"temperature": 0.9, "top_p": 0.95, "seed": 3}):
        meta = eng.run(CK, PROMPT, max_new_tokens=40, **kw)
        assert meta["timing"]["precision"] == "bf16" and meta["checkpoint"]["precision"] == "bf16"
        assert 1 <= meta["output_len"] <= 40 and meta["stop_reason"] in inf.STOP_REASONS
        assert meta["generation"]["decode"] == "kv_cache"
        check = meta["generation"]["trace_check"]
        assert isinstance(check["top1_match"], bool) and 0.0 <= check["max_abs_dp"] <= 1.0
        for tk in meta["tokens"][meta["prompt_len"]:]:
            g = tk["gen"]
            assert g["from_pos"] == tk["i"] - 1 and 0.0 < g["p"] <= 1.0 and len(g["top"]) == 5
            assert all(0.0 <= a["p"] <= 1.0 for a in g["top"])
            assert g["top"][0]["p"] >= g["top"][-1]["p"]
            if kw:
                assert 0.0 < g["p_sampling"] <= 1.0
            else:
                assert g["rank"] == 0 and g["top"][0]["id"] == tk["id"]
        # the readers work for output positions of a bf16 run
        last = meta["n_tokens"] - 1
        assert len(eng.token_info(meta["run_id"], last)["lens"]) == L + 1
        assert len(eng.acts_bytes(meta["run_id"], "token", last)) == L * I * 2
        # the same request again gives the same output in bf16 too (greedy, or sampled with its seed)
        assert _out_ids(eng.run(CK, PROMPT, max_new_tokens=40, **kw)) == _out_ids(meta)


def test_tiny_probabilities_are_not_rounded_to_zero(inf: Any) -> None:
    assert inf._p6(None) is None
    assert inf._p6(0.0) == 0.0                       # excluded stays exactly 0
    assert inf._p6(0.1234567) == 0.123457
    assert inf._p6(6e-7) == 1e-06 and inf._p6(5e-7) == 5e-07 and inf._p6(4.9e-7) == 4.9e-07
    assert inf._p6(3.21e-9) == 3.2e-09 and inf._p6(1e-30) == 1e-30
    # an extreme but allowed temperature: the sampling distribution stays finite, and tokens it all but excludes
    # keep a positive (tiny) probability instead of 0.0
    model = _model()
    gen = inf.generate(model, torch.tensor(IDS, dtype=torch.long), max_new_tokens=4, temperature=inf.MIN_TEMPERATURE, seed=1)
    assert len(gen.ids) == 4 and all(0.0 < s["p_sampling"] <= 1.0 for s in gen.steps)
    # a top_p too small for float32 still keeps the top token (it used to keep nothing: NaN, then a crash)
    tiny = inf._sampling_dist(torch.tensor([3.0, 1.0, 0.5, -2.0]), 1.0, 1e-300)
    assert tiny.tolist() == [1.0, 0.0, 0.0, 0.0]
    logits = torch.tensor([1000.0, 0.0, -1000.0])
    d = inf._sampling_dist(logits, inf.MIN_TEMPERATURE, 1.0)
    assert bool(torch.isfinite(d).all()) and float(d[0]) == 1.0


def test_non_finite_sampling_distribution_is_reported_not_crashed(inf: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    monkeypatch.setattr(inf, "_sampling_dist", lambda logits, _t, _p: torch.full_like(logits, float("nan")))
    with pytest.raises(inf.PromptError) as err:
        inf.generate(model, torch.tensor(IDS, dtype=torch.long), max_new_tokens=3, temperature=1.0, seed=1)
    assert err.value.status == 500 and "sampling distribution" in str(err.value)


def test_load_warns_when_doc_start_is_not_file_sep(inf: Any, exports: Path, tmp_path: Path,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    import shutil
    tokenizers = pytest.importorskip("tokenizers")

    eng = _engine(inf, exports)
    eng.run(CK, PROMPT, max_new_tokens=0)
    arch = eng.status()["loaded"]["arch"]
    assert arch["doc_start_id"] == BOS and arch["file_sep_id"] == BOS and arch["doc_start_is_file_sep"] is True
    assert "WARNING" not in capsys.readouterr().err
    # the same weights with a tokenizer whose <|file_sep|> is another id than config.bos_token_id
    root = tmp_path / "exports"
    shutil.copytree(exports / CK, root / CK)
    vocab = {f"t{i}": i for i in range(V)}
    vocab["<|file_sep|>"] = 6
    del vocab["t6"]
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="t3"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|file_sep|>"])
    tok.save(str(root / CK / "hf" / "tokenizer.json"))
    other = _engine(inf, root)
    meta = other.run(CK, "t7 t8 <|file_sep|> t20 t5 t21", max_new_tokens=0)
    err = capsys.readouterr().err
    assert "WARNING" in err and "config.bos_token_id = 5" in err and "<|file_sep|> is 6" in err
    arch = other.status()["loaded"]["arch"]
    assert arch["file_sep_id"] == 6 and arch["doc_start_is_file_sep"] is False
    assert meta["checkpoint"]["arch"]["doc_start_is_file_sep"] is False
    assert [tk["doc"] for tk in meta["tokens"]] == [0, 0, 0, 0, 1, 1]        # split at id 5 (the model's rule), not at <|file_sep|>


def test_generate_leaves_the_model_untouched(inf: Any) -> None:
    model = _model()
    ids = torch.tensor(IDS, dtype=torch.long)
    with torch.no_grad():
        before = model(input_ids=ids.unsqueeze(0), packed_doc_mask=True).logits.clone()
    inf.generate(model, ids, max_new_tokens=6, temperature=1.0, seed=3)
    with torch.no_grad():
        after = model(input_ids=ids.unsqueeze(0), packed_doc_mask=True).logits
    assert torch.equal(before, after) and not model.training


def test_one_run_at_a_time_during_generation_and_no_reap_mid_run(inf: Any, exports: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """A long generation holds the run lock: a second run is refused (409), the status reports progress, and the
    idle reaper (0.1 s here, far shorter than the run) cannot drop the model under it."""
    eng = _engine(inf, exports, idle_unload_s=0.1)
    entered, release = threading.Event(), threading.Event()
    real_generate = inf.generate

    def slow_generate(*a: Any, **k: Any) -> Any:
        k["on_step"](2)                                  # as if two tokens were out
        entered.set()
        assert release.wait(30)
        return real_generate(*a, **k)

    monkeypatch.setattr(inf, "generate", slow_generate)
    result: dict[str, Any] = {}
    th = threading.Thread(target=lambda: result.setdefault("meta", eng.run(CK, PROMPT, max_new_tokens=7)))
    th.start()
    try:
        assert entered.wait(30)
        st = eng.status()
        assert st["busy"] is True and st["progress"] == {"phase": "generate", "generated": 2, "max_new_tokens": 7}
        with pytest.raises(inf.Busy) as busy:
            eng.run(CK, PROMPT, max_new_tokens=7)
        assert busy.value.status == 409
        status, _, body = inf.handle_post(
            eng, "/api/prompt/run", json.dumps({"checkpoint": CK, "text": PROMPT, "max_new_tokens": 3}).encode())
        assert status == 409 and "one run at a time" in json.loads(body)["error"]
        # bad parameters are still a 400 while busy (validation comes before the lock), never a 409
        status, _, _ = inf.handle_post(
            eng, "/api/prompt/run", json.dumps({"checkpoint": CK, "text": PROMPT, "max_new_tokens": 999}).encode())
        assert status == 400
        assert eng.unload() is False
        threading.Event().wait(0.6)                      # several reaper periods pass while the run is in flight
        assert eng.status()["loaded"] is not None and eng.status()["busy"] is True
    finally:
        release.set()
        th.join(30)
    meta = result["meta"]
    assert meta["output_len"] == 7 and eng.status()["busy"] is False and eng.status()["progress"] is None
    assert len(eng.token_info(meta["run_id"], meta["n_tokens"] - 1)["lens"]) == L + 1


# --------------------------------------------------------------------------------------------------------------
# Compare checkpoints: the same prompt and scoring rule on every checkpoint, in training order
# --------------------------------------------------------------------------------------------------------------
CMP_PREFIX = "t7 t8 t9 t10"                     # one document, no document start
CMP_TOKENS = {"s3": 1_000_000, "s1": 2_000_000, "rig": 3_000_000, "s2": 4_000_000, "zz-no-receipt": None}
CMP_ORDER = ["s3", "s1", "rig", "s2", "zz-no-receipt"]          # by global_tokens; no token count sorts last


def _seeded_model(seed: int) -> torch.nn.Module:
    """The tiny test model with different weights per seed (a different "checkpoint" of the same architecture)."""
    model = _model()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.25 * torch.randn(p.shape, generator=gen))
    return model


def _write_export(root: Path, name: str, model: torch.nn.Module, tokens: int | None) -> None:
    import tokenizers

    hf = root / name / "hf"
    hf.mkdir(parents=True)
    model.save_pretrained(str(hf))
    vocab = {f"t{i}": i for i in range(V)}
    vocab["<|file_sep|>"] = BOS
    del vocab[f"t{BOS}"]
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="t3"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|file_sep|>"])
    tok.save(str(hf / "tokenizer.json"))
    if tokens is not None:
        (root / name / "stage_receipt.json").write_text(json.dumps({"global_tokens": tokens, "step": tokens // 1000}), encoding="utf-8")


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Five tiny checkpoints of one architecture with different weights. "rig" is the one the comparisons are
    rigged for: the probe target is its own top next token and the expected answer is its own greedy output, so
    it passes by construction; whether another one passes is computed independently in each test."""
    pytest.importorskip("tokenizers")
    root = tmp_path_factory.mktemp("compare-exports")
    models = {"s3": _seeded_model(3), "s1": _seeded_model(1), "rig": _seeded_model(77), "s2": _seeded_model(2),
              "zz-no-receipt": _seeded_model(9)}
    for name, model in models.items():
        _write_export(root, name, model, CMP_TOKENS[name])
    ids = torch.tensor([7, 8, 9, 10], dtype=torch.long)
    with torch.no_grad():
        last = {name: torch.softmax(m(input_ids=ids.unsqueeze(0), packed_doc_mask=True).logits[0, -1].float(), dim=-1)
                for name, m in models.items()}
    return {"root": root, "models": models, "ids": ids, "last": last, "target_id": int(last["rig"].argmax())}


def _wait_compare(eng: Any, timeout: float = 120.0) -> dict[str, Any]:
    tick = threading.Event()
    for _ in range(int(timeout / 0.02)):
        job = eng.compare_status()["job"]
        if job is not None and job["state"] != "running":
            return job
        tick.wait(0.02)
    raise AssertionError(f"the comparison did not finish in {timeout} s: {eng.compare_status()}")


def _count_loads(inf: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Wraps the model class so that every load is counted and checks, just before each one, how many models loaded
    earlier are still alive (after a garbage collection). ``alive_before`` must be all zeros: one model at a time."""
    import gc
    import weakref

    real_cls = inf._import_model_class()
    seen: dict[str, Any] = {"loads": [], "alive_before": [], "refs": []}

    class Counting:
        @staticmethod
        def from_pretrained(path: str, **kw: Any) -> Any:
            gc.collect()
            seen["alive_before"].append(sum(1 for r in seen["refs"] if r() is not None))
            model = real_cls.from_pretrained(path, **kw)
            seen["refs"].append(weakref.ref(model))
            seen["loads"].append(Path(path).parent.name)
            return model

    monkeypatch.setattr(inf, "_import_model_class", lambda: Counting)
    return seen


def test_probe_matches_trace_and_logit_lens(inf: Any, ckpts: dict[str, Any]) -> None:
    model, ids = ckpts["models"]["rig"], ckpts["ids"]
    tr = inf.trace(model, ids, keep_logits=True)
    p_out = torch.softmax(torch.from_numpy(tr.logits[-1]), dim=-1)
    top1 = int(p_out.argmax())
    # the model's own top token as the target: every number has a counterpart in the trace
    pr = inf.probe(model, ids, top1)
    assert pr["passed"] is True and pr["rank"] == 0 and pr["target_id"] == top1 == ckpts["target_id"]
    assert pr["p"] == pytest.approx(float(p_out[top1]), rel=1e-5)
    assert pr["top"][0]["id"] == top1 and [a["id"] for a in pr["top"]] == torch.topk(p_out, 5).indices.tolist()
    runner_up = int(torch.topk(p_out, 2).indices[1])
    assert pr["competitor"]["id"] == runner_up and pr["competitor"]["p"] == pytest.approx(float(p_out[runner_up]), rel=1e-5)
    assert len(pr["streams"]) == L + 1
    for s, st in enumerate(pr["streams"]):
        assert st["stream"] == s and st["after_layer"] == s - 1
        assert st["rank"] == int(tr.final_rank[s, -1])
        assert st["p"] == pytest.approx(float(tr.final_p[s, -1]), rel=1e-4, abs=1e-7)
        assert st["top_id"] == int(tr.lens_ids[s, -1, 0])
        assert st["top_p"] == pytest.approx(float(tr.lens_p[s, -1, 0]), rel=1e-4)
    first, stable = inf.first_top1(tr.final_rank)
    assert pr["first_lead_stream"] == int(first[-1]) and pr["stable_lead_stream"] == int(stable[-1])
    assert pr["lens_matches_output"] is True and pr["streams"][-1]["rank"] == 0
    assert pr["ties"] == 0 and pr["nonfinite_streams"] == [] and all(st["finite"] for st in pr["streams"])

    # a target that is not the top token: rank and probability straight from the model's logits and from logit_lens
    order = torch.argsort(p_out, descending=True)
    for want_rank in (1, 7, V - 1):
        tid = int(order[want_rank])
        pr = inf.probe(model, ids, tid)
        assert pr["passed"] is False and pr["rank"] == int((p_out > p_out[tid]).sum()) == want_rank
        assert pr["p"] == pytest.approx(float(p_out[tid]), rel=1e-5)
        assert pr["competitor"]["id"] == top1                    # the strongest competitor of a loser is the winner
        assert pr["stable_lead_stream"] is None
        leads = [st["rank"] == 0 for st in pr["streams"]]
        assert pr["first_lead_stream"] == (leads.index(True) if any(leads) else None)
    # the lens of an early stream, computed here from the hidden state the model itself produced
    tid = int(order[3])
    pr = inf.probe(model, ids, tid)
    with torch.no_grad():
        hs = model.model.embed_tokens(ids.unsqueeze(0))[0, -1]
        p0 = torch.softmax(inf.logit_lens(model, hs.unsqueeze(0))[0], dim=-1)
    assert pr["streams"][0]["p"] == pytest.approx(float(p0[tid]), rel=1e-4)
    assert pr["streams"][0]["rank"] == int((p0 > p0[tid]).sum())
    # nothing is left on the model, and bad input is refused
    assert all(len(b._forward_hooks) == 0 for b in model.model.trunk)
    for bad in (-1, V):
        with pytest.raises(inf.PromptError) as err:
            inf.probe(model, ids, bad)
        assert err.value.status == 422
    with pytest.raises(inf.PromptError):
        inf.probe(model, torch.zeros(0, dtype=torch.long), 1)


def test_probe_reports_ties_and_never_ranks_a_non_finite_lens_stream(inf: Any, ckpts: dict[str, Any],
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    import copy

    model, ids, target = copy.deepcopy(ckpts["models"]["rig"]).eval(), ckpts["ids"], ckpts["target_id"]
    base = inf.probe(model, ids, target)
    assert base["rank"] == 0 and base["ties"] == 0
    # an exact tie for first place: another token gets the target's logit. Still rank 0 (nothing is MORE likely),
    # and the tie is reported so the page can say "tied"
    other = (target + 3) % V

    def tie(_m: Any, _a: Any, out: Any) -> None:
        out.logits[0, -1, other] = out.logits[0, -1, target]

    handle = model.register_forward_hook(tie)
    try:
        tied = inf.probe(model, ids, target)
    finally:
        handle.remove()
    assert tied["rank"] == 0 and tied["passed"] is True and tied["ties"] == 1
    assert tied["competitor"]["id"] == other and tied["competitor"]["p"] == tied["p"]

    # a lens that is not finite in two streams (one of them a stream where the target would lead): a NaN compares
    # false with everything, so "tokens more likely than the target" would be 0 = rank 0 = "leads"
    lead_at = base["first_lead_stream"]
    assert lead_at is not None
    bad = {lead_at, 0}
    real_lens = inf.logit_lens
    calls = {"n": -1}

    def lens(m: Any, r: Any) -> Any:
        calls["n"] += 1
        out = real_lens(m, r)
        if calls["n"] in bad:
            out = out.clone()
            out[..., 0] = float("nan") if calls["n"] == lead_at else float("inf")
        return out

    monkeypatch.setattr(inf, "logit_lens", lens)
    pr = inf.probe(model, ids, target)
    assert calls["n"] == L
    assert pr["nonfinite_streams"] == sorted(bad)
    for s_i in bad:
        st = pr["streams"][s_i]
        assert st["finite"] is False and st["rank"] is None and st["p"] is None and st["top_id"] is None
    assert pr["first_lead_stream"] not in bad
    assert all(pr["streams"][i]["finite"] and pr["streams"][i]["rank"] == base["streams"][i]["rank"] for i in range(L + 1) if i not in bad)
    if lead_at == L:                       # the last stream itself is not finite: nothing leads and nothing is compared
        assert pr["first_lead_stream"] is None and pr["stable_lead_stream"] is None and pr["lens_matches_output"] is None
    else:
        assert pr["stable_lead_stream"] is None or pr["stable_lead_stream"] > lead_at
    assert pr["rank"] == 0 and pr["passed"] is True          # the verdict is the model's own output, which is finite
    # every stream non-finite: the target leads nowhere
    bad = set(range(L + 1))
    calls["n"] = -1
    monkeypatch.setattr(inf, "logit_lens", lambda m, r: real_lens(m, r) * float("nan"))
    pr = inf.probe(model, ids, target)
    assert pr["nonfinite_streams"] == list(range(L + 1)) and pr["first_lead_stream"] is None and pr["stable_lead_stream"] is None
    assert pr["lens_matches_output"] is None and pr["passed"] is True


def test_compare_probe_runs_in_token_order_with_one_model_in_memory(inf: Any, ckpts: dict[str, Any],
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _count_loads(inf, monkeypatch)
    eng = _engine(inf, ckpts["root"])
    target = ckpts["target_id"]
    started = eng.compare_start({"mode": "probe", "text": CMP_PREFIX, "target": f"t{target}"})
    assert started["schema"] == "orrery-prompt-compare-v1" and started["job"]["total"] == 5
    assert [r["name"] for r in started["job"]["results"]] == CMP_ORDER          # training order, known before any load
    job = _wait_compare(eng)
    assert job["state"] == "done" and job["finished"] == 5 and job["error"] is None and job["current"] is None
    assert job["spec"] == {"mode": "probe", "text": CMP_PREFIX, "target": f"t{target}"}
    assert "teacher-forced" in job["rule_text"] and job["precision"] == "fp32"
    assert [r["name"] for r in job["results"]] == CMP_ORDER
    assert [r["global_tokens"] for r in job["results"]] == [CMP_TOKENS[n] for n in CMP_ORDER]
    # sequential, in that order, and never two models alive: checked before every load
    assert seen["loads"] == CMP_ORDER
    assert seen["alive_before"] == [0, 0, 0, 0, 0], seen["alive_before"]
    import gc
    gc.collect()
    assert sum(1 for r in seen["refs"] if r() is not None) == 1            # the last one stays for the next request
    assert eng.status()["loaded"]["name"] == "zz-no-receipt" and eng.status()["busy"] is False
    verdicts = {}
    for r in job["results"]:
        p_out = ckpts["last"][r["name"]]
        pr = r["probe"]
        assert r["state"] == "done" and r["cached"] is False and r["error"] is None
        assert pr["target"] == {"id": target, "text": f"t{target}", "n_tokens": 1, "first_token_only": False}
        assert pr["rank"] == int((p_out > p_out[target]).sum())
        assert pr["p"] == pytest.approx(float(p_out[target]), rel=1e-4, abs=1e-6)
        assert r["pass"] is (pr["rank"] == 0)
        others = p_out.clone()
        others[target] = -1
        assert pr["competitor"]["id"] == int(others.argmax()) and pr["competitor"]["text"] == f"t{int(others.argmax())}"
        assert len(pr["streams"]) == L + 1 and pr["streams"][-1]["rank"] == pr["rank"] and pr["lens_matches_output"] is True
        assert pr["prompt_tokens"] == 4 and pr["truncated"] is False
        assert pr["ties"] == 0 and pr["nonfinite_streams"] == [] and all(st["finite"] for st in pr["streams"])
        assert sum(a["target"] for a in pr["top"]) == (1 if pr["rank"] < 5 else 0)
        t = r["timing"]
        assert t["load_s"] > 0 and t["forward_s"] > 0 and t["lens_s"] >= 0 and t["total_s"] >= t["load_s"] and t["device"] == "cpu"
        verdicts[r["name"]] = r["pass"]
    assert verdicts["rig"] is True                                   # rigged: the target is its own top token
    assert not all(verdicts.values()), "the fixture needs at least one checkpoint that fails"
    # a typed target of several tokens is scored on its first token, and says so
    eng.compare_start({"mode": "probe", "text": CMP_PREFIX, "target": f"t{target} t9 t9", "checkpoints": ["rig"]})
    one = _wait_compare(eng)["results"]
    assert len(one) == 1 and one[0]["pass"] is True
    assert one[0]["probe"]["target"] == {"id": target, "text": f"t{target}", "n_tokens": 3, "first_token_only": True}
    # the same probe by ids (a token selected in a run) is the same measurement
    eng.compare_start({"mode": "probe", "prefix_ids": [7, 8, 9, 10], "target_id": target, "source_text": CMP_PREFIX,
                       "source_pos": 4, "checkpoints": ["s1", "rig"]})
    by_id = _wait_compare(eng)
    assert by_id["spec"]["prefix_ids"] == [7, 8, 9, 10] and by_id["spec"]["source_pos"] == 4
    assert [r["name"] for r in by_id["results"]] == ["s1", "rig"]
    for r in by_id["results"]:
        ref = next(x for x in job["results"] if x["name"] == r["name"])
        assert r["pass"] is ref["pass"] and r["probe"]["rank"] == ref["probe"]["rank"] and r["probe"]["p"] == ref["probe"]["p"]


def test_compare_generated_answer_scoring_rules(inf: Any, ckpts: dict[str, Any]) -> None:
    eng = _engine(inf, ckpts["root"])
    n = 6
    # what each checkpoint generates greedily, from the normal run route: the independent reference
    texts = {name: eng.run(name, CMP_PREFIX, max_new_tokens=n)["output"]["text"] for name in CMP_ORDER}
    want = texts["rig"]
    words = want.split()
    assert len(words) >= 2
    base = {"mode": "generate", "text": CMP_PREFIX, "max_new_tokens": n}

    def run(extra: dict[str, Any]) -> dict[str, Any]:
        eng.compare_start({**base, **extra})
        job = _wait_compare(eng)
        assert job["state"] == "done" and [r["name"] for r in job["results"]] == CMP_ORDER
        for r in job["results"]:
            g = r["generated"]
            assert r["state"] == "done" and g["text"] == texts[r["name"]] and g["decoding"] == "greedy"
            assert g["n_tokens"] <= n and g["stop_reason"] in inf.STOP_REASONS and g["prompt_tokens"] == 4
            assert r["timing"]["generate_s"] > 0 and r["timing"]["score_s"] >= 0
        return job

    # exact match after trimming
    job = run({"rule": "exact", "expected": f"  {want}\n"})
    assert job["spec"]["decoding"] == "greedy" and "greedy" in job["rule_text"] and "never executed" in job["rule_text"]
    assert {r["name"]: r["pass"] for r in job["results"]} == {k: v.strip() == want.strip() for k, v in texts.items()}
    assert next(r for r in job["results"] if r["name"] == "rig")["pass"] is True
    assert not all(r["pass"] for r in job["results"]), "the fixture needs a checkpoint whose answer differs"
    # contains any of
    accept = ["no such text", " ".join(words[:2])]
    job = run({"rule": "contains", "accept": accept})
    for r in job["results"]:
        hit = next((a for a in accept if a in texts[r["name"]]), None)
        assert r["pass"] is (hit is not None) and r["generated"]["matched"] == hit
    assert next(r for r in job["results"] if r["name"] == "rig")["generated"]["matched"] == accept[1]
    # a wildcard pattern, searched anywhere in the answer: the first word, any one character, the second word
    import re                       # the oracle of this test, on a pattern the test builds

    pattern = f"{words[0]}?{words[1]}"
    oracle = re.compile(f"{re.escape(words[0])}.{re.escape(words[1])}", re.DOTALL)
    job = run({"rule": "wildcard", "pattern": pattern})
    assert job["spec"]["pattern"] == pattern and "wildcard pattern anywhere" in job["rule_text"]
    for r in job["results"]:
        m = oracle.search(texts[r["name"]])
        assert r["pass"] is (m is not None) and r["generated"]["matched"] == (m.group(0) if m else None)
    assert next(r for r in job["results"] if r["name"] == "rig")["pass"] is True


def test_score_text_and_the_wildcard_rule(inf: Any) -> None:
    import random
    import re as _re                # an oracle for patterns this test builds itself; never on the module's side
    import time as _time

    def spec(**kw: Any) -> Any:
        return inf.parse_compare({"mode": "generate", "text": "x", **kw})

    assert inf.score_text(spec(rule="exact", expected="a b"), " a b \n") == (True, None)
    assert inf.score_text(spec(rule="exact", expected="a b"), "a  b") == (False, None)
    assert inf.score_text(spec(rule="exact", expected="a b"), "a b c") == (False, None)
    assert inf.score_text(spec(rule="contains", accept=["zz", "b c"]), "a b c") == (True, "b c")
    assert inf.score_text(spec(rule="contains", accept=["B"]), "a b c") == (False, None)          # case-sensitive

    W = inf.wildcard_search
    # a literal is found anywhere (the rule is not anchored), case-sensitively
    assert W("b c", "a b c d") == (2, 5) and W("B", "a b c") is None and W("abc", "ab") is None
    assert W("a", "") is None and W("a", "a") == (0, 1)
    # "*": any run of characters, including none and including line breaks
    assert W("a*c", "xxabcxx") == (2, 5) and W("a*c", "ac") == (0, 2) and W("a*c", "a\n\nc") == (0, 4) and W("a*c", "ca") is None
    assert W("*", "") == (0, 0) and W("*", "anything") == (0, 0)            # "*" alone matches every answer, the empty one too
    assert W("***", "abc") == (0, 0) and W("", "abc") == (0, 0) and W("", "") == (0, 0)
    # a leading or trailing "*" changes nothing about whether it matches (the search is already "anywhere")
    for pat, text in (("ab", "xxabxx"), ("ab", "xxaxbxx"), ("a?c", "abc"), ("a?c", "ac")):
        assert (W(pat, text) is None) == (W("*" + pat, text) is None) == (W(pat + "*", text) is None) == (W("*" + pat + "*", text) is None)
    assert W("return*b", "x\n  return a + b\n") == (4, 16)
    # "?": exactly one character, any character
    assert W("a?c", "abc") == (0, 3) and W("a?c", "ac") is None and W("a?c", "a\nc") == (0, 3) and W("a?c", "abbc") is None
    assert W("?", "") is None and W("?", "x") == (0, 1) and W("???", "ab") is None and W("???", "abcd") == (0, 3)
    assert W("a?*c", "ac") is None and W("a?*c", "abc") == (0, 3) and W("a*?c", "abbbc") == (0, 5)
    # everything else is literal: no escapes, classes, groups, anchors or repeats
    for lit in ("(", ")", "+", "[", "]", "{2}", "\\", ".", "^", "$", "|", "\\d", "[a-z]", "(a|b)+", "a{2,3}", "^a$", "\\*"):
        if "*" in lit:
            continue
        assert W(lit, "<" + lit + ">") == (1, 1 + len(lit)), lit
    assert W(".", "abc") is None and W("a+", "aaa") is None and W("[ab]", "a") is None and W("^a", "a") is None and W("a|b", "a") is None
    assert W("f(x) + [1]", "y = f(x) + [1]\n") == (4, 14) and W("\\d", "5") is None
    # "\" does not escape: "\*" is a backslash followed by any run
    assert W("\\*z", "a\\bcz") == (1, 5) and W("\\*z", "a*z") is None
    # a literal "*" or "?" in the answer can only be matched as any character
    assert W("a?b", "a?b") == (0, 3) and W("a?b", "a*b") == (0, 3)
    # which match is reported: the one that ends first, and of those the shortest
    assert W("a*b", "aXaYbZb") == (2, 5) and W("a", "bab a") == (1, 2) and W("a*", "xaaa") == (1, 2) and W("*a", "xaaa") == (1, 2)

    # against an independent oracle on small random cases (patterns built here from a 3-letter alphabet)
    rng = random.Random(20261211)
    for _ in range(4000):
        pat = "".join(rng.choice("ab*?(") for _ in range(rng.randint(0, 6)))
        text = "".join(rng.choice("ab(") for _ in range(rng.randint(0, 9)))
        oracle = _re.compile("".join(".*" if c == "*" else "." if c == "?" else _re.escape(c) for c in pat), _re.DOTALL)
        got = W(pat, text)
        assert (got is not None) == (oracle.search(text) is not None), (pat, text, got)
        if got is not None:
            assert 0 <= got[0] <= got[1] <= len(text) and oracle.fullmatch(text[got[0]:got[1]]) is not None, (pat, text, got)

    # through the rule: what matched is reported, cut to the answer cap
    assert inf.score_text(spec(rule="wildcard", pattern="return a ? b"), "  return a + b\n") == (True, "return a + b")
    assert inf.score_text(spec(rule="wildcard", pattern="return a ? b"), "  return a +  b\n") == (False, None)
    assert inf.score_text(spec(rule="wildcard", pattern="def *(*):"), "x\ndef add(a, b):\n    pass") == (True, "def add(a, b):")
    assert inf.score_text(spec(rule="wildcard", pattern="*"), "") == (True, "")
    long_hit = inf.score_text(spec(rule="wildcard", pattern="a*z"), "a" + "m" * 900 + "z")
    assert long_hit[0] is True and len(long_hit[1]) == inf.COMPARE_MAX_ANSWER_CHARS
    with pytest.raises(inf.PromptError) as err:                      # an absurdly long answer: no verdict, not a fail
        inf.score_text(spec(rule="wildcard", pattern="a"), "b" * (inf.COMPARE_MAX_SCORED_CHARS + 1))
    assert err.value.status == 422 and "no verdict" in str(err.value)
    assert inf.score_text(spec(rule="wildcard", pattern="a"), "b" * inf.COMPARE_MAX_SCORED_CHARS) == (False, None)

    # worst cases, at the pattern cap and far past any answer 64 tokens can make: no input makes it slow. A
    # backtracking matcher needs astronomically many steps for the first two.
    cap = inf.COMPARE_MAX_WILDCARD_CHARS
    assert cap == 200
    hard = [
        ("*a" * (cap // 2), "a" * 2000),                    # 100 stars, every one with a choice at every character
        ("*a" * (cap // 2 - 1) + "*b", "a" * 2000),         # ... and it fails only at the very end
        ("a*" * (cap // 2), "a" * 1999 + "b"),
        ("?" * cap, "a" * 2000), ("?" * cap, "a" * (cap - 1)),
        ("*?" * (cap // 2), "ab" * 1000), ("a" * cap, ("a" * 199 + "b") * 10),
        ("*a?" * (cap // 3) + "*b", "a" * 2000),
    ]
    want = [True, False, True, True, False, True, False, False]
    t0 = _time.perf_counter()
    got_hard = [W(pat, text) is not None for pat, text in hard]
    took = _time.perf_counter() - t0
    assert got_hard == want
    assert took < 0.5, f"{len(hard)} worst-case searches took {took:.3f} s"
    print(f"wildcard worst cases: {len(hard)} searches in {took * 1000:.1f} ms")
    t0 = _time.perf_counter()
    assert inf.score_text(spec(rule="wildcard", pattern="*a" * 99 + "*b"), "a" * inf.COMPARE_MAX_SCORED_CHARS) == (False, None)
    assert _time.perf_counter() - t0 < 0.5

    # validation: every string up to the cap is a pattern; nothing else is
    assert spec(rule="wildcard", pattern="x" * cap).pattern == "x" * cap
    assert spec(rule="wildcard", pattern="(((a)+)+)+ {999}{999} (?x) [z-a] \\").rule == "wildcard"    # plain characters here
    for bad, why in (("x" * (cap + 1), "limit is 200"), ("", "non-empty"), (None, "non-empty"), (5, "non-empty"), (["a"], "non-empty"), (True, "non-empty")):
        with pytest.raises(inf.PromptError) as err:
            spec(rule="wildcard", pattern=bad)
        assert err.value.status == 400 and why in str(err.value), (bad, str(err.value))
    # the regex rule is gone: refused by name, with what to use instead, whatever comes with it
    for extra in ({"pattern": "abc"}, {"pattern": "(" * 22 + "a" + ")+" * 22}, {}):
        with pytest.raises(inf.PromptError) as err:
            spec(rule="regex", **extra)
        assert err.value.status == 400 and "'regex' is not supported" in str(err.value) and "wildcard" in str(err.value)
    assert inf.COMPARE_RULES == ("exact", "contains", "wildcard")


def test_no_request_pattern_is_ever_compiled_as_a_regular_expression(inf: Any) -> None:
    """inference.py has no regular-expression engine at all: not imported, not reachable. A pattern from a request
    cannot be compiled by a module that is not there (compiling one cost seconds and gigabytes: nested groups with
    '+' are exponential in regex.compile, with no counted repeat and no inline flag in the pattern)."""
    import ast

    tree = ast.parse(INFERENCE_PY.read_text(encoding="utf-8"))
    banned = {"re", "regex", "fnmatch", "glob", "sre_compile", "sre_parse", "_sre"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):            # a bare eval / exec / compile / __import__ (model.eval() is a method)
                assert fn.id not in ("__import__", "eval", "exec", "compile"), f"{fn.id}() at line {node.lineno}"
            elif isinstance(fn, ast.Attribute):
                assert fn.attr not in ("import_module", "compile", "fullmatch", "finditer"), f".{fn.attr}() at line {node.lineno}"
    assert not (imported & banned), f"inference.py imports {sorted(imported & banned)}"
    for name in ("re", "regex", "_regex", "fnmatch", "check_regex", "COMPARE_REGEX_TIMEOUT_S", "COMPARE_MAX_REGEX_CHARS"):
        assert not hasattr(inf, name), name
    # scoring a wildcard answer with every regular-expression entry point booby-trapped: none is called
    import re as _re
    import fnmatch as _fn

    def trap(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a regular expression was compiled while scoring")

    saved = [(_re, "compile", _re.compile), (_re, "_compile", _re._compile), (_fn, "translate", _fn.translate)]
    try:
        import regex as _rx
        saved.append((_rx, "compile", _rx.compile))
    except ImportError:
        pass
    try:
        for mod, attr, _ in saved:
            setattr(mod, attr, trap)
        sp = inf.parse_compare({"mode": "generate", "text": "x", "rule": "wildcard", "pattern": "((a)+)+ *b?"})
        assert inf.score_text(sp, "((a)+)+ xxbz") == (True, "((a)+)+ xxbz")
        assert sp.public()["pattern"] == "((a)+)+ *b?" and "wildcard pattern" in sp.rule_text()
        with pytest.raises(inf.PromptError):
            inf.parse_compare({"mode": "generate", "text": "x", "rule": "regex", "pattern": "((a)+)+"})
    finally:
        for mod, attr, real in saved:
            setattr(mod, attr, real)


CMP_BAD = [
    ({}, 400, "mode"),
    ({"mode": "code"}, 400, "mode"),
    ({"mode": ["probe"]}, 400, "mode"),
    ({"mode": "probe", "text": CMP_PREFIX}, 400, "target"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "target_id": 1}, 400, "exactly one"),
    ({"mode": "probe", "target": "t1"}, 400, "exactly one"),
    ({"mode": "probe", "text": CMP_PREFIX, "prefix_ids": [1], "target": "t1"}, 400, "exactly one"),
    ({"mode": "probe", "text": "", "target": "t1"}, 400, "empty"),
    ({"mode": "probe", "text": 7, "target": "t1"}, 400, "string"),
    ({"mode": "probe", "text": "x" * 32769, "target": "t1"}, 413, "limit"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "   "}, 400, "non-empty"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "x" * 513}, 400, "limit"),
    ({"mode": "probe", "text": CMP_PREFIX, "target_id": -1}, 400, "target_id"),
    ({"mode": "probe", "text": CMP_PREFIX, "target_id": 1.5}, 400, "integer"),
    ({"mode": "probe", "text": CMP_PREFIX, "target_id": True}, 400, "integer"),
    ({"mode": "probe", "prefix_ids": [], "target_id": 1}, 400, "prefix_ids"),
    ({"mode": "probe", "prefix_ids": [1, "2"], "target_id": 1}, 400, "integer"),
    ({"mode": "probe", "prefix_ids": [1, -2], "target_id": 1}, 400, "non-negative"),
    ({"mode": "probe", "prefix_ids": [1] * 513, "target_id": 1}, 400, "prefix_ids"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "rule": "exact"}, 400, "does not apply"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "max_new_tokens": 4}, 400, "does not apply"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "source_pos": -1}, 400, "source_pos"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "source_text": 5}, 400, "source_text"),
    ({"mode": "generate", "text": CMP_PREFIX}, 400, "rule"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "python"}, 400, "rule"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exec", "expected": "1"}, 400, "rule"),
    ({"mode": "generate", "rule": "exact", "expected": "a"}, 400, "string"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact"}, 400, "expected"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": ""}, 400, "expected"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "accept": ["a"]}, 400, "does not apply"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "contains", "accept": []}, 400, "accept"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "contains", "accept": "a"}, 400, "accept"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "contains", "accept": ["a", ""]}, 400, "accept"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "contains", "accept": ["a"] * 17}, 400, "accept"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "regex", "pattern": "abc"}, 400, "'regex' is not supported"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "regex", "pattern": "(" * 22 + "a" + ")+" * 22}, 400, "'regex' is not supported"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "wildcard"}, 400, "non-empty"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "wildcard", "pattern": ""}, 400, "non-empty"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "wildcard", "pattern": ["a"]}, 400, "non-empty"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "wildcard", "pattern": "x" * 201}, 400, "limit"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "wildcard", "pattern": "a", "expected": "a"}, 400, "does not apply"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "pattern": "a"}, 400, "does not apply"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "max_new_tokens": 0}, 400, "max_new_tokens"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "max_new_tokens": 65}, 400, "max_new_tokens"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "max_new_tokens": "8"}, 400, "integer"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "temperature": 0.8}, 400, "greedy"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "seed": 3}, 400, "greedy"),
    ({"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "a", "target": "t1"}, 400, "does not apply"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "checkpoints": []}, 400, "checkpoints"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "checkpoints": "rig"}, 400, "checkpoints"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "checkpoints": ["rig", 3]}, 400, "checkpoints"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "checkpoints": ["rig", "rig"]}, 400, "twice"),
    ({"mode": "probe", "text": CMP_PREFIX, "target": "t1", "checkpoints": ["rig", "nope"]}, 404, "unknown checkpoint"),
]


def test_compare_requests_are_validated_before_any_lock(inf: Any, ckpts: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Every malformed request is refused with its own status while the run lock is HELD by someone else: a 409
    here would mean validation came after the lock. No model is loaded for any of them."""
    seen = _count_loads(inf, monkeypatch)
    eng = _engine(inf, ckpts["root"])
    post = lambda body: inf.handle_post(eng, "/api/prompt/compare", body)      # noqa: E731
    assert eng._run_lock.acquire(blocking=False)
    try:
        for raw in (b"\xff", b"[]", b"7", b"not json"):
            assert post(raw)[0] == 400
        for body, want, why in CMP_BAD:
            status, ctype, out = post(json.dumps(body).encode())
            assert status == want and why in json.loads(out)["error"], (body, status, out)
            assert ctype.startswith("application/json")
        # a valid request is the only thing the lock refuses
        status, _, out = post(json.dumps({"mode": "probe", "text": CMP_PREFIX, "target": "t1"}).encode())
        assert status == 409 and "one at a time" in json.loads(out)["error"]
        assert eng.compare_status() == {"schema": "orrery-prompt-compare-v1", "job": None}
    finally:
        eng._run_lock.release()
    assert seen["loads"] == []
    empty = inf.PromptEngine(ckpts["root"] / "rig" / "hf", precision="fp32", idle_unload_s=0)      # a directory with no export
    status, _, out = inf.handle_post(empty, "/api/prompt/compare", json.dumps({"mode": "probe", "text": "a", "target": "b"}).encode())
    assert status == 404 and "nothing to compare" in json.loads(out)["error"]
    # the limits the page reads
    lim = eng.status()["limits"]["compare"]
    assert lim["max_new_tokens"] == 64 and lim["default_max_new_tokens"] == 32 and lim["max_wildcard_chars"] == 200
    assert lim["rules"] == ["exact", "contains", "wildcard"] and lim["code_execution"] is False and lim["regex"] is False
    assert not [k for k in lim if "regex" in k and k != "regex"], "no regex limit is left in the status"


def test_compare_checkpoint_errors_are_per_checkpoint(inf: Any, ckpts: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
    eng = _engine(inf, ckpts["root"])
    # a token id no checkpoint has: every checkpoint reports it, none passes or fails, and the job still ends
    eng.compare_start({"mode": "probe", "prefix_ids": [7, V + 5], "target_id": 1, "checkpoints": ["s1", "rig"]})
    job = _wait_compare(eng)
    assert job["state"] == "done" and job["finished"] == 2
    for r in job["results"]:
        assert r["state"] == "error" and r["pass"] is None and "vocabulary" in r["error"] and "probe" not in r
    # an unexpected failure in one checkpoint: the others are still scored, and no local path reaches the page
    real_probe = inf.probe
    calls = {"n": 0}

    def flaky(*a: Any, **k: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(r"boom at C:\secret\path")
        return real_probe(*a, **k)

    monkeypatch.setattr(inf, "probe", flaky)
    eng.compare_start({"mode": "probe", "text": CMP_PREFIX, "target_id": ckpts["target_id"], "checkpoints": ["s1", "rig"]})
    job = _wait_compare(eng)
    first, second = job["results"]
    assert first["state"] == "error" and first["pass"] is None and "RuntimeError" in first["error"] and "secret" not in first["error"]
    assert second["state"] == "done" and second["pass"] is True
    assert "secret" in capsys.readouterr().err
    assert eng.status()["busy"] is False
    # errors are not cached: the next comparison measures that checkpoint again
    eng.compare_start({"mode": "probe", "text": CMP_PREFIX, "target_id": ckpts["target_id"], "checkpoints": ["s1", "rig"]})
    job = _wait_compare(eng)
    assert [(r["state"], r["cached"]) for r in job["results"]] == [("done", False), ("done", True)]
    # a prompt longer than the token window is not cut (the cut would remove its end: a verdict about a different
    # position); the checkpoint gets no verdict and the reason is in the row. Both modes.
    monkeypatch.setattr(inf, "probe", real_probe)
    monkeypatch.setattr(inf, "MAX_PROMPT_TOKENS", len(CMP_PREFIX.split()) - 1)
    for body in ({"mode": "probe", "text": CMP_PREFIX, "target_id": 1}, {"mode": "generate", "text": CMP_PREFIX, "rule": "exact", "expected": "x"}):
        eng.compare_start({**body, "checkpoints": ["s1", "rig"]})
        job = _wait_compare(eng)
        assert job["state"] == "done"
        for r in job["results"]:
            assert r["state"] == "error" and r["pass"] is None and "probe" not in r and "generated" not in r
            assert f"is {len(CMP_PREFIX.split())} tokens" in r["error"] and "not cut" in r["error"], r["error"]
    monkeypatch.undo()
    # a checkpoint that cannot be loaded for lack of RAM is an error of that checkpoint, with the reason
    low = _engine(inf, ckpts["root"], free_ram_gb=lambda: 0.5)
    low.compare_start({"mode": "probe", "text": CMP_PREFIX, "target_id": 1, "checkpoints": ["rig"]})
    job = _wait_compare(low)
    assert job["results"][0]["state"] == "error" and "free RAM" in job["results"][0]["error"] and low.status()["loaded"] is None


def test_compare_cancel_keeps_finished_results_and_frees_the_lock(inf: Any, ckpts: dict[str, Any],
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(inf, ckpts["root"])
    assert eng.compare_cancel() == {"schema": "orrery-prompt-compare-v1", "job": None}       # nothing to cancel: no error
    entered, release = threading.Event(), threading.Event()
    real_probe = inf.probe
    calls: list[int] = []

    def gated(*a: Any, **k: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:                              # hold the second checkpoint until the test has cancelled
            entered.set()
            assert release.wait(30)
        return real_probe(*a, **k)

    monkeypatch.setattr(inf, "probe", gated)
    body = {"mode": "probe", "text": CMP_PREFIX, "target_id": ckpts["target_id"]}
    eng.compare_start(body)
    try:
        assert entered.wait(60)
        mid = eng.compare_status()["job"]
        assert mid["state"] == "running" and mid["finished"] == 1 and mid["current"]["name"] == "s1" and mid["current"]["phase"] == "probe"
        assert [r["state"] for r in mid["results"]] == ["done", "running", "pending", "pending", "pending"]
        assert mid["elapsed_s"] >= 0 and mid["cancel_requested"] is False
        status, _, out = inf.handle_post(eng, "/api/prompt/compare/cancel", b"")
        assert status == 200 and json.loads(out)["job"]["cancel_requested"] is True
        assert json.loads(out)["job"]["state"] == "running"          # the checkpoint in flight finishes first
    finally:
        release.set()
    job = _wait_compare(eng)
    assert job["state"] == "cancelled" and job["finished"] == 2 and job["current"] is None
    assert [r["state"] for r in job["results"]] == ["done", "done", "skipped", "skipped", "skipped"]
    assert all(r["pass"] is None for r in job["results"][2:]) and len(calls) == 2
    assert eng.status()["busy"] is False
    monkeypatch.setattr(inf, "probe", real_probe)
    # the lock is free again, and what was finished is not measured twice
    assert eng.run("rig", CMP_PREFIX, max_new_tokens=0)["n_tokens"] == 4
    eng.compare_start(body)
    job = _wait_compare(eng)
    assert job["state"] == "done" and job["cancel_requested"] is False
    assert [r["cached"] for r in job["results"]] == [True, True, False, False, False]

    # a cancel that arrives while a checkpoint is generating stops between two tokens
    real_generate = inf.generate

    def cancel_mid_generation(*a: Any, **k: Any) -> Any:
        if Path(eng.status()["loaded"]["name"]).name == "s1":
            eng.compare_cancel()
        return real_generate(*a, **k)

    monkeypatch.setattr(inf, "generate", cancel_mid_generation)
    eng.compare_start({"mode": "generate", "text": CMP_PREFIX, "rule": "contains", "accept": ["t1"], "max_new_tokens": 8})
    job = _wait_compare(eng)
    assert job["state"] == "cancelled" and job["finished"] == 1
    assert [r["state"] for r in job["results"]] == ["done", "skipped", "skipped", "skipped", "skipped"]
    assert "generated" not in job["results"][1] and eng.status()["busy"] is False


def test_compare_cache_answers_without_a_model(inf: Any, ckpts: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    seen = _count_loads(inf, monkeypatch)
    eng = _engine(inf, ckpts["root"])
    body = {"mode": "probe", "text": CMP_PREFIX, "target_id": ckpts["target_id"], "checkpoints": ["s3", "s1", "rig"]}
    eng.compare_start(body)
    first = _wait_compare(eng)
    assert seen["loads"] == ["s3", "s1", "rig"] and first["cached"] == 0
    # the same comparison again: finished in the answer to the POST itself, even while a normal run holds the lock
    assert eng._run_lock.acquire(blocking=False)
    try:
        status, _, out = inf.handle_post(eng, "/api/prompt/compare", json.dumps(body).encode())
        again = json.loads(out)["job"]
        assert status == 202 and again["state"] == "done" and again["cached"] == 3 and again["finished"] == 3
        assert again["job_id"] != first["job_id"]
        for a, b in zip(first["results"], again["results"]):
            assert b["cached"] is True and b["pass"] is a["pass"] and b["probe"] == a["probe"] and b["timing"] == a["timing"]
        # one checkpoint more is not fully cached: that needs the lock
        more = {**body, "checkpoints": ["s3", "s1", "rig", "s2"]}
        assert inf.handle_post(eng, "/api/prompt/compare", json.dumps(more).encode())[0] == 409
    finally:
        eng._run_lock.release()
    assert seen["loads"] == ["s3", "s1", "rig"]
    eng.compare_start(more)
    job = _wait_compare(eng)
    assert [r["cached"] for r in job["results"]] == [True, True, True, False] and seen["loads"][3:] == ["s2"]
    # another scoring spec is another measurement
    eng.compare_start({**body, "target_id": (ckpts["target_id"] + 1) % V, "checkpoints": ["rig"]})
    job = _wait_compare(eng)
    assert job["results"][0]["cached"] is False and job["results"][0]["pass"] is False
    # and so is a weight file that changed under the same name
    weights = ckpts["root"] / "s3" / "hf" / "model.safetensors"
    st = weights.stat()
    os.utime(weights, (st.st_atime, st.st_mtime + 120))
    try:
        eng.compare_start(body)
        job = _wait_compare(eng)
        assert [r["cached"] for r in job["results"]] == [False, True, True]
    finally:
        os.utime(weights, (st.st_atime, st.st_mtime))
    # the cache is bounded
    monkeypatch.setattr(inf, "COMPARE_CACHE_ENTRIES", 2)
    eng.compare_start({**body, "target_id": (ckpts["target_id"] + 2) % V})
    _wait_compare(eng)
    assert len(eng._compare_cache) == 2


def test_a_comparison_and_a_normal_run_never_overlap(inf: Any, ckpts: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    eng = _engine(inf, ckpts["root"], idle_unload_s=0.1)
    entered, release = threading.Event(), threading.Event()
    real_probe = inf.probe

    def slow_probe(*a: Any, **k: Any) -> Any:
        entered.set()
        assert release.wait(30)
        return real_probe(*a, **k)

    monkeypatch.setattr(inf, "probe", slow_probe)
    body = {"mode": "probe", "text": CMP_PREFIX, "target_id": ckpts["target_id"], "checkpoints": ["rig", "s2"]}
    eng.compare_start(body)
    try:
        assert entered.wait(60)
        st = eng.status()
        assert st["busy"] is True and st["progress"]["phase"] == "compare" and st["compare"]["state"] == "running"
        with pytest.raises(inf.Busy) as busy:
            eng.run("rig", CMP_PREFIX)
        assert busy.value.status == 409
        status, _, out = inf.handle_post(eng, "/api/prompt/run", json.dumps({"checkpoint": "rig", "text": CMP_PREFIX}).encode())
        assert status == 409
        with pytest.raises(inf.Busy):
            eng.compare_start({**body, "checkpoints": ["s1"]})
        assert eng.unload() is False
        threading.Event().wait(0.5)                      # several idle-reaper periods: the model stays under the job
        assert eng.status()["loaded"] is not None
    finally:
        release.set()
    job = _wait_compare(eng)
    assert job["state"] == "done" and [r["state"] for r in job["results"]] == ["done", "done"]
    monkeypatch.setattr(inf, "probe", real_probe)

    # the other way round: a normal run in flight refuses a comparison, and nothing of it starts
    entered.clear()
    release.clear()
    real_trace = inf.trace

    def slow_trace(*a: Any, **k: Any) -> Any:
        entered.set()
        assert release.wait(30)
        return real_trace(*a, **k)

    monkeypatch.setattr(inf, "trace", slow_trace)
    result: dict[str, Any] = {}
    th = threading.Thread(target=lambda: result.setdefault("meta", eng.run("rig", CMP_PREFIX, max_new_tokens=0)))
    th.start()
    try:
        assert entered.wait(60)
        fresh = {"mode": "probe", "text": CMP_PREFIX, "target": "t9"}
        status, _, out = inf.handle_post(eng, "/api/prompt/compare", json.dumps(fresh).encode())
        assert status == 409 and "one at a time" in json.loads(out)["error"]
        assert eng.compare_status()["job"]["job_id"] == job["job_id"]          # the earlier job is still the one on show
    finally:
        release.set()
        th.join(30)
    assert result["meta"]["n_tokens"] == 4 and eng.status()["busy"] is False


def test_compare_routes_on_the_real_server(live_server: tuple[Any, str]) -> None:
    srv_mod, base = live_server
    good = {"Content-Type": "application/json", "X-Orrery-Token": srv_mod.CSRF_TOKEN}
    assert json.loads(_http(base + "/api/prompt/compare/status")[2]) == {"schema": "orrery-prompt-compare-v1", "job": None}
    payload = json.dumps({"mode": "generate", "text": PROMPT, "rule": "wildcard", "pattern": "t?*", "max_new_tokens": 3}).encode()
    # starting and cancelling are POSTs behind the page's CSRF token
    assert _http(base + "/api/prompt/compare", data=payload, headers={"Content-Type": "application/json"})[0] == 403
    assert _http(base + "/api/prompt/compare/cancel", data=b"", headers={"X-Orrery-Token": "wrong"})[0] == 403
    assert _http(base + "/api/prompt/compare")[0] == 404
    assert json.loads(_http(base + "/api/prompt/compare/status")[2])["job"] is None
    assert _http(base + "/api/prompt/compare", data=b'{"mode":"generate"}', headers=good)[0] == 400
    status, _, body = _http(base + "/api/prompt/compare", data=payload, headers=good)
    assert status == 202, body
    job_id = json.loads(body)["job"]["job_id"]
    tick = threading.Event()
    for _ in range(3000):
        job = json.loads(_http(base + "/api/prompt/compare/status")[2])["job"]
        if job["state"] != "running":
            break
        tick.wait(0.02)
    assert job["job_id"] == job_id and job["state"] == "done" and job["total"] == 1
    res = job["results"][0]
    assert res["name"] == "tiny-0.01B" and res["state"] == "done" and res["pass"] is True
    assert res["generated"]["decoding"] == "greedy" and res["generated"]["matched"].startswith("t")
    status, _, body = _http(base + "/api/prompt/compare/cancel", data=b"", headers=good)
    assert status == 200 and json.loads(body)["job"]["state"] == "done"            # nothing running: unchanged
    st = json.loads(_http(base + "/api/prompt/status")[2])
    assert st["busy"] is False and st["compare"] == {"job_id": job_id, "state": "done"}


def test_residual_flow_matches_real_block_boundaries(inf: Any) -> None:
    model = _model()
    captured: dict[int, dict[str, np.ndarray]] = {i: {} for i in range(L)}
    handles = []
    for i, block in enumerate(model.model.trunk):
        handles.append(block.register_forward_pre_hook(
            lambda _m, args, i=i: captured[i].__setitem__("input", args[0][0].detach().double().numpy().copy())))
        handles.append(block.ffn_norm.register_forward_pre_hook(
            lambda _m, args, i=i: captured[i].__setitem__("post", args[0][0].detach().double().numpy().copy())))
        handles.append(block.register_forward_hook(
            lambda _m, _args, out, i=i: captured[i].__setitem__("output", out[0][0].detach().double().numpy().copy())))
    try:
        tr = inf.trace(model, torch.tensor(IDS))
    finally:
        for h in handles:
            h.remove()
    assert tr.residual_flow.shape == (L, len(IDS), 6)
    for layer, point in captured.items():
        x, y, z = (point[k] for k in ("input", "post", "output"))
        attn, mlp = y - x, z - y
        rms = lambda a: np.sqrt(np.mean(a * a, axis=-1))
        cosine = (attn * mlp).sum(-1) / (np.linalg.norm(attn, axis=-1) * np.linalg.norm(mlp, axis=-1))
        want = np.stack((rms(x), rms(y), rms(z), rms(attn), rms(mlp), cosine), axis=-1)
        np.testing.assert_allclose(tr.residual_flow[layer], want, rtol=2e-6, atol=1e-7)
        assert np.isfinite(want).all() and np.max(rms(attn)) > .001 and np.max(rms(mlp)) > .001
    # These are owned scalar arrays. No [layer, token, hidden] residual data stays in Trace.
    assert tr.residual_flow.dtype == np.float32 and tr.residual_flow.flags.owndata
    assert tr.residual_flow.nbytes == L * len(IDS) * 6 * 4
    assert tr.output_entropy_bits.nbytes + tr.top1_margin.nbytes == len(IDS) * 8
    old = tr.residual_flow.copy()
    for point in captured.values():
        for a in point.values():
            a.fill(100)
    np.testing.assert_array_equal(tr.residual_flow, old)


def test_residual_scalars_known_values_and_zero_directions(inf: Any) -> None:
    before = torch.tensor([[3., 4.], [0., 0.], [2., -2.], [1.e30, -1.e30]])
    post = before + torch.tensor([[1., 0.], [0., 0.], [1., 0.], [1.e30, 0.]])
    after = post + torch.tensor([[-2., 0.], [0., 0.], [0., 0.], [0., 1.e30]])
    data = inf.residual_scalars(before, post, after)
    np.testing.assert_allclose(data[0], [math.sqrt(12.5), 4., math.sqrt(10.), math.sqrt(.5), math.sqrt(2.), -1.], rtol=1e-6)
    assert np.isnan(data[1, 5]) and np.isnan(data[2, 5])
    assert np.isfinite(data[:, :5]).all() and data[3, 5] == pytest.approx(0.)
    with pytest.raises(inf.PromptError, match="matching"):
        inf.residual_scalars(before, post[:1], after)


def test_output_entropy_and_margin_use_entire_vocabulary(inf: Any) -> None:
    tr = inf.trace(_model(), torch.tensor(IDS), top_k=1, keep_logits=True)
    p = torch.softmax(torch.from_numpy(tr.logits).double(), dim=-1)
    entropy = -(p * torch.log2(p)).sum(-1).numpy()
    top = torch.topk(p, 2, dim=-1).values
    np.testing.assert_allclose(tr.output_entropy_bits, entropy, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(tr.top1_margin, (top[:, 0] - top[:, 1]).numpy(), rtol=2e-5, atol=1e-7)
    assert np.all(tr.output_entropy_bits > -np.log2(tr.lens_p[-1, :, 0]))
    assert np.isfinite(tr.output_entropy_bits).all() and (tr.top1_margin >= 0).all()
    assert tr.lens_p.shape[-1] == 1


def test_token_info_residual_flow_missing_and_nonfinite_are_null(inf: Any, traced: tuple[Any, Any, Any]) -> None:
    tr, _, _ = traced
    first, stable = inf.first_top1(tr.final_rank)
    run = dict(trace=tr, first=first, stable=stable,
               lens_text=[[[str(t) for t in row] for row in stream] for stream in tr.lens_ids])
    eng = object.__new__(inf.PromptEngine)
    eng._get_run = lambda _rid: run
    flow = eng.token_info("fixture", 6)["residual_flow"]
    assert len(flow["layers"]) == L
    assert set(flow["layers"][0]) == set(inf.RESIDUAL_FLOW_FIELDS)
    assert all(isinstance(v, float) for row in flow["layers"] for v in row.values())
    assert flow["output_entropy_bits"] == float(tr.output_entropy_bits[6])
    assert flow["top1_margin"] == float(tr.top1_margin[6])
    bad = tr.residual_flow.copy()
    bad[0, 6, 0] = np.inf
    bad[0, 6, 5] = np.nan
    run["trace"] = replace(tr, residual_flow=bad)
    info = eng.token_info("fixture", 6)
    assert info["residual_flow"]["layers"][0]["input_rms"] is None
    assert info["residual_flow"]["layers"][0]["update_cosine"] is None
    json.dumps(info, allow_nan=False)
    run["trace"] = replace(tr, residual_flow=None, output_entropy_bits=None, top1_margin=None)
    info = eng.token_info("fixture", 6)
    assert info["residual_flow"] == dict(layers=[None] * L, output_entropy_bits=None, top1_margin=None)
    json.dumps(info, allow_nan=False)


def test_residual_hooks_removed_when_forward_fails(inf: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    def fail(*_args, **_kwargs):
        raise RuntimeError("fixture forward failure")
    monkeypatch.setattr(model.model.trunk[1].ffn, "forward", fail)
    with pytest.raises(RuntimeError, match="fixture forward failure"):
        inf.trace(model, torch.tensor(IDS))
    for block in model.model.trunk:
        assert not block._forward_pre_hooks and not block._forward_hooks
        assert not block.ffn_norm._forward_pre_hooks and not block.ffn.ffn.down_proj._forward_pre_hooks
        assert "_sdpa" not in vars(block.mixer)
    assert not model.model.rotary_emb._forward_pre_hooks
