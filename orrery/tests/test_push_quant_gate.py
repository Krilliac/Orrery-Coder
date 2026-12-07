"""C13-B: push_to_hf refuses a quantized GGUF unless a quant gate receipt supports it.

Supports = sha256-bound to the file, complete, ``dry_run`` exactly false, the protocol equal to
``quant_gate_protocol.RELEASE_PROTOCOL`` on every key, run on the checkpoint in ``--dir``, and a PASS that the receipt's
own counts re-derive (full item counts, both arms, sanity and numeric checks passed, no void reasons, a non-vacuous
reference). These receipts are built by hand from the protocol module; test_quant_release_gate.py feeds real gate
output through the same checker.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from orrery import push_to_hf
from orrery import quant_gate_protocol as QP
from orrery.tests.test_hf_pro_stream import _write_minimal_model_release

Q8_0, F32, BF16 = 8, 0, 30
SUITES = QP.REQUIRED_SUITES


def _gguf(path: Path, *, weight_type: int, salt: bytes = b"") -> Path:
    """Minimal GGUF v3 tied to the minimal release config: one 2-D weight of ``weight_type`` plus a 1-D F32 norm."""

    def s(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 4))
    buf += s("general.architecture") + struct.pack("<I", 8) + s("qwen3")
    for key, value in (("qwen3.embedding_length", 8), ("qwen3.block_count", 1), ("qwen3.vocab_size", 16)):
        buf += s(key) + struct.pack("<II", 4, value)
    buf += s("blk.0.attn_q.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 32, 8) + struct.pack("<IQ", weight_type, 0)
    buf += s("output_norm.weight") + struct.pack("<I", 1) + struct.pack("<Q", 8) + struct.pack("<IQ", F32, 64)
    while len(buf) % 32:
        buf.append(0)
    buf += b"\x00" * 16 + salt
    path.write_bytes(bytes(buf))
    return path


def release_protocol(**overrides) -> dict:
    """A protocol section equal to RELEASE_PROTOCOL (each OneOf resolved to an allowed backend, as the gate records it)."""
    def plain(v):
        if isinstance(v, QP.OneOf):
            return v[0]
        if isinstance(v, dict) or hasattr(v, "items"):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, tuple):
            return [plain(x) for x in v]
        return v

    proto = plain(QP.RELEASE_PROTOCOL)
    proto["isolation"] = {"bash_suite": "wsl", "powershell_suite": "windows-sandbox", "mbpp_sanitized": "wsl"}
    proto.update(overrides)
    return proto


def release_dir(path: Path) -> Path:
    """The smallest folder ``checkpoint_fingerprint`` accepts: config.json plus one safetensors file."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type": "orrery"}', encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")
    return path


def _counts(ref_pass: dict, other_pass: dict, discord=(2, 2)) -> dict:
    """Comparisons with the counts a full run produces; ``discord`` = (ref-only, other-only) passes on each suite."""
    n_arith = QP.RELEASE_PROTOCOL["arith_items"]
    rp, op = ref_pass["arithmetic"], other_pass["arithmetic"]
    drop, fails = QP.judge_arithmetic(n_arith, rp, op, max_drop_points=2.0)
    out = {"arithmetic": {"n": n_arith, "ref_pass": rp, "other_pass": op, "ref_em": rp / n_arith, "other_em": op / n_arith,
                          "drop_points": drop, "max_drop_points": 2.0, "fails": fails}}
    for s, n in QP.SUITE_SIZES.items():
        b, c = discord
        r = ref_pass[s]
        o = r - b + c
        p, f = QP.judge_suite(b, c, alpha=0.05)
        out[s] = {"n": n, "ref_pass": r, "other_pass": o, "ref_pass_at_1": r / n, "other_pass_at_1": o / n,
                  "ref_only_pass": b, "other_only_pass": c, "mcnemar_p": p, "alpha": 0.05, "fails": f}
    return out


def _arms(cmp: dict, quant_name: str = "Q8_0") -> dict:
    return {"reference": {k: {"n": v["n"], "rate": v["ref_pass"] / v["n"]} for k, v in cmp.items()},
            quant_name: {k: {"n": v["n"], "rate": v["other_pass"] / v["n"]} for k, v in cmp.items()}}


REF_PASS = {"arithmetic": 150, "bash_suite": 60, "powershell_suite": 55, "mbpp_sanitized": 120}


def release_receipt(gguf: Path | None, rel: Path, *, sha: str | None = None, verdict: str = "PASS",
                    discord=(2, 2), other_pass: dict | None = None, ref_pass: dict | None = None) -> dict:
    """A self-consistent release-grade receipt for ``gguf`` judged on the checkpoint in ``rel``."""
    ref = ref_pass or REF_PASS
    other = other_pass or {**ref, "arithmetic": ref["arithmetic"] - 1}
    cmp = _counts(ref, other, discord)
    return {
        "schema": QP.SCHEMA, "status": "complete", "void_reasons": [], "dry_run": False, "release_shortfalls": [],
        "protocol": release_protocol(), "checkpoint": QP.checkpoint_fingerprint(rel),
        "reference": {"name": "reference", "gguf_name": "ref.gguf", "gguf_sha256": "f" * 64},
        "arms": _arms(cmp), "sanity": {"ok": True, "reasons": []},
        "numeric_check": {"ok": True, "prompt_set": QP.NUMERIC_PROMPT_SET, "prompts_sha256": QP.NUMERIC_PROMPTS_SHA256,
                          "max_gap": 0.002, "tolerance": 0.006},
        "quants": {"Q8_0": {"gguf_sha256": sha or push_to_hf.sha256_file(gguf), "verdict": verdict, "reasons": [],
                            "comparisons": cmp}},
    }


def write(path: Path, receipt: dict) -> Path:
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return path


def check(gguf: Path, receipt_path: Path | None, rel: Path):
    return push_to_hf.check_quant_gate(gguf, push_to_hf.verify_gguf_artifact(gguf), receipt_path, release_dir=rel)


@pytest.fixture
def env(tmp_path):
    """(quantized gguf, release dir, receipt path holding a valid release receipt)."""
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    return g, rel, write(tmp_path / "r.json", release_receipt(g, rel))


def refuse(env, mutate, match):
    g, rel, r = env
    rec = json.loads(r.read_text(encoding="utf-8"))
    mutate(rec)
    write(r, rec)
    with pytest.raises(ValueError, match=match):
        check(g, r, rel)


# ---- GGUF classification ------------------------------------------------------------------------------
def test_verify_reports_quantized_only_for_2d_non_float_tensors(tmp_path):
    q = push_to_hf.verify_gguf_artifact(_gguf(tmp_path / "q.gguf", weight_type=Q8_0))
    assert q["quantized"] is True and q["weight_types"] == [Q8_0]
    assert push_to_hf.verify_gguf_artifact(_gguf(tmp_path / "f.gguf", weight_type=F32))["quantized"] is False
    b = push_to_hf.verify_gguf_artifact(_gguf(tmp_path / "b.gguf", weight_type=BF16))
    assert b["quantized"] is False and b["weight_types"] == [BF16]


@pytest.mark.parametrize("ggml_type,expected", [(1, False), (24, False), (12, True), (2, True), (16, True)])
def test_ggml_type_classification(tmp_path, ggml_type, expected):
    g = _gguf(tmp_path / f"t{ggml_type}.gguf", weight_type=ggml_type)
    assert push_to_hf.verify_gguf_artifact(g)["quantized"] is expected


# ---- the happy path and the basic refusals --------------------------------------------------------------
def test_unquantized_gguf_needs_no_receipt(tmp_path):
    g = _gguf(tmp_path / "bf16.gguf", weight_type=BF16)
    assert check(g, None, tmp_path) == {"required": False}


def test_quantized_gguf_without_receipt_is_refused(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    with pytest.raises(ValueError, match="no quant gate receipt"):
        check(g, None, release_dir(tmp_path / "rel"))


def test_a_consistent_release_receipt_beside_the_file_is_accepted_and_hash_bound(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    write(tmp_path / "quant_gate.json", release_receipt(g, rel))
    out = check(g, None, rel)
    assert out["required"] is True and out["verdict"] == "PASS" and out["sha256"] == push_to_hf.sha256_file(g)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r["quants"]["Q8_0"].update(verdict="REFUSE"), "verdict 'REFUSE'"),
        (lambda r: r.update(status="void"), "not complete"),
        (lambda r: r.update(dry_run=True), "dry-run"),
        (lambda r: r["quants"]["Q8_0"].update(gguf_sha256="0" * 64), "stale or belongs to another"),
        (lambda r: r.update(schema="orrery-quant-gate-v1"), "not a orrery-quant-gate-v2"),
    ],
)
def test_bad_receipts_are_refused(env, mutate, match):
    refuse(env, mutate, match)


def test_receipt_goes_stale_when_the_file_changes(env):
    g, rel, r = env
    _gguf(g, weight_type=Q8_0, salt=b"edited")
    with pytest.raises(ValueError, match="stale"):
        check(g, r, rel)


def test_wrong_schema_and_garbage_receipts_are_refused(tmp_path):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    with pytest.raises(ValueError, match="not a orrery-quant-gate-v2"):
        check(g, write(tmp_path / "r.json", {"schema": "other", "status": "complete"}), rel)
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read"):
        check(g, tmp_path / "bad.json", rel)


@pytest.mark.parametrize("quants", [None, [], "x", {"Q8_0": "PASS"}, {}])
def test_malformed_quants_section_is_refused_not_crashed(env, quants):
    refuse(env, lambda r: r.update(quants=quants), "does not cover")


def test_sibling_pass_entry_does_not_cover_a_refused_file(env):
    """A receipt whose Q8_0 PASSes but whose entry for THIS file's hash REFUSEs must refuse this file."""
    def mutate(r):
        mine = r["quants"].pop("Q8_0")
        r["quants"]["Q8_0"] = dict(mine, gguf_sha256="a" * 64)
        r["quants"]["Q4_K_M"] = dict(mine, verdict="REFUSE", reasons=["arith"])
    refuse(env, mutate, "verdict 'REFUSE'")


@pytest.mark.parametrize("second_verdict", ["PASS", "REFUSE"])
def test_two_entries_with_this_files_hash_are_ambiguous_and_refused(env, second_verdict):
    refuse(env, lambda r: r["quants"].update(Q8_0_copy=dict(r["quants"]["Q8_0"], verdict=second_verdict)), "ambiguous")


# ---- dry_run must be exactly false ------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["<drop>", None, 0, "false"])
def test_dry_run_must_be_an_explicit_false(env, value):
    refuse(env, (lambda r: r.pop("dry_run")) if value == "<drop>" else (lambda r: r.update(dry_run=value)), "dry_run")


# ---- the protocol allowlist: every key, perturbed in turn -------------------------------------------------
def _perturb(value):
    """A value that differs from ``value`` (and from every member of a OneOf)."""
    if isinstance(value, bool):
        return not value
    if value is None:
        return 5
    if isinstance(value, (int, float)):
        return value * 2 + 1
    if isinstance(value, str):
        return value + "-other"
    if isinstance(value, list):
        return value[:-1]
    if isinstance(value, dict):
        first = next(iter(value))
        return {**value, first: "unsandboxed"}
    raise AssertionError(f"no perturbation for {value!r}")


@pytest.mark.parametrize("key", sorted(QP.RELEASE_PROTOCOL))
def test_every_release_protocol_key_is_enforced(env, key):
    """Changing or dropping ANY key of RELEASE_PROTOCOL makes the receipt not release-grade (no knob can be forgotten)."""
    proto = release_protocol()
    assert QP.release_shortfalls(proto) == []
    changed = dict(proto, **{key: _perturb(proto[key])})
    gaps = QP.release_shortfalls(changed)
    assert len(gaps) == 1 and gaps[0].startswith(key + ":"), gaps
    dropped = {k: v for k, v in proto.items() if k != key}
    assert [g.split(":")[0] for g in QP.release_shortfalls(dropped)] == [key]
    refuse(env, lambda r: r.update(protocol=changed), "not a release-grade run")
    refuse(env, lambda r: r.update(protocol=dropped), "not a release-grade run")


def test_an_unexpected_protocol_key_is_a_shortfall(env):
    proto = dict(release_protocol(), hidden_knob=1)
    assert QP.release_shortfalls(proto) == ["hidden_knob: unexpected protocol key"]
    refuse(env, lambda r: r.update(protocol=proto), "not a release-grade run")


@pytest.mark.parametrize(
    "change",
    [
        {"max_new_tokens": 1}, {"timeout": 0.01}, {"limit": 5}, {"arith_items": 5}, {"arith_items": 1000},
        {"suites": ["bash_suite"]}, {"sanity_pass": False}, {"numeric_check": None},
        {"isolation": {"bash_suite": "auto", "powershell_suite": "windows-sandbox", "mbpp_sanitized": "wsl"}},
        {"isolation": {"bash_suite": "fixture", "powershell_suite": "windows-sandbox", "mbpp_sanitized": "wsl"}},
        {"isolation": {"bash_suite": "wsl"}}, {"isolation": "wsl"}, {"isolation": None},
        {"temperature": 0.7}, {"ctx_size": 512}, {"arith_items": True}, {"arith_items": "300"},
    ],
)
def test_reduced_or_unsandboxed_protocols_are_refused(env, change):
    proto = release_protocol(**change)
    assert QP.release_shortfalls(proto)
    refuse(env, lambda r: r.update(protocol=proto), "not a release-grade run")


@pytest.mark.parametrize("protocol", ["<drop>", "full", None, []])
def test_missing_or_malformed_protocol_is_refused(env, protocol):
    refuse(env, (lambda r: r.pop("protocol")) if protocol == "<drop>" else (lambda r: r.update(protocol=protocol)),
           "not a release-grade run")


def test_approved_isolation_is_exactly_the_registered_backends():
    from orrery import execution_guard

    assert push_to_hf.QUANT_GATE_APPROVED_ISOLATION == frozenset(execution_guard.ISOLATION_BACKENDS)
    assert set(QP.RESOLVED_ISOLATION) == QP.SELECTABLE_ISOLATION - {"auto"}


# ---- the evidence: the verdict is re-derived, not trusted -------------------------------------------------
def test_refuse_counts_edited_to_pass_are_refused(tmp_path):
    """Probe B: a real REFUSE (12 suite items lost, 0 gained) with only ``verdict`` (and ``fails``) edited to PASS."""
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    rec = release_receipt(g, rel, discord=(12, 0))
    assert rec["quants"]["Q8_0"]["comparisons"]["bash_suite"]["fails"] is True
    with pytest.raises(ValueError, match="fail the release rule"):
        check(g, write(tmp_path / "r.json", rec), rel)
    for c in rec["quants"]["Q8_0"]["comparisons"].values():
        c["fails"] = False
    with pytest.raises(ValueError, match="fail the release rule"):
        check(g, write(tmp_path / "r.json", rec), rel)
    big_drop = release_receipt(g, rel, other_pass={**REF_PASS, "arithmetic": REF_PASS["arithmetic"] - 30})
    big_drop["quants"]["Q8_0"]["comparisons"]["arithmetic"]["fails"] = False
    with pytest.raises(ValueError, match="arithmetic: the recorded counts fail"):
        check(g, write(tmp_path / "r.json", big_drop), rel)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r.update(void_reasons=["sanity: disagree"]), "void_reasons"),  # probe C
        (lambda r: r.pop("void_reasons"), "void_reasons"),
        (lambda r: r.update(sanity={"ok": False}), "sanity"),
        (lambda r: r.update(sanity=None), "sanity"),
        (lambda r: r.update(numeric_check=None), "numeric check"),
        (lambda r: r["numeric_check"].update(ok=False), "numeric check"),
        (lambda r: r["numeric_check"].update(prompt_set="orrery-numeric-v0"), "numeric check"),
        (lambda r: r["numeric_check"].update(prompts_sha256="0" * 64), "numeric check"),
        (lambda r: r.pop("reference"), "no reference GGUF"),
        (lambda r: r.update(arms={}), "arms"),  # probe D
        (lambda r: r["arms"].pop("Q8_0"), "arms"),
        (lambda r: r["arms"]["reference"]["bash_suite"].update(rate=0.9), "arm summaries"),
        (lambda r: r["arms"]["Q8_0"]["arithmetic"].update(n=5), "arm summaries"),
        (lambda r: r["quants"]["Q8_0"]["comparisons"]["arithmetic"].update(n=299), "n=299"),
        (lambda r: r["quants"]["Q8_0"]["comparisons"]["bash_suite"].update(n=1), "n=1"),  # probe E
        (lambda r: r["quants"]["Q8_0"]["comparisons"]["mbpp_sanitized"].update(n=256), "n=256"),
        (lambda r: r["quants"]["Q8_0"]["comparisons"]["bash_suite"].update(other_only_pass=5), "discordant"),
        (lambda r: r["quants"]["Q8_0"]["comparisons"]["bash_suite"].update(ref_pass=101), "n=100"),
        (lambda r: r["quants"]["Q8_0"]["comparisons"]["bash_suite"].update(fails=True), "fail the release rule"),
        (lambda r: r["quants"]["Q8_0"]["comparisons"].pop("powershell_suite"), "comparisons cover"),
        (lambda r: r["quants"]["Q8_0"].update(comparisons={}), "comparisons cover"),
    ],
)
def test_receipts_whose_evidence_does_not_support_pass_are_refused(env, mutate, match):
    refuse(env, mutate, match)


def test_a_vacuous_reference_is_refused(tmp_path):
    """A reference at 0% on every probe passes every paired test against an equally broken quant: nothing was measured."""
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    zero = dict.fromkeys(REF_PASS, 0)
    rec = release_receipt(g, rel, discord=(0, 0), other_pass=zero, ref_pass=zero)
    with pytest.raises(ValueError, match="vacuous reference"):
        check(g, write(tmp_path / "r.json", rec), rel)


def test_a_minimal_handwritten_receipt_is_refused(tmp_path):
    """Probe G: six plausible keys, no evidence."""
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    rec = {"schema": QP.SCHEMA, "status": "complete", "dry_run": False,
           "protocol": {"limit": None, "arith_items": 300, "suites": list(SUITES), "isolation": "wsl"},
           "quants": {"x": {"gguf_sha256": push_to_hf.sha256_file(g), "verdict": "PASS",
                            "comparisons": {"arithmetic": {"n": 300}, **{s: {"n": 1} for s in SUITES}}}}}
    with pytest.raises(ValueError, match="not a release-grade run"):
        check(g, write(tmp_path / "r.json", rec), rel)
    rec["protocol"] = release_protocol()
    rec["checkpoint"] = QP.checkpoint_fingerprint(rel)
    with pytest.raises(ValueError, match="does not support its PASS"):
        check(g, write(tmp_path / "r.json", rec), rel)


# ---- the receipt names the checkpoint being pushed ---------------------------------------------------------
@pytest.mark.parametrize("what", ["config", "weights", "extra shard", "no weights", "no checkpoint", "partial"])
def test_receipt_for_another_checkpoint_is_refused(env, what):
    g, rel, r = env
    if what == "config":
        (rel / "config.json").write_text('{"model_type": "orrery", "hidden_size": 9}', encoding="utf-8")
    elif what == "weights":
        (rel / "model.safetensors").write_bytes(b"other weights")
    elif what == "extra shard":
        (rel / "model-00002.safetensors").write_bytes(b"more")
    elif what == "no weights":
        (rel / "model.safetensors").unlink()
    elif what == "no checkpoint":
        rec = json.loads(r.read_text(encoding="utf-8"))
        rec["checkpoint"] = None
        write(r, rec)
    else:
        rec = json.loads(r.read_text(encoding="utf-8"))
        rec["checkpoint"].pop("weights_sha256")
        write(r, rec)
    with pytest.raises(ValueError, match="was not run on the checkpoint"):
        check(g, r, rel)


# ---- push_to_hf.main ---------------------------------------------------------------------------------------
class _FakeApi:
    seen: dict = {}

    def create_repo(self, **kw):
        pass

    def create_commit(self, repo_id, operations, **kw):
        _FakeApi.seen["names"] = [op.path_in_repo for op in operations]
        return "ok"


def test_main_dry_run_refuses_then_accepts_a_quantized_gguf(tmp_path, monkeypatch):
    import huggingface_hub

    rel = _write_minimal_model_release(tmp_path / "rel")
    g = _gguf(tmp_path / "model-q8_0.gguf", weight_type=Q8_0)
    argv = ["--dir", str(rel), "--repo-id", "u/m", "--include-gguf", str(g)]
    with pytest.raises(ValueError, match="no quant gate receipt"):
        push_to_hf.main(argv + ["--dry-run"])
    write(tmp_path / "quant_gate.json", release_receipt(g, rel, verdict="REFUSE"))
    with pytest.raises(ValueError, match="verdict 'REFUSE'"):
        push_to_hf.main(argv + ["--dry-run"])
    other = release_dir(tmp_path / "other_ckpt")
    write(tmp_path / "quant_gate.json", release_receipt(g, other))
    with pytest.raises(ValueError, match="was not run on the checkpoint"):
        push_to_hf.main(argv + ["--dry-run"])
    write(tmp_path / "quant_gate.json", release_receipt(g, rel))
    push_to_hf.main(argv + ["--dry-run"])  # a supported PASS: verification succeeds, nothing uploaded

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    _FakeApi.seen.clear()
    push_to_hf.main(argv)
    assert "model-q8_0.gguf" in _FakeApi.seen["names"]
    # an explicit --quant-gate elsewhere works too
    (tmp_path / "quant_gate.json").unlink()
    receipt = write(tmp_path / "elsewhere.json", release_receipt(g, rel))
    push_to_hf.main(argv + ["--quant-gate", str(receipt), "--dry-run"])


def test_main_refuses_when_the_gguf_changes_between_the_gate_check_and_the_upload_snapshot(tmp_path, monkeypatch):
    """The upload copy is hashed again: a same-size edit after check_quant_gate (invisible to the header re-check)
    must stop the upload before anything is sent."""
    import huggingface_hub

    rel = _write_minimal_model_release(tmp_path / "rel")
    g = _gguf(tmp_path / "model-q8_0.gguf", weight_type=Q8_0)
    write(tmp_path / "quant_gate.json", release_receipt(g, rel))
    real_check = push_to_hf.check_quant_gate

    def check_then_tamper(*a, **kw):
        out = real_check(*a, **kw)
        data = bytearray(g.read_bytes())
        data[-1] ^= 0xFF  # a padding byte: same size, same header
        g.write_bytes(bytes(data))
        return out

    monkeypatch.setattr(push_to_hf, "check_quant_gate", check_then_tamper)
    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    _FakeApi.seen.clear()
    with pytest.raises(ValueError, match="changed between the quant gate check and the upload snapshot"):
        push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", "--include-gguf", str(g)])
    assert "names" not in _FakeApi.seen
