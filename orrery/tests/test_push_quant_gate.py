"""C13-B: push_to_hf refuses a quantized GGUF unless a quant gate receipt supports it.

Supports = sha256-bound to the file, complete, ``dry_run`` exactly false, the protocol equal to
``quant_gate_protocol.RELEASE_PROTOCOL`` on every key, run on the checkpoint in ``--dir``, and a PASS that the receipt's
own counts re-derive (full item counts, both arms, a sanity pass, a numeric check re-judged from its recorded per-prompt
pairs and logit spreads, the MBPP-sanitized file's hash and size, no void reasons, a non-vacuous reference). These receipts are built by hand from the protocol module; test_quant_release_gate.py feeds real gate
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
MBPP_RECORD = {"sha256": "c" * 64, "n_tasks": QP.SUITE_SIZES["mbpp_sanitized"]}


def numeric_record(kind: str = "bf16", normalized: float = 0.004, std: float = 2.0, top1: bool = True) -> dict:
    """A numeric check record as main writes it: every prompt's largest gap is ``normalized`` x ``std`` (its logit std).

    The figures are computed here, not by ``QP.numeric_prompt_figures``, so the checker is compared with an
    independent derivation."""
    tol = QP.NUMERIC_NORMALIZED_TOLERANCE[kind]
    prompts = []
    for i in range(QP.NUMERIC_PROMPT_COUNT):
        server = [[100 + 10 * i + j, -0.25 - j] for j in range(QP.NUMERIC_TOP_K)]  # distinct per prompt, as real prompts are
        at = [lp + (normalized * std if j == 1 else 0.0) for j, (_, lp) in enumerate(server)]
        ranked = [[sid, lp] for (sid, _), lp in zip(server, at)]
        if not top1:
            ranked[0], ranked[1] = ranked[1], ranked[0]
        gap = max(abs(lp - t) for (_, lp), t in zip(server, at))
        prompts.append({"prompt_index": i, "n_tokens": 10 + i, "server_top": server, "torch_top": ranked, "torch_at_server_top": at,
                        "logit_std": std, "gap": gap, "normalized_gap": gap / std, "top1_agree": top1})
    worst = max(p["normalized_gap"] for p in prompts)
    return {"prompt_set": QP.NUMERIC_PROMPT_SET, "prompts_sha256": QP.NUMERIC_PROMPTS_SHA256, "top_k": QP.NUMERIC_TOP_K,
            "metric": QP.NUMERIC_METRIC, "tolerance": tol, "prompts": prompts, "max_gap": max(p["gap"] for p in prompts),
            "max_normalized_gap": worst, "ok": worst <= tol and top1, "weight_kind": kind, "reference_weights_rounded_to": kind,
            "reference_rounding": QP.NUMERIC_REFERENCE_ROUNDING,
            "reference_dtype": QP.NUMERIC_REFERENCE_DTYPE, "reference_device": "cpu", "hf_dtype": "bfloat16",
            "n_gpu_layers": 0}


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
        "arms": _arms(cmp), "sanity": {"ok": True, "reasons": []}, "numeric_check": numeric_record(),
        "datasets": {"mbpp_sanitized": dict(MBPP_RECORD)},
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


def _old_format(r):
    """The b7c149a receipt shape: an absolute max gap and a bare ok, no per-prompt pairs, no dataset record."""
    r["numeric_check"] = {"ok": True, "prompt_set": QP.NUMERIC_PROMPT_SET, "prompts_sha256": QP.NUMERIC_PROMPTS_SHA256,
                          "top_k": 5, "tolerance": 0.006, "gaps": [0.002] * 9, "max_gap": 0.002, "top1_agree": [True] * 9,
                          "weight_kind": "bf16"}
    r.pop("datasets")


def test_an_old_format_receipt_is_refused(env):
    """A receipt written before the normalized numeric check (absolute gaps, no pairs, no MBPP hash) is refused."""
    fresh = env[2].read_text(encoding="utf-8")
    refuse(env, _old_format, "numeric check: metric is None")
    env[2].write_text(fresh, encoding="utf-8")
    refuse(env, lambda r: r.pop("datasets"), "no MBPP-sanitized dataset record")


def _edit_prompt(i, **fields):
    def mutate(r):
        r["numeric_check"]["prompts"][i].update(fields)
    return mutate


def _over_tolerance(r):
    """Pairs that really fail (normalized gap 0.05 > 0.0264 for bf16) with every derived field and ok hand-set to pass."""
    bad = numeric_record(normalized=0.05)
    assert bad["ok"] is False
    good = r["numeric_check"]
    for mine, theirs in zip(good["prompts"], bad["prompts"]):
        mine.update(server_top=theirs["server_top"], torch_top=theirs["torch_top"],
                    torch_at_server_top=theirs["torch_at_server_top"])


def _loosened_tolerance(r):
    """A real miss (normalized gap 0.05) recorded with tolerance 1.0 and ok true: the checker judges with its own band."""
    r["numeric_check"] = dict(numeric_record(normalized=0.05), tolerance=1.0, ok=True)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r["numeric_check"].update(ok=None), "ok is not true"),
        (_loosened_tolerance, "fails when judged again"),
        (lambda r: r["numeric_check"].update(metric="absolute-v0"), "metric"),
        (lambda r: r["numeric_check"].update(top_k=3), "top_k"),
        (lambda r: r["numeric_check"].update(reference_dtype="bfloat16"), "reference_dtype"),
        (lambda r: r["numeric_check"].pop("reference_rounding"), "reference_rounding"),  # the pre-F03 all-tensor rule
        (lambda r: r["numeric_check"].update(reference_rounding="weight-type-all-v0"), "reference_rounding"),
        (lambda r: r["numeric_check"].update(weight_kind="q8_0"), "no tolerance for weight_kind 'q8_0'"),
        (lambda r: r["numeric_check"].pop("weight_kind"), "no tolerance for weight_kind None"),
        (lambda r: r["numeric_check"].pop("reference_weights_rounded_to"), "reference_weights_rounded_to"),
        (lambda r: r["numeric_check"].update(reference_weights_rounded_to="f16"), "reference_weights_rounded_to"),
        (lambda r: r["numeric_check"].update(tolerance=1.0), "recorded tolerance 1.0"),
        (lambda r: r["numeric_check"].pop("hf_dtype"), "hf_dtype"),
        (lambda r: r["numeric_check"].pop("n_gpu_layers"), "n_gpu_layers"),
        (lambda r: r["numeric_check"].update(n_gpu_layers=True), "n_gpu_layers"),
        (lambda r: r["numeric_check"]["prompts"].pop(), "per-prompt records missing"),
        (lambda r: r["numeric_check"].pop("prompts"), "per-prompt records missing"),
        (_edit_prompt(3, logit_std=0.0), "prompt 3 has malformed"),
        (_edit_prompt(3, logit_std=True), "prompt 3 has malformed"),
        (_edit_prompt(2, server_top=[[1, -0.1]] * 4), "prompt 2 has malformed"),
        (_edit_prompt(2, torch_at_server_top=[0.0] * 4), "prompt 2 has malformed"),
        (_edit_prompt(2, torch_top=[[True, -0.1]] * 5), "prompt 2 has malformed"),
        (_edit_prompt(5, normalized_gap=0.0), "prompt 5's recorded"),
        (_edit_prompt(5, gap=0.0), "prompt 5's recorded"),
        (_edit_prompt(5, top1_agree=False), "prompt 5's recorded"),
        (lambda r: r["numeric_check"].update(max_normalized_gap=0.0), "max_normalized_gap does not match"),
        (_over_tolerance, "fails when judged again"),
        (lambda r: r.update(numeric_check=numeric_record(top1=False)), "fails when judged again"),
        (lambda r: r.update(numeric_check=numeric_record(normalized=0.03)), "fails when judged again"),
        (lambda r: r["datasets"]["mbpp_sanitized"].update(n_tasks=258), "no MBPP-sanitized dataset record"),
        (lambda r: r["datasets"]["mbpp_sanitized"].update(sha256="c" * 63), "no MBPP-sanitized dataset record"),
        (lambda r: r["datasets"]["mbpp_sanitized"].update(sha256="c" * 65), "no MBPP-sanitized dataset record"),  # X3
        (lambda r: r["datasets"]["mbpp_sanitized"].update(sha256="c" * 64 + "\n"), "no MBPP-sanitized dataset record"),
        (lambda r: r["datasets"]["mbpp_sanitized"].update(sha256="C" * 64), "no MBPP-sanitized dataset record"),
        (lambda r: r["datasets"].pop("mbpp_sanitized"), "no MBPP-sanitized dataset record"),
    ],
)
def test_the_numeric_check_is_judged_again_from_its_recorded_fields(env, mutate, match):
    refuse(env, mutate, match)


@pytest.mark.parametrize("kind", ["bf16", "f16", "f32"])
def test_a_numeric_check_within_its_types_tolerance_is_accepted(tmp_path, kind):
    g = _gguf(tmp_path / "q.gguf", weight_type=Q8_0)
    rel = release_dir(tmp_path / "rel")
    tol = QP.NUMERIC_NORMALIZED_TOLERANCE[kind]
    rec = release_receipt(g, rel)
    rec["numeric_check"] = numeric_record(kind, normalized=tol * 0.9, std=4.0)  # trained-scale spread: raw gaps > old bands
    assert rec["numeric_check"]["max_gap"] > 0.006  # the old absolute bf16 band would have refused it
    assert check(g, write(tmp_path / "r.json", rec), rel)["verdict"] == "PASS"
    rec["numeric_check"] = numeric_record(kind, normalized=tol * 1.1, std=4.0)
    with pytest.raises(ValueError, match="fails when judged again"):
        check(g, write(tmp_path / "r.json", rec), rel)


def test_a_short_reference_sha_is_refused(env):
    """Mutant R14: the reference GGUF hash must be a full 64-character sha256 (X3: the whole string, lowercase hex)."""
    refuse(env, lambda r: r["reference"].update(gguf_sha256="f" * 63), "no reference GGUF recorded")
    refuse(env, lambda r: r["reference"].update(gguf_sha256="f" * 65), "no reference GGUF recorded")
    refuse(env, lambda r: r["reference"].update(gguf_sha256="f" * 63 + "g"), "no reference GGUF recorded")
    refuse(env, lambda r: r["reference"].update(gguf_sha256="f" * 64 + "\n"), "no reference GGUF recorded")


def _grow(probe: str, n: int):
    """Comparisons (and arm summaries) on ``n`` items for ``probe``, every count self-consistent."""
    def mutate(r):
        c = r["quants"]["Q8_0"]["comparisons"][probe]
        c["n"] = n
        for arm, key in (("reference", "ref_pass"), ("Q8_0", "other_pass")):
            r["arms"][arm][probe] = {"n": n, "rate": c[key] / n}
    return mutate


@pytest.mark.parametrize("probe,n", [("arithmetic", 301), ("bash_suite", 101), ("mbpp_sanitized", 258)])
def test_comparisons_on_more_items_than_a_full_run_are_refused(env, probe, n):
    """Mutant R9 (``n < n_expected``): a comparison on more items than the release size is not that release run."""
    refuse(env, _grow(probe, n), f"{probe}: judged on n={n}")


@pytest.mark.parametrize("key,value", [("n_samples", True), ("top_p", True), ("temperature", False), ("arith_seed", False)])
def test_a_bool_is_not_a_number_in_the_protocol(env, key, value):
    """Mutant R16: True == 1 and False == 0 in Python; the allowlist must still refuse a bool where a number is due."""
    assert value == QP.RELEASE_PROTOCOL[key]
    proto = release_protocol(**{key: value})
    assert [g.split(":")[0] for g in QP.release_shortfalls(proto)] == [key]
    refuse(env, lambda r: r.update(protocol=proto), "not a release-grade run")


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


# ---- cycle 6: internal-consistency checks on the recorded numeric pairs (each is a forged receipt that is otherwise
# self-consistent: every derived field is recomputed, so only the named check can refuse it) ----
def _rebuild(i, *, server=None, torch_top=None, at=None, **fields):
    """Replace prompt ``i``'s pairs and recompute its gap / normalized gap / top-1 and the record's max and ok."""
    def mutate(r):
        n = r["numeric_check"]
        p = n["prompts"][i]
        p["server_top"] = server if server is not None else p["server_top"]
        p["torch_top"] = torch_top if torch_top is not None else p["torch_top"]
        p["torch_at_server_top"] = at if at is not None else p["torch_at_server_top"]
        p.update(fields)
        p["gap"] = max(abs(lp - t) for (_, lp), t in zip(p["server_top"], p["torch_at_server_top"]))
        p["normalized_gap"] = p["gap"] / p["logit_std"]
        p["top1_agree"] = p["server_top"][0][0] == p["torch_top"][0][0]
        n["max_normalized_gap"] = max(q["normalized_gap"] for q in n["prompts"])
        n["max_gap"] = max(q["gap"] for q in n["prompts"])
    return mutate


def _prompt(i):
    return numeric_record()["prompts"][i]


def test_a_consistent_rebuild_is_still_accepted(env):
    """The forged-receipt helper itself must not trip any check (otherwise the tests below prove nothing)."""
    g, rel, r = env
    rec = json.loads(r.read_text(encoding="utf-8"))
    _rebuild(3)(rec)
    assert check(g, write(r, rec), rel)["verdict"] == "PASS"


def _torch_value_differs(r):
    p = r["numeric_check"]["prompts"][3]
    top = [list(x) for x in p["torch_top"]]
    top[1][1] -= 0.5  # token top[1][0] is also in torch_at_server_top, with the old value
    _rebuild(3, torch_top=top)(r)


def _server_ids_repeat(r):
    p = _prompt(2)
    server = [list(x) for x in p["server_top"]]
    server[3][0] = server[1][0]
    _rebuild(2, server=server)(r)


def _torch_ids_repeat(r):
    p = _prompt(2)
    top = [list(x) for x in p["torch_top"]]
    top[4] = list(top[3])
    _rebuild(2, torch_top=top)(r)


def _server_logprob_positive(r):
    p = _prompt(6)
    server = [list(x) for x in p["server_top"]]
    server[2][1] = 0.25
    _rebuild(6, server=server, at=[lp for _, lp in server])(r)


def _torch_logprob_positive(r):
    p = _prompt(6)
    at = list(p["torch_at_server_top"])
    at[4] = 0.5
    server = [list(x) for x in p["server_top"]]
    server[4][1] = 0.5
    top = [list(x) for x in p["torch_top"]]
    top[4][1] = 0.5
    _rebuild(6, server=server, torch_top=top, at=at)(r)


def _duplicate_record(r):
    prompts = r["numeric_check"]["prompts"]
    dup = dict(prompts[0], prompt_index=4, n_tokens=prompts[4]["n_tokens"])
    prompts[4] = dup


def _same_index_twice(r):
    r["numeric_check"]["prompts"][4]["prompt_index"] = 3


def _extra_record(r):
    r["numeric_check"]["prompts"].append(dict(_prompt(0), prompt_index=9, server_top=[[900 + j, -1.0 - j] for j in range(5)],
                                              torch_top=[[900 + j, -1.0 - j] for j in range(5)],
                                              torch_at_server_top=[-1.0 - j for j in range(5)]))


@pytest.mark.parametrize(
    "mutate,match",
    [
        (_torch_value_differs, "PyTorch logprob for token .* in torch_at_server_top but"),
        (_server_ids_repeat, "prompt 2's server top-k ids are not unique"),
        (_torch_ids_repeat, "prompt 2's PyTorch top-k ids are not unique"),
        (_server_logprob_positive, "prompt 6 has a logprob above 0"),
        (_torch_logprob_positive, "prompt 6 has a logprob above 0"),
        (_duplicate_record, "prompt 4 repeats the figures of prompt 0"),
        (_same_index_twice, "record 4 has prompt_index 3, not 4"),
        (_extra_record, "per-prompt records missing or extra"),
        (_rebuild(1, n_tokens=0), "prompt 1's n_tokens 0"),
        (_rebuild(1, n_tokens=21), "prompt 1's n_tokens 21"),  # the prompt is 20 bytes: no tokenizer emits more tokens
        (_rebuild(1, n_tokens=True), "prompt 1's n_tokens True"),
        (_rebuild(1, n_tokens="12"), "prompt 1's n_tokens '12'"),
        (_rebuild(1, prompt_index=True), "record 1 has prompt_index True"),
        (lambda r: r["numeric_check"]["prompts"][1].pop("n_tokens"), "prompt 1's n_tokens None"),
        (lambda r: r["numeric_check"]["prompts"][1].pop("prompt_index"), "record 1 has prompt_index None"),
    ],
)
def test_forged_numeric_receipts_with_inconsistent_pairs_are_refused(env, mutate, match):
    refuse(env, mutate, match)


def test_negative_token_ids_are_malformed(env):
    """Mutant X4: a token id below 0 is not a token id (in the server's or PyTorch's list)."""
    refuse(env, _edit_prompt(2, server_top=[[-1 if j == 0 else 100 + j, -0.25 - j] for j in range(5)]), "prompt 2 has malformed")
    refuse(env, _edit_prompt(2, torch_top=[[-5 if j == 4 else 100 + j, -0.25 - j] for j in range(5)]), "prompt 2 has malformed")
