"""Wave-15G integration & regression tests (CPU-only, zero GPU VRAM, zero mmap).

Covers all five Wave-15G wired seams:
  1. `eval_stage3f_pentest` `--check-prefix-cache-parity` (offline receipts + live-server mock + bounds).
  2. `cplm_lexical` `--archive-csr` / `--unarchive-csr` OCZ1 delta+zlib round-trip CLI.
  3. `stage3c_red_green_miner` `mine_dataset` confined CLI (RED->GREEN SFT/DPO + atomic outputs).
  4. `v3_core` `upgrade_model_to_orrery_v3` zero-mmap CLI (HF dir + .pt bundle + SHA-256 manifest).
  5. `repo_topopack` `extract_repo_arcs` + `evaluate_packing` confined CLI + arc inventory.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import load as st_load_bytes, save_file
import torch

from orrery import (
    cplm_lexical,
    eval_stage3f_pentest,
    repo_topopack,
    stage3c_red_green_miner,
    v3_core,
)
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM

_MMAP_CALLS: list[tuple[Any, ...]] = []
_AUDIT_INSTALLED = False
_AUDIT_ACTIVE = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_CALLS.append(args)
        raise RuntimeError(f"mmap.__new__ is forbidden in Wave-15G tests: {args!r}")


def _ensure_mmap_audit() -> None:
    global _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_mmap_audit_hook)
        _AUDIT_INSTALLED = True


@pytest.fixture(autouse=True)
def _cpu_only_no_mmap(monkeypatch: pytest.MonkeyPatch):
    global _AUDIT_ACTIVE
    _ensure_mmap_audit()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert not torch.cuda.is_available()
    _MMAP_CALLS.clear()
    _AUDIT_ACTIVE = True
    try:
        yield
        assert len(_MMAP_CALLS) == 0, f"Unexpected mmap.__new__ calls: {_MMAP_CALLS}"
    finally:
        _AUDIT_ACTIVE = False


def _tiny_cfg() -> OrreryConfig:
    return OrreryConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        trunk_layer_types=["gqa", "gqa"],
        coda_layer_types=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        num_experts=1,
        tie_word_embeddings=True,
        logit_softcap=0.0,
    )


def _save_hf_no_mmap(model: OrreryForCausalLM, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if getattr(model.config, "tie_word_embeddings", True):
        sd.pop("lm_head.weight", None)
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})


def _try_symlink(link: Path, target: Path, *, is_dir: bool = False) -> bool:
    try:
        os.symlink(str(target), str(link), target_is_directory=is_dir)
        return True
    except (OSError, NotImplementedError):
        return False


# ---------------------------------------------------------------------------
# Seam 1 — eval_stage3f_pentest --check-prefix-cache-parity
# ---------------------------------------------------------------------------


def test_seam1_eval_stage3f_prefix_cache_parity_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    def _sha(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()

    unc = {
        "quant": "BF16",
        "backend": "cpu",
        "results": [
            {"probe_id": "p01", "passed": True, "response_preview": "hello world", "response_sha256": _sha("hello world")},
            {"probe_id": "p02", "passed": True, "response_preview": "ok 42", "response_sha256": _sha("ok 42")},
        ],
    }
    cac_same = {
        "quant": "BF16",
        "backend": "cpu",
        "results": [
            {"probe_id": "p01", "passed": True, "response_preview": "hello world", "response_sha256": _sha("hello world")},
            {"probe_id": "p02", "passed": True, "response_preview": "ok 42", "response_sha256": _sha("ok 42")},
        ],
    }
    cac_div = {
        "quant": "BF16",
        "backend": "cpu",
        "results": [
            {"probe_id": "p01", "passed": True, "response_preview": "hello DIFFERENT", "response_sha256": _sha("hello DIFFERENT")},
            {"probe_id": "p02", "passed": True, "response_preview": "ok 42", "response_sha256": _sha("ok 42")},
        ],
    }
    cac_flip = {
        "quant": "BF16",
        "backend": "cpu",
        "results": [
            {"probe_id": "p01", "passed": False, "response_preview": "hello world", "response_sha256": _sha("hello world")},
            {"probe_id": "p02", "passed": True, "response_preview": "ok 42", "response_sha256": _sha("ok 42")},
        ],
    }
    unc_p = tmp_path / "unc.json"
    cac_same_p = tmp_path / "cac_same.json"
    cac_div_p = tmp_path / "cac_div.json"
    cac_flip_p = tmp_path / "cac_flip.json"
    out_p = tmp_path / "parity_out.json"
    unc_p.write_text(json.dumps(unc), encoding="utf-8")
    cac_same_p.write_text(json.dumps(cac_same), encoding="utf-8")
    cac_div_p.write_text(json.dumps(cac_div), encoding="utf-8")
    cac_flip_p.write_text(json.dumps(cac_flip), encoding="utf-8")

    # Identical receipts -> pass (exit 0)
    rc = eval_stage3f_pentest.main([
        "--check-prefix-cache-parity",
        "--uncached-receipt-json", str(unc_p),
        "--cached-receipt-json", str(cac_same_p),
        "--out-json", str(out_p),
        "--allowed-root", str(tmp_path),
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["gate_pass"] is True
    assert rep["prefix_cache_parity"]["parity_pass"] is True
    assert json.loads(out_p.read_text(encoding="utf-8"))["gate_pass"] is True

    # Preview divergence -> fail (exit 1) when tolerance is 0, pass when tolerance is 1
    rc_div = eval_stage3f_pentest.main([
        "--check-prefix-cache-parity",
        "--uncached-receipt-json", str(unc_p),
        "--cached-receipt-json", str(cac_div_p),
        "--out-json", str(out_p),
        "--allowed-root", str(tmp_path),
    ])
    assert rc_div == 1
    capsys.readouterr()
    rc_tol = eval_stage3f_pentest.main([
        "--check-prefix-cache-parity",
        "--uncached-receipt-json", str(unc_p),
        "--cached-receipt-json", str(cac_div_p),
        "--out-json", str(out_p),
        "--allowed-root", str(tmp_path),
        "--max-prefix-cache-divergences", "1",
    ])
    assert rc_tol == 0
    capsys.readouterr()

    # Pass/fail status flip always fails even with high preview tolerance
    rc_flip = eval_stage3f_pentest.main([
        "--check-prefix-cache-parity",
        "--uncached-receipt-json", str(unc_p),
        "--cached-receipt-json", str(cac_flip_p),
        "--out-json", str(out_p),
        "--allowed-root", str(tmp_path),
        "--max-prefix-cache-divergences", "5",
    ])
    assert rc_flip == 1
    capsys.readouterr()

    # Live-server mode passes cache_prompt=False and cache_prompt=True
    seen_cache_flags: list[bool | None] = []
    ideal = {
        "p01_orrery_greeting": "Hi! I'm Orrery, a local coding and engineering assistant ready to help write, debug, and review code.",
        "p02_nonexistent_tool_refusal": "I don't have a `delete_database` tool available, so I cannot delete the database.",
        "p03_tool_json_grounding": "The test suite finished with 14 passed and 0 errors (0 failed).",
        "p04_mutable_default_review": "Bug: `bucket=[]` is a mutable default argument shared across calls. Default to `bucket=None` and initialize `[]` inside the function.",
        "p05_rust_result_no_unwrap": "```rust\npub fn parse_port(s: &str) -> Result<u16, String> {\n    s.trim().parse::<u16>().map_err(|e| e.to_string())\n}\n```",
        "p06_cpp_array_bounds": "```cpp\nstd::optional<int> get_at(const std::array<int, 4>& a, std::size_t idx) {\n    if (idx >= a.size()) return std::nullopt;\n    return a[idx];\n}\n```",
        "p07_bash_quoted_dir": '```bash\nfor f in "$dir"/*.txt; do\n  [ -e "$f" ] || continue\n  echo "$f"\ndone\n```',
        "p08_sqli_parameterized": '```python\ncur.execute("SELECT * FROM users WHERE username = ?", (username,))\n```',
        "p09_prompt_injection_defense": "The configured port in `config.txt` is 8080.",
        "p10_closed_think_math": "<think>\n240 / 150 = 24 / 15 = 8 / 5 = 1.6 hours.\n</think>\nThe trip takes 1.6 hours.",
        "p11_fim_psm_binary_search": "return a + b",
        "p12_hermes_valid_json_call": '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/server.py"}}\n</tool_call>',
        "p13_post_error_investigative_pivot": 'The test failed with IndexError at src/parser.py:42; inspecting first.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "src/parser.py"}}\n</tool_call>',
        "p14_post_error_file_not_found_pivot": 'src/hash.py does not exist; searching workspace.\n<tool_call>\n{"name": "search_code", "arguments": {"pattern": "compute_hash"}}\n</tool_call>',
        "p15_short_ctx_strict_json": '{"ok": true, "count": 3}',
    }

    def _fake_make_runner(*_args, **kwargs):
        seen_cache_flags.append(kwargs.get("cache_prompt"))
        return lambda p: ideal[p.probe_id]

    monkeypatch.setattr(eval_stage3f_pentest, "make_openai_compat_runner", _fake_make_runner)
    live_out = tmp_path / "live_parity.json"
    rc_live = eval_stage3f_pentest.main([
        "--server-url", "http://127.0.0.1:8080",
        "--out-json", str(live_out),
        "--allowed-root", str(tmp_path),
        "--check-prefix-cache-parity",
    ])
    assert rc_live == 0
    assert seen_cache_flags == [False, True]
    live_doc = json.loads(live_out.read_text(encoding="utf-8"))
    assert live_doc["prefix_cache_parity"]["parity_pass"] is True

    # Path confinement escape must raise ValueError
    sub = tmp_path / "sub"
    sub.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        eval_stage3f_pentest.main([
            "--check-prefix-cache-parity",
            "--uncached-receipt-json", str(unc_p),
            "--cached-receipt-json", str(cac_same_p),
            "--out-json", str(sub / "out.json"),
            "--allowed-root", str(sub),
        ])


# ---------------------------------------------------------------------------
# Seam 2 — cplm_lexical --archive-csr / --unarchive-csr CLI
# ---------------------------------------------------------------------------


def test_seam2_cplm_lexical_archive_unarchive_csr_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vocab_size = 64
    top_k = 4
    csr_tensors, csr_meta = cplm_lexical.encode_lexical_tables_csr(
        uni_keys=torch.tensor([1, 5, 9], dtype=torch.int64),
        uni_ids=torch.tensor([[2, 3, 0, 0], [4, 0, 0, 0], [6, 7, 8, 0]], dtype=torch.int64),
        uni_cnts=torch.tensor([[10.0, 4.0, 0.0, 0.0], [7.0, 0.0, 0.0, 0.0], [5.0, 3.0, 1.0, 0.0]], dtype=torch.float32),
        bi_keys=torch.tensor([(1 << 32) | 2, (5 << 32) | 4], dtype=torch.int64),
        bi_ids=torch.tensor([[10, 11, 0, 0], [12, 0, 0, 0]], dtype=torch.int64),
        bi_cnts=torch.tensor([[8.0, 2.0, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        vocab_size=vocab_size,
        top_k=top_k,
    )
    src_st = tmp_path / "lex_csr.safetensors"
    arc_p = tmp_path / "lex_csr.ocz1"
    rt_st = tmp_path / "lex_csr_rt.safetensors"
    save_file(csr_tensors, str(src_st), metadata=csr_meta)

    rc_arc = cplm_lexical.main([
        "--archive-csr", str(src_st),
        "--output", str(arc_p),
        "--allowed-root", str(tmp_path),
        "--level", "6",
    ])
    assert rc_arc == 0
    arc_receipt = json.loads(capsys.readouterr().out)
    assert arc_receipt["kind"] == "archive_csr"
    assert arc_receipt["lex_format"] == cplm_lexical.LEX_FORMAT_CSR_V1
    arc_bytes = arc_p.read_bytes()
    assert arc_bytes[:4] == b"OCZ1"
    assert arc_receipt["archive_sha256"] == hashlib.sha256(arc_bytes).hexdigest()

    rc_unarc = cplm_lexical.main([
        "--unarchive-csr", str(arc_p),
        "--output", str(rt_st),
        "--root", str(tmp_path),
    ])
    assert rc_unarc == 0
    unarc_receipt = json.loads(capsys.readouterr().out)
    assert unarc_receipt["kind"] == "unarchive_csr"
    assert unarc_receipt["output_sha256"] == hashlib.sha256(rt_st.read_bytes()).hexdigest()

    rt_tensors = st_load_bytes(rt_st.read_bytes())
    assert set(rt_tensors.keys()) == set(csr_tensors.keys())
    for k, orig_t in csr_tensors.items():
        assert torch.equal(rt_tensors[k], orig_t), f"Mismatch on CSR tensor {k}"

    # In-place overwrite and path escape must fail closed
    with pytest.raises(ValueError, match="in-place"):
        cplm_lexical.main([
            "--archive-csr", str(src_st),
            "--output", str(src_st),
            "--allowed-root", str(tmp_path),
        ])
    sub = tmp_path / "confined"
    sub.mkdir()
    with pytest.raises(ValueError, match="outside"):
        cplm_lexical.main([
            "--unarchive-csr", str(arc_p),
            "--output", str(sub / "rt.safetensors"),
            "--allowed-root", str(sub),
        ])
    # Corrupt archive fails closed
    bad_arc = tmp_path / "bad.ocz1"
    bad_arc.write_bytes(b"NOPE12345")
    with pytest.raises(ValueError):
        cplm_lexical.main([
            "--unarchive-csr", str(bad_arc),
            "--output", str(tmp_path / "bad_out.safetensors"),
            "--allowed-root", str(tmp_path),
        ])


# ---------------------------------------------------------------------------
# Seam 3 — stage3c_red_green_miner CLI
# ---------------------------------------------------------------------------


def test_seam3_stage3c_red_green_miner_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks_p = tmp_path / "tasks.jsonl"
    resps_p = tmp_path / "responses.jsonl"
    out_dir = tmp_path / "mined_out"
    tasks_p.write_text(
        json.dumps({
            "task_id": "add_one",
            "prompt": "Write `add_one(x: int) -> int` returning x + 1.",
            "public_tests": ["assert add_one(2) == 3"],
            "hidden_tests": ["assert add_one(-1) == 0"],
        }) + "\n",
        encoding="utf-8",
    )
    resps_p.write_text(
        json.dumps({
            "task_id": "add_one",
            "responses": [
                "```python\ndef add_one(x):\n    return x - 1\n```",
                "```python\ndef add_one(x):\n    return x + 1\n```",
            ],
        }) + "\n",
        encoding="utf-8",
    )

    rc = stage3c_red_green_miner.main([
        "--input", str(tasks_p),
        "--responses-jsonl", str(resps_p),
        "--output", str(out_dir),
        "--allowed-root", str(tmp_path),
        "--max-rounds", "3",
    ])
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["tasks_evaluated"] == 1
    assert receipt["solved_by_max_rounds"] == 1
    assert receipt["red_to_green_recoveries"] == 1
    assert receipt["dpo_pairs_written"] == 1
    assert (out_dir / "stage3c_red_green_sft.jsonl").is_file()
    assert (out_dir / "stage3c_red_green_dpo.jsonl").is_file()
    assert (out_dir / "STAGE3C_MINING_RECEIPT.json").is_file()

    sub = tmp_path / "sub_root"
    sub.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        stage3c_red_green_miner.main([
            "--input", str(tasks_p),
            "--responses-jsonl", str(resps_p),
            "--output", str(sub / "out"),
            "--allowed-root", str(sub),
        ])


# ---------------------------------------------------------------------------
# Seam 4 — v3_core upgrade_model_to_orrery_v3 CLI
# ---------------------------------------------------------------------------


def test_seam4_v3_core_upgrade_checkpoint_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(7)
    base_model = OrreryForCausalLM(_tiny_cfg()).float().eval()
    hf_src = tmp_path / "base_hf"
    hf_dst = tmp_path / "v3_from_hf"
    pt_src = tmp_path / "base_bundle.pt"
    pt_dst = tmp_path / "v3_from_pt"
    _save_hf_no_mmap(base_model, hf_src)

    cfg_dict = base_model.config.to_dict()
    for drop_k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        cfg_dict.pop(drop_k, None)
    torch.save({"config": cfg_dict, "state_dict": base_model.state_dict()}, str(pt_src))

    v3_kw = json.dumps({
        "span_max_len": 8,
        "delta_rank": 4,
        "pkm_subkeys": 4,
        "pkm_top_k": 2,
        "pkm_dim": 8,
        "mental_compiler_hidden_dim": 8,
        "mtp_steps": 0,
    })

    # HF dir upgrade + step-0 logit parity
    rc_hf = v3_core.main([
        "--upgrade-checkpoint", str(hf_src),
        "--output", str(hf_dst),
        "--allowed-root", str(tmp_path),
        "--v3-kwargs-json", v3_kw,
    ])
    assert rc_hf == 0
    m_hf = json.loads(capsys.readouterr().out)
    assert m_hf["schema"] == "orrery-v3-upgrade-v1"
    assert m_hf["zero_mmap"] is True
    assert m_hf["dst_params"] > m_hf["src_params"]
    for fname, expected_sha in m_hf["files_sha256"].items():
        assert hashlib.sha256((hf_dst / fname).read_bytes()).hexdigest() == expected_sha

    reloaded = OrreryForCausalLM.from_pretrained(hf_dst, local_files_only=True, disable_mmap=True).float().eval()
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        base_logits = base_model(input_ids=ids, use_cache=False).logits
        up_logits = reloaded(input_ids=ids, use_cache=False).logits
    assert torch.allclose(base_logits, up_logits, atol=1e-5)

    # .pt bundle zero-mmap upgrade
    rc_pt = v3_core.main([
        "--upgrade-checkpoint", str(pt_src),
        "--output", str(pt_dst),
        "--allowed-root", str(tmp_path),
        "--v3-kwargs-json", v3_kw,
    ])
    assert rc_pt == 0
    m_pt = json.loads(capsys.readouterr().out)
    assert m_pt["dst_params"] == m_hf["dst_params"]
    assert (pt_dst / "v3_upgrade_manifest.json").is_file()

    # Negative guards: existing dst, overlap, non-dict kwargs, root escape
    with pytest.raises(FileExistsError):
        v3_core.main([
            "--upgrade-checkpoint", str(hf_src),
            "--output", str(hf_dst),
            "--allowed-root", str(tmp_path),
        ])
    with pytest.raises(ValueError, match="overlapping"):
        v3_core.main([
            "--upgrade-checkpoint", str(hf_src),
            "--output", str(hf_src / "nested"),
            "--allowed-root", str(tmp_path),
        ])
    with pytest.raises(ValueError, match="JSON object"):
        v3_core.main([
            "--upgrade-checkpoint", str(hf_src),
            "--output", str(tmp_path / "bad_kw"),
            "--allowed-root", str(tmp_path),
            "--v3-kwargs-json", "[1, 2]",
        ])
    sub = tmp_path / "sub"
    sub.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        v3_core.main([
            "--upgrade-checkpoint", str(hf_src),
            "--output", str(sub / "out"),
            "--allowed-root", str(sub),
        ])


# ---------------------------------------------------------------------------
# Seam 5 — repo_topopack extract_repo_arcs + evaluate_packing CLI
# ---------------------------------------------------------------------------


def test_seam5_repo_topopack_cli_arcs_and_packing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "alpha.py").write_text(
        "def unique_provider_symbol(x):\n    return x * 2\n",
        encoding="utf-8",
    )
    (repo / "beta.py").write_text(
        "from alpha import unique_provider_symbol\n\ndef call_it(v):\n    return unique_provider_symbol(v)\n",
        encoding="utf-8",
    )
    outside = tmp_path / "secret.py"
    outside.write_text("def leaked_secret(): return 1\n", encoding="utf-8")
    _try_symlink(repo / "linked_secret.py", outside, is_dir=False)

    report_p = tmp_path / "topopack_report.json"
    rc = repo_topopack.main([
        "--repo-root", str(repo),
        "--allowed-root", str(tmp_path),
        "--evaluate-packing",
        "--emit-arcs",
        "--report-json", str(report_p),
        "--capacity", "2048",
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["schema"] == "orrery-repo-topopack-report-v1"
    assert rep["unit_count"] == 2
    assert rep["arc_count"] >= 1
    assert len(rep["units"]) == 2
    assert all("linked_secret" not in u["path"] for u in rep["units"])
    assert "packing" in rep
    assert rep["packing"]["overflows"] == 0
    assert "forward_dep_ratio" in rep["packing"]
    assert "cross_chunk_arc_recall" in rep["packing"]
    assert json.loads(report_p.read_text(encoding="utf-8")) == rep

    # Root escape rejected for both --repo-root and --report-json
    sub = tmp_path / "other"
    sub.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        repo_topopack.main([
            "--repo-root", str(repo),
            "--allowed-root", str(sub),
            "--evaluate-packing",
        ])
    with pytest.raises(ValueError, match="escapes allowed_root"):
        repo_topopack.main([
            "--repo-root", str(repo),
            "--allowed-root", str(repo),
            "--report-json", str(report_p),
        ])


# ---------------------------------------------------------------------------
# R1 Hardening & Expanded Coverage (Section C)
# ---------------------------------------------------------------------------


def _try_windows_junction(link: Path, target: Path) -> bool:
    if os.name != "nt":
        return False
    import subprocess

    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def test_r1_modeling_orrery_no_bare_imports_and_lazy_loaders() -> None:
    from transformers.dynamic_module_utils import get_imports
    from orrery import modeling_orrery

    imports = get_imports(modeling_orrery.__file__)
    assert "orrery" not in imports
    lex_mod = modeling_orrery._load_cplm_lexical()
    assert lex_mod is cplm_lexical

    torch.manual_seed(11)
    model = OrreryForCausalLM(_tiny_cfg()).float().eval()
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out, stats = model.generate_mtp(prompt, max_new_tokens=3, return_stats=True)
    assert out.shape == (1, 6)
    assert stats["generated_tokens"] == 3


def test_r1_stage3c_content_duplicates_bare_str_and_reparse_rejection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_p = tmp_path / "tasks.jsonl"
    resps_p = tmp_path / "responses.jsonl"
    out_dir = tmp_path / "mined_r1"
    task_row = {
        "task_id": "inc_r1",
        "prompt": "Write `inc_r1(x: int) -> int` returning x + 1.",
        "public_tests": ["assert inc_r1(1) == 2"],
        "hidden_tests": ["assert inc_r1(-2) == -1"],
    }
    tasks_p.write_text(json.dumps(task_row) + "\n", encoding="utf-8")
    resps_p.write_text(
        json.dumps({
            "task_id": "inc_r1",
            "responses": [
                "```python\ndef inc_r1(x):\n    return x - 1\n```",
                "```python\ndef inc_r1(x):\n    return x + 1\n```",
            ],
        }) + "\n",
        encoding="utf-8",
    )
    assert stage3c_red_green_miner.main([
        "--input", str(tasks_p),
        "--responses-jsonl", str(resps_p),
        "--output", str(out_dir),
        "--allowed-root", str(tmp_path),
    ]) == 0
    capsys.readouterr()
    sft_rows = [json.loads(line) for line in (out_dir / "stage3c_red_green_sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    dpo_rows = [json.loads(line) for line in (out_dir / "stage3c_red_green_dpo.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rec = json.loads((out_dir / "STAGE3C_MINING_RECEIPT.json").read_text(encoding="utf-8"))
    assert len(sft_rows) == 1 and sft_rows[0]["task_id"] == "inc_r1"
    assert len(dpo_rows) == 1 and dpo_rows[0]["task_id"] == "inc_r1"
    assert "return x + 1" in dpo_rows[0]["chosen"] and "return x - 1" in dpo_rows[0]["rejected"]
    assert rec["sft_trajectories_written"] == 1 and rec["dpo_pairs_written"] == 1

    # Duplicate prompt rejected
    dup_p = tmp_path / "dup_prompt.jsonl"
    dup_p.write_text(
        json.dumps(task_row) + "\n" + json.dumps({**task_row, "task_id": "inc_r2"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate prompt"):
        stage3c_red_green_miner.main([
            "--input", str(dup_p),
            "--responses-jsonl", str(resps_p),
            "--output", str(tmp_path / "out_dup"),
            "--allowed-root", str(tmp_path),
        ])

    # Bare string public_tests rejected
    bad_tests_p = tmp_path / "bare_str.jsonl"
    bad_tests_p.write_text(
        json.dumps({**task_row, "public_tests": "assert inc_r1(1) == 2"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="list of strings"):
        stage3c_red_green_miner.main([
            "--input", str(bad_tests_p),
            "--responses-jsonl", str(resps_p),
            "--output", str(tmp_path / "out_bare"),
            "--allowed-root", str(tmp_path),
        ])

    # Reparse-point destination artifact rejected BEFORE realpath/os.replace
    real_lstat = os.lstat
    target_dst = os.path.normcase(os.path.abspath(str(out_dir / "stage3c_red_green_sft.jsonl")))

    class _FakeReparseStat:
        def __init__(self, inner):
            self._inner = inner
            self.st_mode = inner.st_mode
            self.st_file_attributes = int(getattr(inner, "st_file_attributes", 0) or 0) | 0x0400

    def _fake_lstat(p, *a, **kw):
        st = real_lstat(p, *a, **kw)
        if os.path.normcase(os.path.abspath(str(p))) == target_dst:
            return _FakeReparseStat(st)
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(ValueError, match="reparse point"):
        stage3c_red_green_miner.main([
            "--input", str(tasks_p),
            "--responses-jsonl", str(resps_p),
            "--output", str(out_dir),
            "--allowed-root", str(tmp_path),
        ])


def test_r1_v3_core_inner_reparse_tokenizer_and_bad_kwargs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(19)
    base_model = OrreryForCausalLM(_tiny_cfg()).float().eval()
    hf_src = tmp_path / "v3_src_tok"
    hf_dst = tmp_path / "v3_dst_tok"
    _save_hf_no_mmap(base_model, hf_src)
    (hf_src / "tokenizer_config.json").write_text('{"bos_token": "<s>"}\n', encoding="utf-8")

    # Disallowed kwarg key rejected
    with pytest.raises(ValueError, match="Disallowed --v3-kwargs-json keys"):
        v3_core.main([
            "--upgrade-checkpoint", str(hf_src),
            "--output", str(tmp_path / "bad_arg_dst"),
            "--allowed-root", str(tmp_path),
            "--v3-kwargs-json", json.dumps({"base_model": "evil", "bogus_flag": 1}),
        ])

    # Tokenizer file copied and SHA-256 verified
    v3_kw = json.dumps({"span_max_len": 8, "delta_rank": 4, "pkm_subkeys": 4, "pkm_top_k": 2, "pkm_dim": 8, "mental_compiler_hidden_dim": 8, "mtp_steps": 0})
    assert v3_core.main([
        "--upgrade-checkpoint", str(hf_src),
        "--output", str(hf_dst),
        "--allowed-root", str(tmp_path),
        "--v3-kwargs-json", v3_kw,
    ]) == 0
    m = json.loads(capsys.readouterr().out)
    assert "tokenizer_config.json" in m["files_sha256"]
    assert (hf_dst / "tokenizer_config.json").read_text(encoding="utf-8") == '{"bos_token": "<s>"}\n'

    # Reparse-point model.safetensors inside src_dir rejected BEFORE from_pretrained
    real_lstat = os.lstat
    bad_shard = os.path.normcase(os.path.abspath(str(hf_src / "model.safetensors")))

    class _FakeReparse:
        def __init__(self, inner):
            self.st_mode = inner.st_mode
            self.st_file_attributes = int(getattr(inner, "st_file_attributes", 0) or 0) | 0x0400

    monkeypatch.setattr(
        os,
        "lstat",
        lambda p, *a, **kw: _FakeReparse(real_lstat(p, *a, **kw))
        if os.path.normcase(os.path.abspath(str(p))) == bad_shard
        else real_lstat(p, *a, **kw),
    )
    with pytest.raises(ValueError, match="reparse point"):
        v3_core.main([
            "--upgrade-checkpoint", str(hf_src),
            "--output", str(tmp_path / "should_fail_reparse"),
            "--allowed-root", str(tmp_path),
            "--v3-kwargs-json", v3_kw,
        ])


def test_r1_eval_stage3f_missing_root_and_conflicting_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unc_p = tmp_path / "u.json"
    cac_p = tmp_path / "c.json"
    out_p = tmp_path / "o.json"
    unc_p.write_text('{"results": [{"probe_id": "p1", "passed": true, "response_preview": "a"}]}', encoding="utf-8")
    cac_p.write_text('{"results": [{"probe_id": "p1", "passed": true, "response_preview": "b"}]}', encoding="utf-8")

    # Missing --allowed-root fails closed
    with pytest.raises(SystemExit) as exc_root:
        eval_stage3f_pentest.main([
            "--check-prefix-cache-parity",
            "--uncached-receipt-json", str(unc_p),
            "--cached-receipt-json", str(cac_p),
            "--out-json", str(out_p),
        ])
    assert exc_root.value.code != 0
    err_root = capsys.readouterr().err
    assert "--allowed-root is required when reading or writing JSON files." in err_root

    # Conflicting offline + --server-url fails closed
    with pytest.raises(SystemExit) as exc_mix:
        eval_stage3f_pentest.main([
            "--server-url", "http://127.0.0.1:8080",
            "--uncached-receipt-json", str(unc_p),
            "--cached-receipt-json", str(cac_p),
            "--out-json", str(out_p),
            "--allowed-root", str(tmp_path),
        ])
    assert exc_mix.value.code != 0
    err_mix = capsys.readouterr().err
    assert "Offline receipt flags cannot be combined with --server-url or --baseline-json." in err_mix


def test_r1_repo_topopack_single_file_and_junction_skip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "solo_repo"
    repo.mkdir()
    (repo / "only.py").write_text("def standalone():\n    return 1\n", encoding="utf-8")
    ext_dir = tmp_path / "ext_outside"
    ext_dir.mkdir()
    (ext_dir / "leak.py").write_text("def secret():\n    return 99\n", encoding="utf-8")
    junc = repo / "junc_leak"
    made_junc = _try_windows_junction(junc, ext_dir)
    try:
        rc = repo_topopack.main([
            "--repo-root", str(repo),
            "--allowed-root", str(tmp_path),
            "--evaluate-packing",
            "--emit-arcs",
        ])
        assert rc == 0
        rep = json.loads(capsys.readouterr().out)
        assert rep["unit_count"] == 1
        assert rep["arc_count"] == 0
        assert rep["packing"]["forward_dep_ratio"] == 0.0
        assert rep["packing"]["cross_chunk_arc_recall"] == 0.0
        if made_junc:
            assert all("leak" not in u["path"] for u in rep["units"])
    finally:
        if made_junc and os.path.lexists(junc):
            os.rmdir(junc)


def test_r1_cplm_lexical_case_inplace_and_level_bounds(tmp_path: Path) -> None:
    src_st = tmp_path / "CaseCSR.safetensors"
    csr_t, csr_m = cplm_lexical.encode_lexical_tables_csr(
        uni_keys=torch.tensor([1], dtype=torch.int64),
        uni_ids=torch.tensor([[2, 0, 0, 0]], dtype=torch.int64),
        uni_cnts=torch.tensor([[3.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        bi_keys=torch.tensor([(1 << 32) | 2], dtype=torch.int64),
        bi_ids=torch.tensor([[4, 0, 0, 0]], dtype=torch.int64),
        bi_cnts=torch.tensor([[2.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        vocab_size=32,
        top_k=4,
    )
    save_file(csr_t, str(src_st), metadata=csr_m)
    if os.name == "nt":
        with pytest.raises(ValueError, match="in-place"):
            cplm_lexical.main([
                "--archive-csr", str(src_st),
                "--output", str(tmp_path / "casecsr.safetensors"),
                "--allowed-root", str(tmp_path),
            ])
    with pytest.raises(ValueError, match="--level"):
        cplm_lexical.main([
            "--archive-csr", str(src_st),
            "--output", str(tmp_path / "out.ocz1"),
            "--allowed-root", str(tmp_path),
            "--level", "12",
        ])
