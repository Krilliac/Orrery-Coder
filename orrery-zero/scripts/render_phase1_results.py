"""Deterministic P2/P3 Markdown renderer for `REPO/orrery-zero/PHASE1-RESULTS.md`.

Generates every numerical claim programmatically from verified JSON receipts on
disk (never hardcoded). Every metric is tagged `[MEASURED]`, `[PROJECTED]`, or
`[PUBLISHED]`, and every benchmark/ablation claim states its baseline,
parameter count, and seed count in the same sentence (`P3`). Supports
`--check` to verify `PHASE1-RESULTS.md` matches the live JSON receipts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "orrery-zero" / "PHASE1-RESULTS.md"

DEFAULT_PATHS = {
    "bench_json": REPO_ROOT / "orrery-zero" / "benchmarks" / "RTX5070TI-HYBRID-BENCH.json",
    "ablation_json": REPO_ROOT / "orrery-zero" / "node1" / "ABLATION-ZERO-HYBRID-RESULT.json",
    "sizing_json": REPO_ROOT / "orrery-zero" / "sizing" / "DUAL-NODE-SIZING-PLAN.json",
    "tokenizer_manifest": REPO_ROOT / "orrery-zero" / "tokenizer" / "TOKENIZER-V2-MANIFEST.json",
    "pretrain_manifest": REPO_ROOT / "orrery-zero" / "factory" / "PRETRAIN-CORPUS-MANIFEST.json",
    "factory_manifest": REPO_ROOT / "orrery-zero" / "factory" / "FACTORY-MANIFEST.json",
    "decon_proof": REPO_ROOT / "orrery-zero" / "factory" / "DECONTAMINATION-PROOF-ZERO.json",
    "e1_receipt": REPO_ROOT / "orrery-zero" / "eval" / "E1-CONTROL-TRACK-RECEIPT.json",
    "a1_receipt": REPO_ROOT / "orrery-zero" / "ablation" / "A1-PILOT-AND-SCALING-RECEIPT.json",
    "smoke_receipt": REPO_ROOT / "orrery-zero" / "train" / "SMOKE-PHASE1-RECEIPT.json",
    "cloud_preflight": REPO_ROOT / "orrery-zero" / "hf_cloud" / "CLOUD-PREFLIGHT-RECEIPT.json",
    "cloud_calibrate": REPO_ROOT / "orrery-zero" / "hf_cloud" / "CLOUD-CALIBRATION-RECEIPT.json",
}


def _load_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None:
        return "—"
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:,.{digits}f}"
    return str(val)


def _fmt_wilson(ci: dict[str, Any] | None) -> str:
    if not ci:
        return "—"
    passed = int(ci.get("passed", 0))
    n = int(ci.get("n", 0))
    rate = float(ci.get("rate", 0.0)) * 100.0
    lo = float(ci.get("ci_lo", 0.0)) * 100.0
    hi = float(ci.get("ci_hi", 0.0)) * 100.0
    return f"{passed}/{n} ({rate:.1f}%, 95% CI [{lo:.1f}%, {hi:.1f}%]) [MEASURED]"


def _render_e1_section(e1: dict[str, Any] | None) -> list[str]:
    lines = ["## 1. E1 Evaluation Harness & Open Control Track (`[MEASURED]` + `[PUBLISHED]`)", ""]
    if e1 is None:
        lines.append("- `[PENDING — receipt not yet generated: orrery-zero/eval/E1-CONTROL-TRACK-RECEIPT.json]`")
        lines.append("")
        return lines

    lines.append(
        f"- **Prompt formats & stop rules:** `humaneval` ({e1.get('humaneval_total', 164)} problems) and "
        f"`mbpp_sanitized` ({e1.get('mbpp_sanitized_total', '—')} problems), evaluated deterministically inside CPython WASI "
        f"on `{e1.get('device_used', 'unknown')}` (`cuda_available={e1.get('cuda_available')}`)."
    )
    lines.append("")
    models = e1.get("models") or []
    if models:
        lines.append("| Model | Params | Held-out `bpb` | HumanEval Greedy | HumanEval `n=20` pass@1 / pass@10 | MBPP-sanitized Greedy | MBPP `n=20` pass@1 / pass@10 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in models:
            meta = m.get("meta") or {}
            params = _fmt_num(meta.get("param_count"))
            hb = m.get("heldout_bpb") or {}
            bpb_str = f"`{hb['bpb']:.4f}` ({hb.get('docs_scored', 0)} docs) [MEASURED]" if "bpb" in hb else "—"
            he = m.get("humaneval") or {}
            he_g = _fmt_wilson(he.get("greedy_pass_at_1"))
            he_s = he.get("sampling") or {}
            he_s_str = (
                f"{he_s.get('pass_at_1_unbiased', 0.0):.4f} / {he_s.get('pass_at_10_unbiased', 0.0):.4f} [MEASURED]"
                if he_s
                else "—"
            )
            mb = m.get("mbpp_sanitized") or {}
            mb_g = _fmt_wilson(mb.get("greedy_pass_at_1"))
            mb_s = mb.get("sampling") or {}
            mb_s_str = (
                f"{mb_s.get('pass_at_1_unbiased', 0.0):.4f} / {mb_s.get('pass_at_10_unbiased', 0.0):.4f} [MEASURED]"
                if mb_s
                else "—"
            )
            lines.append(f"| `{m.get('model')}` | {params} | {bpb_str} | {he_g} | {he_s_str} | {mb_g} | {mb_s_str} |")
        lines.append("")

    refs = e1.get("e2_published_references") or []
    if refs:
        lines.append("**E2 Published Token-Scale Calibration (`[PUBLISHED]`):**")
        for r in refs:
            extra = f", HumanEval `{r['humaneval_published']}`" if r.get("humaneval_published") else ""
            lines.append(f"- `{r.get('model')}` (`{r.get('params')}` params): `{r.get('training_tokens')}` tokens (`[{r.get('status', 'PUBLISHED')}]`{extra}).")
        lines.append("")
    return lines


def _render_a1_section(a1: dict[str, Any] | None) -> list[str]:
    lines = ["## 2. A1 Matched Core Ablation (Dense GQA vs 3:1 Hybrid)", ""]
    if a1 is None:
        lines.append("- `[PENDING — receipt not yet generated: orrery-zero/ablation/A1-PILOT-AND-SCALING-RECEIPT.json]`")
        lines.append("")
        return lines

    mm = a1.get("match_meta") or {}
    dec = a1.get("decision") or {}
    seeds = a1.get("seeds") or []
    n_seeds = len(seeds)
    lines.append(
        f"- **Matched specification (`[MEASURED]`):** Dense GQA `{_fmt_num(mm.get('arm1_gqa_params'))}` params (`inter={mm.get('arm1_intermediate_size')}`) vs "
        f"3:1 Hybrid `{_fmt_num(mm.get('arm2_hybrid_params'))}` params (`inter={mm.get('arm2_intermediate_size')}`, param delta `{mm.get('param_diff_pct')}%`), "
        f"all add-ons disabled, `{_fmt_num(a1.get('tokens_per_arm'))}` tokens/arm across `{n_seeds}` seed(s) (`{seeds}`) on `{a1.get('device')}`."
    )
    lines.append(
        f"- **Decision (`{dec.get('verdict')}`):** GQA mean `bpb={dec.get('gqa_mean_bpb')}` (spread `{dec.get('gqa_seed_spread')}`) vs "
        f"Hybrid mean `bpb={dec.get('hybrid_mean_bpb')}` (spread `{dec.get('hybrid_seed_spread')}`), delta `{dec.get('bpb_advantage_hybrid_over_gqa')}` [MEASURED]; "
        f"32k cache savings `{dec.get('cache_savings_at_32k_mb')}` MB [MEASURED]. {dec.get('rationale', '')}"
    )
    lines.append("")

    for arm_key in ("arm1_gqa", "arm2_hybrid"):
        runs = (a1.get("arms") or {}).get(arm_key) or []
        if not runs:
            continue
        lines.append(f"**{arm_key}** (`{n_seeds}` seed(s)):")
        for r in runs:
            ret = r.get("long_range_retrieval") or {}
            lines.append(
                f"- Seed `{r.get('seed')}` (`{r.get('steps')}` steps, `{_fmt_num(r.get('tokens_seen'))}` tokens): "
                f"`final_bpb={r.get('final_bpb')}` [MEASURED], `{_fmt_num(r.get('tokens_per_sec'))}` tok/s [MEASURED], "
                f"peak VRAM `{r.get('peak_vram_mb')}` MB [MEASURED], "
                f">{ret.get('distance_tokens')}-tok retrieval CE `{ret.get('retrieval_ce_nats')}` (`bpb={ret.get('retrieval_bpb')}`) [MEASURED]."
            )
    scaling = a1.get("context_scaling") or {}
    if scaling:
        lines.append("")
        lines.append("| Context `T` | GQA Prefill (ms) | Hybrid Prefill (ms) | GQA Cache (MB) | Hybrid Cache (MB) | GQA Peak VRAM (MB) | Hybrid Peak VRAM (MB) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        gqa_map = {row.get("seq_len"): row for row in (scaling.get("arm1_gqa") or [])}
        hyb_map = {row.get("seq_len"): row for row in (scaling.get("arm2_hybrid") or [])}
        for seq_len in sorted(set(gqa_map) | set(hyb_map)):
            gr = gqa_map.get(seq_len) or {}
            hr = hyb_map.get(seq_len) or {}
            lines.append(
                f"| `{seq_len:,}` | `{gr.get('prefill_median_ms', gr.get('status', '—'))}` | "
                f"`{hr.get('prefill_median_ms', hr.get('status', '—'))}` | "
                f"`{gr.get('theoretical_cache_mb', '—')}` | `{hr.get('theoretical_cache_mb', '—')}` | "
                f"`{gr.get('peak_vram_mb', '—')}` | `{hr.get('peak_vram_mb', '—')}` |"
            )
    lines.append("")
    return lines


def _render_kernels_section(bench: dict[str, Any] | None, ablation: dict[str, Any] | None) -> list[str]:
    lines = ["## 3. Kernel Benchmarks & Legacy Phase-1 Node1 Receipt (`[MEASURED]`)", ""]
    if bench is None:
        lines.append("- `[PENDING — receipt not yet generated: orrery-zero/benchmarks/RTX5070TI-HYBRID-BENCH.json]`")
    else:
        lines.append(
            f"- **RTX 5070 Ti Kernel Benchmark (`{bench.get('device')}`, `torch {bench.get('torch_version')}`, dtype `{bench.get('dtype')}`, active backend `{bench.get('fused_deltanet_backend')}`):**"
        )
        scales = bench.get("scales") or {}
        for scale_name, sdata in scales.items():
            ps = sdata.get("param_summary") or {}
            total_p = ps.get("total_params") or ps.get("active_params_per_token")
            lt = sdata.get("layer_counts") or {}
            lines.append(
                f"- **Scale `{scale_name}` (`{_fmt_num(total_p)}` params, `deltanet={lt.get('deltanet')}, gqa={lt.get('gqa')}`, single benchmark sweep):**"
            )
            results = sdata.get("results") or []
            # Discover all backends dynamically (`eager`, `fla`, `orrery_fused`, `gqa`, ...)
            arm_names: list[str] = []
            for row in results:
                for k, v in row.items():
                    if k != "seq_len" and isinstance(v, dict) and k not in arm_names:
                        arm_names.append(k)
            header = "| Seq `T` | " + " | ".join(f"`{a}` prefill (ms) / train (tok/s) / VRAM (GB)" for a in arm_names) + " |"
            sep = "|---:|" + "|".join("---:" for _ in arm_names) + "|"
            lines.append("")
            lines.append(header)
            lines.append(sep)
            for row in results:
                cells: list[str] = []
                for a in arm_names:
                    st = row.get(a) or {}
                    if st.get("status") != "ok":
                        cells.append(f"`{st.get('status', '—')}`")
                    else:
                        pf = st.get("prefill_median_ms", st.get("prefill_ms"))
                        tps = st.get("train_median_tok_per_sec", st.get("train_tok_per_sec"))
                        vram = st.get("train_peak_vram_gb", st.get("prefill_peak_vram_gb"))
                        cells.append(f"`{_fmt_num(pf)}` ms / `{_fmt_num(tps, 1)}` tok/s / `{vram}` GB [MEASURED]")
                lines.append(f"| `{row.get('seq_len'):,}` | " + " | ".join(cells) + " |")
            lines.append("")

    if ablation is not None:
        arms = ablation.get("arms") or {}
        # An interrupted or incomplete run must not read as a finished measurement.
        incomplete = bool(ablation.get("partial")) or ablation.get("completed", True) is False
        tag = "[PARTIAL - run did not complete]" if incomplete else "[MEASURED]"
        gqa = arms.get("arm5_v3_gqa") or {}
        hyb = arms.get("arm6_v3_hybrid") or {}
        vs_r13 = ablation.get("vs_round13") or {}
        c16 = ablation.get("context_16k_scaling") or []
        d16 = next((r for r in c16 if r.get("arm") == "arm1_dense_16k" and r.get("seq_len") == 16384), {})
        h16 = next((r for r in c16 if r.get("arm") == "arm6_v3_hybrid_16k" and r.get("seq_len") == 16384), {})
        d16_iters = f" ({d16.get('prefill_iters')}-iter median)" if d16.get("prefill_iters") else ""
        h16_iters = f" ({h16.get('prefill_iters')}-iter median)" if h16.get("prefill_iters") else ""
        lines.append(
            f"- **Node1 RX 9060 XT Legacy 50-Step v3 Ablation (`{ablation.get('device')}`, seed `{ablation.get('seed')}` — 1 seed, 50 steps, un-matched params + all pillars on):** "
            f"`arm6_v3_hybrid` (`{_fmt_num((hyb.get('param_summary') or {}).get('total_params'))}` params) ran at `{hyb.get('steady_state_tokens_per_second')}` tok/s vs "
            f"`arm5_v3_gqa` (`{_fmt_num((gqa.get('param_summary') or {}).get('total_params'))}` params) at `{gqa.get('steady_state_tokens_per_second')}` tok/s {tag} "
            f"(vs Round 13 eager baseline `{vs_r13.get('r13_hybrid_tok_per_sec')}` tok/s -> `{vs_r13.get('hybrid_tok_per_sec_speedup')}x` vs eager). "
            f"Held-out supervised CE (`{hyb.get('heldout_total_tokens')}` tokens): `{hyb.get('heldout_overall_ce')}` vs `{gqa.get('heldout_overall_ce')}` (not adopted as trunk evidence pending A1). "
            f"At `16k` context on Node1, hybrid prefill measured `{h16.get('prefill_ms')}` ms{h16_iters} (`{h16.get('total_cache_mb')}` MB cache) vs dense `arm1_dense_16k` `{d16.get('prefill_ms')}` ms{d16_iters} (`{d16.get('total_cache_mb')}` MB cache) {tag}."
        )
        lines.append("")
    return lines


def _render_data_and_tokenizer_section(
    tok_man: dict[str, Any] | None,
    pretrain_man: dict[str, Any] | None,
    fac_man: dict[str, Any] | None,
    decon: dict[str, Any] | None,
) -> list[str]:
    lines = ["## 4. Tokenizer, Pretraining Shards, WASI Factory & Decontamination", ""]
    if tok_man is None:
        lines.append("- **Tokenizer V2 (`B7`):** `[PENDING — orrery-zero/tokenizer/TOKENIZER-V2-MANIFEST.json not yet generated]`")
    else:
        bm = tok_man.get("benchmarks") or {}
        py_bm = bm.get("python_repo_25") or {}
        cpp_bm = bm.get("boost_dev_cpp_25") or {}
        sha = tok_man.get("tokenizer_json_sha256") or tok_man.get("sha256") or "—"
        py_ws = py_bm.get("whitespace_share")
        py_cpt = py_bm.get("chars_per_token")
        cpp_ws = cpp_bm.get("whitespace_share")
        cpp_cpt = cpp_bm.get("chars_per_token")
        ref_name = bm.get("reference_model") or "reference"
        comb_rel = bm.get("combined_chars_per_token_rel_diff")
        py_ws_s = f"{py_ws * 100:.2f}%" if isinstance(py_ws, (int, float)) else f"{tok_man.get('python_whitespace_pct', '—')}%"
        py_cpt_s = f"{py_cpt:.3f}" if isinstance(py_cpt, (int, float)) else f"{tok_man.get('python_chars_per_token', '—')}"
        cpp_ws_s = f"{cpp_ws * 100:.2f}%" if isinstance(cpp_ws, (int, float)) else "—"
        cpp_cpt_s = f"{cpp_cpt:.3f}" if isinstance(cpp_cpt, (int, float)) else "—"
        comb_s = f", combined delta vs `{ref_name}` `{comb_rel * 100:.2f}%`" if isinstance(comb_rel, (int, float)) else ""
        lines.append(
            f"- **Tokenizer V2 (`B7`, `{tok_man.get('tokenizer_name', 'tok32k_code_v2')}`):** `{tok_man.get('vocab_size', '—')}` vocab, "
            f"sha256 `{sha[:16]}...`, Python whitespace share `{py_ws_s}` (`{py_cpt_s}` chars/tok), C++ whitespace share `{cpp_ws_s}` (`{cpp_cpt_s}` chars/tok{comb_s}) [MEASURED]."
        )

    if pretrain_man is None:
        lines.append("- **Pretraining Corpus (`B8`):** `[PENDING — orrery-zero/factory/PRETRAIN-CORPUS-MANIFEST.json not yet generated]`")
    else:
        lines.append(
            f"- **Pretraining Corpus (`B8`):** `{_fmt_num(pretrain_man.get('unique_train_tokens'))}` unique train tokens, "
            f"`{_fmt_num(pretrain_man.get('unique_val_tokens'))}` held-out repo-split val tokens, "
            f"`max_recommended_budget_tokens={_fmt_num(pretrain_man.get('max_recommended_budget_tokens'))}` (<= 4x unique cap) [MEASURED]."
        )

    if fac_man is not None:
        ws = fac_man.get("workspaces") or {}
        rows = fac_man.get("rows") or {}
        hm = fac_man.get("headline_metrics") or {}
        mt_cnt = rows.get("mt_trajectories_total", rows.get("mt_total"))
        se_cnt = rows.get("se_views_total", rows.get("se_total"))
        cr_cnt = rows.get("critic_views_total", rows.get("critic_total"))
        edit_eps = hm.get("edit_stage_wasi_verified_episodes")
        edit_str = f", edit-stage WASI episodes `{_fmt_num(edit_eps)}`" if edit_eps is not None else ""
        lines.append(
            f"- **WASI SFT/RL Factory (`FACTORY-MANIFEST.json`):** `{_fmt_num(ws.get('total_verified'))}` verified workspaces "
            f"(train `{_fmt_num(ws.get('train'))}`, dev `{_fmt_num(ws.get('dev'))}`, rl `{_fmt_num(ws.get('rl_pool'))}`{edit_str}), "
            f"MT trajectories `{_fmt_num(mt_cnt)}` / SE views `{_fmt_num(se_cnt)}` / Critic views `{_fmt_num(cr_cnt)}`, "
            f"`allow_llm_generated_seeds={fac_man.get('allow_llm_generated_seeds')}` [MEASURED]."
        )
    if decon is not None:
        lines.append(
            f"- **Decontamination (`DECONTAMINATION-PROOF-ZERO.json`):** `blocked_hits={decon.get('blocked_hits')}` across "
            f"`{decon.get('eval_sources_checked_count')}` eval sources (`blocked_ast_hashes={_fmt_num(decon.get('blocked_ast_hashes_count'))}`, "
            f"`blocked_15grams={_fmt_num(decon.get('blocked_15grams_count'))}`) [MEASURED]."
        )
    lines.append("")
    return lines


def _render_cloud_and_sizing_section(
    sizing: dict[str, Any] | None,
    preflight: dict[str, Any] | None,
    calibrate: dict[str, Any] | None,
    smoke: dict[str, Any] | None,
) -> list[str]:
    lines = ["## 5. Sizing Plan, Cloud Calibration & Local Smoke Receipt", ""]
    if sizing is not None:
        presets = sizing.get("presets") or {}
        if isinstance(presets, dict):
            lines.append("**Dual-Node Presets (`DUAL-NODE-SIZING-PLAN.json`):**")
            for pname, pinfo in presets.items():
                ps = pinfo.get("parameter_summary") or {}
                tv = pinfo.get("training_vram") or {}
                hr = pinfo.get("cpu_host_ram") or {}
                ec = pinfo.get("export_compatibility") or {}
                role = "serving_only" if pinfo.get("serving_only") else (pinfo.get("deployment_mode") or "trainable")
                vram_s = f", FP32-master train VRAM `{tv['full_fp32_master_total_gib']} GiB`" if "full_fp32_master_total_gib" in tv else ""
                ram_s = f", CPU table `{hr['total_cpu_table_training_gb']} GB`" if "total_cpu_table_training_gb" in hr else ""
                gguf_s = f", GGUF `{ec['gguf_exportable']}`" if "gguf_exportable" in ec else ""
                lines.append(
                    f"- `{pname}` (`{role}`): core `{_fmt_num(ps.get('core_vram_params'))}` / total `{_fmt_num(ps.get('total_params'))}` params"
                    f"{vram_s}{ram_s}{gguf_s} (`[PROJECTED]` budget formulas), "
                    f"`trainable_locally={pinfo.get('trainable_locally', pinfo.get('trainable_via_sparseloco'))}`."
                )
        elif isinstance(presets, list):
            for pinfo in presets:
                lines.append(f"- `{pinfo.get('name')}`: `{_fmt_num(pinfo.get('total_params'))}` params (`[PROJECTED]` budget formulas).")
    if calibrate is None:
        lines.append("- **HF Cloud Calibration (`B6`):** `[PENDING — orrery-zero/hf_cloud/CLOUD-CALIBRATION-RECEIPT.json not yet generated; cost rates are [PROJECTED] until live measured]`")
    else:
        cal_entries = calibrate.get("presets") if isinstance(calibrate.get("presets"), list) else [calibrate]
        for c_row in cal_entries:
            flavor = c_row.get("flavor") or c_row.get("device") or "unknown"
            preset = c_row.get("preset", "unknown")
            is_local = str(flavor).startswith("local") or float(c_row.get("cloud_spend_usd", 0.0) or 0.0) == 0.0
            cost_tag = "[PROJECTED]" if is_local else "[MEASURED]"
            lines.append(
                f"- **Calibration (`B6`, `{preset}` on `{flavor}`):** measured `{_fmt_num(c_row.get('measured_tok_s'))}` tok/s, "
                f"`{c_row.get('implied_tflops')}` TFLOPS [MEASURED]; "
                f"`{_fmt_num(c_row.get('tokens_per_usd'))}` tok/USD @ `${c_row.get('hourly_usd_est', 2.75):.2f}/hr` {cost_tag}."
            )
    if preflight is not None:
        checks = preflight.get("checks") or {}
        init_ce = (checks.get("init_ce") or {}).get("measured")
        overfit_ce = (checks.get("single_batch_overfit") or {}).get("final_ce")
        res_diff = (checks.get("resume_equivalence") or {}).get("max_step_loss_diff")
        lines.append(
            f"- **Cloud Preflight (`T3`, `{preflight.get('preset', 'unknown')}` on `{preflight.get('device', 'unknown')}`):** "
            f"passed=`{preflight.get('passed')}` (`init_ce={init_ce}`, `overfit_ce={overfit_ce}`, `resume_diff={res_diff}`) [MEASURED]."
        )
    if smoke is not None:
        steps_val = smoke.get("steps_completed", smoke.get("steps"))
        ckpt = smoke.get("checkpoint") or {}
        reload_diff = smoke.get("reload_max_abs_logit_diff", ckpt.get("cpu_fp32_reload_max_abs_logit_diff"))
        init_v = (smoke.get("initial_val") or {}).get("val_loss")
        final_v = (smoke.get("final_val") or {}).get("val_loss")
        val_str = f", val `{init_v}` -> `{final_v}`" if (init_v is not None and final_v is not None) else ""
        opt_str = f" (`{smoke.get('optimizer')}` via `{smoke.get('trainer_entrypoint')}`)" if smoke.get("trainer_entrypoint") else ""
        lines.append(
            f"- **Local RTX 5070 Ti Smoke (`SMOKE-PHASE1-RECEIPT.json`):** `{_fmt_num((smoke.get('param_summary') or {}).get('total_params'))}` params{opt_str}, "
            f"`{steps_val}` steps (`{_fmt_num(smoke.get('tokens_seen'))}` tokens) at `{_fmt_num(smoke.get('tokens_per_sec'))}` tok/s{val_str}, "
            f"reload diff `{reload_diff}` [MEASURED]."
        )
    lines.append("")
    return lines


def render_markdown(paths: dict[str, Path] | None = None) -> str:
    p = dict(DEFAULT_PATHS)
    if paths:
        p.update(paths)

    bench = _load_optional_json(p.get("bench_json"))
    ablation = _load_optional_json(p.get("ablation_json"))
    sizing = _load_optional_json(p.get("sizing_json"))
    tok_man = _load_optional_json(p.get("tokenizer_manifest"))
    pretrain_man = _load_optional_json(p.get("pretrain_manifest"))
    fac_man = _load_optional_json(p.get("factory_manifest"))
    decon = _load_optional_json(p.get("decon_proof"))
    e1 = _load_optional_json(p.get("e1_receipt"))
    a1 = _load_optional_json(p.get("a1_receipt"))
    smoke = _load_optional_json(p.get("smoke_receipt"))
    preflight = _load_optional_json(p.get("cloud_preflight"))
    calibrate = _load_optional_json(p.get("cloud_calibrate"))

    chunks: list[str] = [
        "# Orrery-Zero Verification, Benchmarks & Ablation Results",
        "",
        "> **Generated deterministically** by `orrery-zero/scripts/render_phase1_results.py` directly from verified JSON receipts (`P2`/`P3`). Do not hand-edit numbers.",
        "",
    ]
    chunks.extend(_render_e1_section(e1))
    chunks.extend(_render_a1_section(a1))
    chunks.extend(_render_kernels_section(bench, ablation))
    chunks.extend(_render_data_and_tokenizer_section(tok_man, pretrain_man, fac_man, decon))
    chunks.extend(_render_cloud_and_sizing_section(sizing, preflight, calibrate, smoke))
    chunks.append("---")
    chunks.append("*Verify freshness with `python orrery-zero/scripts/render_phase1_results.py --check`.*")
    chunks.append("")
    return "\n".join(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="Exit non-zero if --out differs from deterministic render")
    for key, default_path in DEFAULT_PATHS.items():
        flag = "--" + key.replace("_", "-")
        parser.add_argument(flag, type=Path, default=default_path)
    args = parser.parse_args(argv)

    paths = {key: getattr(args, key) for key in DEFAULT_PATHS}
    rendered = render_markdown(paths)
    if args.check:
        if not args.out.is_file():
            sys.stderr.write(f"Missing rendered file: {args.out}\n")
            return 1
        existing = args.out.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing != rendered:
            sys.stderr.write(f"{args.out} is out of date vs JSON receipts; re-run render_phase1_results.py\n")
            return 1
        print(f"OK: {args.out} matches live JSON receipts ({len(rendered)} bytes)")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Wrote {args.out} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
