"""Evaluates step-1536, orrery-delta-1b-k1, orrery-delta-v2-1b-k1, and orrery-delta-v2-1b-k4
across all 7 sealed suites:
  1. r11-historical
  2. r11-fresh
  3. r11-confirmation
  4. r12-fresh
  5. Foundation-03 Blind MBPP-24
  6. Foundation-03 Blind HumanEval-64
  7. Foundation-03 Blind Workspace-10

Plus runs independent model-free CPU+WASI audits and writes SHOOTOUT-R13-SUMMARY.json.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    RAYON_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
WORK = R13.parent
REPO = WORK / "publish-orrery" / "repository"
EVAL_DIR = Path(r"D:\CodexScratch\orrery-coder-20261201\eval")
F03_EVAL = EVAL_DIR / "foundation-03"
WASI_RUNTIME = EVAL_DIR / "wasm/runtime"
WASM_SITE = EVAL_DIR / "wasm/runtime-env/Lib/site-packages"

for p in (str(REPO), str(WASM_SITE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast  # noqa: E402
from orrery.eval_coder import source_from_completion  # noqa: E402
from orrery.posttrain_code import configure_chat_tokenizer, conversation_token_ids  # noqa: E402
from orrery.tool_agent import ReferenceLibrary, run_episode  # noqa: E402
from orrery.tool_bench import ToolTask, grade as bench_grade, materialize as bench_materialize, public_test_runner  # noqa: E402
from orrery.wasm_python_eval import WasmPythonJudge  # noqa: E402
from orrery.workspace_tools import WorkspaceTools  # noqa: E402


def save_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_actor_and_identity(model_path: Path, mode: str, device: str = "cuda"):
    """Load dense or Delta model in torch.no_grad() (never inference_mode) with softcap=30 verified."""
    model_path = model_path.resolve()
    if mode == "dense":
        from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
        model = OrreryForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float32)
        if device == "cuda":
            model = model.to("cuda")
            set_attention_backend(model, "cudnn")
    elif mode in ("delta_k1", "delta_k4", "v3"):
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=True, dtype=torch.float32)
        if device == "cuda":
            model = model.to("cuda")
            mod_obj = sys.modules[model.__class__.__module__]
            mod_obj.set_attention_backend(model, "cudnn")
        pkm = getattr(getattr(model, "model", None), "pkm", None)
        if pkm is not None and getattr(model.config, "pkm_device", "cpu") == "cpu":
            pkm.place_table_on_cpu()
            assert pkm.value_embed.weight.device.type == "cpu"
    else:
        raise ValueError(mode)

    model.tie_weights()
    model.eval()
    softcap = float(getattr(model.config, "logit_softcap", 0.0))
    assert abs(softcap - 30.0) < 1e-6, f"Expected softcap=30.0, got {softcap}"

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_path, local_files_only=True), True)
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    nl_ids = sorted(set(x for s in ("\n", "\n\n", ":\n") for x in tok.encode(s, add_special_tokens=False)))
    dev = torch.device(device)
    k = 4 if mode in ("delta_k4", "v3") else 1

    def _gen(messages: list[dict], limit: int) -> str:
        prefix = conversation_token_ids(tok, messages, True)
        if len(prefix) + limit > 2048:
            # Trim middle turns only if context overflow would happen
            m = list(messages)
            while len(prefix) + limit > 2048 and len(m) >= 6:
                m = m[:2] + m[4:]
                prefix = conversation_token_ids(tok, m, True)
            if len(prefix) + limit > 2048:
                raise ValueError("Evaluation prompt exceeds context")
        inputs = torch.tensor([prefix], device=dev)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()
        with torch.no_grad(), ctx:
            if k <= 1:
                out = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    do_sample=False,
                    max_new_tokens=limit,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=tok.pad_token_id,
                )
            elif mode == "v3" and hasattr(model, "generate_v3"):
                out = model.generate_v3(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    k=k,
                    max_new_tokens=limit,
                    top_p=0.9,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=tok.pad_token_id,
                    newline_token_ids=nl_ids,
                    seed=130405,
                )
            else:
                out = model.generate_with_mental_compiler(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    k=k,
                    max_new_tokens=limit,
                    top_p=0.9,
                    use_cache=True,
                    eos_token_id=eos,
                    pad_token_id=tok.pad_token_id,
                    seed=130404,
                )
        return tok.decode(out[0, len(prefix) :].tolist(), skip_special_tokens=True).strip()

    def actor(messages):
        return _gen(messages, 240)

    def synthesis_actor(messages):
        return _gen(messages, 512)

    r12_eval = _load_mod("r12_ev_id", WORK / "orrery-round12/evaluation/r12-fresh/evaluate_r12.py")
    digest, files = r12_eval.checkpoint_identity(model_path)
    identity = {
        "model": str(model_path),
        "mode": mode,
        "lookahead_k": k,
        "model_sha256": digest,
        "config_sha256": _sha(model_path / "config.json"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "logit_softcap": softcap,
        "mc_min_margin": getattr(model.config, "mc_min_margin", None),
        "mc_uncertainty_threshold": getattr(model.config, "mc_uncertainty_threshold", None),
        "critic_min_margin": getattr(model.config, "critic_min_margin", None),
        "critic_uncertainty_threshold": getattr(model.config, "critic_uncertainty_threshold", None),
        "critic_fault_ceiling": getattr(model.config, "critic_fault_ceiling", None),
        "host_filled_queries": False,
        "constrained_generation": False,
    }

    def cleanup():
        nonlocal model
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    return actor, synthesis_actor, identity, cleanup


def eval_python_suite(suite_path: Path, synthesis_actor, judge: WasmPythonJudge, out_path: Path) -> dict:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    tasks = suite["tasks"]
    results = []
    passed = 0
    leaks = 0
    for t in tasks:
        raw = synthesis_actor([{"role": "user", "content": t["prompt"]}])
        is_leak = ('{"tool"' in raw or '"tool":' in raw)
        if is_leak:
            leaks += 1
        ok = False
        err = None
        if not is_leak:
            try:
                src = source_from_completion(raw)
                imp = "\n".join(t.get("test_imports") or [])
                full = (imp + "\n" + src).strip() if imp else src
                res = judge.check(full, t["tests"])
                ok = bool(res.get("passed") is True)
                if not ok:
                    err = res.get("detail") or (res.get("output") or "")[:200]
            except Exception as exc:
                err = str(exc)
        if ok:
            passed += 1
        results.append({"id": t["id"], "entry_point": t.get("entry_point"), "passed": ok, "leak": is_leak, "detail": err})
    summary = {"suite": suite["suite"], "total": len(tasks), "passed": passed, "leaks": leaks, "results": results}
    save_json(out_path, summary)
    return {"total": len(tasks), "passed": passed, "leaks": leaks}


def eval_workspace_suite(suite_path: Path, actor, judge: WasmPythonJudge, out_path: Path) -> dict:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    tasks_raw = suite["tasks"]
    results = []
    passed = 0
    for t in tasks_raw:
        tt = ToolTask(
            id=t["id"],
            prompt=t["prompt"],
            sandbox_files=dict(t["sandbox_files"]),
            candidate_path=t["candidate_path"],
            public_tests=tuple(t["public_tests"]),
            mutable_paths=tuple(t["mutable_paths"]),
            dialect=t.get("dialect", "powershell"),
            _hidden_tests=tuple(t["hidden_tests"]),
            _docs=tuple(t.get("docs") or ()),
        )
        with tempfile.TemporaryDirectory(prefix="r13_ws_") as tmp:
            root = Path(tmp)
            files = bench_materialize(tt, root)
            tools = WorkspaceTools(root, allowed_files=files, test_runner=public_test_runner(tt, judge))
            ep = run_episode(actor, tt.prompt, tools, ReferenceLibrary.for_workspace(root, files), max_actions=10)
            g = bench_grade(tt, root, judge, events=ep["events"], completion=ep["completion"])
            ok = bool(g.get("passed") is True)
            if ok:
                passed += 1
            results.append({"id": t["id"], "passed": ok, "grade": g, "turns": len(ep.get("events", []))})
    summary = {"suite": suite["suite"], "total": len(tasks_raw), "passed": passed, "results": results}
    save_json(out_path, summary)
    return {"total": len(tasks_raw), "passed": passed}


def run_model_free_audits(run_dir: Path) -> dict:
    wasm_py = Path(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Scripts\python.exe")
    py = str(wasm_py) if wasm_py.is_file() else sys.executable
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    audits = {}
    specs = [
        ("r11_fresh", WORK / "orrery-round11/evaluation/audit.py", run_dir / "r11-fresh"),
        ("r11_confirmation", WORK / "orrery-round11/evaluation/confirmation/audit.py", run_dir / "r11-confirmation"),
        ("r12_fresh", WORK / "orrery-round12/evaluation/r12-fresh/audit_r12.py", run_dir / "r12-fresh"),
    ]
    for key, script, sub_dir in specs:
        if not sub_dir.exists() or not script.is_file():
            audits[key] = {"status": "missing"}
            continue
        proc = subprocess.run([py, "-B", str(script), str(sub_dir)], env=env, capture_output=True, text=True)
        audits[key] = {"returncode": proc.returncode, "passed": proc.returncode == 0, "tail": proc.stdout.strip()[-300:]}
    return audits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true", help="Re-run R11/R12 baselines instead of reusing verified SHOOTOUT-SUMMARY receipts")
    ap.add_argument("--resume", action="store_true", help="Reuse completed MODEL-R13-SUMMARY.json contenders")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = ap.parse_args()

    t0 = time.monotonic()
    r12_shoot_path = WORK / "orrery-round12/evaluation/runs/SHOOTOUT-SUMMARY.json"
    r12_shoot = json.loads(r12_shoot_path.read_text(encoding="utf-8")) if r12_shoot_path.is_file() else {}
    r12_models = r12_shoot.get("models", {})

    r11_hist = _load_mod("r11_hist_ev", WORK / "orrery-round11/quality/regression.py")
    r11_fresh = _load_mod("r11_fresh_ev", WORK / "orrery-round11/evaluation/evaluate.py")
    r11_conf = _load_mod("r11_conf_ev", WORK / "orrery-round11/evaluation/confirmation/evaluate.py")
    r12_fresh = _load_mod("r12_fresh_ev", WORK / "orrery-round12/evaluation/r12-fresh/evaluate_r12.py")

    contenders = [
        ("step-1536", WORK / "orrery-round11/full-training/step-1536", "dense", True),
        ("orrery-delta-1b-k1", WORK / "orrery-round12/delta/orrery-delta-1b", "delta_k1", True),
        ("orrery-delta-v2-1b-k1", R13 / "checkpoints/orrery-delta-v2-1b", "delta_k1", False),
        ("orrery-delta-v2-1b-k4", R13 / "checkpoints/orrery-delta-v2-1b", "delta_k4", False),
    ]
    v3_ckpt = R13 / "checkpoints/orrery-v3-1b"
    if v3_ckpt.is_dir():
        contenders.append(("orrery-v3-1b", v3_ckpt, "v3", False))

    all_results: dict[str, dict] = {}
    for label, mpath, mode, allow_r12_cache in contenders:
        m_t0 = time.monotonic()
        print(f"\n=== [Shootout] Evaluating {label} ({mode}) ===", flush=True)
        out_dir = HERE / "runs" / label
        summary_file = out_dir / "MODEL-R13-SUMMARY.json"
        if args.resume and summary_file.is_file():
            m_res = json.loads(summary_file.read_text(encoding="utf-8"))
            all_results[label] = m_res
            print(f"[Shootout] Resumed completed contender {label} from {summary_file}", flush=True)
            continue
        if out_dir.exists():
            import shutil
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        actor, synth_actor, identity, cleanup = make_actor_and_identity(mpath, mode, device=args.device)
        m_res: dict = {"identity": identity}

        # Reuse R11/R12 suites for frozen baselines ONLY if SHA matches R12 SHOOTOUT-SUMMARY and not --no-cache
        reused = False
        if allow_r12_cache and not args.no_cache and label in r12_models:
            prev = r12_models[label]
            prev_sha = (prev.get("identity") or {}).get("model_sha256")
            if prev_sha == identity["model_sha256"]:
                for sk in ("r11_historical", "r11_fresh", "r11_confirmation", "r12_fresh"):
                    m_res[sk] = prev[sk]
                m_res["r11_r12_source"] = "verified_sha_cached_r12_shootout"
                reused = True

        if not reused:
            m_res["r11_r12_source"] = "fresh_executed"
            m_res["r11_historical"] = r11_hist.evaluate(actor, out_dir / "r11-historical", identity=identity)["summary"]
            m_res["r11_fresh"] = r11_fresh.evaluate(actor, out_dir / "r11-fresh", identity=identity)
            m_res["r11_confirmation"] = r11_conf.evaluate(actor, out_dir / "r11-confirmation", identity=identity)
            m_res["r12_fresh"] = r12_fresh.evaluate(actor, out_dir / "r12-fresh", identity=identity, synthesis_actor=synth_actor)
            m_res["audits"] = run_model_free_audits(out_dir)

        # Always run ALL 3 Foundation-03 blind suites fresh on every contender!
        judge = None
        for _att in range(4):
            try:
                judge = WasmPythonJudge(WASI_RUNTIME, seconds=2.0, fuel=3_000_000_000, memory_mib=192, output_bytes=8192)
                break
            except RuntimeError:
                gc.collect()
                time.sleep(3.0)
        if judge is None:
            judge = WasmPythonJudge(WASI_RUNTIME, seconds=2.0, fuel=3_000_000_000, memory_mib=192, output_bytes=8192)
        try:
            m_res["f03_mbpp_24"] = eval_python_suite(F03_EVAL / "mbpp/final/suite.json", synth_actor, judge, out_dir / "f03_mbpp_24.json")
            m_res["f03_humaneval_64"] = eval_python_suite(F03_EVAL / "humaneval/final/suite.json", synth_actor, judge, out_dir / "f03_humaneval_64.json")
            m_res["f03_workspace_10"] = eval_workspace_suite(F03_EVAL / "workspace/suite.json", actor, judge, out_dir / "f03_workspace_10.json")
        finally:
            judge.close()

        cleanup()
        m_res["elapsed_seconds"] = round(time.monotonic() - m_t0, 2)
        save_json(out_dir / "MODEL-R13-SUMMARY.json", m_res)
        all_results[label] = m_res
        print(json.dumps({
            "label": label,
            "f03_mbpp_24": m_res["f03_mbpp_24"],
            "f03_humaneval_64": m_res["f03_humaneval_64"],
            "f03_workspace_10": m_res["f03_workspace_10"],
            "r12_fresh_summary": m_res["r12_fresh"].get("coding"),
            "r12_synth": m_res["r12_fresh"].get("synthesis"),
            "r12_mt": m_res["r12_fresh"].get("multiturn"),
        }, indent=2), flush=True)

    summary = {
        "schema": "orrery-r13-shootout-summary-v1",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "suites": [
            "r11_historical",
            "r11_fresh",
            "r11_confirmation",
            "r12_fresh",
            "f03_mbpp_24",
            "f03_humaneval_64",
            "f03_workspace_10",
        ],
        "models": all_results,
    }
    save_json(HERE / "SHOOTOUT-R13-SUMMARY.json", summary)
    print(f"\n[Shootout] Complete in {summary['elapsed_seconds']}s -> {HERE / 'SHOOTOUT-R13-SUMMARY.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
