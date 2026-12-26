"""Wave-11 regression tests for `merge_and_calibrate_3x1.ps1 -AttachCplmLexSidecar` and `A/B #13` math invariants."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MOE_ROOT = Path(os.environ["ORRERY_MOE_ROOT"]) if os.environ.get("ORRERY_MOE_ROOT") else REPO_ROOT.parent.parent
SCRIPTS_DIR = MOE_ROOT / "scripts"
MERGE_PS1 = SCRIPTS_DIR / "merge_and_calibrate_3x1.ps1"
CALIB_LEX_PS1 = SCRIPTS_DIR / "calibrate_3x1_p4_b3_lex.ps1"
CALIB_LEX_PY = SCRIPTS_DIR / "calibrate_3x1_p4_b3_lex.py"
DEFAULT_BASE_DIR = MOE_ROOT / "moe_3x1_base"
DEFAULT_FAMILIES = MOE_ROOT / "data" / "router_calib_3x1_families.json"
DEFAULT_TOK_DIR = (
    Path(os.environ["ORRERY_TOK_DIR"])
    if os.environ.get("ORRERY_TOK_DIR")
    else (MOE_ROOT / "tok32k_ml_v2")
)


def _ps_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    return env


def _write_tiny_tokenizer(tok_dir: Path, vocab_size: int = 320) -> dict[str, str]:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from orrery.data_pipeline import compute_tokenizer_sha256, compute_tokenizer_sidecars_sha256

    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "<bos>": 15}
    for i in range(20):
        if i not in vocab.values():
            vocab[f"<|spec_{i}|>"] = i
    next_id = 20
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    while next_id < vocab_size:
        vocab[f"tok_{next_id}"] = next_id
        next_id += 1
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (tok_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {"bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>", "pad_token": "<pad>"},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "tokenizer_sha256": compute_tokenizer_sha256(tok_dir),
        "tokenizer_sidecars_sha256": compute_tokenizer_sidecars_sha256(tok_dir),
    }


def _write_verified_dataset(data_dir: Path, tok_dir: Path, tok_hashes: dict[str, str], vocab_size: int = 320) -> tuple[Path, Path, Path, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1337)
    train_toks = rng.integers(20, vocab_size, size=4096, dtype=np.uint16)
    train_toks[::64] = 15
    val_toks = rng.integers(20, vocab_size, size=1024, dtype=np.uint16)
    val_toks[::64] = 15
    lex_dir = data_dir / "lex_disjoint"
    lex_dir.mkdir(parents=True, exist_ok=True)
    # Distinct disjoint lexical shard repeating structured motifs for non-zero coverage
    motif = np.array([15, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39], dtype=np.uint16)
    lex_toks = np.tile(motif, 256)
    lex_bin = lex_dir / "lex_000.bin"
    lex_bin.write_bytes(lex_toks.astype("<u2").tobytes())

    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    train_bin.write_bytes(train_toks.astype("<u2").tobytes())
    val_bin.write_bytes(val_toks.astype("<u2").tobytes())

    manifest = {
        "format_version": 1,
        "dataset": "synthetic_wave11",
        "split_seed": 1337,
        "vocab_size": vocab_size,
        "eos_token_id": 2,
        "bos_token_id": 15,
        "doc_start_token_id": 15,
        "tokenizer_dir": str(tok_dir),
        "tokenizer_sha256": tok_hashes["tokenizer_sha256"],
        "tokenizer_json_sha256": tok_hashes["tokenizer_sha256"],
        "tokenizer_sidecars_sha256": tok_hashes["tokenizer_sidecars_sha256"],
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 1], "train": [1, 2]},
        "token_counts": {"train": int(train_toks.size), "val": int(val_toks.size)},
        "shards": {
            "train": {
                "filename": "train.bin",
                "num_tokens": int(train_toks.size),
                "num_bytes": int(train_toks.nbytes),
                "sha256": hashlib.sha256(train_bin.read_bytes()).hexdigest(),
            },
            "val": {
                "filename": "val.bin",
                "num_tokens": int(val_toks.size),
                "num_bytes": int(val_toks.nbytes),
                "sha256": hashlib.sha256(val_bin.read_bytes()).hexdigest(),
            },
        },
    }
    man_path = data_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    fam_path = data_dir / "families.json"
    fam_path.write_text(json.dumps([{"name": "synth", "manifest": str(man_path), "weight": 1.0}], indent=2) + "\n", encoding="utf-8")
    return fam_path, train_bin, val_bin, lex_dir


def _make_tiny_3x1_ckpt(model, out_dir: Path, *, sharded: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(str(out_dir))
    sd = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not (bool(getattr(model.config, "tie_word_embeddings", False)) and k == "lm_head.weight")
    }
    if not sharded:
        save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
        return
    keys = sorted(sd.keys())
    mid = max(1, len(keys) // 2)
    s1 = {k: sd[k] for k in keys[:mid]}
    s2 = {k: sd[k] for k in keys[mid:]}
    save_file(s1, str(out_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(s2, str(out_dir / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2) + "\n",
        encoding="utf-8",
    )


def _init_mock_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    orr = repo_dir / "orrery"
    orr.mkdir(parents=True, exist_ok=True)
    (orr / "__init__.py").write_text("", encoding="utf-8")
    for mod in ("merge_experts.py", "verify_coder_growth.py", "cplm_lexical.py", "export_gguf.py"):
        (orr / mod).write_text("", encoding="utf-8")
    # Provide all base flags + all CPLM flags EXCEPT `--use-cplm-novel-lexical-mem`
    flags = [
        "--resume", "--tune", "--use-aux-loss-free-router", "--router-bias-mode",
        "--router-bias-update-speed", "--router-aux-loss-coef", "--data-families",
        "--family-exhaustion", "--tokenizer-dir", "--out", "--release-name", "--total-tokens",
        "--sr-bf16-weights", "--optim-state-dtype", "--ocp-fp8-linear", "--muon-ns-mode",
        "--use-cplm-head", "--cplm-dim", "--use-cplm-pmi-prior", "--use-cplm-uncertainty-gate",
        "--use-cplm-support-tilt", "--cplm-lexical-data-dir", "--cplm-lexical-max-tokens",
        "--cplm-lexical-top-k", "--cplm-lexical-min-count", "--cplm-lexical-disjoint-skip-tokens",
    ]
    lines = ["import argparse", "p = argparse.ArgumentParser()"]
    lines.extend(f'p.add_argument("{f}")' for f in flags)
    (orr / "train_lm.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "mock"], check=True)


@pytest.mark.skipif(not MERGE_PS1.is_file(), reason="Requires external merge_and_calibrate_3x1.ps1 script")
def test_o2_fail_closed_missing_novel_lexical_mem_flag(tmp_path: Path) -> None:
    mock_repo = tmp_path / "mock_repo"
    _init_mock_git_repo(mock_repo)
    receipts = tmp_path / "receipts"
    proc = subprocess.run(
        [
            "powershell", "-NoProfile", "-File", str(MERGE_PS1),
            "-DryRun", "-AttachCplmLexSidecar",
            "-RepoRoot", str(mock_repo),
            "-ReceiptsDir", str(receipts),
        ],
        capture_output=True,
        text=True,
        env=_ps_env(),
        timeout=60,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0
    assert "O2_MISSING_CPLM_LEX_FLAGS" in combined
    assert "--use-cplm-novel-lexical-mem" in combined


@pytest.mark.skipif(not MERGE_PS1.is_file(), reason="Requires external merge_and_calibrate_3x1.ps1 script")
def test_o2_fail_closed_missing_cplm_lex_script(tmp_path: Path) -> None:
    missing_script = tmp_path / "does_not_exist.ps1"
    proc = subprocess.run(
        [
            "powershell", "-NoProfile", "-File", str(MERGE_PS1),
            "-DryRun", "-AttachCplmLexSidecar",
            "-RepoRoot", str(REPO_ROOT),
            "-CplmLexScript", str(missing_script),
            "-ReceiptsDir", str(tmp_path / "receipts"),
        ],
        capture_output=True,
        text=True,
        env=_ps_env(),
        timeout=60,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode != 0
    assert "O2_MISSING_CPLM_LEX_SCRIPT" in combined


@pytest.mark.skipif(
    not (MERGE_PS1.is_file() and DEFAULT_BASE_DIR.is_dir() and DEFAULT_FAMILIES.is_file() and DEFAULT_TOK_DIR.is_dir()),
    reason="Requires local merge script, 3x1 base directory, families manifest, and tokenizer",
)
def test_dryrun_attach_cplm_lex_sidecar_on_wave6_repo(tmp_path: Path) -> None:
    receipts = tmp_path / "receipts"
    proc = subprocess.run(
        [
            "powershell", "-NoProfile", "-File", str(MERGE_PS1),
            "-DryRun", "-AttachCplmLexSidecar",
            "-RepoRoot", str(REPO_ROOT),
            "-BaseDir", str(DEFAULT_BASE_DIR),
            "-CalibFamilies", str(DEFAULT_FAMILIES),
            "-TokenizerDir", str(DEFAULT_TOK_DIR),
            "-CplmLexCsrFormat", "csr_v1",
            "-CplmLexSteps", "30",
            "-CplmLexMaxTokens", "6000000",
            "-ReceiptsDir", str(receipts),
            "-PythonExe", sys.executable,
        ],
        capture_output=True,
        text=True,
        env=_ps_env(),
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    dry_rec_path = receipts / "dryrun_merge_and_calibrate_3x1.json"
    assert dry_rec_path.is_file()
    dry_rec = json.loads(dry_rec_path.read_text(encoding="utf-8"))
    assert dry_rec["passed"] is True
    assert dry_rec["attach_cplm_lex_sidecar"] is True
    assert dry_rec["cplm_lex_csr_format"] == "csr_v1"
    assert dry_rec["cplm_lex_steps"] == 30
    assert dry_rec["cplm_lex_max_tokens"] == 6000000
    assert dry_rec["cplm_lex_dryrun_passed"] is True
    assert Path(dry_rec["cplm_lex_dryrun_receipt"]).is_file()


@pytest.mark.skipif(not (MERGE_PS1.is_file() and CALIB_LEX_PS1.is_file()), reason="Requires external 3x1 merge scripts")
def test_end_to_end_synthetic_sharded_moe_attach_cplm_lex_sidecar(tmp_path: Path) -> None:
    from orrery.configuration_orrery import OrreryConfig
    from orrery.modeling_orrery import OrreryForCausalLM

    vocab_size = 320
    tok_dir = tmp_path / "tok"
    tok_hashes = _write_tiny_tokenizer(tok_dir, vocab_size=vocab_size)
    fam_path, train_bin, val_bin, lex_dir = _write_verified_dataset(tmp_path / "data", tok_dir, tok_hashes, vocab_size=vocab_size)

    cfg = OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        use_loop_cond=False,
        use_engram=False,
        intra_doc_mask=True,
        attn_value_residual=True,
        tie_word_embeddings=True,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(42)
    base_model = OrreryForCausalLM(cfg).float()
    base_dir = tmp_path / "base"
    _make_tiny_3x1_ckpt(base_model, base_dir, sharded=True)

    # Create 3 distinct trained specialists (perturb only owned expert's down_proj)
    spec_dirs: list[Path] = []
    for eidx in range(3):
        m = OrreryForCausalLM(cfg).float()
        m.load_state_dict(base_model.state_dict())
        with torch.no_grad():
            touched = 0
            for pname, p in m.named_parameters():
                if f".experts.{eidx}.down_proj." in pname:
                    p.add_(0.05 * (eidx + 1))
                    touched += 1
            assert touched > 0, f"Expected expert {eidx} down_proj parameters to exist"
        sd_dir = tmp_path / f"e{eidx}"
        _make_tiny_3x1_ckpt(m, sd_dir, sharded=True)
        spec_dirs.append(sd_dir)

    merged_dir = tmp_path / "merged"
    lex_out_dir = tmp_path / "p4_b3_lex_out"
    receipts = tmp_path / "receipts"
    proc = subprocess.run(
        [
            "powershell", "-NoProfile", "-File", str(MERGE_PS1),
            "-SkipPullE1", "-SkipWsmMerge",
            "-AttachCplmLexSidecar",
            "-RepoRoot", str(REPO_ROOT),
            "-BaseDir", str(base_dir),
            "-E0Out", str(spec_dirs[0]),
            "-E1Out", str(spec_dirs[1]),
            "-E2Out", str(spec_dirs[2]),
            "-MergedDir", str(merged_dir),
            "-CalibFamilies", str(fam_path),
            "-TokenizerDir", str(tok_dir),
            "-ReceiptsDir", str(receipts),
            "-CplmLexScript", str(CALIB_LEX_PS1),
            "-CplmLexOutDir", str(lex_out_dir),
            "-CplmLexDevice", "cpu",
            "-CplmLexSteps", "4",
            "-CplmLexBatchSize", "2",
            "-CplmLexSeqLen", "32",
            "-CplmLexValTokens", "256",
            "-CplmLexMaxTokens", "4096",
            "-CplmLexTopK", "8",
            "-CplmLexMinCount", "2",
            "-CplmLexCsrFormat", "csr_v1",
            "-CplmLexTrainBin", str(train_bin),
            "-CplmLexValBin", str(val_bin),
            "-CplmLexDataDir", str(lex_dir),
            "-CplmLexSaveCheckpoint",
            "-PythonExe", sys.executable,
        ],
        capture_output=True,
        text=True,
        env=_ps_env(),
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    stage_rec_path = receipts / "p4_b3_lex_3x1_stage_receipt.json"
    calib_rec_path = receipts / "p4_b3_lex_3x1_calibration_receipt.json"
    manifest_path = merged_dir / "merge_lineage_manifest.json"
    assert stage_rec_path.is_file()
    assert calib_rec_path.is_file()
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stage_rec = json.loads(stage_rec_path.read_text(encoding="utf-8"))
    calib_rec = json.loads(calib_rec_path.read_text(encoding="utf-8"))

    assert stage_rec["passed"] is True
    assert stage_rec["input_lineage_sha256"] == manifest["input_lineage_sha256"]
    assert stage_rec["target_ckpt"] == str(merged_dir)
    assert stage_rec["repo_root"] == str(REPO_ROOT)
    assert calib_rec["passed"] is True
    assert calib_rec["input_lineage_sha256"] == manifest["input_lineage_sha256"]
    assert calib_rec["freeze_verification"]["max_trunk_abs_diff"] == 0.0
    assert calib_rec["simplex_verification"]["simplex_max_abs_err"] < 1e-5
    assert calib_rec["disjointness_receipt"]["overlap_detected"] is False
    assert (lex_out_dir / "config.json").is_file()
    assert (lex_out_dir / "cplm_lexical_receipt.json").is_file()


def _make_cplm_test_config(vocab_size: int = 128, *, dirichlet_backoff: bool = False):
    from orrery.configuration_orrery import OrreryConfig

    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        use_loop_cond=False,
        use_engram=False,
        intra_doc_mask=True,
        attn_value_residual=True,
        tie_word_embeddings=True,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_pmi_prior=True,
        cplm_use_uncertainty_gate=True,
        cplm_use_support_tilt=True,
        cplm_use_novel_lexical_mem=True,
        cplm_use_dirichlet_backoff=dirichlet_backoff,
        cplm_lexical_top_k=4,
    )


def test_dirichlet_backoff_config_validation() -> None:
    from orrery.configuration_orrery import OrreryConfig

    with pytest.raises(ValueError, match="cplm_use_dirichlet_backoff=True requires"):
        OrreryConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_prelude_layers=0,
            num_trunk_layers=2,
            num_coda_layers=0,
            trunk_layer_types=["gqa", "gqa"],
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            use_cplm_head=True,
            cplm_use_induction=True,
            cplm_use_uncertainty_gate=True,
            cplm_use_novel_lexical_mem=False,
            cplm_use_dirichlet_backoff=True,
        )


def test_dirichlet_backoff_default_false_exact_zero_diff_and_h1_invariants() -> None:
    from orrery.modeling_orrery import OrreryForCausalLM

    vocab_size = 128
    bos = 15
    cfg_off = _make_cplm_test_config(vocab_size=vocab_size, dirichlet_backoff=False)
    cfg_on = _make_cplm_test_config(vocab_size=vocab_size, dirichlet_backoff=True)

    torch.manual_seed(123)
    m_off_a = OrreryForCausalLM(cfg_off).float().eval()
    torch.manual_seed(123)
    m_off_b = OrreryForCausalLM(cfg_off).float().eval()
    assert m_off_a.cplm_head is not None and m_off_b.cplm_head is not None
    assert m_off_a.cplm_head.use_dirichlet_backoff is False
    assert m_off_a.cplm_head.raw_dirichlet_tau is None
    assert m_off_a.cplm_head.raw_count_gamma is None
    assert m_off_a.cplm_head.novel_lex_gate_proj is not None
    assert m_off_a.cplm_head.novel_lex_gate_proj.in_features == 14  # unchanged wave-9/10 shape!

    # Populate tables with intentional OVERLAP between bi and uni candidates (token 77 in BOTH!)
    uni_keys = torch.tensor([20, 30, 40], dtype=torch.int64)
    uni_ids = torch.tensor([[77, 88, 99, 128], [66, 77, 128, 128], [55, 66, 77, 88]], dtype=torch.int32)
    uni_cnts = torch.tensor([[10.0, 5.0, 2.0, 0.0], [8.0, 4.0, 0.0, 0.0], [12.0, 6.0, 3.0, 2.0]], dtype=torch.float32)
    bi_keys = torch.tensor([(20 << 32) | 30, (30 << 32) | 40], dtype=torch.int64)
    bi_ids = torch.tensor([[77, 101, 128, 128], [55, 102, 128, 128]], dtype=torch.int32)
    bi_cnts = torch.tensor([[2.0, 2.0, 0.0, 0.0], [3.0, 2.0, 0.0, 0.0]], dtype=torch.float32)

    m_off_a.cplm_head.set_lexical_memory(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts, bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts
    )
    m_off_b.cplm_head.set_lexical_memory(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts, bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts
    )

    xb = torch.tensor([[bos, 20, 30, 40, 77, 88, bos, 25, 26, 20, 30, 101]], dtype=torch.long)
    with torch.no_grad():
        o_a = m_off_a(input_ids=xb, labels=xb, return_logits=True, packed_doc_mask=True)
        o_b = m_off_b(input_ids=xb, labels=xb, return_logits=True, packed_doc_mask=True)
        assert float((o_a.logits - o_b.logits).abs().max().item()) == 0.0

    # Now build H1 model with non-zero gate weights stressing duplicate bi/uni merging!
    torch.manual_seed(123)
    m_on = OrreryForCausalLM(cfg_on).float().eval()
    assert m_on.cplm_head is not None
    assert m_on.cplm_head.use_dirichlet_backoff is True
    assert m_on.cplm_head.novel_lex_gate_proj is not None
    assert m_on.cplm_head.novel_lex_gate_proj.in_features == 16  # +2 Dirichlet features
    assert m_on.cplm_head.raw_dirichlet_tau is not None and m_on.cplm_head.raw_count_gamma is not None
    param_delta = sum(p.numel() for p in m_on.parameters()) - sum(p.numel() for p in m_off_a.parameters())
    assert param_delta == 4, f"Expected +4 params (+2 gate weights, +2 Dirichlet scalars), got {param_delta}"

    m_on.cplm_head.set_lexical_memory(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts, bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts
    )
    with torch.no_grad():
        torch.manual_seed(999)
        m_on.cplm_head.novel_lex_gate_proj.weight.normal_(0.0, 0.5)
        m_on.cplm_head.novel_lex_gate_proj.bias.fill_(2.5)
        out_full = m_on(input_ids=xb, labels=xb, return_logits=True, packed_doc_mask=True)
        simplex_err = float((out_full.logits.double().exp().sum(dim=-1) - 1.0).abs().max().item())
        assert simplex_err < 2e-6, f"H1 simplex error {simplex_err} >= 2e-6"

        # Fast target-NLL == full gather-NLL parity
        hidden = m_on.model(input_ids=xb, use_cache=False, packed_doc_mask=True).last_hidden_state
        tok_nll, _, _ = m_on.cplm_head.forward_nll(
            hidden,
            xb,
            xb[:, 1:].contiguous(),
            m_on.lm_head.weight,
            bos_token_id=bos,
            softcap=float(getattr(cfg_on, "logit_softcap", 0.0)),
            use_chunked=False,
        )
        gather_nll = -out_full.logits.gather(-1, xb[:, 1:].unsqueeze(-1)).squeeze(-1)
        assert float((tok_nll - gather_nll).abs().max().item()) < 1e-5

        # Strict <|file_sep|> cross-doc isolation on Doc B
        xb_mut = xb.clone()
        xb_mut[:, 1:6] = torch.tensor([[50, 51, 52, 53, 54]], dtype=torch.long)
        out_mut = m_on(input_ids=xb_mut, return_logits=True, packed_doc_mask=True)
        assert float((out_full.logits[:, 6:, :] - out_mut.logits[:, 6:, :]).abs().max().item()) < 1e-5

        # Strict 1-step causality
        xb_fut = xb.clone()
        xb_fut[:, 8:] = 60
        out_fut = m_on(input_ids=xb_fut, return_logits=True, packed_doc_mask=True)
        assert float((out_full.logits[:, :7, :] - out_fut.logits[:, :7, :]).abs().max().item()) < 1e-5

    # Verify finite non-zero gradients on raw_dirichlet_tau, raw_count_gamma, and novel_lex_gate_proj
    m_on.train()
    loss = m_on(input_ids=xb, labels=xb, packed_doc_mask=True).loss
    loss.backward()
    for name in ("raw_dirichlet_tau", "raw_count_gamma"):
        p = getattr(m_on.cplm_head, name)
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item())
    assert m_on.cplm_head.novel_lex_gate_proj.weight.grad is not None
    assert float(m_on.cplm_head.novel_lex_gate_proj.weight.grad.abs().sum().item()) > 0.0
    assert bool(torch.isfinite(m_on.cplm_head.novel_lex_gate_proj.weight.grad).all().item())


def test_train_lm_validate_run_args_dirichlet_and_lexical_mem_chains(tmp_path: Path) -> None:
    from orrery.train_lm import _validate_run_args, build_arg_parser

    parser = build_arg_parser()
    lex_dir = tmp_path / "lex"
    lex_dir.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # (a) Valid --use-cplm-novel-lexical-mem --cplm-lexical-data-dir without Dirichlet MUST pass.
    args_ok = parser.parse_args(
        [
            "--data-dir", str(data_dir),
            "--out", str(tmp_path / "out_ok"),
            "--use-cplm-head",
            "--use-cplm-novel-lexical-mem",
            "--cplm-lexical-data-dir", str(lex_dir),
        ]
    )
    _validate_run_args(args_ok)

    # (b) Invalid lexical bounds WITHOUT Dirichlet MUST still be caught (never skipped or misreported).
    args_bad_bounds = parser.parse_args(
        [
            "--data-dir", str(data_dir),
            "--out", str(tmp_path / "out_bad_bounds"),
            "--use-cplm-head",
            "--use-cplm-novel-lexical-mem",
            "--cplm-lexical-data-dir", str(lex_dir),
            "--cplm-lexical-max-tokens", "0",
            "--cplm-lexical-top-k", "0",
            "--cplm-lexical-min-count", "0",
            "--cplm-lexical-disjoint-skip-tokens", "-5",
        ]
    )
    with pytest.raises(ValueError) as exc_bounds:
        _validate_run_args(args_bad_bounds)
    msg_bounds = str(exc_bounds.value)
    assert "--cplm-lexical-data-dir requires --use-cplm-novel-lexical-mem" not in msg_bounds
    assert "--cplm-lexical-max-tokens must be >= 1" in msg_bounds
    assert "--cplm-lexical-top-k must be >= 1" in msg_bounds
    assert "--cplm-lexical-min-count must be >= 1" in msg_bounds
    assert "--cplm-lexical-disjoint-skip-tokens must be >= 0" in msg_bounds

    # (c) --use-cplm-dirichlet-backoff on a fresh model without --use-cplm-novel-lexical-mem MUST raise.
    args_bad_dir = parser.parse_args(
        [
            "--data-dir", str(data_dir),
            "--out", str(tmp_path / "out_bad_dir"),
            "--use-cplm-head",
            "--use-cplm-dirichlet-backoff",
        ]
    )
    with pytest.raises(ValueError, match="--use-cplm-dirichlet-backoff on a fresh model requires --use-cplm-novel-lexical-mem"):
        _validate_run_args(args_bad_dir)

    # (d) --tune cplm-head recognizes --use-cplm-dirichlet-backoff without false "--tune cplm-head requires --use-cplm-head".
    args_tune = parser.parse_args(
        [
            "--data-dir", str(data_dir),
            "--out", str(tmp_path / "out_tune"),
            "--tune", "cplm-head",
            "--use-cplm-dirichlet-backoff",
        ]
    )
    with pytest.raises(ValueError) as exc_tune:
        _validate_run_args(args_tune)
    assert "--tune cplm-head on a fresh model requires --use-cplm-head" not in str(exc_tune.value)


def test_export_gguf_dirichlet_fail_closed_and_wave10_compat(tmp_path: Path) -> None:
    from safetensors.torch import load_file
    from orrery.export_gguf import export_orrery_to_gguf
    from orrery.modeling_orrery import OrreryForCausalLM

    vocab_size = 320
    tok_dir = tmp_path / "tok"
    _write_tiny_tokenizer(tok_dir, vocab_size=vocab_size)

    uni_keys = torch.tensor([20, 30], dtype=torch.int64)
    uni_ids = torch.tensor([[40, 41, 42, 43], [50, 51, vocab_size, vocab_size]], dtype=torch.int32)
    uni_cnts = torch.tensor([[8.0, 4.0, 2.0, 1.0], [5.0, 3.0, 0.0, 0.0]], dtype=torch.float32)
    bi_keys = torch.tensor([(20 << 32) | 30], dtype=torch.int64)
    bi_ids = torch.tensor([[40, 60, vocab_size, vocab_size]], dtype=torch.int32)
    bi_cnts = torch.tensor([[3.0, 2.0, 0.0, 0.0]], dtype=torch.float32)

    # (a) Wave-12 unlocked: cplm_use_dirichlet_backoff=True exports cleanly with (1, 16) gate weight and FP32 Dirichlet scalars.
    cfg_dir = _make_cplm_test_config(vocab_size=vocab_size, dirichlet_backoff=True)
    cfg_dir.logit_softcap = 0.0
    m_dir = OrreryForCausalLM(cfg_dir).float().eval()
    assert m_dir.cplm_head is not None
    m_dir.cplm_head.set_lexical_memory(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts, bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts
    )
    ckpt_dir = tmp_path / "ckpt_dir"
    _make_tiny_3x1_ckpt(m_dir, ckpt_dir, sharded=False)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt_dir / fn)
    out_dir_gguf = tmp_path / "out_dir.gguf"
    export_orrery_to_gguf(
        ckpt_dir,
        out_dir_gguf,
        outtype="f32",
        write_modelfile=False,
        cplm_lex_format="csr_v1",
    )
    dir_sidecar_path = out_dir_gguf.with_suffix(out_dir_gguf.suffix + ".cplm.safetensors")
    assert dir_sidecar_path.is_file()
    dir_sc_sd = load_file(str(dir_sidecar_path))
    assert tuple(dir_sc_sd["cplm_head.novel_lex_gate_proj.weight"].shape) == (1, 16)
    assert dir_sc_sd["cplm_head.raw_dirichlet_tau"].dtype == torch.float32
    assert dir_sc_sd["cplm_head.raw_count_gamma"].dtype == torch.float32
    from safetensors import safe_open

    with safe_open(str(dir_sidecar_path), framework="pt", device="cpu") as sf:
        dir_meta = sf.metadata() or {}
    assert dir_meta.get("orrery_cplm_use_dirichlet_backoff") == "1"

    # (b) cplm_use_dirichlet_backoff=False exports cleanly with (1, 14) gate weight, meta="0", and zero Dirichlet keys.
    cfg_std = _make_cplm_test_config(vocab_size=vocab_size, dirichlet_backoff=False)
    cfg_std.logit_softcap = 0.0
    m_std = OrreryForCausalLM(cfg_std).float().eval()
    assert m_std.cplm_head is not None
    m_std.cplm_head.set_lexical_memory(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts, bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts
    )
    ckpt_std = tmp_path / "ckpt_std"
    _make_tiny_3x1_ckpt(m_std, ckpt_std, sharded=False)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt_std / fn)
    out_gguf = tmp_path / "out_std.gguf"
    export_orrery_to_gguf(
        ckpt_std,
        out_gguf,
        outtype="f32",
        write_modelfile=False,
        cplm_lex_format="csr_v1",
    )
    sidecar_path = out_gguf.with_suffix(out_gguf.suffix + ".cplm.safetensors")
    assert sidecar_path.is_file()
    sc_sd = load_file(str(sidecar_path))
    assert tuple(sc_sd["cplm_head.support_tilt_proj.weight"].shape) == (1, 12)
    assert tuple(sc_sd["cplm_head.novel_lex_gate_proj.weight"].shape) == (1, 14)
    assert "cplm_head.raw_dirichlet_tau" not in sc_sd
    assert "cplm_head.raw_count_gamma" not in sc_sd
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
    assert meta.get("orrery_cplm_use_dirichlet_backoff") == "0"


def test_enable_cplm_head_bf16_keeps_dirichlet_scalars_fp32() -> None:
    from orrery.modeling_orrery import OrreryForCausalLM

    cfg = _make_cplm_test_config(vocab_size=128, dirichlet_backoff=False)
    model = OrreryForCausalLM(cfg).to(dtype=torch.bfloat16)
    assert model.cplm_head is not None
    upgraded = model.enable_cplm_head(use_dirichlet_backoff=True)
    assert upgraded.use_dirichlet_backoff is True
    assert upgraded.support_tilt_proj is not None and upgraded.support_tilt_proj.weight.dtype == torch.float32
    assert upgraded.novel_lex_gate_proj is not None and upgraded.novel_lex_gate_proj.weight.dtype == torch.float32
    assert upgraded.raw_dirichlet_tau is not None and upgraded.raw_dirichlet_tau.dtype == torch.float32
    assert upgraded.raw_count_gamma is not None and upgraded.raw_count_gamma.dtype == torch.float32


def test_train_lm_resume_dirichlet_requires_novel_lexical_mem(tmp_path: Path) -> None:
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.train_lm import main as train_lm_main

    vocab_size = 320
    tok_dir = tmp_path / "tok"
    tok_hashes = _write_tiny_tokenizer(tok_dir, vocab_size=vocab_size)
    _fam_path, _tbin, _vbin, _ldir = _write_verified_dataset(tmp_path / "data", tok_dir, tok_hashes, vocab_size=vocab_size)
    cfg = _make_cplm_test_config(vocab_size=vocab_size, dirichlet_backoff=False)
    cfg.cplm_use_novel_lexical_mem = False
    cfg.cplm_use_support_tilt = False
    m = OrreryForCausalLM(cfg).float()
    ckpt = tmp_path / "resume_ckpt"
    _make_tiny_3x1_ckpt(m, ckpt, sharded=False)
    cfg_json_path = ckpt / "config.json"
    cfg_raw = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    cfg_raw["tokenizer_sha256"] = tok_hashes["tokenizer_sha256"]
    cfg_raw["tokenizer_sidecars_sha256"] = tok_hashes["tokenizer_sidecars_sha256"]
    cfg_json_path.write_text(json.dumps(cfg_raw, indent=2) + "\n", encoding="utf-8")

    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(tok_dir / fn, ckpt / fn)

    with pytest.raises(ValueError, match="--use-cplm-dirichlet-backoff on --resume requires"):
        train_lm_main(
            [
                "--device", "cpu",
                "--resume", str(ckpt),
                "--data-families", str(_fam_path),
                "--tokenizer-dir", str(tok_dir),
                "--out", str(tmp_path / "out_res"),
                "--total-tokens", "64",
                "--seq-len", "32",
                "--batch-size", "1",
                "--grad-accum", "1",
                "--use-cplm-dirichlet-backoff",
            ]
        )


@pytest.mark.skipif(not MERGE_PS1.is_file(), reason="Requires external merge_and_calibrate_3x1.ps1 script")
def test_merge_dryrun_handles_apostrophe_in_paths(tmp_path: Path) -> None:
    from orrery.modeling_orrery import OrreryForCausalLM

    odd_root = tmp_path / "O'Brien_dir"
    odd_root.mkdir(parents=True, exist_ok=True)
    tok_dir = odd_root / "tok'1"
    tok_hashes = _write_tiny_tokenizer(tok_dir, vocab_size=320)
    fam_path, _, _, _ = _write_verified_dataset(odd_root / "data'1", tok_dir, tok_hashes, vocab_size=320)
    cfg = _make_cplm_test_config(vocab_size=320, dirichlet_backoff=False)
    base_dir = odd_root / "base'ckpt"
    _make_tiny_3x1_ckpt(OrreryForCausalLM(cfg).float(), base_dir, sharded=False)
    receipts = odd_root / "receipts'out"

    proc = subprocess.run(
        [
            "powershell", "-NoProfile", "-File", str(MERGE_PS1),
            "-DryRun", "-AttachCplmLexSidecar",
            "-RepoRoot", str(REPO_ROOT),
            "-BaseDir", str(base_dir),
            "-CalibFamilies", str(fam_path),
            "-TokenizerDir", str(tok_dir),
            "-ReceiptsDir", str(receipts),
            "-PythonExe", sys.executable,
        ],
        capture_output=True,
        text=True,
        env=_ps_env(),
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    dry_rec = json.loads((receipts / "dryrun_merge_and_calibrate_3x1.json").read_text(encoding="utf-8"))
    assert dry_rec["passed"] is True
    assert dry_rec["attach_cplm_lex_sidecar"] is True
    assert dry_rec["cplm_lex_dryrun_passed"] is True
    assert "O'Brien_dir" in dry_rec["cplm_lex_dryrun_target_ckpt"]


