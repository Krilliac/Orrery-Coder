"""Synthetic, offline CPU tests against the installed Orrery implementation."""
import io
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True

import pytest
import safetensors.torch as st
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.upcycle import upcycle_1b_to_2b_depth as depth
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryCache, OrreryForCausalLM


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def work(tmp_path: Path):
    with depth._staging_directory(tmp_path) as folder:
        yield folder


def tiny(layers=3, mode="scalar", **options):
    torch.random.default_generator.manual_seed(31415)
    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=71, hidden_size=32, intermediate_size=64, num_trunk_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        attn_value_residual=mode != "off", attn_value_residual_per_head=mode == "head",
        attn_value_residual_dynamic=mode == "dynamic", **options,
    )
    model = OrreryForCausalLM(cfg).eval()
    # Non-default, distinct mixtures expose resets to constructor defaults.
    with torch.no_grad():
        for i, block in enumerate(model.model.trunk):
            mixer = block.mixer
            if mixer.value_lam is not None:
                mixer.value_lam.copy_(torch.linspace(0.14, 0.71, mixer.value_lam.numel()) + i / 100)
            if mixer.vres_gate_proj is not None:
                mixer.vres_gate_proj.weight.normal_(std=0.07)
                mixer.vres_gate_proj.bias.fill_(i / 10)
                mixer.vres_gate_norm.weight.fill_(0.8)
    return model


def strict_model(cfg, state):
    model = OrreryForCausalLM(cfg)
    model.load_state_dict(state, strict=True)
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert (model.lm_head.weight is model.model.embed_tokens.weight) == cfg.tie_word_embeddings
    return model.eval()


def grow(model, target):
    return strict_model(*depth.upcycle_state_dict(model.config, model.state_dict(), target))


TOKENS = torch.tensor([[1, 3, 6, 4, 5, 2, 1, 8, 9], [1, 18, 19, 20, 4, 5, 68, 70, 2]])


@torch.no_grad()
def compare_logits(before, after, label):
    a = before(TOKENS, use_cache=False).logits
    b = after(TOKENS, use_cache=False).logits
    assert a.shape == b.shape == (*TOKENS.shape, before.config.vocab_size)
    assert torch.isfinite(a).all() and a.std() > 0
    diff = (a - b).abs().max().item()
    print(f"{label} max_abs_diff={diff:.9g}")
    assert diff < 1e-5


@pytest.mark.parametrize("layers,target,mode", [
    (20, 28, "scalar"), (20, 32, "head"), (20, 43, "scalar"),
    (4, 7, "off"), (3, 8, "dynamic"), (1, 3, "head"), (1, 2, "dynamic"),
])
def test_forward_identity_and_layer_placement(layers, target, mode):
    original = tiny(layers, mode, tie_word_embeddings=mode != "off")
    snapshot = {k: v.clone() for k, v in original.state_dict().items()}
    after = grow(original, target)
    cfg = after.config
    assert cfg.num_trunk_layers == cfg.num_hidden_layers == cfg.effective_depth() == target
    assert cfg.trunk_layer_types == ["gqa"] * target
    assert original.config.num_hidden_layers == layers
    assert cfg.hidden_size == original.config.hidden_size and cfg.head_dim == original.config.head_dim
    assert len(after.model.trunk) == target
    current = original.state_dict()
    assert all(torch.equal(current[k], v) for k, v in snapshot.items())

    retained = {i * target // layers: i for i in range(layers)}
    assert 0 in retained
    identities = []

    def check_block(module, args, output):
        assert torch.equal(args[0], output[0])
        identities.append(module)

    for j, block in enumerate(after.model.trunk):
        if j in retained:
            donor = original.model.trunk[retained[j]].state_dict()
            for key, param in block.state_dict().items():
                assert torch.equal(param, donor[key])
            continue
        donor = after.model.trunk[max(idx for idx in retained if idx < j)]
        assert torch.equal(block.mixer.q_proj.weight, donor.mixer.q_proj.weight)
        assert block.mixer.q_proj.weight.data_ptr() != donor.mixer.q_proj.weight.data_ptr()
        assert torch.equal(block.ffn.ffn.up_proj.weight, donor.ffn.ffn.up_proj.weight)
        assert torch.count_nonzero(block.mixer.o_proj.weight) == 0
        assert torch.count_nonzero(block.ffn.ffn.down_proj.weight) == 0
        if mode in ("scalar", "head"):
            assert block.mixer.value_lam.shape == ((2,) if mode == "head" else (1,))
            assert (block.mixer.value_lam == 1).all()
        elif mode == "dynamic":
            assert (block.mixer.vres_gate_norm.weight == 1).all()
            assert (block.mixer.vres_gate_proj.weight == 0).all()
            assert (block.mixer.vres_gate_proj.bias == 0).all()
        else:
            assert block.mixer.vres_role is None and block.mixer.value_lam is None
        block.register_forward_hook(check_block)
    compare_logits(original, after, f"{layers}->{target} {mode}")
    assert len(identities) == target - layers


@torch.no_grad()
def test_cached_decode_and_padding():
    before = tiny(4, "head", attn_output_gate="headwise", embed_norm=True, mlp_act="relu2")
    after = grow(before, 7)
    mask = torch.ones_like(TOKENS)
    mask[1, -3:] = 0
    a = before(TOKENS, attention_mask=mask).logits
    b = after(TOKENS, attention_mask=mask).logits
    assert (a - b).abs().max().item() < 1e-5
    caches = [OrreryCache(), OrreryCache()]
    for chunk in (TOKENS[:, :-2], TOKENS[:, -2:-1], TOKENS[:, -1:]):
        a, b = [m(chunk, past_key_values=cache, use_cache=True).logits
                for m, cache in zip((before, after), caches)]
        assert (a - b).abs().max().item() < 1e-5
    assert all(cache.get_seq_length() == TOKENS.shape[1] for cache in caches)


def test_zero_outputs_can_learn_on_first_backward():
    after = grow(tiny(), 6).train()
    after(TOKENS, use_cache=False).logits.square().mean().backward()
    for block in after.model.trunk[1::2]:
        for proj in (block.mixer.o_proj, block.ffn.ffn.down_proj):
            grad = proj.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0


def test_eval_disables_configured_dropout():
    model = tiny(resid_dropout=0.3, embed_dropout=0.1)
    after = grow(model, 5)
    assert after.config.resid_dropout == 0.3 and after.config.embed_dropout == 0.1
    compare_logits(model, after, "dropout in eval")


def save_hf(model, folder, sharded=False):
    folder.mkdir()
    model.config.to_json_file(folder / "config.json")
    weights = model.state_dict()
    if model.config.tie_word_embeddings:
        del weights["lm_head.weight"]
    if not sharded:
        (folder / "model.safetensors").write_bytes(st.save(weights))
        return
    mapping = {}
    for i in range(2):
        filename = f"part-{i}.safetensors"
        chunk = dict(list(weights.items())[i::2])
        (folder / filename).write_bytes(st.save(chunk))
        mapping.update(dict.fromkeys(chunk, filename))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}), "utf8")


def reload_output(folder):
    # Independent decoder. Never call from_pretrained, load_file or safe_open.
    cfg = OrreryConfig.from_dict(json.loads((folder / "config.json").read_bytes()))
    state = {}
    files = sorted(folder.glob("*.safetensors"))
    mapping = {}
    for file in files:
        chunk = st.load(file.read_bytes())
        assert state.keys().isdisjoint(chunk)
        state.update(chunk)
        mapping.update(dict.fromkeys(chunk, file.name))
    if len(files) > 1:
        index = json.loads((folder / "model.safetensors.index.json").read_bytes())
        assert index["weight_map"] == mapping
        assert index["metadata"]["total_size"] == sum(t.nbytes for t in state.values())
    else:
        assert files[0].name == "model.safetensors"
    if cfg.tie_word_embeddings:
        assert "lm_head.weight" not in state
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return strict_model(cfg, state)


@pytest.mark.parametrize("source", ["single", "indexed", "trainer"])
def test_checkpoint_round_trip(work, source, monkeypatch):
    model = tiny(5, "dynamic", tie_word_embeddings=source != "indexed")
    src, dst = work / "source", work / "expanded"
    if source == "trainer":
        src = src.with_suffix(".pt")
        config = dict(model.config.to_dict(), __recorded__=True)
        model.fuse_projections()
        weights = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
        assert any("qkv_proj" in k for k in weights)
        buffer = io.BytesIO()
        torch.save({"model_state_dict": weights, "optimizer_state_dict": {"unused": torch.ones(9)},
                    "extra": {"run_config": {"model_config": config},
                              "document_start": {"id": 1, "kind": "bos"}}}, buffer)
        src.write_bytes(buffer.getvalue())
    else:
        save_hf(model, src, sharded=source == "indexed")

    def forbidden(*args, **kwargs):
        pytest.fail("A file-backed loader was called")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch, "from_file", forbidden)
    monkeypatch.setattr(st, "load_file", forbidden)
    monkeypatch.setattr(st, "safe_open", forbidden)
    with depth.ScopedNoMmapGuard():
        if source == "single":
            depth.main(["--src", str(src), "--dst", str(dst), "--target-layers", "8"])
        else:
            depth.convert_checkpoint(src, dst, 8, shard_bytes=24 << 10)
            assert (dst / "model.safetensors.index.json").is_file()
        restored = reload_output(dst)
    report = json.loads((dst / "depth_expansion.json").read_bytes())
    assert report["original_to_target"] == [0, 1, 3, 4, 6]
    assert report["inserted_layers"] == [2, 5, 7]
    if source == "trainer":
        assert restored.config.document_start == {"id": 1, "kind": "bos"}
        compare_logits(model, restored, "trainer fused forward")
        model.unfuse_projections()
    compare_logits(model, restored, source)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mixed_storage_dtypes(work, dtype):
    model = tiny().to(dtype=dtype)
    for block in model.model.trunk[1:]:
        block.mixer.value_lam.data = block.mixer.value_lam.data.float()
    src, dst = work / "source", work / "expanded"
    save_hf(model, src)
    depth.convert_checkpoint(src, dst, 6)
    weights = st.load((dst / "model.safetensors").read_bytes())
    for j in range(6):
        assert weights[f"model.trunk.{j}.mixer.q_proj.weight"].dtype == dtype
        if j:
            assert weights[f"model.trunk.{j}.mixer.value_lam"].dtype == torch.float32


@pytest.mark.parametrize("target", [2, 3, True, 4.5])
def test_reject_invalid_target(target):
    with pytest.raises(ValueError, match="target_layers"):
        depth.layer_plan(3, target)


@pytest.mark.parametrize("options", [
    {"num_experts": 2}, {"num_recursions": 2},
    {"trunk_layer_types": ["gqa", "deltanet", "gqa"]},
    {"unet_skips": True}, {"value_embeds": 1},
])
def test_reject_incompatible_architecture(options):
    cfg = OrreryConfig.minimal_pretrain_core(num_trunk_layers=3, **options)
    with pytest.raises(ValueError, match="dense GQA|Unsupported"):
        depth.expanded_config(cfg, 4)


@pytest.mark.parametrize("fault", ["missing", "shape", "nonfinite", "untied", "extra"])
def test_refuse_broken_source(fault):
    model = tiny()
    state = model.state_dict()
    key = "model.trunk.1.mixer.o_proj.weight"
    if fault == "missing":
        del state[key]
    elif fault == "shape":
        state[key] = state[key][:1]
    elif fault == "nonfinite":
        state[key][0, 0] = float("nan")
    elif fault == "untied":
        state["lm_head.weight"] = state["lm_head.weight"] + 1
    else:
        state["model.trunk.4.x"] = torch.ones(1)
    with pytest.raises(ValueError, match="source|Tied LM"):
        depth.upcycle_state_dict(model.config, state, 5)


def test_no_overwrite_or_partial_export(work):
    src, dst = work / "source", work / "target"
    save_hf(tiny(), src)
    for bad in (src, src / "nested", work):
        with pytest.raises(ValueError, match="fresh destination"):
            depth.convert_checkpoint(src, bad, 5)
    weights = src / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1])
    with pytest.raises(ValueError, match="offsets"):
        depth.convert_checkpoint(src, dst, 5, shard_bytes=1024)
    assert list(work.iterdir()) == [src]


def test_refuse_shard_escape(work):
    src = work / "source"
    save_hf(tiny(), src, sharded=True)
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"key": "../bad.safetensors"}}), "utf8")
    with pytest.raises(ValueError, match="plain local"):
        depth.convert_checkpoint(src, work / "out", 4)


def test_parameter_counts_for_1b_geometry_meta_only():
    base = OrreryConfig.minimal_pretrain_core(
        vocab_size=32768, hidden_size=2048, intermediate_size=5632,
        num_attention_heads=16, num_key_value_heads=4, num_trunk_layers=20,
        max_position_embeddings=32768, attn_value_residual=True,
    )
    for n, expected in [(20, 968973331), (28, 1329718299), (32, 1510090783), (43, 2006115114)]:
        cfg = base if n == 20 else depth.expanded_config(base, n)
        with torch.device("meta"):
            model = OrreryForCausalLM(cfg)
        assert all(p.is_meta for p in model.parameters())
        assert sum(p.numel() for p in model.parameters()) == expected
