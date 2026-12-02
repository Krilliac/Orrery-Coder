import pytest
import torch
from transformers import PreTrainedTokenizerFast
from orrery.grow_dense_core import expand, query_channels
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.tests.test_posttrain_code import fixture_model


def test_group_aware_width_and_identity_depth(tmp_path):
    torch.set_num_threads(1)
    source, _ = fixture_model(tmp_path)
    dense = OrreryForCausalLM.from_pretrained(source, local_files_only=True)
    with torch.no_grad():
        dense.model.loop_cond.gamma.uniform_(-0.02, 0.02)
        dense.model.loop_cond.beta.uniform_(-0.02, 0.02)
    dense.save_pretrained(source)
    dst = tmp_path / "wider"
    receipt = expand(source, dst, width=48, intermediate=96, layers=3, shard_bytes=8000)
    grown = OrreryForCausalLM.from_pretrained(dst, local_files_only=True)
    assert receipt["grown_params"]["total_params"] > receipt["source_params"]["total_params"]
    assert grown.get_input_embeddings().weight is grown.get_output_embeddings().weight
    assert query_channels(dense.config, grown.config).tolist() == list(range(16)) + list(range(24, 40))
    assert (
        PreTrainedTokenizerFast.from_pretrained(dst).get_vocab()
        == PreTrainedTokenizerFast.from_pretrained(source).get_vocab()
    )
    dense.eval()
    grown.eval()
    for model in (dense, grown):
        set_attention_backend(model, "math")
    ids = torch.tensor([[8, 3, 14, 22], [17, 27, 25, 19]])
    with torch.no_grad():
        y = dense(ids, use_cache=False).logits
        z = grown(ids, use_cache=False).logits
        torch.testing.assert_close(y, z, atol=3e-6, rtol=2e-5)
        assert torch.equal(y.argmax(-1), z.argmax(-1))
    grown.train()
    loss = grown(ids, labels=ids, use_cache=False).loss
    loss.backward()
    assert grown.model.trunk[1].mixer.o_proj.weight.grad.abs().sum() > 0
    assert grown.model.trunk[0].ffn.ffn.down_proj.weight.grad[:, 64:].abs().sum() > 0
    assert grown.model.embed_tokens.weight.grad[:, 32:].abs().sum() > 0


def test_bad_group_or_shrink_refused_before_write(tmp_path):
    source, _ = fixture_model(tmp_path)
    for dims in [(40, 96, 2), (24, 64, 2), (48, 40, 2)]:
        dst = tmp_path / ("x" + str(dims[0]))
        with pytest.raises(ValueError):
            expand(source, dst, width=dims[0], intermediate=dims[1], layers=dims[2])
        assert not dst.exists()


def test_transfer_emits_fp32_when_caller_uses_other_default(tmp_path):
    source, _ = fixture_model(tmp_path)
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        dst = tmp_path / "fp32-export"
        expand(source, dst, width=48, intermediate=72, layers=1)
    finally:
        torch.set_default_dtype(prev)
    grown = OrreryForCausalLM.from_pretrained(dst, local_files_only=True)
    assert {p.dtype for p in grown.parameters()} == {torch.float32}
