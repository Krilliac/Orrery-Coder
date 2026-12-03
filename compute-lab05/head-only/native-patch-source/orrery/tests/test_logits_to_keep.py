import pytest
import torch
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM

def model(chunked=False):
    torch.manual_seed(191)
    torch.set_num_threads(1)
    return OrreryForCausalLM(OrreryConfig(vocab_size=48,hidden_size=32,intermediate_size=64,
        num_trunk_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,
        use_engram=False,num_experts=1,mtp_steps=0,use_chunked_ce=chunked,chunked_ce_size=4,
        bos_token_id=1,eos_token_id=2,pad_token_id=0)).eval()

@pytest.mark.parametrize('positions',[1,3,0,torch.tensor([0,2,4]),torch.tensor([-1])])
def test_inference_projection_and_shape(positions):
    m=model();ids=torch.tensor([[1,3,4,5,6],[1,7,8,9,10]])
    with torch.inference_mode():
        full=m(ids,use_cache=False).logits
        partial=m(ids,use_cache=False,logits_to_keep=positions).logits
    selected=slice(-positions,None)if isinstance(positions,int)else positions
    torch.testing.assert_close(partial,full[:,selected],atol=1e-6,rtol=1e-6)

@pytest.mark.parametrize('chunked',[False,True])
@pytest.mark.parametrize('positions',[1,torch.tensor([0,3])])
def test_labels_keep_full_loss_and_gradients(chunked,positions):
    m=model(chunked);ids=torch.tensor([[1,3,4,5,6]])
    a=m(ids,labels=ids,use_cache=False)
    a.loss.backward();grad=m.lm_head.weight.grad.clone();m.zero_grad(set_to_none=True)
    b=m(ids,labels=ids,use_cache=False,logits_to_keep=positions)
    b.loss.backward()
    torch.testing.assert_close(a.loss,b.loss,atol=0,rtol=0)
    torch.testing.assert_close(m.lm_head.weight.grad,grad,atol=0,rtol=0)
    if a.logits is None:assert b.logits is None
    else:torch.testing.assert_close(a.logits,b.logits,atol=0,rtol=0)

@pytest.mark.parametrize('use_cache',[False,True])
def test_greedy_generate_and_head_width(use_cache):
    m=model();ids=torch.tensor([[1,7,8,9]])
    with torch.inference_mode():
        default=m.generate(ids,max_new_tokens=5,do_sample=False,use_cache=use_cache,eos_token_id=None)
        a=m.generate(ids,max_new_tokens=5,do_sample=False,use_cache=use_cache,logits_to_keep=0,eos_token_id=None)
        widths=[]
        hook=m.lm_head.register_forward_pre_hook(lambda mod,args:widths.append(args[0].shape[1]))
        b=m.generate(ids,max_new_tokens=5,do_sample=False,use_cache=use_cache,logits_to_keep=1,eos_token_id=None)
        hook.remove()
    assert torch.equal(a,b) and torch.equal(default,a)
    assert len(widths)==5 and set(widths)=={1}

def test_cached_multi_token_decode_preserves_cache():
    m=model();ids=torch.tensor([[1,3,4,5,6,7]])
    with torch.inference_mode():
        one=m(ids[:,:4],use_cache=True,logits_to_keep=1)
        out=m(ids[:,4:],attention_mask=torch.ones_like(ids),past_key_values=one.past_key_values,use_cache=True,logits_to_keep=2)
        full=m(ids,use_cache=False).logits
    torch.testing.assert_close(out.logits,full[:,-2:],atol=1e-5,rtol=1e-5)

@pytest.mark.parametrize('bad',[-1,True,1.5,torch.tensor([[1]]),torch.tensor([1.])])
def test_invalid_selection_rejected(bad):
    with pytest.raises(ValueError,match='logits_to_keep'):
        model()(torch.tensor([[1,3]]),logits_to_keep=bad)
