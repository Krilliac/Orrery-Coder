import copy
import torch

from orrery import OrreryConfig, OrreryForCausalLM
from orrery.posttrain_code import collate_examples, group_update_examples


def test_physical_chunks_preserve_dense_update_with_padding():
    torch.manual_seed(439)
    a=OrreryForCausalLM(OrreryConfig(vocab_size=96,hidden_size=32,intermediate_size=64,
        num_trunk_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
        use_chunked_ce=False)).train()
    b=copy.deepcopy(a)
    rows=[{"input_ids":torch.randint(3,96,(n,)).tolist(),"target_tokens":n-4,"answer_start":4} for n in (19,27,42,12,55)]
    direct=[rows[:3],rows[3:]]
    grouped=group_update_examples(direct,2)
    assert sorted(id(x) for chunk in grouped for x in chunk)==sorted(map(id,rows))
    assert all(len(chunk)<=2 for chunk in grouped)
    total=sum(x["target_tokens"] for x in rows)
    def backward(model,chunks,quantum):
        loss_sum=0
        for chunk in chunks:
            data=collate_examples(chunk,0,torch.device("cpu"),True,quantum)
            assert "attention_mask" not in data and data["input_ids"].shape[1]%quantum==0
            loss=model(**data,use_cache=False,return_pure_ce=True).loss
            value=loss*sum(x["target_tokens"] for x in chunk)/total
            value.backward();loss_sum+=value.detach().item()
        return loss_sum
    assert abs(backward(a,direct,8)-backward(b,grouped,32))<2e-6
    for x,y in zip(a.parameters(),b.parameters(),strict=True):
        if x.grad is not None:
            torch.testing.assert_close(x.grad,y.grad,rtol=2e-4,atol=2e-6)
