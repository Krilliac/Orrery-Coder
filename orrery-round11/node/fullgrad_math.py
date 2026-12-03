import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def _head_logprob(hidden, weight, targets, softcap):
    logits = F.linear(hidden, weight)
    if softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    return -F.cross_entropy(logits.float(), targets, reduction="sum")


def sequence_logprobs(model, batch, chunk_size=128):
    """Sum shifted assistant-token log probabilities without prompt or padding targets."""
    hidden = model.model(
        input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"),
        use_cache=False, return_dict=True,
    ).last_hidden_state
    targets = batch["labels"][:, 1:]
    hidden = hidden[:, :-1]
    softcap = float(getattr(model.config, "logit_softcap", 0.0))
    scores = []
    for i in range(hidden.shape[0]):
        keep = targets[i] != -100
        states, labels = hidden[i][keep], targets[i][keep]
        if not states.shape[0]:
            raise ValueError("Every preference answer needs at least one supervised token")
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, states.shape[0], chunk_size):
            x, y = states[start:start + chunk_size], labels[start:start + chunk_size]
            if torch.is_grad_enabled() and (x.requires_grad or model.lm_head.weight.requires_grad):
                value = checkpoint(_head_logprob, x, model.lm_head.weight, y, softcap, use_reentrant=False)
            else:
                value = _head_logprob(x, model.lm_head.weight, y, softcap)
            total = total + value
        scores.append(total)
    return torch.stack(scores)
