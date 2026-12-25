import torch
import torch.nn.functional as F

@torch.no_grad()
def predict(model, x, temperature=1.0, tta=False):
    model.eval()
    if tta:
        logits = sum(model(torch.flip(x, dims=[3])) for _ in [0]) / 2 + model(x) / 2
    else:
        logits = model(x)
    probs = F.softmax(logits / temperature, dim=-1)
    conf, pred = probs.max(dim=-1)
    return pred, conf, probs

def z_axis_score(conf: torch.Tensor, correct: torch.Tensor) -> float:
    """0 = абсурд, 1 = семантика."""
    reward = conf * correct.float()
    return float(reward.mean().item())
