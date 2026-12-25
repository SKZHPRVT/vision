import torch
import torch.nn.functional as F

def extract_features(model, x: torch.Tensor) -> torch.Tensor:
    _, f = model(x, return_features=True)
    return f

def normalize_features(f: torch.Tensor) -> torch.Tensor:
    return F.normalize(f, p=2, dim=-1)
