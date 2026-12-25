import numpy as np
import torch
import torch.nn.functional as F

def shannon_entropy(p: np.ndarray) -> float:
    p = p.flatten().astype(np.float64)
    p = p / (p.sum() + 1e-12)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def image_entropy(img_bgr: np.ndarray) -> float:
    gray = img_bgr.mean(axis=2).astype(np.uint8)
    hist = np.bincount(gray.flatten(), minlength=256).astype(np.float64)
    return shannon_entropy(hist)

def feature_entropy(feats: torch.Tensor) -> float:
    """Энтропия распределения активаций признаков. Меньше = структура, больше = хаос."""
    f = feats.detach().float()
    f = f - f.min()
    f = f / (f.max() + 1e-12)
    p = F.softmax(f.view(f.size(0), -1), dim=-1)
    ent = -(p * (p + 1e-12).log()).sum(dim=-1).mean()
    return float(ent.item())

def y_axis_score(feats: torch.Tensor, max_entropy: float = 10.0) -> float:
    """Нормализуем энтропию в [0,1], где 1 = структура."""
    e = feature_entropy(feats)
    return float(max(0.0, min(1.0, 1.0 - e / max_entropy)))
