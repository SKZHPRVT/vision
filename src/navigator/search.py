import numpy as np
import torch
from src.utils.metrics import compute_metrics
from src.navigator.diagnostics import measure_xyz
from src.utils.logger import get_logger

log = get_logger("search")


@torch.no_grad()
def evaluate(model, loader, device, num_classes, metric="accuracy", temperature=1.0):
    model.eval()
    preds, trues, probas = [], [], []
    for x, y in loader:
        x = x.to(device)
        proba = torch.softmax(model(x) / temperature, -1)
        preds.append(proba.argmax(-1).cpu().numpy())
        trues.append(y.numpy())
        probas.append(proba.cpu().numpy())
    return compute_metrics(np.concatenate(trues), np.concatenate(preds),
                           np.concatenate(probas), num_classes, metric)


def find_reference(model, golden_loader, device, num_classes,
                   metric="accuracy", temperature=1.0):
    from src.navigator.reference import ReferenceFrame
    xyz = measure_xyz(model, golden_loader, device, temperature)
    metrics = evaluate(model, golden_loader, device, num_classes, metric, temperature)
    ref = ReferenceFrame(X=xyz["X"], Y=xyz["Y"], Z=xyz["Z"])
    log.info(f"    Golden metrics: acc={metrics['accuracy']:.4f}")
    return ref, metrics
