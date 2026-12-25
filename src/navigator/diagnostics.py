import numpy as np
import torch
from src.physics.quality import x_axis_score
from src.math_layer.entropy import y_axis_score
from src.cognition.semantics import z_axis_score, predict


@torch.no_grad()
def measure_xyz(model, loader, device="cuda", temperature=1.0):
    """
    Меряет X, Y, Z на loader-е.
    ВАЖНО: loader уже применяет sensor, поэтому X-скор считается
    по УЖЕ ОБРАБОТАННЫМ картинкам — это и позволяет autotune-у двигать X.
    """
    model.eval()
    Xs, Ys, Zs = [], [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred, conf, _ = predict(model, x, temperature=temperature)
        correct = (pred == y)

        # X: физика — уже с учётом sensor-трансформа
        for i in range(x.size(0)):
            img = x[i].detach().cpu().numpy().transpose(1, 2, 0)
            # денормализация imagenet
            img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            img = (img * 255).clip(0, 255).astype(np.uint8)
            Xs.append(x_axis_score(img))

        # Y: математика — энтропия признаков
        _, feats = model(x, return_features=True)
        Ys.append(y_axis_score(feats))

        # Z: когниция
        Zs.append(z_axis_score(conf, correct))

    return {
        "X": float(np.mean(Xs)),
        "Y": float(np.mean(Ys)),
        "Z": float(np.mean(Zs)),
    }
