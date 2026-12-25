import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from tqdm import tqdm

from src.utils.io import load_yaml
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.utils.metrics import compute_metrics
from src.data.loader import build_loaders
from src.models import Vision42Model

log = get_logger("train")

def main(cfg_path="configs/default.yaml"):
    cfg = load_yaml(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"
    log.info(f"Device: {device}")

    train_loader, val_loader, classes = build_loaders(cfg)
    log.info(f"Classes: {classes}")

    model = Vision42Model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])

    best = 0.0
    patience = 0
    ckpt_dir = Path(cfg["logging"]["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        sched.step()

        # val
        model.eval()
        import numpy as np
        preds, trues, probas = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                logits = model(x)
                proba = torch.softmax(logits, -1)
                preds.append(proba.argmax(-1).cpu().numpy())
                trues.append(y.numpy())
                probas.append(proba.cpu().numpy())
        m = compute_metrics(np.concatenate(trues), np.concatenate(preds),
                            np.concatenate(probas), cfg["data"]["num_classes"],
                            cfg["navigator"]["metric"])
        log.info(f"Epoch {epoch} | acc={m['accuracy']:.4f} f1={m['f1_macro']:.4f} top3={m['top3']:.4f}")

        if m["main"] > best:
            best = m["main"]
            patience = 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "classes": classes},
                       ckpt_dir / "best.pt")
            log.info(f"  ✔ Saved best = {best:.4f}")
        else:
            patience += 1
            if patience >= cfg["train"]["early_stop_patience"]:
                log.info("Early stop.")
                break

    log.info(f"Done. Best = {best:.4f}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    main(args.config)
