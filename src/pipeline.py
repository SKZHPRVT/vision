import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from src.utils.io import load_yaml
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.utils.metrics import compute_metrics
from src.utils.autodata import prepare_data
from src.utils.report import write_report
from src.data.loader import build_loaders
from src.models import Vision42Model
from src.physics.sensor_pipeline import SensorPipeline
from src.navigator.reference import ReferenceFrame
from src.navigator.search import find_reference
from src.navigator.diagnostics import measure_xyz
from src.navigator.autotune import autotune

log = get_logger("pipeline")


def step_data(cfg, cfg_path):
    log.info("▐ ШАГ 1/5: подготовка данных")
    info = prepare_data(
        root=cfg["data"]["root"],
        val_split=cfg["data"]["val_split"],
        seed=cfg["project"]["seed"],
    )
    cfg["data"]["num_classes"] = info["num_classes"]
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    log.info(f"  Классы ({info['num_classes']}): {info['classes']}")
    return info


def step_train(cfg, device):
    log.info("▐ ШАГ 2/5: обучение")
    sensor = SensorPipeline(
        x_value=cfg["physics"]["exposure"],
        y_value=cfg["math_layer"]["blur"],
    )
    train_loader, val_loader, classes = build_loaders(cfg, sensor=sensor, split="train")
    model = Vision42Model(cfg).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["train"]["label_smoothing"])

    ckpt_dir = Path(cfg["logging"]["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best, best_metrics, patience = 0.0, {}, 0

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"  эпоха {epoch}/{cfg['train']['epochs']}",
                    leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()

        model.eval()
        preds, trues, probas = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                proba = torch.softmax(model(x), -1)
                preds.append(proba.argmax(-1).cpu().numpy())
                trues.append(y.numpy())
                probas.append(proba.cpu().numpy())
        m = compute_metrics(np.concatenate(trues), np.concatenate(preds),
                            np.concatenate(probas),
                            cfg["data"]["num_classes"], cfg["navigator"]["metric"])
        log.info(f"    эпоха {epoch:02d} | acc={m['accuracy']:.4f} "
                 f"f1={m['f1_macro']:.4f} top3={m.get('top3', 0):.4f}")

        if m["main"] > best:
            best, best_metrics, patience = m["main"], m, 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "classes": classes},
                       ckpt_dir / "best.pt")
        else:
            patience += 1
            if patience >= cfg["train"]["early_stop_patience"]:
                log.info("    ранняя остановка")
                break

    ckpt = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    log.info(f"  Лучшая метрика: {best:.4f}")
    return model, best_metrics


def step_reference(cfg, model, device):
    log.info("▐ ШАГ 3/5: поиск эталона (0,0,0) на golden")
    sensor = SensorPipeline(
        x_value=cfg["physics"]["exposure"],
        y_value=cfg["math_layer"]["blur"],
    )
    golden_loader, _ = build_loaders(cfg, sensor=sensor, split="golden")
    ref, metrics = find_reference(
        model, golden_loader, device,
        cfg["data"]["num_classes"], cfg["navigator"]["metric"],
        cfg["cognition"]["temperature"],
    )
    ref.save(Path(cfg["logging"]["ckpt_dir"]) / "reference.json")
    log.info(f"  Эталон: {ref}")
    return ref


def step_autotune(cfg, model, device, cfg_path):
    log.info("▐ ШАГ 4/5: автотюн бинаров (X, Y, Z) → (0,0,0)")
    knobs, final_cfg, history, _ = autotune(
        model=model, cfg=cfg, device=device,
        max_iters=cfg["navigator"].get("autotune_iters", 25),
        step=cfg["navigator"].get("autotune_step", 0.06),
        tol=cfg["navigator"].get("autotune_tol", 0.05),
        patience=cfg["navigator"].get("autotune_patience", 4),
        cfg_path=cfg_path,
        ckpt_dir=cfg["logging"]["ckpt_dir"],
    )
    return knobs, final_cfg, history


def step_diagnose(cfg, model, device, ref):
    log.info("▐ ШАГ 5/5: диагностика test")
    sensor = SensorPipeline(
        x_value=cfg["physics"]["exposure"],
        y_value=cfg["math_layer"]["blur"],
    )
    test_loader, _ = build_loaders(cfg, sensor=sensor, split="test")
    xyz = measure_xyz(model, test_loader, device, cfg["cognition"]["temperature"])
    delta = ref.delta(xyz)
    log.info(f"  Test XYZ: { {k: round(v,3) for k,v in xyz.items()} }")
    log.info(f"  Delta:    { {k: round(v,3) for k,v in delta.items()} }")
    for axis, d in delta.items():
        if d < -0.1:
            log.warning(f"    {axis}↓ система ниже эталона на {abs(d):.3f}")
        elif d > 0.1:
            log.info(f"    {axis}↑ система выше эталона на {d:.3f}")
    return xyz, delta


def run_all(cfg_path="configs/default.yaml"):
    t0 = time.time()
    cfg = load_yaml(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"

    log.info("=" * 60)
    log.info("VISION — полный прогон")
    log.info(f"Device: {device}")
    log.info("=" * 60)

    data_info = step_data(cfg, cfg_path)
    model, train_metrics = step_train(cfg, device)
    ref = step_reference(cfg, model, device)
    knobs, final_cfg, history = step_autotune(cfg, model, device, cfg_path)

    cfg = load_yaml(cfg_path)
    xyz, delta = step_diagnose(cfg, model, device, ref)

    write_report(
        Path(cfg["logging"]["log_dir"]) / "final_report.json",
        data_info=data_info,
        train_metrics=train_metrics,
        reference=ref,
        autotune_history=history,
        test_xyz=xyz,
        test_delta=delta,
        knobs={k: getattr(knobs, k).value for k in ["X", "Y", "Z"]},
        cfg_path=cfg_path,
    )

    elapsed = time.time() - t0
    log.info("=" * 60)
    log.info(f"ГОТОВО за {elapsed:.1f}с")
    log.info(f"Отчёт: {cfg['logging']['log_dir']}/final_report.txt")
    log.info("=" * 60)
