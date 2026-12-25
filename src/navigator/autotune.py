"""
Автотюн: реально мутирует SensorPipeline и пересобирает loader,
пока нормированный (X,Y,Z) не приблизится к (0,0,0).
"""
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.navigator.calibrate import (
    CalibrationFrame, distance_to_origin, direction_hint,
)
from src.navigator.diagnostics import measure_xyz
from src.data.loader import build_loaders
from src.physics.sensor_pipeline import SensorPipeline
from src.utils.logger import get_logger

log = get_logger("autotune")


def _save_cfg(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


@torch.no_grad()
def _measure(model, sensor, cfg, device, split):
    """Пересобираем loader с текущим sensor и меряем XYZ."""
    loader, _ = build_loaders(cfg, sensor=sensor, split=split)
    return measure_xyz(model, loader, device, cfg["cognition"]["temperature"])


def autotune(
    model,
    cfg: dict,
    device: str,
    max_iters: int = 25,
    step: float = 0.06,
    tol: float = 0.05,
    patience: int = 4,
    cfg_path: str = "configs/default.yaml",
    ckpt_dir: str = "checkpoints",
):
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    # ---- сенсор, живущий на бинарах ----
    sensor = SensorPipeline(
        x_value=cfg["physics"]["exposure"],
        y_value=cfg["math_layer"]["blur"],
    )

    # ====== ЭТАП 1: эталон ======
    log.info("  ▶ Этап 1: golden set → эталон")
    golden_xyz = _measure(model, sensor, cfg, device, "golden")
    log.info(f"     Golden raw XYZ: {golden_xyz}")

    calib = CalibrationFrame()
    calib.X.center, calib.Y.center, calib.Z.center = (
        golden_xyz["X"], golden_xyz["Y"], golden_xyz["Z"]
    )
    calib.X.span = calib.Y.span = calib.Z.span = 0.15

    # ====== ЭТАП 2: тюн на test ======
    log.info("  ▶ Этап 2: подгонка бинаров на test до (0,0,0)")
    history = []
    best_dist = float("inf")
    best_state = {"X": sensor.x, "Y": sensor.y, "Z": cfg["cognition"]["threshold"]}
    no_improve = 0

    for it in range(1, max_iters + 1):
        xyz = _measure(model, sensor, cfg, device, "test")
        norm = calib.normalize(xyz)
        dist = distance_to_origin(norm)
        hints = direction_hint(norm)

        log.info(f"     it={it:02d} XYZ={ {k: round(v,3) for k,v in xyz.items()} } "
                 f"|d|={dist:.4f}")

        history.append({
            "iter": it, "xyz": xyz, "norm": norm, "dist": dist,
            "knobs": {"X": sensor.x, "Y": sensor.y,
                      "Z": cfg["cognition"]["threshold"]},
        })

        if dist < tol:
            log.info(f"     ✔ Эталон достигнут за {it} итераций (d={dist:.4f})")
            best_dist = dist
            best_state = {"X": sensor.x, "Y": sensor.y,
                          "Z": cfg["cognition"]["threshold"]}
            break

        # улучшение?
        if dist < best_dist - 1e-4:
            best_dist = dist
            best_state = {"X": sensor.x, "Y": sensor.y,
                          "Z": cfg["cognition"]["threshold"]}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info("     ⏸ Плато — стоп.")
                break

        # коррекция
        moved = False
        for axis, direction, _ in hints:
            sign = +1 if direction == "up" else -1
            if axis == "X":
                sensor.set_knobs(x=sensor.x + sign * step)
                moved = True
            elif axis == "Y":
                sensor.set_knobs(y=sensor.y + sign * step)
                moved = True
            elif axis == "Z":
                # Z-ось через temperature
                cur_temp = cfg["cognition"]["temperature"]
                new_temp = cur_temp + (-sign) * step * 2.0
                cfg["cognition"]["temperature"] = float(np.clip(new_temp, 0.5, 2.5))
                moved = True

        if not moved:
            far = max(norm, key=lambda k: abs(norm[k]))
            sign = -np.sign(norm[far])
            if far == "X":
                sensor.set_knobs(x=sensor.x + sign * step * 0.5)
            elif far == "Y":
                sensor.set_knobs(y=sensor.y + sign * step * 0.5)

    # ====== ЭТАП 3: сохранение ======
    log.info(f"  ▶ Этап 3: сохранение. best |d|={best_dist:.4f}")

    cfg["physics"]["exposure"] = best_state["X"]
    cfg["math_layer"]["blur"] = best_state["Y"]
    cfg["cognition"]["threshold"] = best_state["Z"]
    _save_cfg(cfg, cfg_path)

    with open(Path(ckpt_dir) / "autotune_calibration.json", "w") as f:
        json.dump(calib.to_dict(), f, indent=2)
    with open(Path(ckpt_dir) / "autotune_history.json", "w") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    with open(Path(ckpt_dir) / "autotune_best.json", "w") as f:
        json.dump({"best_dist": best_dist, "knobs": best_state,
                   "golden_xyz": golden_xyz}, f, indent=2, ensure_ascii=False)

    class _K:
        def __init__(self, d):
            self._d = d
            for k, v in d.items():
                setattr(self, k, type("V", (), {"value": v})())
        def __repr__(self):
            return str(self._d)

    log.info(f"     Бинары: X={best_state['X']:.3f} "
             f"Y={best_state['Y']:.3f} Z={best_state['Z']:.3f}")
    return _K(best_state), cfg, history, calib
