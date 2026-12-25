"""
Самообучающийся диагностический прогон.

Первый запуск:
    python scripts/autotune.py

Что делает:
    1. Грузит best.pt
    2. Ищет эталон (0,0,0) на golden set
    3. Крутит бинары X, Y, Z на golden, пока не сойдётся
    4. Перезаписывает configs/default.yaml подобранными значениями
    5. Сохраняет историю в checkpoints/autotune_history.json
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.utils.io import load_yaml
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.models import Vision42Model
from src.navigator.autotune import autotune

log = get_logger("autotune_main")


def main(cfg_path="configs/default.yaml"):
    cfg = load_yaml(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"
    log.info(f"Device: {device}")

    ckpt_path = Path(cfg["logging"]["ckpt_dir"]) / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Нет {ckpt_path}. Сначала прогони: python scripts/train.py"
        )

    ckpt = torch.load(ckpt_path, map_location=device)
    model = Vision42Model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    knobs, final_cfg, history, calib = autotune(
        model=model,
        cfg=cfg,
        device=device,
        max_iters=cfg["navigator"].get("autotune_iters", 20),
        step=cfg["navigator"].get("autotune_step", 0.08),
        tol=cfg["navigator"].get("autotune_tol", 0.05),
        patience=cfg["navigator"].get("autotune_patience", 3),
        cfg_path=cfg_path,
        ckpt_dir=cfg["logging"]["ckpt_dir"],
    )

    log.info("=== Итог ===")
    log.info(f"knobs: {knobs}")
    log.info(f"итераций: {len(history)}")
    log.info(f"финальный |d|: {history[-1]['dist']:.4f}")


if __name__ == "__main__":
    main()
