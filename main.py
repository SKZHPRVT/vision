#!/usr/bin/env python3
"""VISION — единая точка входа."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser(description="VISION pipeline")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", default="all",
                    choices=["all", "data", "train", "reference", "autotune", "diagnose"])
    ap.add_argument("--resume", action="store_true",
                    help="пропустить обучение, если best.pt уже есть")
    args = ap.parse_args()

    try:
        import torch, torchvision, cv2, sklearn, yaml, numpy  # noqa
    except ImportError as e:
        print(f"❌ Не хватает: {e.name}\n   pip install -r requirements.txt")
        sys.exit(1)

    from src.utils.logger import get_logger
    from src.utils.io import load_yaml
    from src.utils.seed import set_seed
    import torch

    log = get_logger("main")
    cfg_path = args.config
    if not Path(cfg_path).exists():
        log.error(f"Нет конфига: {cfg_path}")
        sys.exit(1)

    cfg = load_yaml(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"

    if args.only == "all":
        from src.pipeline import run_all, step_data, step_train
        ckpt = Path(cfg["logging"]["ckpt_dir"]) / "best.pt"
        if args.resume and ckpt.exists():
            log.info(f"⏩ --resume: пропускаю обучение ({ckpt})")
            step_data(cfg, cfg_path)
            from src.pipeline import step_reference, step_autotune, step_diagnose
            from src.models import Vision42Model
            ckpt_data = torch.load(ckpt, map_location=device)
            model = Vision42Model(cfg).to(device)
            model.load_state_dict(ckpt_data["model"])
            model.eval()
            ref = step_reference(cfg, model, device)
            knobs, _, history = step_autotune(cfg, model, device, cfg_path)
            cfg = load_yaml(cfg_path)
            xyz, delta = step_diagnose(cfg, model, device, ref)
            from src.utils.report import write_report
            write_report(Path(cfg["logging"]["log_dir"]) / "final_report.json",
                         data_info={"num_classes": cfg["data"]["num_classes"],
                                    "classes": ckpt_data.get("classes", [])},
                         train_metrics={}, reference=ref,
                         autotune_history=history, test_xyz=xyz, test_delta=delta,
                         knobs={k: getattr(knobs, k).value for k in ["X","Y","Z"]},
                         cfg_path=cfg_path)
            log.info("ГОТОВО (resume)")
        else:
            run_all(cfg_path)
        return

    from src.pipeline import (step_data, step_train, step_reference,
                              step_autotune, step_diagnose)
    from src.models import Vision42Model
    from src.navigator.reference import ReferenceFrame

    if args.only == "data":
        step_data(cfg, cfg_path); return
    if args.only == "train":
        step_data(cfg, cfg_path); step_train(cfg, device); return

    ckpt_path = Path(cfg["logging"]["ckpt_dir"]) / "best.pt"
    if not ckpt_path.exists():
        log.error(f"Нет {ckpt_path}. Сначала обучи.")
        sys.exit(1)
    ckpt = torch.load(ckpt_path, map_location=device)
    model = Vision42Model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if args.only == "reference":
        step_reference(cfg, model, device); return
    if args.only == "autotune":
        step_autotune(cfg, model, device, cfg_path); return
    if args.only == "diagnose":
        ref = ReferenceFrame.load(Path(cfg["logging"]["ckpt_dir"]) / "reference.json")
        step_diagnose(cfg, model, device, ref); return


if __name__ == "__main__":
    main()
