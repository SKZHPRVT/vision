import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader
from src.utils.io import load_yaml, save_json
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.data.dataset import FolderDataset
from src.data.transforms import build_transforms
from src.models import Vision42Model
from src.navigator.reference import ReferenceFrame
from src.navigator.search import tune_knobs

log = get_logger("tune")

def main(cfg_path="configs/default.yaml"):
    cfg = load_yaml(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(Path(cfg["logging"]["ckpt_dir"]) / "best.pt", map_location=device)
    model = Vision42Model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tf = build_transforms(cfg["data"]["image_size"], "none", train=False)
    val_ds = FolderDataset(cfg["data"]["test_dir"], transform=tf)
    val_loader = DataLoader(val_ds, batch_size=cfg["data"]["batch_size"],
                            shuffle=False, num_workers=cfg["project"]["num_workers"])

    ref = ReferenceFrame.load("checkpoints/reference.json")
    knobs, best = tune_knobs(model, val_loader, ref, device,
                             cfg["data"]["num_classes"],
                             cfg["navigator"]["tune_steps"],
                             cfg["navigator"]["tune_delta"],
                             cfg["navigator"]["metric"])
    save_json({"knobs": {k: v.value for k, v in knobs.items()}, "best": best},
              "logs/tuned_knobs.json")
    log.info(f"Tuned: {knobs} | best={best}")

if __name__ == "__main__":
    main()
