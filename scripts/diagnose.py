import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader
from src.utils.io import load_yaml
from src.utils.seed import set_seed
from src.utils.logger import get_logger
from src.data.dataset import FolderDataset
from src.data.transforms import build_transforms
from src.models import Vision42Model
from src.navigator.reference import ReferenceFrame
from src.navigator.diagnostics import measure_xyz

log = get_logger("diagnose")

def main(cfg_path="configs/default.yaml"):
    cfg = load_yaml(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(Path(cfg["logging"]["ckpt_dir"]) / "best.pt", map_location=device)
    model = Vision42Model(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    tf = build_transforms(cfg["data"]["image_size"], "none", train=False)
    test_ds = FolderDataset(cfg["data"]["test_dir"], transform=tf)
    test_loader = DataLoader(test_ds, batch_size=cfg["data"]["batch_size"],
                             shuffle=False, num_workers=cfg["project"]["num_workers"])

    ref = ReferenceFrame.load("checkpoints/reference.json")
    xyz = measure_xyz(model, test_loader, device, cfg["cognition"]["temperature"])
    delta = ref.delta(xyz)

    log.info(f"Test  XYZ: {xyz}")
    log.info(f"Ref   XYZ: {ref}")
    log.info(f"Delta XYZ: {delta}")
    log.info("Диагноз:")
    if delta["X"] < -0.1: log.warning("  X↓ физика: темно/шумно → exposure+, denoise+")
    if delta["Y"] < -0.1: log.warning("  Y↓ математика: хаос → фильтры+, аугментации-")
    if delta["Z"] < -0.1: log.warning("  Z↓ когниция: абсурд → threshold+, TTA+, ensemble+")

if __name__ == "__main__":
    main()
