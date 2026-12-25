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
from src.navigator.search import find_reference

log = get_logger("find_reference")

def main(cfg_path="configs/default.yaml"):
    cfg = load_yaml(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = cfg["project"]["device"] if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(Path(cfg["logging"]["ckpt_dir"]) / "best.pt", map_location=device)
    model = Vision42Model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tf = build_transforms(cfg["data"]["image_size"], "none", train=False)
    golden = FolderDataset(cfg["data"]["golden_dir"], transform=tf)
    golden_loader = DataLoader(golden, batch_size=cfg["data"]["batch_size"],
                               shuffle=False, num_workers=cfg["project"]["num_workers"])

    ref, metrics = find_reference(model, golden_loader, device,
                                  cfg["data"]["num_classes"],
                                  cfg["navigator"]["metric"],
                                  cfg["cognition"]["temperature"])
    ref.save("checkpoints/reference.json")
    save_json(metrics, "logs/reference_metrics.json")
    log.info(f"Reference saved: {ref}")

if __name__ == "__main__":
    main()
