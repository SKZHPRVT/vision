import torch.nn as nn
from .backbone import build_backbone
from .heads import build_head

class Vision42Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        mcfg = cfg["model"]
        self.backbone, feat_dim = build_backbone(mcfg["backbone"], mcfg["pretrained"])
        self.head = build_head(mcfg["head"], feat_dim, cfg["data"]["num_classes"], mcfg["dropout"])
        self.feat_dim = feat_dim

    def forward(self, x, return_features=False):
        f = self.backbone(x)
        logits = self.head(f)
        if return_features:
            return logits, f
        return logits
