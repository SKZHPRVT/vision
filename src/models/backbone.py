import torch.nn as nn
from torchvision import models

def build_backbone(name="resnet50", pretrained=True):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        feat_dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        feat_dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        feat_dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    elif name == "vit_b_16":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if pretrained else None)
        feat_dim = m.heads.head.in_features
        m.heads = nn.Identity()
    else:
        raise ValueError(f"Unknown backbone: {name}")
    return m, feat_dim
