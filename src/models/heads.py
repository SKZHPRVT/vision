import torch.nn as nn

class LinearHead(nn.Module):
    def __init__(self, in_dim, num_classes, dropout=0.3):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_dim, num_classes)
    def forward(self, x):
        return self.fc(self.drop(x))

class MLPHead(nn.Module):
    def __init__(self, in_dim, num_classes, dropout=0.3, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
    def forward(self, x):
        return self.net(x)

def build_head(name, in_dim, num_classes, dropout=0.3):
    if name == "linear":
        return LinearHead(in_dim, num_classes, dropout)
    if name == "mlp":
        return MLPHead(in_dim, num_classes, dropout)
    raise ValueError(f"Unknown head: {name}")
