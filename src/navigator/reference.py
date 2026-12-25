import json
from pathlib import Path
from dataclasses import dataclass, asdict

@dataclass
class ReferenceFrame:
    X: float
    Y: float
    Z: float

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path: str):
        with open(path, "r") as f:
            d = json.load(f)
        return ReferenceFrame(**d)

    def delta(self, xyz: dict) -> dict:
        return {k: xyz[k] - getattr(self, k) for k in ["X", "Y", "Z"]}

    def __repr__(self):
        return f"ReferenceFrame(X={self.X:.3f}, Y={self.Y:.3f}, Z={self.Z:.3f})"
