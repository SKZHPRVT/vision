"""
Калибровка: превращаем сырые X, Y, Z в нормализованные координаты,
где (0, 0, 0) — эталон.
"""
import numpy as np
from dataclasses import dataclass, asdict, field


@dataclass
class AxisCalibration:
    """Нормировка одной оси: (raw - center) / span."""
    center: float = 0.5
    span: float = 0.5
    min_seen: float = 0.0
    max_seen: float = 1.0

    def normalize(self, raw: float) -> float:
        """Возвращает координату относительно эталона: 0 = эталон."""
        return (raw - self.center) / (self.span + 1e-9)

    def update_bounds(self, raw: float):
        self.min_seen = min(self.min_seen, raw)
        self.max_seen = max(self.max_seen, raw)

    def refit(self):
        """Пересчитать center/span по наблюдённым границам."""
        self.center = (self.min_seen + self.max_seen) / 2
        self.span = max((self.max_seen - self.min_seen) / 2, 1e-3)


@dataclass
class CalibrationFrame:
    X: AxisCalibration = field(default_factory=AxisCalibration)
    Y: AxisCalibration = field(default_factory=AxisCalibration)
    Z: AxisCalibration = field(default_factory=AxisCalibration)

    def normalize(self, xyz: dict) -> dict:
        return {k: getattr(self, k).normalize(xyz[k]) for k in ["X", "Y", "Z"]}

    def update(self, xyz: dict):
        for k in ["X", "Y", "Z"]:
            getattr(self, k).update_bounds(xyz[k])

    def refit(self):
        for k in ["X", "Y", "Z"]:
            getattr(self, k).refit()

    def to_dict(self):
        return {k: asdict(getattr(self, k)) for k in ["X", "Y", "Z"]}

    @staticmethod
    def from_dict(d):
        return CalibrationFrame(
            X=AxisCalibration(**d["X"]),
            Y=AxisCalibration(**d["Y"]),
            Z=AxisCalibration(**d["Z"]),
        )


def distance_to_origin(norm_xyz: dict) -> float:
    """L2-расстояние до (0,0,0)."""
    return float(np.sqrt(sum(v**2 for v in norm_xyz.values())))


def direction_hint(norm_xyz: dict, thresh=0.15) -> list:
    """Подсказка: какие оси ушли от нуля и куда."""
    hints = []
    if norm_xyz["X"] < -thresh:
        hints.append(("X", "up", "физика: темно/шумно → exposure+, denoise+"))
    elif norm_xyz["X"] > thresh:
        hints.append(("X", "down", "физика: пересвет → exposure-, clahe-"))
    if norm_xyz["Y"] < -thresh:
        hints.append(("Y", "up", "математика: хаос → фильтры+, аугментации-"))
    elif norm_xyz["Y"] > thresh:
        hints.append(("Y", "down", "математика: переструктурировано → аугментации+"))
    if norm_xyz["Z"] < -thresh:
        hints.append(("Z", "up", "когниция: абсурд → threshold+, TTA+, ensemble+"))
    elif norm_xyz["Z"] > thresh:
        hints.append(("Z", "down", "когниция: переуверенность → temperature+"))
    return hints
