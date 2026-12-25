"""
SensorPipeline — превращает бинары X и Y в реальные трансформации пикселей.

X-ось (физика):   exposure, denoise, clahe  → свет ↔ тьма
Y-ось (математика): blur, sharpen           → геометрия ↔ хаос

Применяется ПОСЛЕ ToTensor (работаем с тензором [0,1]).
"""
import torch
import torch.nn.functional as F


class SensorPipeline:
    """
    knobs: dict с ключами X, Y в [0,1]
       X=0.0 → тьма/шум, X=1.0 → яркий чистый
       Y=0.0 → хаос/размытие, Y=1.0 → резкая геометрия
    """
    def __init__(self, x_value: float = 0.5, y_value: float = 0.5, enabled: bool = True):
        self.x = float(x_value)
        self.y = float(y_value)
        self.enabled = enabled

    def set_knobs(self, x=None, y=None):
        if x is not None:
            self.x = float(max(0.0, min(1.0, x)))
        if y is not None:
            self.y = float(max(0.0, min(1.0, y)))

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return tensor
        x = self._apply_physics(tensor)
        x = self._apply_geometry(x)
        return x

    # ---------- X-ось: физика ----------
    def _apply_physics(self, t: torch.Tensor) -> torch.Tensor:
        # exposure: X=0.5 → gain=1.0, X=0.0 → 0.5x, X=1.0 → 1.5x
        gain = 0.5 + self.x
        t = t * gain

        # denoise (мягкая медиана через avg_pool как прокси): чем меньше X, тем меньше denoise
        if self.x < 0.5:
            # добавляем шум, если физика плохая
            noise_level = (0.5 - self.x) * 0.15
            if noise_level > 0:
                t = t + torch.randn_like(t) * noise_level

        # clahe-прокси: усиление контраста относительно среднего
        if self.x > 0.5:
            mean = t.mean(dim=(1, 2, 3), keepdim=True)
            strength = (self.x - 0.5) * 1.2
            t = t + (t - mean) * strength

        return t.clamp(0.0, 1.0)

    # ---------- Y-ось: математика ----------
    def _apply_geometry(self, t: torch.Tensor) -> torch.Tensor:
        # Y=0.5 → без изменений, Y<0.5 → размытие, Y>0.5 → шарпинг
        delta = self.y - 0.5

        if delta < -0.05:
            # blur
            ksize = max(3, int(3 + abs(delta) * 12) | 1)  # нечётное
            sigma = abs(delta) * 3.0
            t = self._gaussian_blur(t, ksize, sigma)

        elif delta > 0.05:
            # sharpen (unsharp mask)
            sigma = 0.5 + delta * 1.5
            blurred = self._gaussian_blur(t, 5, sigma)
            amount = delta * 2.5
            t = t + (t - blurred) * amount

        return t.clamp(0.0, 1.0)

    @staticmethod
    def _gaussian_blur(t: torch.Tensor, ksize: int, sigma: float) -> torch.Tensor:
        # строим 1D гауссиан, применяем дважды (по H и W)
        ax = torch.arange(ksize, dtype=t.dtype, device=t.device) - (ksize - 1) / 2
        kernel = torch.exp(-(ax ** 2) / (2 * sigma ** 2 + 1e-9))
        kernel = kernel / kernel.sum()

        C = t.shape[1]
        k_h = kernel.view(1, 1, ksize, 1).repeat(C, 1, 1, 1)
        k_w = kernel.view(1, 1, 1, ksize).repeat(C, 1, 1, 1)

        pad = ksize // 2
        t = F.pad(t, (0, 0, pad, pad), mode="reflect")
        t = F.conv2d(t, k_h, groups=C)
        t = F.pad(t, (pad, pad, 0, 0), mode="reflect")
        t = F.conv2d(t, k_w, groups=C)
        return t


class SensorTransform:
    """Обёртка для использования в transforms.Compose."""
    def __init__(self, sensor: SensorPipeline):
        self.sensor = sensor

    def __call__(self, tensor):
        return self.sensor(tensor)
