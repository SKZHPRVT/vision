import cv2
import numpy as np

class Sensor:
    """X-ось бинара: физика изображения."""
    def __init__(self, exposure=0.5, clahe=True, denoise=True):
        self.exposure = exposure
        self.clahe_on = clahe
        self.denoise_on = denoise
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        x = img_bgr.copy()
        # exposure: 0 = тьма, 1 = свет
        gain = 0.5 + self.exposure
        x = np.clip(x.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        if self.denoise_on:
            x = cv2.fastNlMeansDenoisingColored(x, None, 5, 5, 7, 21)

        if self.clahe_on:
            lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = self.clahe.apply(l)
            x = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        return x
