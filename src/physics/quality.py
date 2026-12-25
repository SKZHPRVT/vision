import cv2
import numpy as np

def brightness_score(img_bgr: np.ndarray) -> float:
    """0 = тьма, 1 = идеальная яркость."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean = gray.mean() / 255.0
    return float(1.0 - abs(mean - 0.5) * 2)

def contrast_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(min(gray.std() / 80.0, 1.0))

def sharpness_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(min(lap / 500.0, 1.0))

def noise_score(img_bgr: np.ndarray) -> float:
    """1 = чисто, 0 = шумно."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = np.abs(gray - blur).mean()
    return float(max(0.0, 1.0 - noise / 20.0))

def x_axis_score(img_bgr: np.ndarray) -> float:
    return float(np.mean([
        brightness_score(img_bgr),
        contrast_score(img_bgr),
        sharpness_score(img_bgr),
        noise_score(img_bgr),
    ]))
