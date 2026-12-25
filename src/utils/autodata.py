"""
Автоподготовка данных.

Если пользователь закинул только:
    data/raw/<class>/*.jpg
— сам раскидает на train/val/test/golden.

Если уже есть train/test/golden — не трогает.

Если golden нет — берёт самые "чистые" примеры из train
(по X-скору физики).
"""
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.utils.logger import get_logger
from src.physics.quality import x_axis_score

log = get_logger("autodata")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(folder: Path):
    return [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS]


def _has_classes(folder: Path) -> bool:
    if not folder.exists():
        return False
    return any(d.is_dir() and _list_images(d) for d in folder.iterdir())


def prepare_data(root="data", val_split=0.15, test_split=0.15, golden_per_class=10, seed=42):
    """
    Гарантирует наличие: data/train, data/test, data/golden (по классам).
    Возвращает dict с путями и списком классов.
    """
    random.seed(seed)
    np.random.seed(seed)
    root = Path(root)
    raw = root / "raw"
    train = root / "train"
    test = root / "test"
    golden = root / "golden"

    # уже всё готово?
    if _has_classes(train) and _has_classes(test):
        log.info("Данные уже разложены. Пропускаю подготовку.")
        if not _has_classes(golden):
            log.info("Golden нет — соберу из train по качеству.")
            _make_golden_from_train(train, golden, golden_per_class)
        return _summary(train, test, golden)

    # есть raw — раскладываем
    if _has_classes(raw):
        log.info(f"Нашёл data/raw — раскладываю на train/test/golden")
        _split_raw(raw, train, test, golden, val_split, test_split, golden_per_class)
        return _summary(train, test, golden)

    # есть только train — сами разделим
    if _has_classes(train):
        log.info("Есть только data/train — разделю на test/golden")
        _split_train(train, test, golden, test_split, golden_per_class)
        return _summary(train, test, golden)

    raise RuntimeError(
        "Нет данных. Положи файлы в data/raw/<класс>/*.jpg "
        "или сразу в data/train/<класс>/*.jpg"
    )


def _safe_mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _split_raw(raw: Path, train: Path, test: Path, golden: Path,
               val_split, test_split, golden_per_class):
    for cls_dir in sorted([d for d in raw.iterdir() if d.is_dir()]):
        cls = cls_dir.name
        imgs = _list_images(cls_dir)
        if not imgs:
            continue
        random.shuffle(imgs)

        n = len(imgs)
        n_test = max(1, int(n * test_split))
        n_golden = min(golden_per_class, max(1, n // 10))
        n_train = max(1, n - n_test - n_golden)

        parts = {
            train / cls: imgs[:n_train],
            golden / cls: imgs[n_train:n_train + n_golden],
            test / cls: imgs[n_train + n_golden:],
        }
        for dst, files in parts.items():
            _safe_mkdir(dst)
            for f in files:
                shutil.copy2(f, dst / f.name)
        log.info(f"  {cls}: train={len(parts[train/cls])} "
                 f"golden={len(parts[golden/cls])} test={len(parts[test/cls])}")


def _split_train(train: Path, test: Path, golden: Path,
                 test_split, golden_per_class):
    for cls_dir in sorted([d for d in train.iterdir() if d.is_dir()]):
        cls = cls_dir.name
        imgs = _list_images(cls_dir)
        if not imgs:
            continue
        random.shuffle(imgs)
        n = len(imgs)
        n_test = max(1, int(n * test_split))
        n_golden = min(golden_per_class, max(1, n // 10))
        n_keep = max(1, n - n_test - n_golden)

        # оставляем в train только n_keep, остальное раскидываем
        keep, rest = imgs[:n_keep], imgs[n_keep:]
        for f in rest:
            f.unlink()
        golden_imgs = rest[:n_golden]
        test_imgs = rest[n_golden:]

        _safe_mkdir(golden / cls)
        _safe_mkdir(test / cls)
        for f in golden_imgs:
            shutil.copy2(f, golden / cls / f.name)
        for f in test_imgs:
            shutil.copy2(f, test / cls / f.name)


def _make_golden_from_train(train: Path, golden: Path, per_class: int):
    """Отбираем golden по X-скору физики — самые чистые кадры."""
    for cls_dir in sorted([d for d in train.iterdir() if d.is_dir()]):
        cls = cls_dir.name
        imgs = _list_images(cls_dir)
        if not imgs:
            continue
        scored = []
        for p in imgs:
            img = cv2.imread(str(p))
            if img is None:
                continue
            scored.append((x_axis_score(img), p))
        scored.sort(reverse=True, key=lambda t: t[0])
        picked = scored[:per_class]
        dst = golden / cls
        _safe_mkdir(dst)
        for _, p in picked:
            shutil.copy2(p, dst / p.name)
        log.info(f"  {cls}: golden={len(picked)} (из {len(imgs)})")


def _summary(train, test, golden):
    classes = sorted([d.name for d in train.iterdir() if d.is_dir()])
    return {
        "train_dir": str(train),
        "test_dir": str(test),
        "golden_dir": str(golden),
        "classes": classes,
        "num_classes": len(classes),
    }
