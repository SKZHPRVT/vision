# VISION — шаблон для хакатона по машинному зрению

**3 столпа × 2 полюса × 7 свойств = 42 узла.**
**3 бинара (X, Y, Z) → эталон (0, 0, 0).**

## Что это

Единый пайплайн, который сам:
1. Раскладывает `data/raw/` на train/test/golden.
2. Обучает модель.
3. Ищет эталон `(0,0,0)` на golden.
4. Автотюнит бинары X, Y, Z до сходимости.
5. Диагностирует test против эталона.
6. Пишет отчёт.

## Быстрый старт

См. [SETUP.md](SETUP.md).

Кратко:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas pyyaml tqdm scikit-learn opencv-python pillow matplotlib rich

# данные: data/raw/<класс>/*.jpg
python main.py