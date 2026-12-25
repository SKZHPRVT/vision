# Быстрый старт VISION

## 1. venv
python3 -m venv .venv
source .venv/bin/activate         # Linux/Mac
# .venv\Scripts\activate          # Windows

## 2. Зависимости (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas pyyaml tqdm scikit-learn opencv-python pillow matplotlib rich

## 3. Данные
# Кидаем:
#   data/raw/<класс1>/*.jpg
#   data/raw/<класс2>/*.jpg

## 4. Запуск
python main.py

## 5. Результаты
# logs/final_report.txt       — финальный отчёт
# checkpoints/autotune_history.json — траектория сходимости
# configs/default.yaml        — обновлён подобранными бинарами
