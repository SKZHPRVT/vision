# VISION — End-to-End Computer Vision Pipeline

A modular, reproducible PyTorch pipeline for rapid computer vision experimentation, multi-stage preprocessing, automated parameter tuning, and reference-based model diagnostics. Built and battle-tested for high-speed CV hackathon workflows.

## Key Features

- **Modular CLI Execution:** Run the entire end-to-end pipeline or execute individual stages (`data`, `train`, `reference`, `autotune`, `diagnose`) with `--resume` checkpoint support.
- **Configurable Processing Layers:**
  - *Image Preprocessing (`physics`):* Exposure adjustment, CLAHE contrast enhancement, denoising, and ImageNet normalization.
  - *Feature & Augmentation Layer (`math_layer`):* Configurable blur, augmentation policies, and feature normalization.
  - *Inference Calibration (`cognition`):* Confidence thresholding, temperature scaling, Test-Time Augmentation (TTA), and ensembling support.
- **Reference-Based Diagnostics (`navigator`):** Calibrates a clean baseline `(0, 0, 0)` on a `golden` validation split, iteratively auto-tunes decision axes (`X, Y, Z`) with early stopping patience, and evaluates test drift against the reference frame.
- **Structured Observability:** Exports comprehensive JSON diagnostic reports (`logs/final_report.json`), tracks `Accuracy`, `Macro F1`, and `Top-3 Accuracy`, and integrates with TensorBoard.

## Pipeline Stages

1. **Data Preparation (`data`):** Splits raw images (`data/raw/<class>/*.jpg`) into `train`, `test`, and `golden` subsets.
2. **Model Training (`train`):** Trains a configurable backbone (default: `ResNet-50`) using AdamW, Cosine Annealing LR scheduler, label smoothing, and early stopping.
3. **Reference Calibration (`reference`):** Builds `reference.json` on the `golden` dataset to establish baseline behavior.
4. **Iterative Auto-Tuning (`autotune`):** Optimizes `X, Y, Z` control parameters until convergence on the target metric.
5. **Diagnostic Evaluation (`diagnose`):** Compares test predictions against the golden reference frame to surface edge-case anomalies and outputs `final_report.json`.

## Project Structure

- `main.py` — Unified CLI entry point (`--config`, `--only`, `--resume`)
- `configs/default.yaml` — Centralized YAML configuration for data, model, training, and tuning
- `src/models/` — Model architectures (`Vision42Model`)
- `src/navigator/` — Reference frame calibration and auto-tuning logic
- `src/utils/` — Logging, YAML I/O, deterministic seeding, metrics (`accuracy`, `f1_macro`, `top3`), and JSON report generation
- `scripts/` & `notebooks/` — Auxiliary scripts and exploratory analysis
- `checkpoints/` & `logs/` — Saved model weights (`best.pt`), `reference.json`, TensorBoard logs, and `final_report.json`

## Quick Start

1. **Create and activate a virtual environment:**
   `python3 -m venv .venv && source .venv/bin/activate`
2. **Install dependencies:**
   `pip install -r requirements.txt`
3. **Prepare your dataset:**
   Place labeled images inside `data/raw/<class_name>/`.
4. **Run the full pipeline:**
   `python main.py --config configs/default.yaml`
5. **Run specific stages or resume from checkpoint:**
   `python main.py --resume` or `python main.py --only diagnose`
