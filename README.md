# VISION — End-to-End Computer Vision Pipeline

A modular, reproducible PyTorch pipeline for rapid computer vision experimentation, automated hyperparameter/threshold tuning, and reference-based model diagnostics. Originally developed and battle-tested in a competitive CV hackathon environment.

## Pipeline Workflow

Running `python main.py` executes a complete 6-stage automated workflow:

1. Automated Data Splitting: Organizes raw images from `data/raw/<class>/*.jpg` into `train`, `test`, and `golden` (reference validation) subsets.
2. Model Training: Trains the vision backbone using configurable parameters, deterministic seeding, and structured logging.
3. Golden Baseline Calibration: Establishes a clean reference baseline `(0, 0, 0)` on the `golden` dataset to benchmark model behavior.
4. Iterative Auto-Tuning: Automatically optimizes multi-axis decision parameters (`X, Y, Z`) until convergence to maximize target metrics.
5. Diagnostic Evaluation: Evaluates the `test` split against the calibrated golden reference to detect edge-case failures and distribution shifts.
6. Automated Reporting: Generates summary metrics, diagnostic logs, and performance reports.

## Project Structure

- `checkpoints/` — Saved model weights (ignored in git)
- `configs/` — YAML configuration files for training and tuning
- `data/` — Raw and processed datasets (ignored in git)
- `logs/` — Execution and metric logs
- `notebooks/` — Exploratory data analysis and prototyping
- `scripts/` — Helper utilities and preprocessing scripts
- `src/` — Core source code (models, trainers, utils, metrics)
- `main.py` — Main entry point for the end-to-end pipeline
- `requirements.txt` — Python dependencies
- `SETUP.md` — Detailed environment setup instructions

## Quick Start

1. Create and activate a virtual environment: `python3 -m venv .venv && source .venv/bin/activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Prepare your dataset: Place your labeled images inside `data/raw/<class_name>/`
4. Run the pipeline: `python main.py`
