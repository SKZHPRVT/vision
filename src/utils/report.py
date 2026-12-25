"""Финальный отчёт после всего пайплайна."""
import json
from pathlib import Path


def write_report(out_path, *, data_info, train_metrics, reference,
                 autotune_history, test_xyz, test_delta, knobs, cfg_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "data": data_info,
        "train_best": train_metrics,
        "reference_xyz": {
            "X": reference.X, "Y": reference.Y, "Z": reference.Z,
        },
        "autotune_iters": len(autotune_history),
        "autotune_final_dist": autotune_history[-1]["dist"] if autotune_history else None,
        "tuned_knobs": {k: v for k, v in knobs.items()},
        "test_xyz": test_xyz,
        "test_delta": test_delta,
        "config_path": str(cfg_path),
    }

    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # человекочитаемая версия
    txt = out_path.with_suffix(".txt")
    with open(txt, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("VISION — ОТЧЁТ\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Классов: {data_info['num_classes']}\n")
        f.write(f"Классы: {', '.join(data_info['classes'])}\n\n")

        f.write("--- ОБУЧЕНИЕ ---\n")
        for k, v in train_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write("\n")

        f.write("--- ЭТАЛОН (0,0,0) на golden ---\n")
        f.write(f"  X: {reference.X:.4f}\n")
        f.write(f"  Y: {reference.Y:.4f}\n")
        f.write(f"  Z: {reference.Z:.4f}\n\n")

        f.write("--- АВТОТЮН ---\n")
        f.write(f"  Итераций: {len(autotune_history)}\n")
        f.write(f"  Финальное |d|: {report['autotune_final_dist']:.4f}\n")
        f.write(f"  Бинары: {knobs}\n\n")

        f.write("--- ДИАГНОСТИКА TEST ---\n")
        f.write(f"  XYZ: {test_xyz}\n")
        f.write(f"  Delta от эталона: {test_delta}\n\n")

        f.write("--- КОНФИГ ---\n")
        f.write(f"  {cfg_path}\n")
        f.write("=" * 60 + "\n")

    return report
