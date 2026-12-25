import numpy as np
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

def compute_metrics(y_true, y_pred, y_proba=None, num_classes=None, metric="accuracy"):
    results = {}
    results["accuracy"] = accuracy_score(y_true, y_pred)
    results["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)

    if y_proba is not None and num_classes is not None:
        try:
            results["top3"] = top_k_accuracy_score(
                y_true, y_proba, k=min(3, num_classes), labels=list(range(num_classes))
            )
        except Exception:
            results["top3"] = 0.0

    results["main"] = results.get(metric, results["accuracy"])
    return results
