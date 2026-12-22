"""Unified evaluation metrics with Head / Medium / Tail bucket breakdown."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_to_bucket: dict[int, str] | None = None,
) -> dict[str, float]:
    """Compute overall and per-bucket metrics (Head / Medium / Tail).

    Using Macro-F1 per bucket is critical because overall Accuracy hides tail failures.
    """
    present_labels = np.unique(y_true)
    results: dict[str, float] = {
        "overall_acc": float(accuracy_score(y_true, y_pred)),
        "overall_macro_f1": float(
            f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
        ),
        "overall_weighted_f1": float(
            f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0)
        ),
    }

    if class_to_bucket is None:
        return results

    for bucket in ("head", "medium", "tail"):
        bucket_classes = [c for c in present_labels if class_to_bucket.get(int(c)) == bucket]
        if not bucket_classes:
            results[f"{bucket}_acc"] = float("nan")
            results[f"{bucket}_macro_f1"] = float("nan")
            continue

        mask = np.isin(y_true, bucket_classes)
        results[f"{bucket}_acc"] = float(accuracy_score(y_true[mask], y_pred[mask]))
        results[f"{bucket}_macro_f1"] = float(
            f1_score(
                y_true,
                y_pred,
                labels=bucket_classes,
                average="macro",
                zero_division=0,
            )
        )

    return results
