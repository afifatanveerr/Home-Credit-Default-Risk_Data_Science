"""
Phase 5 - Evaluation helpers.
"""
import numpy as np
from sklearn.metrics import (brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def best_f1_threshold(y_true, prob):
    """Threshold that gives the highest class-1 F1 (chosen on the VALIDATION set)."""
    p, r, t = precision_recall_curve(y_true, prob)
    f1 = 2 * p * r / (p + r + 1e-12)
    best = np.argmax(f1[:-1])  # last point has no threshold
    return float(t[best])


def class1_scores(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
    }


def test_scores(y_true, prob, threshold):
    """All the test-set numbers needed for the comparison table."""
    at_05 = class1_scores(y_true, prob, 0.5)
    tuned = class1_scores(y_true, prob, threshold)
    return {
        "test_auc": roc_auc_score(y_true, prob),
        "threshold": threshold,
        "P@0.5": at_05["precision"], "R@0.5": at_05["recall"], "F1@0.5": at_05["f1"],
        "P@tuned": tuned["precision"], "R@tuned": tuned["recall"], "F1@tuned": tuned["f1"],
        "log_loss": log_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6)),
        "brier": brier_score_loss(y_true, prob),
    }
