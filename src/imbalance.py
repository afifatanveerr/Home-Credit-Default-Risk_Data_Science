"""
Phase 3 - Class imbalance handling.

Two options are used in the project, both taken from the course material and
the project manual:

1. No resampling + threshold tuning on the validation set (Lecture 27: with
   class imbalance, pick the threshold that maximises the class-1 F1 score).
2. Random under-sampling of class 0 (the "resampler" named in the project
   manual). It is written with plain numpy so that no extra library is needed.

The under-sampler is only ever applied to TRAINING rows (the training part of
each CV fold, or the full training split for the final fit). Validation and
test rows always keep the real 8% default rate.
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def random_undersample(X, y, random_state=42):
    """Keep every class-1 row and an equal-sized random sample of class-0 rows (1:1)."""
    y = np.asarray(y)
    rng = np.random.RandomState(random_state)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    neg_keep = rng.choice(neg, size=len(pos), replace=False)
    keep = np.sort(np.concatenate([pos, neg_keep]))
    return X.iloc[keep], y[keep]


def fit_pipeline(pipe, X, y, undersample=False, random_state=42):
    """Fit a pipeline, optionally on randomly under-sampled training rows."""
    if undersample:
        X, y = random_undersample(X, y, random_state)
    return pipe.fit(X, y)


def cv_roc_auc(pipe, X, y, n_splits=5, undersample=False, random_state=42):
    """Stratified k-fold CV ROC-AUC (Lecture 25-26: k-fold cross-validation).

    The whole pipeline (imputer, winsorizer, scaler, encoders, model) is refit
    on the training part of every fold, and the under-sampler (if used) only
    touches that training part, so nothing leaks from the held-out fold.
    """
    y = np.asarray(y)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = []
    for train_idx, valid_idx in folds.split(X, y):
        model = clone(pipe)
        fit_pipeline(model, X.iloc[train_idx], y[train_idx], undersample, random_state)
        prob = model.predict_proba(X.iloc[valid_idx])[:, 1]
        scores.append(roc_auc_score(y[valid_idx], prob))
    return np.array(scores)
