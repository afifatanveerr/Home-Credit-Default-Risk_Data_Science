"""
Phase 3 - Encoding & scaling pipeline (ColumnTransformer, as required by the project manual).

Everything here is FITTED, so it must only ever see training rows.
Putting it inside a sklearn Pipeline makes cross_val_score refit it inside
every fold automatically, so nothing leaks from the validation fold.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler, TargetEncoder)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its 1st and 99th percentile.
    The percentiles are learned in fit() on the training rows only."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# Heavy right-skewed money columns: winsorize + log1p
MONEY_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
              "INCOME_PER_PERSON"]

# Categorical with many levels -> in-fold target encoding
HIGH_CARD_COLS = ["ORGANIZATION_TYPE"]


def build_preprocessor(X):
    """Build the ColumnTransformer for the columns present in X."""
    cat_cols = list(X.select_dtypes(include=["object", "string"]).columns)
    low_card = [c for c in cat_cols if c not in HIGH_CARD_COLS]
    money = [c for c in MONEY_COLS if c in X.columns]
    numeric = [c for c in X.select_dtypes(include="number").columns
               if c not in money and c != "SK_ID_CURR"]

    money_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("winsor", Winsorizer(0.01, 0.99)),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("winsor", Winsorizer(0.01, 0.99)),
        ("scale", StandardScaler()),
    ])
    onehot_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # Plain one-hot encoding (Lecture 24). handle_unknown="ignore" only makes
        # sure a category that never appears in the training rows does not crash
        # the validation / test transform.
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    # sklearn's TargetEncoder uses internal 5-fold cross fitting during
    # fit_transform, so a row's own TARGET is never used to encode that row.
    target_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("target", TargetEncoder(target_type="binary", random_state=42)),
        ("scale", StandardScaler()),
    ])

    return ColumnTransformer([
        ("money", money_pipe, money),
        ("num", num_pipe, numeric),
        ("onehot", onehot_pipe, low_card),
        ("target_enc", target_pipe, HIGH_CARD_COLS),
    ], verbose_feature_names_out=False)
