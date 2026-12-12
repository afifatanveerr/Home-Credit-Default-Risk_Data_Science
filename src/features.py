"""
Phase 3 - Domain feature engineering.

All new features are simple row-wise ratios/aggregations of an applicant's
own numbers, so they do not use TARGET or other rows (no leakage).
"""
import numpy as np


def add_features(df):
    df = df.copy()

    # 1) How big is the loan compared to yearly income?
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]

    # 2) What share of income goes to the yearly loan payment? (debt burden)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]

    # 3) Payment rate: yearly payment / loan amount (1 / this = loan length in years)
    df["PAYMENT_RATE"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]

    # 4) Loan vs price of the goods: > 1 means borrowing more than the item costs
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]

    # 5) Share of life spent employed (job stability)
    df["EMPLOYED_AGE_RATIO"] = df["YEARS_EMPLOYED"] / df["AGE_YEARS"]

    # 6) Income per family member
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]

    # 7) Combined external credit scores (the three strongest single predictors)
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)   # ignores missing ones
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)

    # 8) Number of documents the applicant provided
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENT_COUNT"] = df[doc_cols].sum(axis=1)

    # Divisions by zero give inf -> treat as missing
    return df.replace([np.inf, -np.inf], np.nan)


NEW_FEATURES = ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "PAYMENT_RATE",
                "CREDIT_GOODS_RATIO", "EMPLOYED_AGE_RATIO", "INCOME_PER_PERSON",
                "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "DOCUMENT_COUNT"]
