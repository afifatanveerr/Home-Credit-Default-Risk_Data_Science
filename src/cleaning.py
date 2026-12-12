"""
Phase 1 - Data cleaning functions.

Everything in this file works row by row (it never looks at other rows or at
TARGET), so it is safe to run BEFORE the train/validation/test split.
Anything that has to *learn* something from the data (medians, scalers,
encoders, outlier caps) lives in preprocessing.py and is fitted on the
training rows only.
"""
import numpy as np
import pandas as pd

# Columns with more missing values than this are dropped (see notebook 1.2)
DROP_THRESHOLD = 0.60

# OWN_CAR_AGE is 66% missing, but only because people without a car have no
# car age (structural null). We keep it and fill it with 0 instead.
KEEP_ANYWAY = ["OWN_CAR_AGE"]


def missing_table(df):
    """Return a table with the number and percent of missing values per column."""
    n = df.isna().sum()
    out = pd.DataFrame({"missing": n, "percent": 100 * n / len(df)})
    return out[out.missing > 0].sort_values("percent", ascending=False)


def columns_to_drop(df):
    """Columns that are too empty to be useful, plus duplicated housing columns."""
    pct = df.isna().mean()
    too_empty = [c for c in pct[pct > DROP_THRESHOLD].index if c not in KEEP_ANYWAY]

    # The housing block has every measure three times (_AVG, _MODE, _MEDI).
    # They are almost perfectly correlated, so we keep only the _AVG version.
    duplicates = [c for c in df.columns if c.endswith("_MODE") or c.endswith("_MEDI")]
    # These three _MODE columns are text columns with no _AVG twin, so keep them.
    text_mode_cols = ["FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "WALLSMATERIAL_MODE",
                      "EMERGENCYSTATE_MODE"]
    duplicates = [c for c in duplicates if c not in text_mode_cols]

    return sorted(set(too_empty + duplicates))


def clean(df, drop_cols):
    """Apply all row-level cleaning steps. Works on train and test the same way."""
    df = df.copy()

    # 1) DAYS_EMPLOYED = 365243 is a fake value (= 1000 years). It belongs
    #    almost only to pensioners. Flag it, then turn it into NaN.
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan

    # 2) Negative day counts -> positive years (easier to read)
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25
    df["YEARS_ID_PUBLISH"] = -df["DAYS_ID_PUBLISH"] / 365.25
    df["YEARS_REGISTRATION"] = -df["DAYS_REGISTRATION"] / 365.25
    df["YEARS_LAST_PHONE_CHANGE"] = -df["DAYS_LAST_PHONE_CHANGE"] / 365.25
    df = df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH",
                          "DAYS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE"])

    # 3) Rare / placeholder categories -> NaN (filled later with the most
    #    common value, learned on the training rows only)
    df.loc[df["CODE_GENDER"] == "XNA", "CODE_GENDER"] = np.nan                    # 4 rows
    df.loc[df["NAME_FAMILY_STATUS"] == "Unknown", "NAME_FAMILY_STATUS"] = np.nan  # 2 rows

    # ORGANIZATION_TYPE = "XNA" is not a mistake: it is exactly the pensioners
    # and unemployed people (structural). Give it a clear name.
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", "Not employed")

    # 4) Structural nulls
    # No car -> no car age. Fill with 0 (FLAG_OWN_CAR already says "no car").
    df.loc[df["FLAG_OWN_CAR"] == "N", "OWN_CAR_AGE"] = 0
    # Occupation is missing mostly for pensioners -> its own category.
    df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Unknown")

    # 5) Missingness indicator flags (missing values here carry information:
    #    people with these values missing default more often)
    df["EXT_SOURCE_1_MISSING"] = df["EXT_SOURCE_1"].isna().astype(int)
    df["EXT_SOURCE_3_MISSING"] = df["EXT_SOURCE_3"].isna().astype(int)
    df["HOUSING_INFO_MISSING"] = df["APARTMENTS_AVG"].isna().astype(int)
    df["BUREAU_INFO_MISSING"] = df["AMT_REQ_CREDIT_BUREAU_YEAR"].isna().astype(int)

    # 6) Drop the columns chosen in columns_to_drop()
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df
