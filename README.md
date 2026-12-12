# Home Credit Default Risk: Predicting Loan Payment Difficulties

**CS4048 Data Science, Course Project (Fall 2026)**
Hussain Nawaz (23F-0845) and Afifa Tanveer (23F-0769), Section 7F

A leak-free, end-to-end binary classification pipeline that predicts whether a loan applicant will have payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`), using `application_train.csv` (307,511 rows x 122 columns, 8.07% positives).

## Repository structure

```
home-credit-default-risk-project/
├── notebooks/
│   └── home_credit_default_risk.ipynb   # ONE self-contained notebook: Phases 1-5, all code, with outputs
├── src/                                  # the same helper functions as importable modules
│   ├── cleaning.py            # Phase 1: row-level cleaning (sentinel, days -> years, rare categories, flags)
│   ├── features.py            # Phase 3: 9 domain features
│   ├── preprocessing.py       # Phase 3: ColumnTransformer (winsorizer, log1p, scaler, One-Hot, TargetEncoder)
│   ├── imbalance.py           # Phase 3: random under-sampling + 5-fold stratified CV loop (training folds only)
│   └── evaluation.py          # Phase 5: threshold tuning and test metrics
├── reports/
│   └── Home_Credit_Default_Risk_Report.pdf   # consolidated final report
├── slides/
│   ├── Home_Credit_Default_Risk_Presentation.pptx   # 8 slides
│   └── Home_Credit_Default_Risk_Presentation.pdf
├── requirements.txt           # pinned libraries used by the notebook
├── README.md
└── .gitignore                 # data/ and outputs/ are not committed
```

## Setup

```bash
git clone <this-repo-url>
cd home-credit-default-risk-project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.13. `requirements.txt` lists exactly what the notebook imports (numpy, pandas, scikit-learn, matplotlib, seaborn, joblib) plus Jupyter to run it.

## Dataset download

The raw data is **not** in this repository (`data/` is in `.gitignore`).

1. Download the Home Credit Default Risk files from **Google Classroom (GCR)**.
2. Put these files in the `data/` folder:
   - `data/application_train.csv` (307,511 x 122)
   - `data/application_test.csv` (48,744 x 121)
   - `data/HomeCredit_columns_description.csv`
3. The first cells of the notebook (Phase 1.1) load the files and check that the shapes match.

## Run

```bash
cd notebooks
jupyter notebook home_credit_default_risk.ipynb
# or run everything headless (about 40 minutes on 2 CPU cores):
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 home_credit_default_risk.ipynb
```

The notebook does not need anything from `src/`. It writes the figures, `leaderboard.csv`, `odds_ratios.csv`, the saved model and the `application_test` predictions to `outputs/`, and the cleaned splits to `data/processed/` (both folders are git-ignored).

## Pipeline summary

1. **Cleaning:** missing-value taxonomy (structural / MAR / MCAR, judged by the default rate when a value is missing vs present), drop > 60% missing and duplicated `_MODE/_MEDI` columns (35 total), `DAYS_EMPLOYED == 365243` → `DAYS_EMPLOYED_ANOM` flag + NaN, days → years, `XNA` handling, 4 missingness flags, winsorize 1/99% + log1p.
2. **Split first:** stratified 70% train / 15% validation / 15% test. All fitted steps live inside a `Pipeline`; the under-sampler only touches training rows.
3. **EDA:** imbalance (11.4 : 1), KDE plots with group medians and single-feature ROC-AUC, default-rate bars with sample counts, correlation ranking + heatmap, multicollinearity audit.
4. **Features:** 9 domain ratios and aggregations; `ColumnTransformer` with One-Hot (low-cardinality), in-fold Target Encoding (`ORGANIZATION_TYPE`) and `StandardScaler`.
5. **Imbalance:** no resampling + threshold tuning on validation (best class-1 F1), or random 1:1 under-sampling of the training folds.
6. **Models:** OLS diagnostic, vanilla / L2 / L1 logistic regression, decision tree (Gini vs entropy, depth tuned), random forest (bagging).
7. **Evaluation:** 5-fold stratified CV, validation-tuned threshold, test metrics, ROC/PR curves, odds ratios, error analysis.

Every technique comes from the CS4048 lectures (L21-L30) or the project manual; Appendix A of the report lists the source of each one.

## Final leaderboard

Ranked by 5-fold stratified CV ROC-AUC. P/R/F1 are for class 1. The tuned threshold is chosen on the validation set.

| # | Model | CV ROC-AUC | Test AUC | F1 @0.50 | Tuned thr. | P / R / F1 @tuned | Log-loss | Brier |
|---|---|---|---|---|---|---|---|---|
| 1 | LR L1 (Lasso) C=0.1, no resampling | 0.7514 ± 0.0063 | 0.7541 | 0.015 | 0.145 | 0.230 / 0.428 / 0.299 | 0.2475 | 0.0681 |
| 2 | LR L2 (Ridge) C=0.01, no resampling | 0.7512 ± 0.0064 | 0.7538 | 0.014 | 0.161 | 0.244 / 0.379 / 0.297 | 0.2476 | 0.0682 |
| 3 | LR vanilla, no resampling | 0.7511 ± 0.0063 | 0.7538 | 0.016 | 0.151 | 0.235 / 0.409 / 0.298 | 0.2476 | 0.0682 |
| 4 | LR vanilla + random under-sampling | 0.7502 ± 0.0066 | 0.7533 | 0.264 | 0.681 | 0.239 / 0.396 / 0.298 | 0.5910 | 0.2023 |
| 5 | Random Forest 300 trees depth=14, no resampling | 0.7497 ± 0.0067 | 0.7530 | 0.000 | 0.142 | 0.237 / 0.413 / 0.301 | 0.2493 | 0.0686 |
| 6 | Decision Tree gini depth=6, no resampling | 0.7236 ± 0.0060 | 0.7261 | 0.036 | 0.147 | 0.213 / 0.422 / 0.284 | 0.2545 | 0.0695 |

Baseline (predict 8.07% for everyone): log-loss 0.2806, Brier 0.0742.

**Final model:** L1 (Lasso) logistic regression, C = 0.1: CV ROC-AUC 0.7514 ± 0.0063, test ROC-AUC 0.7541, tuned F1 0.299 (recall 42.8%, precision 23.0%). The logistic regressions and the random forest are tied within 0.0017 (one CV std ≈ 0.006); the decision tree is clearly weaker. Models trained without resampling are also well calibrated (they beat the baseline log-loss). The risk drivers are explained with the odds ratios of the L2 (Ridge) logistic regression: external credit scores are protective (OR 0.68 per SD for `EXT_SOURCE_3`) and repayment burden raises risk (`AMT_ANNUITY` OR 1.50).
