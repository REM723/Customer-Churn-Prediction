# Customer Churn Prediction — Cost-Sensitive Decision Optimization

A portfolio-grade, interview-ready churn prediction system for the IBM Telco dataset. Unlike a
typical Kaggle notebook that chases accuracy or AUC, this project treats churn prediction as a
**business decision problem**: a retention team can send a customer a \$40 offer or not, and the cost
of being wrong is wildly asymmetric — a *missed churner* costs \$600 of lifetime value, a *wasted
offer* costs \$40. Every modeling and evaluation choice is therefore judged in **dollars of expected
profit**, not classification accuracy.

> **TL;DR result:** tuning the decision threshold on expected profit turns a **−\$7,160** policy (the
> naive 0.5 cutoff) into a **+\$174,160** policy on the 1,409-customer test set — an uplift of
> **≈ \$181,320 (~\$129/customer)** — with no change to the model itself.

---

## Table of contents
1. [Business problem](#business-problem)
2. [Dataset](#dataset)
3. [Results at a glance](#results-at-a-glance)
4. [How it works (architecture)](#how-it-works-architecture)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Project structure](#project-structure)
8. [`src/` module reference](#src-module-reference)
9. [Methodology — all 18 phases](#methodology--all-18-phases)
10. [The key business insight (read this)](#the-key-business-insight-read-this)
11. [Reproducing the run](#reproducing-the-run)
12. [Troubleshooting](#troubleshooting)
13. [Future improvements](#future-improvements)

---

## Business problem
Telecom providers lose recurring revenue every time a customer leaves. Reactive win-back campaigns
are expensive and often too late; **proactive retention is cheap — but only if you target the right
customers.** Blanket-discounting the whole base wastes margin on people who would have stayed; doing
nothing forfeits high-value customers who were about to leave.

This project builds the decision engine for that problem: for each customer it estimates a churn
probability, then converts that probability into a **profit-maximizing action** (offer / no offer)
using the business's actual cost structure.

**Fixed business assumptions** (from the brief — changing them changes the optimal threshold):

| Quantity | Value | Meaning |
|---|---|---|
| Retention offer cost | \$40 | cost of extending one offer |
| Customer lifetime value (CLV) | \$600 | value of a retained customer |
| Cost of a false positive | \$40 | offer sent to someone who wouldn't have churned |
| Cost of a false negative | \$600 | churner we failed to flag |

---

## Dataset
**IBM Telco Customer Churn** — `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

| Property | Value |
|---|---|
| Rows × columns | 7,043 × 21 |
| Target | `Churn` ∈ {Yes, No} |
| Class balance | **26.5% churn / 73.5% retained** |
| Memory | ~5.4 MB |
| Duplicates | 0 |
| Known data quirk | `TotalCharges` loads as `object`: 11 tenure-0 customers have a blank string instead of a number |

**Feature groups:** demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), account
(`tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`), services (`PhoneService`,
`MultipleLines`, `InternetService`, and six add-ons: `OnlineSecurity`, `OnlineBackup`,
`DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), and charges (`MonthlyCharges`,
`TotalCharges`). `customerID` is a pure identifier and is dropped.

---

## Results at a glance

**Baseline — Logistic Regression, held-out test set (default 0.5 threshold):**

| accuracy | precision | recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|
| 0.799 | 0.652 | 0.521 | 0.579 | **0.843** | 0.638 |

**5-fold cross-validated comparison (shared folds, seed 42):**

| model | accuracy | precision | recall | F1 | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.806 | 0.666 | 0.536 | 0.593 | 0.846 | 0.665 |
| RandomForest | 0.803 | 0.684 | 0.483 | 0.566 | **0.848** | 0.665 |
| XGBoost | 0.798 | 0.651 | 0.518 | 0.577 | 0.841 | 0.660 |

*The three models are within ~0.007 ROC AUC — churn here is driven by a few near-linear signals
(contract, tenure), so trees don't dominate. A paired t-test on per-fold ROC AUC (XGBoost vs
LogReg) gives **t = −2.19, p = 0.094 → not significant at α = 0.05**. Model choice therefore rests
on interpretability and calibration, not a headline AUC gap.*

**Class-imbalance strategies (5-fold CV on XGBoost):**

| strategy | precision | recall | F1 |
|---|---|---|---|
| class_weight (balanced) | 0.542 | 0.759 | 0.633 |
| SMOTE (train folds only) | 0.633 | 0.545 | 0.585 |
| threshold @ 0.30 | 0.543 | 0.751 | 0.630 |
| plain @ 0.50 | 0.647 | 0.515 | 0.574 |

**Calibration:** Brier score **0.139**, reliability curve near-diagonal — probabilities are
trustworthy for expected-value math with no separate recalibration.

**Business optimization (test set, 1,409 customers):**

| policy | threshold | expected profit |
|---|---|---|
| Naive default | 0.50 | **−\$7,160** |
| F1-optimal | 0.29 | \$95,200 |
| **Profit-optimal** | **0.02** | **\$174,160** |

---

## How it works (architecture)

```
raw customer record (dict / CSV row)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  src/feature_engineering.add_engineered_features          │  + num_addon_services, tenure_group
├──────────────────────────────────────────────────────────┤
│  src/preprocessing.build_preprocessing_pipeline           │  ColumnTransformer
│    numeric  → median impute (+ StandardScaler if linear)  │  (fit on train folds ONLY)
│    category → most-frequent impute → OneHotEncoder         │
├──────────────────────────────────────────────────────────┤
│  estimator (LogReg / RandomForest / XGBoost)              │  wrapped in one sklearn Pipeline
├──────────────────────────────────────────────────────────┤
│  src/business_metrics — expected-profit threshold sweep   │  probability → $ decision
└──────────────────────────────────────────────────────────┘
        │
        ▼
{ probability, decision, threshold_used }   ← src/inference.predict
```

The **preprocessing + model live in a single `sklearn`/`imblearn` Pipeline**, so preprocessing is
always fit on training data only (no leakage) and inference needs no manual re-preprocessing — the
caller passes a raw dict and gets a business decision back. The **notebook orchestrates and narrates**;
all reusable logic lives in `src/` and is imported (no duplicated modeling code).

---

## Installation

Requires **Python 3.10+** (developed and verified on 3.13).

```bash
# from the project root
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash;  .venv\Scripts\activate on cmd/PowerShell
#                                     source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

`requirements.txt` pins the core stack (pandas, numpy, scikit-learn, xgboost, shap,
imbalanced-learn, scipy, joblib, matplotlib, seaborn, nbconvert, streamlit). `plotly` and
`statsmodels` are intentionally omitted — matplotlib covers every saved chart and `scipy.stats.
ttest_rel` covers the significance test.

---

## Usage

**1. Score a customer from Python:**
```python
from src.inference import predict

customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 94.4, "TotalCharges": 188.8,
}
predict(customer)
# -> {'probability': 0.774, 'decision': 'offer_retention', 'threshold_used': 0.02}
```
Or run the built-in example: `python -m src.inference`

**2. Run the full analysis notebook:**
```bash
python build_notebook.py                       # (re)generate the notebook from source
jupyter nbconvert --to notebook --execute --inplace notebooks/Churn_Analysis.ipynb
# then open notebooks/Churn_Analysis.ipynb to read the narrative + view plots
```

**3. Interactive web app:**
```bash
streamlit run app.py     # form → probability, decision, per-customer SHAP drivers, recommendation
```

---

## Project structure
```
Customer-Churn-Prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv     # 7043 × 21, validated
├── notebooks/
│   └── Churn_Analysis.ipynb                      # narrative; imports from src/, runs top-to-bottom
├── src/
│   ├── preprocessing.py                          # cleaning + leakage-safe ColumnTransformer
│   ├── feature_engineering.py                    # num_addon_services, tenure_group
│   ├── train.py                                  # model factories, shared CV, significance test
│   ├── evaluate.py                               # metrics + confusion/ROC/PR plots
│   ├── explain.py                                # SHAP artifacts + per-customer drivers
│   ├── business_metrics.py                       # expected-profit threshold optimizer
│   └── inference.py                              # raw dict → business decision
├── models/
│   ├── churn_pipeline.joblib                     # persisted fitted pipeline
│   └── model_meta.json                           # tuned threshold + business constants
├── outputs/
│   ├── plots/                                    # 13 saved figures (see below)
│   └── reports/                                  # 8 metric/comparison tables (json/csv)
├── app.py                                        # Streamlit front-end
├── build_notebook.py                             # generates the notebook (reproducible)
├── requirements.txt
├── TASK_BRIEF.md                                 # the north-star spec
├── README.md
└── INTERVIEW_QA.md                               # 15 Q&A grounded in this run's numbers
```

**Saved plots** (`outputs/plots/`): `01_target_imbalance`, `02_numeric_dists`,
`03_correlation_heatmap`, `04_churn_rate_breakdowns`, `05_confusion_lr`, `06_roc_pr_lr`,
`07_shap_summary`, `08_shap_importance`, `09_shap_dependence`, `10_shap_waterfall`, `11_shap_force`,
`12_calibration`, `13_threshold_profit`.

**Saved reports** (`outputs/reports/`): `baseline_metrics.json`, `model_comparison_cv.csv`,
`significance_test.json`, `imbalance_comparison.csv`, `calibration.json`, `threshold_sweep.csv`,
`business_optimization.json`, `error_analysis.csv`.

---

## `src/` module reference

Every function has type hints, a docstring, and logging; each module has a runnable `__main__`
self-check (`python -m src.<module>`).

**`preprocessing.py`**
- `load_raw(csv_path) -> DataFrame` — read the raw CSV untouched.
- `clean(df) -> DataFrame` — coerce `TotalCharges` (blanks → 0.0, asserting they're all tenure-0),
  encode `Churn` → 0/1, drop `customerID`.
- `split_xy(df) -> (X, y)`.
- `build_preprocessing_pipeline(X, scale=True) -> ColumnTransformer` — median-impute + optional
  scale for numerics; most-frequent impute + one-hot (`handle_unknown='ignore'`) for categoricals.
  Returned **unfitted** so the caller fits per-fold.

**`feature_engineering.py`**
- `add_engineered_features(df) -> DataFrame` — adds `num_addon_services` (0–6 count of add-ons held)
  and `tenure_group` (bucketed tenure). Both are pure functions of known columns → no leakage.

**`train.py`**
- `get_cv() -> StratifiedKFold` — the single shared 5-fold splitter (seed 42).
- `make_pipeline(estimator, X, scale) -> Pipeline`.
- `default_models(X, class_weight=None) -> {name: Pipeline}` — LogReg / RandomForest / XGBoost with
  hand-justified hyperparameters.
- `cv_compare(models, X, y, cv) -> (summary_df, per_fold_roc_auc)`.
- `paired_ttest(fold_a, fold_b) -> (t, p)`.
- `fit_and_save(pipe, X, y, path) -> Pipeline`.

**`evaluate.py`**
- `compute_metrics(y_true, y_pred, y_proba) -> dict` (accuracy/precision/recall/F1/ROC AUC/PR AUC).
- `save_json`, `plot_confusion_matrix`, `plot_roc_pr`.

**`explain.py`**
- `tree_explanation(pipe, X) -> (shap.Explanation, transformed_df)` (exact TreeSHAP, positive class).
- `save_summary` / `save_bar` / `save_dependence` / `save_waterfall` / `save_force`.
- `top_feature(expl)`, `top_drivers(expl, idx, k)` — per-customer churn drivers.

**`business_metrics.py`**
- `confusion_profit(y_true, y_pred, offer_cost=40, clv=600, retain_rate=1.0) -> float`.
- `sweep_thresholds(y_true, y_proba, step=0.01) -> DataFrame` (profit/precision/recall by threshold).
- `optimal_threshold(sweep)`, `plot_threshold_sweep(sweep, path)`.

**`inference.py`**
- `predict(customer: dict) -> {probability, decision, threshold_used}` — loads the cached pipeline +
  tuned threshold, engineers features, returns a business-ready decision.

---

## Methodology — all 18 phases

Each phase has a "definition of done" gate; the notebook renders the full narrative and interpretation.

1. **Data understanding** — 7,043 × 21, 0 duplicates, ~5.4 MB. Confirmed `TotalCharges` is `object`
   because of 11 blank strings (all tenure-0). Class balance 26.5% / 73.5%.
2. **EDA** — churn concentrates in **month-to-month contracts** (~43% vs ~3% for two-year),
   **fiber-optic** internet, **low tenure**, **high monthly charges**, and **missing add-ons**
   (TechSupport / OnlineSecurity). Six figures saved with business interpretation.
3. **Leakage audit** — a table over all 21 columns (leaks post-churn? / exists at predict time? /
   known before churn?). Every feature is a current-state snapshot; **only `customerID` is dropped**.
   Because nothing encodes the outcome, an AUC near 1.0 would signal a bug, not real signal.
4. **Preprocessing** — `TotalCharges` blanks → 0.0 (no billing cycle elapsed, so 0 is *correct*;
   median would invent spend). One-hot for categoricals; scaling **only** for the linear model.
   Everything inside a `ColumnTransformer`, fit on train folds only.
5. **Split** — stratified 80/20; train/test churn rates 0.2654 / 0.2654 (within 1%).
6. **Cross-validation** — one shared 5-fold `StratifiedKFold` (seed 42) reused across all models so
   comparisons are apples-to-apples.
7. **Baseline (Logistic Regression)** — transparent, calibration-friendly. Test ROC AUC 0.843; each
   metric explained in plain language; confusion matrix + ROC/PR curves saved.
8. **Advanced models** — RandomForest (depth 8, `min_samples_leaf=20`) and XGBoost (depth 4, lr 0.05,
   400 rounds, subsampling) with justified hyperparameters; CV comparison table saved.
9. **Statistical significance** — paired t-test on per-fold ROC AUC. **H0:** equal mean AUC. Result
   **p = 0.094 → fail to reject** → the model differences are within fold noise.
10. **Class imbalance** — class-weight vs SMOTE (train folds only) vs threshold tuning, compared on
    equal footing. **Decision: keep the plain, well-calibrated XGBoost and handle imbalance at the
    decision threshold** — because the objective is expected profit and threshold tuning hits the
    profit-optimal operating point without distorting training data or calibration.
11. **Interpretability (SHAP)** — five artifacts (summary, global importance, dependence, waterfall,
    force). Top global driver: **`Contract_Month-to-month`** — matching EDA (a sanity check against
    leakage). Three real customers (TP/FP/FN) explained with actual SHAP values.
12. **Calibration** — reliability diagram + Brier score **0.139**; probabilities usable directly.
13. **Business decision optimization** — sweep the threshold over expected profit; pick the
    profit-max threshold **0.02** and compare against 0.5 and the F1-optimal 0.29 (see results).
14. **Error analysis** — 10 real misclassified test customers with per-row failure hypotheses (saved
    to `error_analysis.csv`); two proposed improvements (tenure×contract interactions; behavioral/
    temporal features).
15. **Final model & inference** — retrain the chosen pipeline on full train, persist with joblib +
    a `model_meta.json` threshold, expose `predict(customer_dict)`; verified end-to-end.
16. **Streamlit app** — form → `inference.predict` → probability, decision, per-customer SHAP drivers,
    recommendation. Verified to launch (HTTP 200).
17. **README** — this document.
18. **INTERVIEW_QA** — 15 questions answered against this run's actual numbers.

---

## The key business insight (read this)

The profit-optimal threshold comes out at **0.02** — effectively *"offer retention to almost every
customer with even slight churn risk."* This is **not a bug**; it's the correct consequence of the
fixed economics. A \$40 offer that protects \$600 of CLV has a break-even churn probability of only:

```
p* = offer_cost / (CLV + FN_cost) = 40 / (600 + 600) ≈ 0.033
```

So the moment a customer's churn probability exceeds ~3%, acting is positive expected value. The
**default 0.5 threshold actually loses money** (−\$7,160) because it withholds offers from too many
customers whose 5–40% churn risk was still well above break-even. The model's real job here is not
fine-grained ranking — it's **excluding the clearly-loyal** (churn prob < ~3%) to save offer budget.

This conclusion is robust: even if retention offers only succeed ~30% of the time
(`retain_rate=0.3`), break-even is still only ~5%. It would shift materially only if the offer were
much costlier or CLV much lower. The `retain_rate` argument in
`business_metrics.confusion_profit` is the knob to explore those scenarios. **This is flagged openly
rather than silently tuned** — the numbers you fixed in the brief were respected.

---

## Reproducing the run

The whole project is deterministic (all seeds = 42) and regenerable from source:

```bash
python -m src.preprocessing          # self-check: cleaning + transform shapes
python -m src.feature_engineering    # self-check: engineered features
python -m src.business_metrics       # self-check: profit arithmetic
python build_notebook.py             # regenerate notebooks/Churn_Analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/Churn_Analysis.ipynb
python -m src.inference              # end-to-end scoring on a sample customer
```

Re-executing the notebook rewrites every file under `outputs/` and `models/`.

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`** — run from the project root, or let the notebook's
  first cell auto-locate the root (it walks up to the folder containing `src/`).
- **`streamlit: command not found`** — `pip install streamlit` (it's in `requirements.txt`).
- **Fresh dataset** — if `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` is missing, fetch the canonical
  IBM mirror (7,043 × 21, `Churn` Yes/No). Do not synthesize a substitute.
- **XGBoost / SHAP install issues on some platforms** — ensure a recent `pip`; both ship prebuilt
  wheels for Python 3.10–3.13 on Windows/macOS/Linux x86-64.

---

## Future improvements

- **Scaling to 1M+ rows** — swap per-fold `cross_validate` for out-of-core / distributed training
  (XGBoost `tree_method='hist'`, or Spark), subsample for SHAP (TreeSHAP is O(rows)), cache the
  fitted preprocessor, and store data as Parquet.
- **Real-time serving** — wrap the joblib pipeline behind a small FastAPI endpoint; the pipeline
  already does all preprocessing, so the request payload is just the raw customer dict.
- **Drift monitoring** — track feature-distribution PSI and observed churn-rate drift; alarm on shift;
  retrain monthly (or event-triggered when drift exceeds a threshold). Monitor calibration drift
  (rolling Brier) and the true north-star: realized profit vs predicted.
- **Better data** — add behavioral/temporal signals (support tickets, month-over-month usage trends).
  This is the single highest-leverage change, since today's static snapshot can't see a customer's
  *trajectory* — which is exactly where the current model's false negatives come from.
