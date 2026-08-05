# Customer Churn Prediction — Cost-Sensitive Decision Optimization

Portfolio-grade Telco churn system that optimizes for **expected business profit**, not raw
accuracy. A retention team acts on a *decision* — send a \$40 offer or not — and the cost of being
wrong is wildly asymmetric (a missed churner costs \$600 of lifetime value; a wasted offer costs
\$40). Every modeling choice is judged in dollars.

## Business problem
Telecoms lose revenue when customers leave. Reactive win-back is expensive; proactive retention is
cheap **if you target the right customers**. This project predicts churn probability per customer and
converts it into a profit-maximizing act/don't-act decision.

## Dataset
IBM Telco Customer Churn sample — `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`, **7043 rows × 21
columns**, target `Churn` ∈ {Yes, No}, class balance **26.5% churn / 73.5% retained**. Features cover
demographics, account tenure, subscribed services, contract, billing, and charges.

## Installation
```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
```

## Usage
```bash
# 1. (re)generate and execute the analysis notebook end-to-end
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/Churn_Analysis.ipynb

# 2. score a raw customer from Python
python -m src.inference          # runs a built-in example

# 3. optional interactive app
streamlit run app.py
```

## Project structure
```
data/            raw CSV
notebooks/       Churn_Analysis.ipynb  (narrative; imports from src/)
src/             preprocessing, feature_engineering, train, evaluate,
                 explain, business_metrics, inference
models/          persisted pipeline + model_meta.json (tuned threshold)
outputs/plots/   13 saved figures     outputs/reports/  metrics & tables
app.py           Streamlit front-end   build_notebook.py  notebook generator
```

## Methodology (one paragraph per phase)
1. **Data understanding** — 7043×21, no duplicates; `TotalCharges` ships as `object` because 11
   tenure-0 customers have blank strings.
2. **EDA** — churn concentrates in month-to-month contracts, fiber-optic internet, low tenure, high
   monthly charges, and missing add-ons (TechSupport/OnlineSecurity).
3. **Leakage audit** — every one of the 21 columns is a current-state snapshot; only `customerID`
   is dropped. Nothing encodes the outcome, so a suspiciously high AUC would mean a bug, not signal.
4. **Preprocessing** — `TotalCharges` blanks → 0.0 (no billing cycle elapsed); one-hot categoricals;
   scaling only for the linear model. Built as a `ColumnTransformer`, fit on train folds only.
5. **Split** — stratified 80/20 (train/test churn rates 0.2654 / 0.2655).
6. **Cross-validation** — one shared 5-fold `StratifiedKFold` reused across all models.
7. **Baseline (LogReg)** — test ROC AUC **0.843**, PR AUC 0.638, F1 0.579 at the default 0.5.
8. **Advanced models** — RandomForest and XGBoost with hand-justified hyperparameters; CV ROC AUC
   LogReg 0.846 / RF 0.848 / XGB 0.841 — all within ~0.007.
9. **Significance** — paired t-test on per-fold ROC AUC (XGB vs LogReg): t=−2.19, **p=0.094 → not
   significant** at α=0.05. Model choice therefore rests on interpretability/calibration, not AUC.
10. **Imbalance** — class-weight and SMOTE buy recall at a precision cost; we instead keep the plain
    (well-calibrated) XGBoost and handle imbalance at the **decision threshold**.
11. **Interpretability (SHAP)** — global drivers are contract type, tenure, monthly charges — the
    same levers EDA found. Five artifacts + three real TP/FP/FN customer explanations.
12. **Calibration** — Brier score **0.139**, reliability curve near-diagonal → probabilities are
    trustworthy for expected-value math.
13. **Business optimization** — sweep the threshold on expected profit (see key results).
14. **Error analysis** — 10 real misclassified customers with per-row hypotheses; top improvements
    are tenure×contract interactions and behavioral/temporal features (this snapshot has none).
15. **Final model** — plain XGBoost + tuned threshold, persisted with joblib; `predict()` scores a
    raw customer dict end-to-end.

## Key results
| Metric | Value |
|---|---|
| Baseline LogReg ROC AUC (test) | 0.843 |
| Chosen model | XGBoost (SHAP/interaction support; AUC gap to LogReg not significant) |
| Brier score | 0.139 |
| **Profit-optimal threshold** | **0.02** |
| Expected profit @ optimal threshold (1409 test customers) | **\$174,160** |
| Expected profit @ default 0.5 | −\$7,160 |
| Expected profit @ F1-optimal (0.29) | \$95,200 |
| **Uplift vs naive 0.5** | **≈ \$181,320** (~\$129 / customer) |

**The headline business insight (flagged honestly).** Under the fixed economics (offer \$40, CLV
\$600), the break-even churn probability for offering is only ~3% (`40 / (600 + 600)`). So the
profit-optimal policy is to **offer retention to almost every customer with even slight risk** — the
threshold lands at 0.02, and the default 0.5 actually *loses* money by missing too many \$600
churners. The model's real job here is not fine ranking but **excluding the clearly-loyal to save
offer budget**. This conclusion is robust even if offers only work ~30% of the time (break-even
still ~5%); it would shift materially only if the offer were much costlier or CLV much lower. The
`retain_rate` argument in `src/business_metrics.confusion_profit` is the knob to explore that.

## Business insights
- Contract type is the dominant lever — moving customers off month-to-month is worth more than any
  model tweak.
- Fiber-optic + no TechSupport/OnlineSecurity is the classic high-risk profile.
- With cheap offers and high CLV, err heavily toward acting; precision matters far less than recall.

## Future improvements
- **1M rows:** swap per-fold `cross_validate` for out-of-core / distributed training (XGBoost
  `hist`, Spark), sample for SHAP, and cache the fitted preprocessor.
- **Real-time serving:** wrap the joblib pipeline behind a small FastAPI endpoint; the pipeline
  already does all preprocessing, so the payload is the raw customer dict.
- **Drift monitoring:** track feature distributions and churn-rate PSI, alarm on shift, and retrain
  on a monthly cadence (or event-triggered when drift exceeds a threshold).
- **Data:** add behavioral/temporal signals (support tickets, usage trends) — the biggest lift, since
  today's snapshot can't see a customer's trajectory.
