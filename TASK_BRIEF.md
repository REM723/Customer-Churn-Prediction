# CLAUDE CODE TASK BRIEF — Customer Churn Prediction (Cost-Sensitive Decision Optimization)

Production-grade, interview-ready churn prediction system. Business goal: predict Telco
customer churn while **optimizing for expected business profit, not raw accuracy**.

This file is the north star for the project — every phase below is executed in order, with a
"Definition of Done" gate before moving on.

## Non-negotiable rules
- No placeholder code / TODO / `pass` stubs. Every function implemented and executed once.
- Verify by running, not inspection.
- Persist real artifacts: plots → `outputs/plots/`, tables → `outputs/reports/`, models → `models/`.
- Fail loudly on implausible metrics (AUC=1.0, one feature at 100% importance ⇒ leakage).
- Modular first: logic in `src/*.py`, notebook imports and narrates.
- Type hints, docstrings, logging, PEP8 in `src/`.
- Commit after each phase.

## Fixed business assumptions (Phase 13)
- Retention offer cost: **$40**
- Customer lifetime value: **$600**
- Cost of false positive (needless offer): **$40**
- Cost of false negative (missed churner): **$600**

## Dataset
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — IBM Telco sample, 7043 rows × 21 cols, `Churn` ∈ {Yes,No}.

## Phases
1. Data understanding — shape, dtypes, nulls, dups, class balance, memory, nunique, describe. Call out `TotalCharges` loaded as object.
2. EDA — target imbalance, hist+box for MonthlyCharges/TotalCharges/tenure, correlation heatmap, churn-rate breakdowns (Contract, PaymentMethod, InternetService, SeniorCitizen, Partner, Dependents, TechSupport, OnlineSecurity, PaperlessBilling). Save every chart + interpretation.
3. Data leakage audit — table over 100% of raw columns, keep/drop + reason.
4. Preprocessing (`src/preprocessing.py`) — `TotalCharges` coerce+impute, encoding per feature type, scaling only where needed. `build_preprocessing_pipeline()` via ColumnTransformer, fit on train only.
5. Train/test split — stratified 80/20, class ratios match within ~1%.
6. Cross-validation — 5-fold StratifiedKFold, same splitter/seed reused everywhere.
7. Baseline — LogisticRegression; accuracy/precision/recall/F1/ROC AUC/PR AUC + confusion matrix; save `baseline_metrics.json`.
8. Advanced models — RandomForest + XGBoost, justified hyperparams; CV comparison table saved.
9. Statistical significance — paired test across CV folds, p-value, conclusion at α=0.05.
10. Class imbalance — class_weight vs SMOTE (train folds only) vs threshold tuning; pick one with reasoning.
11. Interpretability (`src/explain.py`, SHAP) — summary, global importance, dependence, waterfall, force plots + 3 real customer explanations (TP/FP/FN).
12. Calibration — reliability diagram + Brier score for chosen model.
13. Business optimization (`src/business_metrics.py`) — expected-profit vs threshold sweep; profit-max threshold vs 0.5/F1.
14. Error analysis — ≥10 misclassified customers with per-row hypotheses + 2 improvements.
15. Final model + inference — retrain on full train, joblib persist, `predict(customer_dict)`.
16. (Optional) Streamlit app.
17. README.md.
18. INTERVIEW_QA.md.

## Deliverable checklist
- [ ] data CSV validated
- [ ] all `src/*.py` implemented + exercised by notebook
- [ ] `notebooks/Churn_Analysis.ipynb` runs top-to-bottom
- [ ] `outputs/plots/` has every chart (Phases 2,8,11,12,13)
- [ ] `outputs/reports/` has metric/comparison tables
- [ ] `models/` has final pipeline
- [ ] README.md + INTERVIEW_QA.md specific to actual results
- [ ] git history is phase-by-phase
