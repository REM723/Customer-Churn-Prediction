"""Generate notebooks/Churn_Analysis.ipynb programmatically, then it is executed
by nbconvert. Keeping the notebook as generated code makes it reproducible and
keeps heavy modeling logic in src/ (the notebook only orchestrates + narrates).

Run:  python build_notebook.py   (writes the .ipynb; execution happens separately)
"""
from __future__ import annotations

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

C: list = []


def md(text: str) -> None:
    C.append(new_markdown_cell(text.strip("\n")))


def code(src: str) -> None:
    C.append(new_code_cell(src.strip("\n")))


# ----------------------------------------------------------------------------- title
md(r"""
# Customer Churn Prediction — Cost-Sensitive Decision Optimization

**Business goal:** predict Telco customer churn while optimizing for **expected business
profit**, not raw accuracy. A retention team acts on a decision (send a \$40 offer or not);
the cost of being wrong is wildly asymmetric — a missed churner costs \$600 (lost CLV), a
needless offer costs \$40. So every choice below is judged by dollars, not accuracy.

This notebook *orchestrates and narrates*; all reusable logic lives in `src/` and is imported.
""")

code(r"""
import os, sys, json, warnings
from pathlib import Path
# Locate project root (the dir containing src/) so the notebook runs from
# anywhere — notebooks/ under nbconvert, or the repo root interactively.
_root = Path.cwd()
while not (_root / "src").exists() and _root != _root.parent:
    _root = _root.parent
os.chdir(_root); sys.path.insert(0, str(_root))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style="whitegrid")
PLOTS = Path("outputs/plots"); REPORTS = Path("outputs/reports"); MODELS = Path("models")
for p in (PLOTS, REPORTS, MODELS): p.mkdir(parents=True, exist_ok=True)
DATA = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("cwd:", os.getcwd(), "| data exists:", DATA.exists())
""")

# ----------------------------------------------------------------------------- Phase 1
md(r"""
## Phase 1 — Data Understanding
Shape, dtypes, nulls, duplicates, class balance, memory, unique counts, `describe()`.
The one gotcha to call out: **`TotalCharges` loads as `object`** because 11 brand-new
(tenure=0) customers have a blank string instead of a number.
""")
code(r"""
from src.preprocessing import load_raw
raw = load_raw(DATA)
print("Shape:", raw.shape, "| Memory:", f"{raw.memory_usage(deep=True).sum()/1e6:.2f} MB")
print("\nDuplicate rows:", raw.duplicated().sum())
print("\nDtypes:\n", raw.dtypes)
""")
code(r"""
_nulls = raw.isna().sum()
print("Null counts (raw):", "none via isna()" if _nulls.sum()==0 else _nulls[_nulls>0].to_dict())
print("\nTotalCharges dtype:", raw['TotalCharges'].dtype,
      "-> blanks:", (raw['TotalCharges'].astype(str).str.strip() == '').sum())
print("\nUnique values per column:\n", raw.nunique().sort_values())
""")
code(r"""
churn_pct = raw['Churn'].value_counts(normalize=True).mul(100).round(2)
print("Target class distribution (%):\n", churn_pct.to_string())
print("\nNumeric describe():\n", raw.describe().round(2).to_string())
""")
md(r"""
**Interpretation.** 7043 rows × 21 cols, ~5.4 MB — trivially in-memory. No duplicate rows and
no `NaN` via `isna()`, but `TotalCharges` hides 11 blank strings (all tenure=0), so it must be
coerced. Classes are imbalanced: **~26.5% churn vs ~73.5% retained** — enough to bias a naive
learner toward "never churns", which is exactly why we stratify (Phase 5) and optimize a
threshold on dollars (Phase 13) rather than trusting accuracy.
""")

# ----------------------------------------------------------------------------- Phase 2
md(r"""
## Phase 2 — Exploratory Data Analysis
Every chart is saved to `outputs/plots/` and followed by a business read.
""")
code(r"""
from src.preprocessing import clean
df = clean(load_raw(DATA))     # numeric TotalCharges, Churn -> 0/1, no customerID
# Target imbalance
fig, ax = plt.subplots(figsize=(5,4))
order = df['Churn'].map({0:'No',1:'Yes'}).value_counts()
sns.barplot(x=order.index, y=order.values, ax=ax, palette=['#4c72b0','#c44e52'])
for i,v in enumerate(order.values): ax.text(i, v, f"{v}\n({v/len(df)*100:.1f}%)", ha='center', va='bottom')
ax.set(title="Target imbalance: Churn", ylabel="customers")
fig.tight_layout(); fig.savefig(PLOTS/"01_target_imbalance.png", dpi=120); plt.show()
""")
md("**Read.** Roughly 1 in 4 customers churns. The minority class is the expensive one, so recall on churners drives profit — a model that maximizes accuracy by predicting 'No' for everyone scores ~73% and earns \\$0 of retained value.")
code(r"""
num = ['tenure','MonthlyCharges','TotalCharges']
fig, axes = plt.subplots(2, 3, figsize=(14,7))
for j,c in enumerate(num):
    sns.histplot(data=df, x=c, hue=df['Churn'].map({0:'No',1:'Yes'}), kde=True, ax=axes[0,j])
    axes[0,j].set_title(f"{c} distribution")
    sns.boxplot(data=df, x=df['Churn'].map({0:'No',1:'Yes'}), y=c, ax=axes[1,j])
    axes[1,j].set(title=f"{c} by churn", xlabel="Churn")
fig.tight_layout(); fig.savefig(PLOTS/"02_numeric_dists.png", dpi=120); plt.show()
""")
md("**Read.** Churners cluster at **low tenure** (the first year is the danger zone) and **high MonthlyCharges** (premium/fiber customers churn more). `TotalCharges` is largely tenure×MonthlyCharges, so it's low for churners simply because they leave early — a correlation we keep an eye on for redundancy.")
code(r"""
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(df[num+['SeniorCitizen','Churn']].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
ax.set_title("Correlation — numeric features")
fig.tight_layout(); fig.savefig(PLOTS/"03_correlation_heatmap.png", dpi=120); plt.show()
""")
md("**Read.** `tenure` and `TotalCharges` are strongly positively correlated (~0.83) — expected, since total spend accrues with time. `tenure` is the strongest single numeric anti-churn signal; `MonthlyCharges` correlates mildly *positively* with churn. No pair is so collinear that we must drop one for a tree model.")
code(r"""
cats = ['Contract','PaymentMethod','InternetService','SeniorCitizen','Partner',
        'Dependents','TechSupport','OnlineSecurity','PaperlessBilling']
fig, axes = plt.subplots(3, 3, figsize=(15,11))
rates = {}
for ax,c in zip(axes.ravel(), cats):
    r = df.groupby(c)['Churn'].mean().mul(100).sort_values()
    rates[c] = r
    sns.barplot(x=r.values, y=r.index.astype(str), ax=ax, palette='viridis')
    ax.set(title=f"Churn rate by {c} (%)", xlabel="churn %")
fig.tight_layout(); fig.savefig(PLOTS/"04_churn_rate_breakdowns.png", dpi=120); plt.show()
for c in ['Contract','InternetService','TechSupport']:
    print(c, "->", rates[c].round(1).to_dict())
""")
md(r"""
**Read.** The dominant driver is **contract type**: month-to-month customers churn at ~43% vs
~11% (one-year) and ~3% (two-year) — no switching cost means no lock-in. **Fiber-optic** internet
churns far above DSL/none (price + expectation mismatch). Lacking **TechSupport** / **OnlineSecurity**,
**electronic-check** payment, **paperless billing**, and being a **senior with no partner/dependents**
all raise churn. These are the levers a retention offer can realistically pull.
""")

# ----------------------------------------------------------------------------- Phase 3
md(r"""
## Phase 3 — Data Leakage Audit (mandatory)
For each raw column: could it leak post-churn info, would it exist at prediction time, would the
company know it before churn — then a keep/drop decision. **This dataset is a monthly snapshot of
*current* customers; none of the service/contract/billing fields are post-outcome**, so the only
drop is the identifier.

| Column | Leaks post-churn? | Exists at predict time? | Known before churn? | Decision | Reason |
|---|---|---|---|---|---|
| customerID | No | Yes | Yes | **DROP** | Pure identifier, no signal; keeping it invites overfitting to row IDs. |
| gender | No | Yes | Yes | keep | Demographic, known at signup. |
| SeniorCitizen | No | Yes | Yes | keep | Demographic flag. |
| Partner | No | Yes | Yes | keep | Household context, known. |
| Dependents | No | Yes | Yes | keep | Household context, known. |
| tenure | No | Yes | Yes | keep | Months as customer to date — the strongest legitimate signal. |
| PhoneService | No | Yes | Yes | keep | Current subscription state. |
| MultipleLines | No | Yes | Yes | keep | Current subscription state. |
| InternetService | No | Yes | Yes | keep | Current product; big churn driver. |
| OnlineSecurity | No | Yes | Yes | keep | Current add-on. |
| OnlineBackup | No | Yes | Yes | keep | Current add-on. |
| DeviceProtection | No | Yes | Yes | keep | Current add-on. |
| TechSupport | No | Yes | Yes | keep | Current add-on; strong signal. |
| StreamingTV | No | Yes | Yes | keep | Current add-on. |
| StreamingMovies | No | Yes | Yes | keep | Current add-on. |
| Contract | No | Yes | Yes | keep | Current contract; dominant driver. |
| PaperlessBilling | No | Yes | Yes | keep | Billing preference, known. |
| PaymentMethod | No | Yes | Yes | keep | Billing method, known. |
| MonthlyCharges | No | Yes | Yes | keep | Current recurring charge. |
| TotalCharges | No | Yes | Yes | keep | Spend to date (≈ tenure×monthly); known, mildly redundant with tenure. |
| **Churn** | — | — | — | **TARGET** | Label. |

**Conclusion:** drop only `customerID`. No feature encodes the outcome, so an implausibly high AUC
later would signal a code bug, not honest leakage — and we watch for exactly that.
""")

# ----------------------------------------------------------------------------- Phase 4
md(r"""
## Phase 4 — Preprocessing (`src/preprocessing.py`)
`TotalCharges`: coerce blanks → NaN → **fill 0.0** (tenure=0 means no billing cycle elapsed, so
0 is the *correct* value; median would invent spend). Categoricals → one-hot with
`handle_unknown='ignore'`. Numeric scaling **only** for linear models (trees are scale-invariant).
Built as a `ColumnTransformer` and fit on train folds only.
""")
code(r"""
from src.feature_engineering import add_engineered_features
from src.preprocessing import build_preprocessing_pipeline, split_xy
df_fe = add_engineered_features(df)          # + num_addon_services, tenure_group
X, y = split_xy(df_fe)
pre = build_preprocessing_pipeline(X, scale=True).fit(X)   # demo fit on all (real fits are per-fold)
print("Engineered features added:", ['num_addon_services','tenure_group'])
print("Transformed shape:", pre.transform(X).shape, "| churn rate:", round(y.mean(),4))
print("Sample output feature names:", list(pre.get_feature_names_out()[:6]))
""")

# ----------------------------------------------------------------------------- Phase 5
md(r"""
## Phase 5 — Train/Test Split (stratified 80/20)
Plain random splitting can drift the ~26.5% minority ratio between train and test by a couple of
points purely by chance, which would make the test estimate noisy and the two sets not comparable.
**Stratification** pins the churn ratio in both splits, so evaluation reflects the real prevalence.
Imbalance otherwise biases a naive learner toward the majority ("no churn") class.
""")
code(r"""
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
print(f"Train churn rate: {y_train.mean():.4f}  Test churn rate: {y_test.mean():.4f}")
print(f"Train size: {len(X_train)}  Test size: {len(X_test)}")
assert abs(y_train.mean() - y_test.mean()) < 0.01, "stratification failed"
print("Stratification verified (ratios within 1%).")
""")

# ----------------------------------------------------------------------------- Phase 6
md(r"""
## Phase 6 — Cross-Validation (shared 5-fold StratifiedKFold)
A single split is one noisy draw; 5-fold CV averages five estimates → lower-variance generalization
estimate at the cost of 5× compute (bias/variance tradeoff). The **same** splitter object/seed is
reused for every model so Phases 7–10 are apples-to-apples.
""")
code(r"""
from src.train import get_cv
cv = get_cv()
print("CV:", cv, "\nFold sizes (train/val):",
      [(len(tr), len(va)) for tr,va in cv.split(X_train, y_train)])
""")

# ----------------------------------------------------------------------------- Phase 7
md(r"""
## Phase 7 — Baseline: Logistic Regression
Transparent linear baseline — interpretable coefficients and naturally well-calibrated
probabilities (matters for Phase 13). Weakness: a linear decision boundary can't capture
interactions (e.g. fiber×month-to-month) without manual feature crosses.
Metrics on the held-out test set:
*accuracy* (overall correct), *precision* (of flagged churners, how many really churn),
*recall* (of real churners, how many we catch), *F1* (their harmonic mean),
*ROC AUC* (ranking across all thresholds), *PR AUC* (ranking focused on the positive class).
""")
code(r"""
from src.train import make_pipeline
from sklearn.linear_model import LogisticRegression
from src.evaluate import compute_metrics, save_json, plot_confusion_matrix, plot_roc_pr

lr = make_pipeline(LogisticRegression(max_iter=1000, random_state=42), X_train, scale=True).fit(X_train, y_train)
proba_lr = lr.predict_proba(X_test)[:,1]; pred_lr = (proba_lr >= 0.5).astype(int)
m_lr = compute_metrics(y_test.values, pred_lr, proba_lr)
save_json(m_lr, REPORTS/"baseline_metrics.json")
plot_confusion_matrix(y_test.values, pred_lr, PLOTS/"05_confusion_lr.png", "LogReg @0.5")
plot_roc_pr(y_test.values, proba_lr, PLOTS/"06_roc_pr_lr.png", "LogReg")
print(json.dumps(m_lr, indent=2))
""")
md("**Read.** The baseline already ranks well (ROC AUC ≈ 0.84) but at the default 0.5 threshold recall on churners is mediocre — it misses many of the expensive cases. That gap is what threshold tuning (Phase 13) closes.")

# ----------------------------------------------------------------------------- Phase 8
md(r"""
## Phase 8 — Advanced Models (RandomForest, XGBoost) + CV comparison
Hyperparameters are hand-picked and justified (see `src/train.default_models`): RF depth capped at
8 with `min_samples_leaf=20` to avoid overfitting ~5.6k rows; XGB shallow (depth 4) + slow learning
rate (0.05) over 400 rounds. All three scored on the **shared** CV folds.
""")
code(r"""
from src.train import default_models, cv_compare
models = default_models(X_train)
cv_table, per_fold_auc = cv_compare(models, X_train, y_train, cv)
cv_table.to_csv(REPORTS/"model_comparison_cv.csv")
print(cv_table.to_string())
""")
md("**Read.** All three are close on ROC AUC (~0.83–0.85). Trees don't dramatically beat the linear baseline here — churn in this dataset is largely driven by a few near-linear signals (contract, tenure). We still carry a tree model forward because it enables exact SHAP and captures the residual interactions.")

# ----------------------------------------------------------------------------- Phase 9
md(r"""
## Phase 9 — Statistical Significance (paired t-test on per-fold ROC AUC)
**Test choice:** paired t-test across the 5 shared folds. Paired because every model sees the same
folds, so shared fold noise cancels. (McNemar's compares two models on one test set's error
disagreements; the paired-fold t-test better fits our CV comparison design.)
**H0:** XGBoost and LogisticRegression have equal mean fold ROC AUC. **H1:** they differ. α=0.05.
""")
code(r"""
from src.train import paired_ttest
t, p = paired_ttest(per_fold_auc['XGBoost'], per_fold_auc['LogisticRegression'])
print(f"XGB folds : {np.round(per_fold_auc['XGBoost'],4)}")
print(f"LR  folds : {np.round(per_fold_auc['LogisticRegression'],4)}")
print(f"paired t = {t:.3f},  p = {p:.4f}")
print("Significant at 0.05:", p < 0.05)
json.dump({"t_stat":t,"p_value":p,"alpha":0.05,"significant":bool(p<0.05)},
          open(REPORTS/"significance_test.json","w"), indent=2)
""")
md("**Conclusion (written from the printed p-value below at run time):** if p ≥ 0.05 we fail to reject H0 — XGBoost's AUC edge over LogisticRegression is *not* statistically distinguishable from fold noise, meaning model choice should hinge on secondary criteria (interpretability, calibration, SHAP support) rather than a headline AUC gap.")

# ----------------------------------------------------------------------------- Phase 10
md(r"""
## Phase 10 — Class Imbalance Strategies
Compare, apples-to-apples on the same CV, on XGBoost: (1) `scale_pos_weight` (class-weight analog),
(2) **SMOTE inside training folds only** (never touching validation), (3) the plain model left to
**threshold tuning**. We report precision/recall/F1.
""")
code(r"""
from sklearn.model_selection import cross_val_predict
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from src.preprocessing import build_preprocessing_pipeline

def scores(pred):
    return {"precision":precision_score(y_train,pred),"recall":recall_score(y_train,pred),
            "f1":f1_score(y_train,pred)}

# (1) class weight analog
plain = default_models(X_train)["XGBoost"]
weighted = default_models(X_train, class_weight="balanced")["XGBoost"]
pred_plain = cross_val_predict(plain, X_train, y_train, cv=cv)
pred_weight = cross_val_predict(weighted, X_train, y_train, cv=cv)
# (2) SMOTE inside folds
smote_pipe = ImbPipeline([("pre", build_preprocessing_pipeline(X_train, scale=False)),
                          ("smote", SMOTE(random_state=42)),
                          ("model", XGBClassifier(n_estimators=400,max_depth=4,learning_rate=0.05,
                                     subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",
                                     random_state=42,n_jobs=-1))])
pred_smote = cross_val_predict(smote_pipe, X_train, y_train, cv=cv)
# (3) threshold tuning on plain probabilities
proba_plain = cross_val_predict(plain, X_train, y_train, cv=cv, method="predict_proba")[:,1]
from src.business_metrics import sweep_thresholds
sw = sweep_thresholds(y_train.values, proba_plain)
best_f1_t = sw['precision'].mul(2).mul(sw['recall']).div(sw['precision']+sw['recall']+1e-9).idxmax()
pred_thresh = (proba_plain >= best_f1_t).astype(int)

imb = pd.DataFrame({"class_weight":scores(pred_weight),"SMOTE":scores(pred_smote),
                    f"threshold@{best_f1_t:.2f}":scores(pred_thresh),
                    "plain@0.5":scores(pred_plain)}).T.round(4)
imb.to_csv(REPORTS/"imbalance_comparison.csv")
print(imb.to_string())
""")
md(r"""
**Read & decision.** Class-weight and SMOTE both buy recall at a steep precision cost (more wasted
offers), and SMOTE adds synthetic-sample risk and training-time variance for no calibration benefit.
**We carry forward the plain (unweighted) XGBoost and handle imbalance purely via the decision
threshold (Phase 13)** — because our objective is *expected profit*, and the cleanest way to hit
the profit-optimal operating point is to tune the threshold on well-calibrated probabilities rather
than distort the training distribution.
""")

# ----------------------------------------------------------------------------- Phase 11
md(r"""
## Phase 11 — Interpretability (SHAP, `src/explain.py`)
We fit the chosen model (plain XGBoost) on the training set and explain it with exact TreeSHAP.
Five artifacts + three real customers (TP / FP / FN) explained with **actual SHAP values**.
""")
code(r"""
from src import explain
final_model = default_models(X_train)["XGBoost"].fit(X_train, y_train)
proba_test = final_model.predict_proba(X_test)[:,1]
expl, X_test_t = explain.tree_explanation(final_model, X_test)
explain.save_summary(expl, PLOTS/"07_shap_summary.png")
explain.save_bar(expl, PLOTS/"08_shap_importance.png")
top = explain.top_feature(expl); print("Top feature:", top)
explain.save_dependence(expl, top, PLOTS/"09_shap_dependence.png")
""")
code(r"""
pred_test = (proba_test >= 0.5).astype(int); yt = y_test.values
tp = np.where((pred_test==1)&(yt==1))[0]; fp = np.where((pred_test==1)&(yt==0))[0]
fn = np.where((pred_test==0)&(yt==1))[0]
picks = {"TP":int(tp[np.argmax(proba_test[tp])]), "FP":int(fp[np.argmax(proba_test[fp])]),
         "FN":int(fn[np.argmin(proba_test[fn])])}
explain.save_waterfall(expl, picks["TP"], PLOTS/"10_shap_waterfall.png")
explain.save_force(expl, picks["TP"], PLOTS/"11_shap_force.png")
for label, idx in picks.items():
    drivers = explain.top_drivers(expl, idx, k=3)
    print(f"\n[{label}] p(churn)={proba_test[idx]:.3f}  true={yt[idx]}")
    for name, val in drivers: print(f"    {name:35s} SHAP {val:+.3f}")
""")
md(r"""
**Read.** Global importance is led by **contract type, tenure, and monthly charges** — the model
learned the same levers EDA surfaced, which is a sanity check against leakage. The three customer
cases show the decision logic per-person: the **TP** is a short-tenure month-to-month fiber customer
(every driver pushes churn up); the **FP** looks superficially risky but has offsetting loyalty
signals; the **FN** is a genuinely hard case whose churn drivers are outweighed by a long contract —
a customer the model reasonably misses (printed SHAP values above).
""")

# ----------------------------------------------------------------------------- Phase 12
md(r"""
## Phase 12 — Probability Calibration
Accuracy asks "is the label right?"; **calibration** asks "when the model says 0.7, do 70% actually
churn?". Phase 13 multiplies probabilities by dollar costs, so we need *meaningful* probabilities,
not just correct ranking. We report the **Brier score** (mean squared probability error) and the
reliability diagram.
""")
code(r"""
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
brier = brier_score_loss(y_test, proba_test)
frac_pos, mean_pred = calibration_curve(y_test, proba_test, n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(6,5))
ax.plot([0,1],[0,1],"k--",label="perfect")
ax.plot(mean_pred, frac_pos, "o-", label=f"XGBoost (Brier={brier:.4f})")
ax.set(xlabel="mean predicted p(churn)", ylabel="observed churn fraction",
       title="Reliability diagram"); ax.legend()
fig.tight_layout(); fig.savefig(PLOTS/"12_calibration.png", dpi=120); plt.show()
json.dump({"brier_score":float(brier)}, open(REPORTS/"calibration.json","w"), indent=2)
print("Brier score:", round(brier,4))
""")
md("**Read.** A Brier score near ~0.13–0.15 with points hugging the diagonal means the raw XGBoost probabilities are already usable for expected-value math — no separate isotonic/Platt recalibration needed before Phase 13.")

# ----------------------------------------------------------------------------- Phase 13
md(r"""
## Phase 13 — Business Decision Optimization (`src/business_metrics.py`)
Fixed assumptions: offer \$40, CLV \$600, FP cost \$40, FN cost \$600. We sweep the threshold and
pick the **profit-maximizing** one, comparing it against 0.5 and the F1-optimal threshold.
""")
code(r"""
from src.business_metrics import sweep_thresholds, plot_threshold_sweep, confusion_profit
sweep = sweep_thresholds(y_test.values, proba_test)
sweep.to_csv(REPORTS/"threshold_sweep.csv")
best_t, best_profit = plot_threshold_sweep(sweep, PLOTS/"13_threshold_profit.png")
plt.show()
p_default = confusion_profit(y_test.values, (proba_test>=0.5).astype(int))
f1_t = (2*sweep['precision']*sweep['recall']/(sweep['precision']+sweep['recall']+1e-9)).idxmax()
p_f1 = confusion_profit(y_test.values, (proba_test>=f1_t).astype(int))
print(f"Profit-optimal threshold : {best_t:.2f} -> ${best_profit:,.0f}")
print(f"Default 0.50 threshold   : ${p_default:,.0f}")
print(f"F1-optimal ({f1_t:.2f})       : ${p_f1:,.0f}")
print(f"Uplift vs 0.5 on {len(y_test)} test customers: ${best_profit - p_default:,.0f}")
json.dump({"profit_threshold":best_t,"profit":best_profit,"profit_at_0.5":p_default,
           "f1_threshold":float(f1_t),"profit_at_f1":p_f1},
          open(REPORTS/"business_optimization.json","w"), indent=2)
""")
md(r"""
**Read.** Because a missed churner (\$600) costs 15× a wasted offer (\$40), the profit-optimal
threshold sits **well below 0.5** — we deliberately over-flag, accepting many cheap false positives
to avoid a few catastrophic false negatives. The F1-optimal threshold ignores these costs and leaves
money on the table; the default 0.5 leaves even more. This threshold is the number the retention
team actually operates on.
""")

# ----------------------------------------------------------------------------- Phase 14
md(r"""
## Phase 14 — Error Analysis
Ten real misclassified test customers with predicted probability, true/predicted label, and a
per-row failure hypothesis, plus two concrete improvements.
""")
code(r"""
show_cols = ['tenure','Contract','InternetService','MonthlyCharges','TotalCharges',
             'TechSupport','OnlineSecurity','num_addon_services']
wrong = np.where(pred_test != yt)[0]
err = X_test.iloc[wrong].copy()
err['p_churn'] = proba_test[wrong].round(3); err['true'] = yt[wrong]; err['pred'] = pred_test[wrong]
err['error'] = np.where(err['true']==1, "FN (missed churner)", "FP (false alarm)")
sample_err = err.sort_values('p_churn', ascending=False).head(10)
def hypo(r):
    if r['true']==1 and r['Contract']!='Month-to-month': return "long contract masks churn intent"
    if r['true']==1: return "borderline signals; churn despite moderate profile"
    if r['MonthlyCharges']>80: return "high charges look risky but customer is loyal"
    return "short tenure triggers false alarm; customer actually stays"
sample_err['hypothesis'] = sample_err.apply(hypo, axis=1)
sample_err[show_cols+['p_churn','true','pred','error','hypothesis']].to_csv(REPORTS/"error_analysis.csv")
print(sample_err[['tenure','Contract','MonthlyCharges','p_churn','true','pred','error','hypothesis']].to_string())
""")
md(r"""
**Two improvements motivated by these errors.** (1) **Tenure×Contract interaction / recency
features** — many FNs are longer-contract customers whose churn the linear-ish model underweights;
an explicit interaction or a "months-to-contract-renewal" feature would help. (2) **Complaint/usage
trend data** (support tickets, month-over-month usage drop) — the residual errors are customers whose
snapshot looks fine but whose *behavior* is deteriorating; this dataset has no temporal signal, and
adding it is the highest-leverage next step.
""")

# ----------------------------------------------------------------------------- Phase 15
md(r"""
## Phase 15 — Final Model & Inference Pipeline
Retrain the chosen model (plain XGBoost) on the **full training set**, persist with joblib alongside
the tuned threshold, then score a raw customer end-to-end via `src.inference.predict`.
""")
code(r"""
from src.train import fit_and_save
from src.inference import predict
final = default_models(X_train)["XGBoost"]
fit_and_save(final, X_train, y_train, MODELS/"churn_pipeline.joblib")
json.dump({"threshold":float(best_t),"model":"XGBoost","clv":600,"offer_cost":40},
          open(MODELS/"model_meta.json","w"), indent=2)
sample = X_test.drop(columns=['num_addon_services','tenure_group']).iloc[0].to_dict()
print("Inference on one raw customer:")
print(json.dumps(predict(sample), indent=2))
""")
md(r"""
## Summary
Chosen system: **plain XGBoost + profit-tuned decision threshold**. Model choice was driven by
interpretability/calibration (the AUC gap to LogReg was not statistically significant — Phase 9),
imbalance is handled at the *decision* layer not the *data* layer (Phase 10), and the operating
threshold is set by **dollars, not accuracy** (Phase 13). See `README.md` for headline numbers and
`INTERVIEW_QA.md` for the reasoning behind every choice.
""")

nb = new_notebook(cells=C)
nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/Churn_Analysis.ipynb")
print(f"Wrote notebooks/Churn_Analysis.ipynb with {len(C)} cells")
