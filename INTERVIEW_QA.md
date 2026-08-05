# Interview Q&A — grounded in this project's actual results

**Why Logistic Regression as a baseline?**
It's the transparent floor: interpretable coefficients, naturally well-calibrated probabilities, and
fast to fit. Here it was not just a strawman — it hit test ROC AUC **0.843** and the *highest* mean
CV AUC alongside RandomForest (0.846). If a linear model is within noise of the trees, that itself is
a finding: churn in this dataset is driven by a few near-linear signals (contract, tenure).

**Why Random Forest?**
A low-variance, non-linear ensemble that needs no scaling and captures feature interactions for free.
It gave the top CV ROC AUC (0.848) and the highest precision (0.684), serving as a sanity check that
bagged trees don't unlock much beyond the linear baseline on this data.

**Why XGBoost?**
Gradient boosting is the standard strong learner for tabular data and pairs with **exact TreeSHAP**.
We carried it forward as the final model — not because it won on AUC (it didn't; 0.841, slightly
*below* LogReg) but because its difference from LogReg was **not statistically significant** (p=0.094)
and it gives fast, exact per-customer explanations plus interaction modeling.

**Why stratified split?**
With 26.5% churn, a plain random 80/20 can drift the minority ratio a couple of points by chance,
making the test estimate noisy and the splits non-comparable. Stratification pinned the churn rate to
0.2654 (train) / 0.2655 (test).

**Why ROC AUC *and* PR AUC?**
ROC AUC measures threshold-independent ranking across both classes; PR AUC focuses on the positive
(churn) class, which matters under imbalance where ROC AUC can look flattering. Here LogReg's ROC AUC
0.843 vs PR AUC 0.638 shows the model ranks well overall but the minority class is genuinely harder.

**Why SHAP over other interpretability methods?**
SHAP gives locally-accurate, additive, sign-and-magnitude attributions with a solid game-theoretic
grounding, and TreeExplainer is exact and cheap for our tree model. Unlike raw feature importances it
explains *individual* predictions (needed for the TP/FP/FN customer write-ups) and, unlike LIME, is
consistent and doesn't depend on a random local surrogate.

**Why threshold tuning instead of the default 0.5?**
0.5 assumes symmetric error costs. Ours are 15:1 ($600 FN vs $40 FP). Sweeping the threshold on
expected profit moved the operating point to **0.02** and turned a **−$7,160** policy (at 0.5) into
**+$174,160** on the 1409-customer test set. The threshold *is* the business decision.

**Why not optimize for accuracy?**
A model that predicts "no churn" for everyone scores ~73.5% accuracy and earns $0 of retained value —
it misses every $600 churner. Accuracy is blind to which errors are expensive; profit is not.

**Difference between calibration and accuracy?**
Accuracy asks "is the predicted label right?"; calibration asks "when the model says 0.7, do ~70% of
those customers actually churn?" Phase 13 multiplies probabilities by dollar costs, so we need honest
probabilities, not merely correct ranking. A model can rank perfectly (AUC 1.0) yet be badly
calibrated and produce wrong expected-value decisions.

**Why Brier score?**
It's the mean squared error between predicted probability and outcome — a single number that rewards
both calibration and sharpness. Ours is **0.139** with a near-diagonal reliability curve, so the raw
XGBoost probabilities were usable directly, no isotonic/Platt recalibration required.

**Why (not) SMOTE?**
We compared it head-to-head: SMOTE gave precision 0.633 / recall 0.545 / F1 0.585 — barely different
from the plain model (0.647 / 0.515 / 0.574) while adding synthetic-sample artifacts and training-time
variance. It also distorts probability calibration, which we depend on. **Not carried forward.**

**Why class weights?**
`class_weight='balanced'` (and the XGB `scale_pos_weight` analog) is the simple, no-synthetic-data way
to bias toward the minority: it lifted recall to 0.759 but dropped precision to 0.542. Useful, but for
a *profit* objective it's cleaner to leave the training distribution alone and move the **threshold**,
which achieves the same recall trade-off without touching calibration.

**What is data leakage, and what did the audit find here?**
Leakage is training on information that wouldn't exist (or wouldn't be known) at prediction time,
inflating offline metrics and collapsing in production. The Phase 3 audit checked all 21 columns:
every feature is a *current-state* snapshot (tenure to date, current contract/services/charges), none
encodes the post-churn outcome. **Only `customerID` was dropped** (a pure identifier). Because there's
no leaky feature, the plausible AUC (~0.84) is reassuring — an AUC near 1.0 would have signaled a bug.

**What would change with 1M rows?**
Move off in-memory `cross_validate`: XGBoost `tree_method='hist'` or distributed training, subsample
for SHAP (TreeSHAP is O(rows)), cache the fitted preprocessor, and consider a single large stratified
validation set instead of 5-fold if compute is tight. Storage/format shifts to Parquet.

**How would this run in production?**
Churn is not latency-critical, so **batch scoring** (nightly/weekly) over the customer base fits best,
writing risk scores + decisions to a table the retention team works from. Real-time scoring via a
FastAPI wrapper around the joblib pipeline is easy if needed (payload = raw customer dict; the pipeline
preprocesses internally). **Retraining:** monthly cadence, or event-triggered when input drift (PSI)
or observed churn rate breaches a threshold. **Monitoring:** feature-distribution drift, calibration
drift (rolling Brier), and business KPI (realized profit vs predicted) — the last is the true north.
