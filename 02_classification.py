"""
02_classification.py — Section C: Supervised Classification
════════════════════════════════════════════════════════════
Model 1 : Random Forest Classifier  (GridSearchCV + LOO CV)
Model 2 : Logistic Regression       (Pipeline + StandardScaler + GridSearchCV + LOO CV)
Target  : at_risk = 1  if  leak_rate > 30%  OR  membership drop > 20% YoY
Valid.  : Leave-One-Out CV  (n ≈ 12 — too small for k-fold)
Metrics : Accuracy · Precision · Recall · F1-score · ROC-AUC
Best    : Highest LOO F1-score wins
Plots   : 2×3 grid — CM×2 | ROC×2 | Feature Importance | Comparison bar
Output  : models/model1_classification.pkl
          visuals/model1_classification.png
════════════════════════════════════════════════════════════
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")

import pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sqlalchemy import text
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, GridSearchCV, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
    classification_report,
)
from db_connection import get_engine
from config import PKL, PLOT

SEP = "=" * 60
print(SEP)
print("  02 — CLASSIFICATION  |  RF  vs  Logistic Regression")
print("  Section C  —  At-Risk Scout Unit Detection")
print(SEP)

# ── 1. Load data ───────────────────────────────────────────────────
engine = get_engine()
with engine.connect() as conn:
    reg = pd.read_sql(text("SELECT * FROM fact_registrations"), conn)
    act = pd.read_sql(text("""
        SELECT fk_unit_type, season,
               AVG(participation_rate)             AS avg_participation_rate,
               AVG(participant_satisfaction_score) AS avg_satisfaction,
               SUM(number_of_camps)  AS total_camps,
               SUM(number_of_trips)  AS total_trips,
               AVG(nb_chefs)         AS avg_chefs,
               AVG(duration_days)    AS avg_duration_days,
               AVG(budget_dt)        AS avg_budget,
               SUM(CASE WHEN school_holidays THEN 1 ELSE 0 END) AS holiday_acts,
               SUM(CASE WHEN ramadan_period  THEN 1 ELSE 0 END) AS ramadan_acts
        FROM fact_activity GROUP BY fk_unit_type, season
    """), conn)
    trn = pd.read_sql(text("""
        SELECT fk_unittype, saison AS season,
               AVG(average_training_level)   AS avg_training_level,
               AVG(average_leadership_level) AS avg_leadership_level,
               AVG(unit_chef_ratio)          AS avg_chef_ratio,
               SUM(training_count)           AS total_training
        FROM fact_training GROUP BY fk_unittype, saison
    """), conn)
    unt = pd.read_sql(text('SELECT "Pk_unittype", unit_type FROM dim_unittype'), conn)
engine.dispose()

# ── 2. Feature engineering ─────────────────────────────────────────
print("\n[A] Feature Engineering")
df = (reg
      .merge(act, left_on=["fk_unittype","season"], right_on=["fk_unit_type","season"], how="left")
      .merge(trn, on=["fk_unittype","season"], how="left")
      .merge(unt, left_on="fk_unittype", right_on="Pk_unittype", how="left"))
if "Pk_unittype" in df.columns:
    df.rename(columns={"Pk_unittype":"pk_ref"}, inplace=True)
df = df[df["nbr_members_previous_season"] > 0].copy()

df["pct_change"]       = (df["nbr_members_season"] - df["nbr_members_previous_season"]) / df["nbr_members_previous_season"] * 100
df["retention_rate"]   = df["retained_members_count"] / df["nbr_members_previous_season"].clip(1) * 100
df["members_per_chef"] = df["nbr_members_season"] / df["avg_chefs"].clip(1)
df["at_risk"]          = ((df["leak_rate"] > 30) | (df["pct_change"] < -20)).astype(int)

FEATURES = [
    "nbr_members_season","nbr_members_previous_season","retained_members_count",
    "leak_rate","pct_change","retention_rate","members_per_chef",
    "avg_participation_rate","avg_satisfaction",
    "total_camps","total_trips","avg_chefs","avg_duration_days",
    "avg_budget","holiday_acts","ramadan_acts",
    "avg_training_level","avg_leadership_level","avg_chef_ratio","total_training",
]
X = df[FEATURES].fillna(df[FEATURES].median())
y = df["at_risk"]
has_both = len(np.unique(y)) > 1

print(f"  Samples  : {len(X)}")
print(f"  Features : {len(FEATURES)}")
print(f"  At-risk  : {y.sum()} / {len(y)}  ({y.mean()*100:.1f}%)")
print(f"  Imbalance handling : class_weight='balanced' in both models")

# ── 3. Model 1 — Random Forest ─────────────────────────────────────
print("\n[C] Model 1 — Random Forest Classifier  (GridSearchCV + LOO)")
loo = LeaveOneOut()
gs_rf = GridSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=42),
    {"n_estimators":[100,200,300], "max_depth":[3,4,5,None], "min_samples_leaf":[1,2]},
    cv=loo, scoring="f1", n_jobs=-1
)
gs_rf.fit(X, y)
clf_rf = gs_rf.best_estimator_
print(f"  Best params : {gs_rf.best_params_}")

y_pred_rf  = cross_val_predict(clf_rf, X, y, cv=loo)
y_proba_rf = cross_val_predict(clf_rf, X, y, cv=loo, method="predict_proba")[:, 1]

metrics_rf = {
    "Accuracy" : round(accuracy_score(y, y_pred_rf), 4),
    "Precision": round(precision_score(y, y_pred_rf, zero_division=0), 4),
    "Recall"   : round(recall_score(y, y_pred_rf,    zero_division=0), 4),
    "F1-score" : round(f1_score(y, y_pred_rf,        zero_division=0), 4),
    "ROC-AUC"  : round(roc_auc_score(y, y_proba_rf), 4) if has_both else None,
}
for k, v in metrics_rf.items():
    print(f"    {k:<12}: {v}")

# ── 4. Model 2 — Logistic Regression ──────────────────────────────
print("\n[C] Model 2 — Logistic Regression  (Pipeline: StandardScaler → LR + GridSearchCV + LOO)")
pipe_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
])
gs_lr = GridSearchCV(
    pipe_lr,
    {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
     "clf__solver": ["lbfgs", "liblinear"]},
    cv=loo, scoring="f1", n_jobs=-1
)
gs_lr.fit(X, y)
clf_lr = gs_lr.best_estimator_
print(f"  Best params : {gs_lr.best_params_}")

y_pred_lr  = cross_val_predict(clf_lr, X, y, cv=loo)
y_proba_lr = cross_val_predict(clf_lr, X, y, cv=loo, method="predict_proba")[:, 1]

metrics_lr = {
    "Accuracy" : round(accuracy_score(y, y_pred_lr), 4),
    "Precision": round(precision_score(y, y_pred_lr, zero_division=0), 4),
    "Recall"   : round(recall_score(y, y_pred_lr,    zero_division=0), 4),
    "F1-score" : round(f1_score(y, y_pred_lr,        zero_division=0), 4),
    "ROC-AUC"  : round(roc_auc_score(y, y_proba_lr), 4) if has_both else None,
}
for k, v in metrics_lr.items():
    print(f"    {k:<12}: {v}")

# ── 5. Comparison & Best Model ─────────────────────────────────────
print("\n[C] Comparison (LOO CV)")
print(f"  {'Metric':<12} {'RandomForest':>14} {'LogisticReg':>13}  Winner")
print("  " + "-"*55)
for k in ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]:
    vr = metrics_rf[k] or 0; vl = metrics_lr[k] or 0
    print(f"  {k:<12} {vr:>14.4f} {vl:>13.4f}  {'RF' if vr>=vl else 'LR'}")

best_name = "RandomForest" if metrics_rf["F1-score"] >= metrics_lr["F1-score"] else "LogisticRegression"
best_clf, best_gs = (clf_rf, gs_rf) if best_name == "RandomForest" else (clf_lr, gs_lr)
best_metrics = metrics_rf if best_name == "RandomForest" else metrics_lr
y_pred_best  = y_pred_rf  if best_name == "RandomForest" else y_pred_lr
y_proba_best = y_proba_rf if best_name == "RandomForest" else y_proba_lr
print(f"\n  >>> Best Model : {best_name}  (F1 = {best_metrics['F1-score']:.4f})")

# Fit best on full data for predictions
best_clf.fit(X, y)
df["prediction"] = best_clf.predict(X)
df["probability"] = best_clf.predict_proba(X)[:, 1]

# Feature importances
clf_rf.fit(X, y)
rf_imp = pd.Series(clf_rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
if best_name == "RandomForest":
    importances = rf_imp
else:
    lr_coef = best_clf.named_steps["clf"].coef_[0]
    importances = pd.Series(np.abs(lr_coef), index=FEATURES).sort_values(ascending=False)

print("\n  Classification Report (Best Model — LOO):")
print(classification_report(y, y_pred_best, target_names=["Safe","At Risk"]))

# ── 6. Plots (2 × 3) ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle(
    "Section C — Classification: At-Risk Scout Unit Detection\n"
    "Random Forest  vs  Logistic Regression  |  Leave-One-Out CV  |  GridSearchCV",
    fontsize=12, fontweight="bold"
)

# [0,0] CM — Random Forest
ConfusionMatrixDisplay(confusion_matrix(y, y_pred_rf),
                       display_labels=["Safe","At Risk"]).plot(ax=axes[0,0], colorbar=False, cmap="Blues")
axes[0,0].set_title(f"Confusion Matrix — Random Forest\n(F1={metrics_rf['F1-score']:.4f})", fontweight="bold")

# [0,1] CM — Logistic Regression
ConfusionMatrixDisplay(confusion_matrix(y, y_pred_lr),
                       display_labels=["Safe","At Risk"]).plot(ax=axes[0,1], colorbar=False, cmap="Oranges")
axes[0,1].set_title(f"Confusion Matrix — Logistic Regression\n(F1={metrics_lr['F1-score']:.4f})", fontweight="bold")

# [0,2] Feature Importances
top10 = importances.head(10)
clr   = "#1565C0" if best_name == "RandomForest" else "#e65100"
axes[0,2].barh(top10.index[::-1], top10.values[::-1], color=clr, alpha=0.85)
axes[0,2].set_title(f"Feature Importances\n{best_name} ★ Best Model", fontweight="bold")
axes[0,2].set_xlabel("Importance"); axes[0,2].grid(axis="x", alpha=0.3)

# [1,0] ROC — Random Forest
if has_both:
    fpr, tpr, _ = roc_curve(y, y_proba_rf)
    axes[1,0].plot(fpr, tpr, lw=2.5, color="#1565C0", label=f"AUC = {metrics_rf['ROC-AUC']:.4f}")
    axes[1,0].plot([0,1],[0,1],"k--", alpha=0.4)
axes[1,0].set(xlabel="FPR", ylabel="TPR")
axes[1,0].set_title("ROC Curve — Random Forest"); axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)

# [1,1] ROC — Logistic Regression
if has_both:
    fpr, tpr, _ = roc_curve(y, y_proba_lr)
    axes[1,1].plot(fpr, tpr, lw=2.5, color="#e65100", label=f"AUC = {metrics_lr['ROC-AUC']:.4f}")
    axes[1,1].plot([0,1],[0,1],"k--", alpha=0.4)
axes[1,1].set(xlabel="FPR", ylabel="TPR")
axes[1,1].set_title("ROC Curve — Logistic Regression"); axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3)

# [1,2] Comparison bar
m_names = ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]
x = np.arange(len(m_names)); w = 0.35
vr = [metrics_rf[m] or 0 for m in m_names]
vl = [metrics_lr[m] or 0 for m in m_names]
bars_rf = axes[1,2].bar(x-w/2, vr, w, label="Random Forest",      color="#1565C0", alpha=0.85)
bars_lr = axes[1,2].bar(x+w/2, vl, w, label="Logistic Regression", color="#e65100", alpha=0.85)
axes[1,2].set_xticks(x); axes[1,2].set_xticklabels(m_names, fontsize=8, rotation=10)
axes[1,2].set_ylim(0, 1.2); axes[1,2].legend(fontsize=8)
axes[1,2].set_title("Model Comparison\n(LOO CV — all metrics)")
axes[1,2].grid(axis="y", alpha=0.3)
for bar in (bars_rf if best_name=="RandomForest" else bars_lr):
    axes[1,2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                   "★", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig(PLOT[1], dpi=150)
print(f"\n  Plot saved -> {PLOT[1]}")

# ── 7. Save pkl ────────────────────────────────────────────────────
with open(PKL[1], "wb") as fh:
    pickle.dump({
        "model"          : best_clf,
        "feature_cols"   : FEATURES,
        "metrics"        : best_metrics,
        "best_params"    : best_gs.best_params_,
        "n_samples"      : len(X),
        "importances"    : importances.to_dict(),
        "predictions"    : df[["season","unit_type","leak_rate","pct_change",
                                "at_risk","prediction","probability"]].to_dict("records"),
        "best_model_name": best_name,
        "comparison": {
            "RandomForest"      : {"metrics": metrics_rf, "best_params": gs_rf.best_params_},
            "LogisticRegression": {"metrics": metrics_lr, "best_params": gs_lr.best_params_},
        },
    }, fh)
print(f"  Model saved -> {PKL[1]}")
print("\n  02_classification.py complete.")
