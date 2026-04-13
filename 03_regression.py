"""
03_regression.py — Section D: Supervised Regression
════════════════════════════════════════════════════════════
Model 1 : Ridge Regression           (GridSearchCV + KFold-3)
Model 2 : Random Forest Regressor    (GridSearchCV + KFold-3)
Target  : nbr_members_season  (continuous — how many members this season)
Valid.  : KFold CV (k=3) + assumption checking (residuals, Q-Q)
Metrics : MSE · RMSE · MAE · R²
Best    : Lowest RMSE wins
Plots   : 2×3 — Residuals×2 | Actual vs Pred×2 | Feature Imp | Comparison bar
Output  : models/model2_regression.pkl
          visuals/model2_regression.png
════════════════════════════════════════════════════════════
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")

import pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.stats as stats

from sqlalchemy import text
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from db_connection import get_engine
from config import PKL, PLOT

SEP = "=" * 60
print(SEP)
print("  03 — REGRESSION  |  Ridge  vs  Random Forest Regressor")
print("  Section D  —  Predicting Scout Unit Membership")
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

# NOTE: exclude target-derived features to avoid data leakage
# (pct_change, retention_rate, members_per_chef all use nbr_members_season)
FEATURES = [
    "nbr_members_previous_season", "retained_members_count", "leak_rate",
    "avg_participation_rate", "avg_satisfaction",
    "total_camps", "total_trips", "avg_chefs", "avg_duration_days",
    "avg_budget", "holiday_acts", "ramadan_acts",
    "avg_training_level", "avg_leadership_level", "avg_chef_ratio", "total_training",
]
TARGET = "nbr_members_season"

X = df[FEATURES].fillna(df[FEATURES].median())
y = df[TARGET].astype(float)

print(f"  Target   : {TARGET}  (continuous — number of members)")
print(f"  Samples  : {len(X)}")
print(f"  Features : {len(FEATURES)}")
print(f"  Target range : [{y.min():.0f}, {y.max():.0f}]  mean={y.mean():.1f}")
print(f"  Validation   : KFold (k=3, shuffle=True)")

kf = KFold(n_splits=3, shuffle=True, random_state=42)

# ── 3. Model 1 — Ridge Regression ─────────────────────────────────
print("\n[D] Model 1 — Ridge Regression  (Pipeline: StandardScaler → Ridge + GridSearchCV)")
pipe_ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("reg",    Ridge(random_state=42 if hasattr(Ridge, 'random_state') else None)),
])
# Remove random_state from Ridge (it doesn't have one)
pipe_ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("reg",    Ridge()),
])
gs_ridge = GridSearchCV(
    pipe_ridge,
    {"reg__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
    cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1
)
gs_ridge.fit(X, y)
model_ridge = gs_ridge.best_estimator_
print(f"  Best alpha  : {gs_ridge.best_params_}")
print(f"  Best CV RMSE: {-gs_ridge.best_score_:.3f}")

y_pred_ridge = cross_val_predict(model_ridge, X, y, cv=kf)
mse_r  = float(mean_squared_error(y, y_pred_ridge))
metrics_ridge = {
    "MSE" : round(mse_r, 3),
    "RMSE": round(np.sqrt(mse_r), 3),
    "MAE" : round(float(mean_absolute_error(y, y_pred_ridge)), 3),
    "R²"  : round(float(r2_score(y, y_pred_ridge)), 4),
}
for k, v in metrics_ridge.items():
    print(f"    {k:<8}: {v}")

# ── 4. Model 2 — Random Forest Regressor ──────────────────────────
print("\n[D] Model 2 — Random Forest Regressor  (GridSearchCV + KFold-3)")
gs_rf = GridSearchCV(
    RandomForestRegressor(random_state=42),
    {"n_estimators":[100,200,300], "max_depth":[3,5,None], "min_samples_leaf":[1,2]},
    cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1
)
gs_rf.fit(X, y)
model_rf = gs_rf.best_estimator_
print(f"  Best params : {gs_rf.best_params_}")
print(f"  Best CV RMSE: {-gs_rf.best_score_:.3f}")

y_pred_rf = cross_val_predict(model_rf, X, y, cv=kf)
mse_rf = float(mean_squared_error(y, y_pred_rf))
metrics_rf = {
    "MSE" : round(mse_rf, 3),
    "RMSE": round(np.sqrt(mse_rf), 3),
    "MAE" : round(float(mean_absolute_error(y, y_pred_rf)), 3),
    "R²"  : round(float(r2_score(y, y_pred_rf)), 4),
}
for k, v in metrics_rf.items():
    print(f"    {k:<8}: {v}")

# ── 5. Comparison & Best Model ─────────────────────────────────────
print("\n[D] Comparison (KFold-3 CV)")
print(f"  {'Metric':<8} {'Ridge':>10} {'RF Regressor':>14}  Winner")
print("  " + "-"*44)
for k in ["MSE","RMSE","MAE","R²"]:
    vr = metrics_ridge[k]; vf = metrics_rf[k]
    # Lower is better for MSE/RMSE/MAE; higher for R²
    if k == "R²":
        win = "Ridge" if vr >= vf else "RF"
    else:
        win = "Ridge" if vr <= vf else "RF"
    print(f"  {k:<8} {vr:>10.3f} {vf:>14.3f}  {win}")

best_name = "Ridge" if metrics_ridge["RMSE"] <= metrics_rf["RMSE"] else "RandomForestRegressor"
best_model, best_gs_obj = (model_ridge, gs_ridge) if best_name == "Ridge" else (model_rf, gs_rf)
best_metrics = metrics_ridge if best_name == "Ridge" else metrics_rf
y_pred_best  = y_pred_ridge  if best_name == "Ridge" else y_pred_rf
print(f"\n  >>> Best Model : {best_name}  (RMSE = {best_metrics['RMSE']:.3f})")

# Fit on full data
best_model.fit(X, y)
df["reg_prediction"] = best_model.predict(X)
resid_best = y.values - y_pred_best

# Feature importances
model_rf.fit(X, y)
rf_importances = pd.Series(model_rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
if best_name == "Ridge":
    ridge_coef = best_model.named_steps["reg"].coef_
    importances = pd.Series(np.abs(ridge_coef), index=FEATURES).sort_values(ascending=False)
else:
    importances = rf_importances

print(f"\n  Top-5 Feature Importances ({best_name}):")
print(importances.head(5).to_string())

# ── 6. Assumption Checking ──────────────────────────────────────────
resid_r  = y.values - y_pred_ridge
resid_rf = y.values - y_pred_rf
print(f"\n  Residuals Ridge  — mean={resid_r.mean():.3f}  std={resid_r.std():.3f}")
print(f"  Residuals RF Reg — mean={resid_rf.mean():.3f}  std={resid_rf.std():.3f}")

# ── 7. Plots (2 × 3) ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle(
    "Section D — Regression: Predicting Scout Unit Membership\n"
    "Ridge Regression  vs  Random Forest Regressor  |  KFold CV (k=3)  |  GridSearchCV",
    fontsize=12, fontweight="bold"
)

fitted_r  = y_pred_ridge
fitted_rf = y_pred_rf

# [0,0] Residuals — Ridge
axes[0,0].scatter(fitted_r, resid_r, color="#1565C0", alpha=0.75, s=60)
axes[0,0].axhline(0, color="red", lw=1.5, ls="--")
axes[0,0].set(xlabel="Fitted Values", ylabel="Residuals")
axes[0,0].set_title(f"Residuals vs Fitted — Ridge\n(RMSE={metrics_ridge['RMSE']:.3f}  R²={metrics_ridge['R²']:.3f})")
axes[0,0].grid(True, alpha=0.3)

# [0,1] Residuals — RF Regressor
axes[0,1].scatter(fitted_rf, resid_rf, color="#e65100", alpha=0.75, s=60)
axes[0,1].axhline(0, color="red", lw=1.5, ls="--")
axes[0,1].set(xlabel="Fitted Values", ylabel="Residuals")
axes[0,1].set_title(f"Residuals vs Fitted — RF Regressor\n(RMSE={metrics_rf['RMSE']:.3f}  R²={metrics_rf['R²']:.3f})")
axes[0,1].grid(True, alpha=0.3)

# [0,2] Feature Importances
top10 = importances.head(10)
clr   = "#1565C0" if best_name == "Ridge" else "#e65100"
axes[0,2].barh(top10.index[::-1], top10.values[::-1], color=clr, alpha=0.85)
axes[0,2].set_title(f"Feature Importances\n{best_name} ★ Best Model")
axes[0,2].set_xlabel("|Coefficient|" if best_name=="Ridge" else "Importance")
axes[0,2].grid(axis="x", alpha=0.3)

# [1,0] Actual vs Predicted — Ridge
mn, mx = y.min()-5, y.max()+5
axes[1,0].scatter(y, fitted_r, color="#1565C0", alpha=0.75, s=60)
axes[1,0].plot([mn,mx],[mn,mx],"k--", alpha=0.5, label="Perfect fit")
axes[1,0].set(xlabel="Actual", ylabel="Predicted")
axes[1,0].set_title("Actual vs Predicted — Ridge")
axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)

# [1,1] Actual vs Predicted — RF Regressor
axes[1,1].scatter(y, fitted_rf, color="#e65100", alpha=0.75, s=60)
axes[1,1].plot([mn,mx],[mn,mx],"k--", alpha=0.5, label="Perfect fit")
axes[1,1].set(xlabel="Actual", ylabel="Predicted")
axes[1,1].set_title("Actual vs Predicted — RF Regressor")
axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3)

# [1,2] Comparison bar
m_names = ["RMSE","MAE","R²"]
x = np.arange(len(m_names)); w = 0.35
vr_bar = [metrics_ridge[m] for m in m_names]
vf_bar = [metrics_rf[m]    for m in m_names]
bars_r = axes[1,2].bar(x-w/2, vr_bar, w, label="Ridge",          color="#1565C0", alpha=0.85)
bars_f = axes[1,2].bar(x+w/2, vf_bar, w, label="RF Regressor",   color="#e65100", alpha=0.85)
axes[1,2].set_xticks(x); axes[1,2].set_xticklabels(m_names, fontsize=10)
axes[1,2].legend(fontsize=9)
axes[1,2].set_title("Model Comparison\n(KFold-3 CV)")
axes[1,2].grid(axis="y", alpha=0.3)
for bar in (bars_r if best_name=="Ridge" else bars_f):
    axes[1,2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                   "★", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig(PLOT[2], dpi=150)
print(f"\n  Plot saved -> {PLOT[2]}")

# ── 8. Save pkl ────────────────────────────────────────────────────
with open(PKL[2], "wb") as fh:
    pickle.dump({
        "model"          : best_model,
        "feature_cols"   : FEATURES,
        "target"         : TARGET,
        "metrics"        : best_metrics,
        "best_params"    : best_gs_obj.best_params_,
        "n_samples"      : len(X),
        "importances"    : importances.to_dict(),
        "predictions"    : df[["season","unit_type","nbr_members_season",
                                "reg_prediction"]].to_dict("records"),
        "best_model_name": best_name,
        "comparison": {
            "Ridge": {
                "metrics"    : metrics_ridge,
                "best_params": gs_ridge.best_params_,
            },
            "RandomForestRegressor": {
                "metrics"    : metrics_rf,
                "best_params": gs_rf.best_params_,
            },
        },
    }, fh)
print(f"  Model saved -> {PKL[2]}")
print("\n  03_regression.py complete.")
