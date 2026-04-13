"""
05_timeseries.py — Section F: Time Series Forecasting
════════════════════════════════════════════════════════════
Model 1 : Linear Regression (Trend)     — sklearn LinearRegression, t as feature
Model 2 : Holt's Exponential Smoothing  — statsmodels, level + linear trend
Analysis: ADF + KPSS stationarity tests, trend decomposition
Train   : t=0,1  (seasons 2023/24 and 2024/25)
Test    : t=2    (season  2025/26)
Metrics : MAPE · RMSE · MAE  per unit + overall
Best    : Lowest overall MAPE wins
Plots   : Per-unit forecasts (both models) + MAPE bar + Stationarity + Comparison
Output  : models/model4_timeseries.pkl
          visuals/model4_timeseries.png
════════════════════════════════════════════════════════════
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")

import pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sqlalchemy import text
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.stattools import adfuller, kpss
from db_connection import get_engine
from config import PKL, PLOT

SEP = "=" * 60
print(SEP)
print("  05 — TIME SERIES  |  Linear Regression  vs  Holt's Exp. Smoothing")
print("  Section F  —  Membership Trend Forecasting")
print(SEP)


def _mape(a, p):
    a, p = np.array(a, float), np.array(p, float)
    m = a != 0
    return float(np.mean(np.abs((a[m]-p[m])/a[m]))*100) if m.any() else np.nan

def _rmse(a, p):
    return float(np.sqrt(mean_squared_error(a, p)))

def _mae(a, p):
    return float(mean_absolute_error(a, p))


# ── 1. Load data ───────────────────────────────────────────────────
engine = get_engine()
with engine.connect() as conn:
    reg = pd.read_sql(text("""
        SELECT r.fk_unittype, r.season, r.nbr_members_season,
               r.leak_rate, r.fk_time, u.unit_type
        FROM fact_registrations r
        JOIN dim_unittype u ON u."Pk_unittype" = r.fk_unittype
        ORDER BY r.fk_unittype, r.fk_time
    """), conn)
engine.dispose()

# ── 2. Feature engineering ─────────────────────────────────────────
print("\n[A] Feature Engineering")
season_order = reg["season"].dropna().drop_duplicates().sort_values().tolist()
reg["t"]     = reg["season"].map({s:i for i,s in enumerate(season_order)}).astype(float)
reg          = reg.sort_values(["fk_unittype","t"])
unit_types   = sorted(reg[reg["fk_unittype"] != 0]["unit_type"].unique())
FUTURE_SEASONS = ["2026/2027","2027/2028"]
future_t       = np.array([[len(season_order)+i] for i in range(2)], float)

print(f"  Seasons    : {season_order}")
print(f"  Unit types : {len(unit_types)}")
print(f"  Train      : t=0,1  |  Test : t=2")
print(f"  Forecast   : {FUTURE_SEASONS}")

# ── 3. Stationarity tests (ADF + KPSS) ────────────────────────────
print("\n[F] Stationarity Tests  (ADF + KPSS)  — informational, n=3 → low power")
stat_rows = []
for ut in unit_types:
    y_u = reg[reg["unit_type"]==ut].sort_values("t")["nbr_members_season"].values.astype(float)
    try:
        adf_s, adf_p = adfuller(y_u, maxlag=0)[:2]
        adf_r = "Stationary" if adf_p < 0.05 else "Non-stationary"
    except Exception:
        adf_s, adf_p, adf_r = np.nan, np.nan, "N/A"
    try:
        kss_s, kss_p = kpss(y_u, regression="c", nlags="auto")[:2]
        kss_r = "Non-stationary" if kss_p < 0.05 else "Stationary"
    except Exception:
        kss_s, kss_p, kss_r = np.nan, np.nan, "N/A"
    stat_rows.append({"unit_type":ut,"adf_stat":adf_s,"adf_p":adf_p,"adf_result":adf_r,
                      "kpss_stat":kss_s,"kpss_p":kss_p,"kpss_result":kss_r})
stat_df = pd.DataFrame(stat_rows)

print(f"  {'Unit':<16} {'ADF stat':>9} {'ADF p':>7} {'ADF':>14}  {'KPSS stat':>10} {'KPSS':>12}")
print("  "+"-"*73)
for _, r in stat_df.iterrows():
    print(f"  {r['unit_type']:<16} {r['adf_stat']:>9.3f} {r['adf_p']:>7.3f} {r['adf_result']:>14}  "
          f"{r['kpss_stat']:>10.3f} {r['kpss_result']:>12}")

# ── 4. Model 1 — Linear Regression ────────────────────────────────
print("\n[F] Model 1 — Linear Regression (OLS, t as time feature)")
print(f"  {'Unit':<16} {'Coef':>8} {'R²':>7} {'MAPE':>8} {'RMSE':>8} {'MAE':>7}")
print("  "+"-"*58)

results_lr, fcst_lr = [], {}
for ut in unit_types:
    sub = reg[reg["unit_type"]==ut].sort_values("t")
    y   = sub["nbr_members_season"].values.astype(float)
    t   = sub["t"].values.reshape(-1,1)
    X_tr, y_tr = t[:-1], y[:-1]
    X_te, y_te = t[-1:], y[-1:]

    lr = LinearRegression().fit(X_tr, y_tr)
    y_hat = lr.predict(X_te)
    mape_u = _mape(y_te, y_hat); rmse_u = _rmse(y_te, y_hat); mae_u = _mae(y_te, y_hat)

    lr_full = LinearRegression().fit(t, y)
    coef    = float(lr_full.coef_[0])
    r2      = float(r2_score(y, lr_full.predict(t)))
    y_fc    = lr_full.predict(future_t).tolist()
    y_fit   = lr_full.predict(t).tolist()
    fc_drop = (min(y_fc) - y[-1]) / max(y[-1], 1) * 100
    at_risk = coef < 0 or fc_drop < -15

    results_lr.append({"unit_type":ut,"last_members":int(y[-1]),"coef":round(coef,3),
                        "r2":round(r2,3),"fc_Y1":round(y_fc[0],1),"fc_Y2":round(y_fc[1],1),
                        "forecast_drop":round(fc_drop,1),"is_declining":bool(coef<0),
                        "at_risk":bool(at_risk),"mape":round(mape_u,2),
                        "rmse":round(rmse_u,2),"mae":round(mae_u,2)})
    fcst_lr[ut] = {"t_obs":t.flatten().tolist(),"y_obs":y.tolist(),"y_fit":y_fit,
                   "t_future":[float(x[0]) for x in future_t],"y_fc":[float(v) for v in y_fc]}
    print(f"  {ut:<16} {coef:>+8.2f} {r2:>7.3f} {mape_u:>7.1f}% {rmse_u:>8.2f} {mae_u:>7.2f}")

results_lr_df = pd.DataFrame(results_lr)
overall_lr    = {"mape":round(results_lr_df["mape"].mean(),2),
                 "rmse":round(results_lr_df["rmse"].mean(),2),
                 "mae" :round(results_lr_df["mae"].mean(), 2)}
print(f"\n  Overall LinReg — MAPE={overall_lr['mape']}%  RMSE={overall_lr['rmse']}  MAE={overall_lr['mae']}")

# ── 5. Model 2 — Holt's Exponential Smoothing ─────────────────────
print("\n[F] Model 2 — Holt's Exponential Smoothing (Linear Trend)")
print(f"  {'Unit':<16} {'alpha':>7} {'beta':>7} {'MAPE':>8} {'RMSE':>8} {'MAE':>7}")
print("  "+"-"*50)

results_holt, fcst_holt = [], {}
for ut in unit_types:
    sub = reg[reg["unit_type"]==ut].sort_values("t")
    y   = sub["nbr_members_season"].values.astype(float)
    t   = sub["t"].values
    y_tr = y[:-1]; y_te = y[-1:]

    # Train on first 2 observations
    try:
        hw_tr  = Holt(y_tr, initialization_method="estimated").fit(optimized=True, damped_trend=False)
        y_hat  = hw_tr.forecast(1)
        alpha  = round(hw_tr.params["smoothing_level"], 4)
        beta   = round(hw_tr.params["smoothing_trend"],  4)
    except Exception:
        # Fallback: manual Holt's with fixed alpha=0.5, beta=0.3
        l0, b0 = y_tr[0], y_tr[1] - y_tr[0]
        alpha, beta = 0.5, 0.3
        l1 = alpha * y_tr[1] + (1-alpha)*(l0+b0)
        b1 = beta*(l1-l0) + (1-beta)*b0
        y_hat = np.array([l1 + b1])

    mape_u = _mape(y_te, y_hat); rmse_u = _rmse(y_te, y_hat); mae_u = _mae(y_te, y_hat)

    # Full fit for forecast
    try:
        hw_full = Holt(y, initialization_method="estimated").fit(optimized=True, damped_trend=False)
        y_fc    = hw_full.forecast(2).tolist()
        alpha_f = round(hw_full.params["smoothing_level"], 4)
        beta_f  = round(hw_full.params["smoothing_trend"],  4)
    except Exception:
        l0, b0 = y[0], (y[-1]-y[0])/max(len(y)-1,1)
        l_last, b_last = y[-1], b0
        y_fc = [l_last + b_last, l_last + 2*b_last]

    fc_drop = (min(y_fc) - y[-1]) / max(y[-1], 1) * 100
    at_risk = y_fc[0] < y[-1] or fc_drop < -15

    results_holt.append({"unit_type":ut,"last_members":int(y[-1]),
                          "alpha":alpha,"beta":beta,
                          "fc_Y1":round(y_fc[0],1),"fc_Y2":round(y_fc[1],1),
                          "forecast_drop":round(fc_drop,1),"at_risk":bool(at_risk),
                          "mape":round(mape_u,2),"rmse":round(rmse_u,2),"mae":round(mae_u,2)})
    fcst_holt[ut] = {"t_obs":t.tolist(),"y_obs":y.tolist(),
                     "t_future":[float(x[0]) for x in future_t],"y_fc":[float(v) for v in y_fc]}
    print(f"  {ut:<16} {alpha:>7.4f} {beta:>7.4f} {mape_u:>7.1f}% {rmse_u:>8.2f} {mae_u:>7.2f}")

results_holt_df = pd.DataFrame(results_holt)
overall_holt    = {"mape":round(results_holt_df["mape"].mean(),2),
                   "rmse":round(results_holt_df["rmse"].mean(),2),
                   "mae" :round(results_holt_df["mae"].mean(), 2)}
print(f"\n  Overall Holt's — MAPE={overall_holt['mape']}%  RMSE={overall_holt['rmse']}  MAE={overall_holt['mae']}")

# ── 6. Comparison & Best Model ─────────────────────────────────────
print("\n[F] Comparison")
print(f"  {'Metric':<8} {'LinReg':>10} {'Holt':>10}  Winner")
print("  " + "-"*36)
for k in ["mape","rmse","mae"]:
    vl = overall_lr[k]; vh = overall_holt[k]
    print(f"  {k:<8} {vl:>10.2f} {vh:>10.2f}  {'LinReg' if vl<=vh else 'Holt'}")

best_name    = "LinearRegression" if overall_lr["mape"] <= overall_holt["mape"] else "Holt"
best_results = results_lr_df   if best_name == "LinearRegression" else results_holt_df
best_fcst    = fcst_lr         if best_name == "LinearRegression" else fcst_holt
best_overall = overall_lr      if best_name == "LinearRegression" else overall_holt
print(f"\n  >>> Best Model : {best_name}  (Overall MAPE = {best_overall['mape']}%)")

# Risk summary
at_risk_u = best_results[best_results["at_risk"]]["unit_type"].tolist()
stable_u  = best_results[~best_results["at_risk"]]["unit_type"].tolist()
print(f"  AT RISK : {at_risk_u}")
print(f"  Stable  : {stable_u}")

# ── 7. Plots ──────────────────────────────────────────────────────
n  = len(unit_types); nc = 3; nr = (n+nc-1)//nc + 3
slbls = season_order + FUTURE_SEASONS

fig, axes = plt.subplots(nr, nc, figsize=(16, 5*nr))
fig.suptitle("Section F — Time Series: Membership Trend Forecasting\n"
             "Linear Regression (OLS)  vs  Holt's Exponential Smoothing  |  "
             "Train t=0,1 / Test t=2  |  MAPE · RMSE · MAE",
             fontsize=11, fontweight="bold")
axes = axes.flatten()

# Per-unit subplots (both models overlaid)
for idx, ut in enumerate(unit_types):
    ax  = axes[idx]
    dlr = fcst_lr[ut];  dh = fcst_holt[ut]
    rlr = results_lr_df[results_lr_df["unit_type"]==ut].iloc[0]
    rh  = results_holt_df[results_holt_df["unit_type"]==ut].iloc[0]
    clr = "#d62728" if rlr["at_risk"] else "#2ca02c"

    # Observed
    ax.plot(dlr["t_obs"], dlr["y_obs"], "ko-", lw=2, ms=6, label="Observed", zorder=4)
    # LinReg trend line
    all_t = dlr["t_obs"] + dlr["t_future"]
    all_y = dlr["y_fit"] + dlr["y_fc"]
    ax.plot(all_t, all_y, "--", color="#1565C0", lw=2, alpha=0.8, label="LinReg")
    ax.plot(dlr["t_future"], dlr["y_fc"], "s", color="#1565C0", ms=8, zorder=4)
    # Holt forecast
    ax.plot(dh["t_future"], dh["y_fc"], "^", color="#e65100", ms=8, zorder=4,
            label="Holt's")
    ax.plot(dh["t_obs"][-1:] + dh["t_future"],
            [dh["y_obs"][-1]] + dh["y_fc"], ":", color="#e65100", lw=1.8, alpha=0.8)

    ax.axvspan(dlr["t_obs"][-1], dlr["t_future"][-1], alpha=0.06, color=clr)
    ax.axvline(len(season_order)-0.5, color="gray", ls=":", alpha=0.5)
    ax.set_xticks(range(len(slbls)))
    ax.set_xticklabels(slbls, rotation=30, ha="right", fontsize=7)
    ax.set_title(f"{ut}  [{'AT RISK' if rlr['at_risk'] else 'Stable'}]"
                 f"\nLR coef={rlr['coef']:+.1f}  Holt MAPE={rh['mape']:.1f}%",
                 color=clr, fontsize=8, fontweight="bold")
    ax.set_ylabel("Members"); ax.legend(fontsize=5); ax.grid(True, alpha=0.3)

# MAPE comparison bar (LinReg vs Holt per unit)
ax_bar = axes[n]
x = np.arange(len(unit_types)); w = 0.35
mape_lr   = results_lr_df.set_index("unit_type").loc[unit_types,"mape"].values
mape_holt = results_holt_df.set_index("unit_type").loc[unit_types,"mape"].values
ax_bar.bar(x-w/2, mape_lr,   w, label="LinearRegression",    color="#1565C0", alpha=0.85)
ax_bar.bar(x+w/2, mape_holt, w, label="Holt's Exp Smoothing", color="#e65100", alpha=0.85)
ax_bar.set_xticks(x); ax_bar.set_xticklabels(unit_types, rotation=20, ha="right", fontsize=8)
ax_bar.set_ylabel("MAPE (%)"); ax_bar.legend(fontsize=8)
ax_bar.set_title("MAPE Comparison per Unit\n(Linear Regression vs Holt's)")
ax_bar.grid(axis="y", alpha=0.3)

# Overall comparison table
ax_tbl = axes[n+1]; ax_tbl.axis("off")
tbl_data = [
    ["MAPE (%)",  f"{overall_lr['mape']:.2f}",   f"{overall_holt['mape']:.2f}",
     "LinReg ✓" if overall_lr["mape"]<=overall_holt["mape"] else "Holt ✓"],
    ["RMSE",      f"{overall_lr['rmse']:.2f}",   f"{overall_holt['rmse']:.2f}",
     "LinReg ✓" if overall_lr["rmse"]<=overall_holt["rmse"] else "Holt ✓"],
    ["MAE",       f"{overall_lr['mae']:.2f}",    f"{overall_holt['mae']:.2f}",
     "LinReg ✓" if overall_lr["mae"]<=overall_holt["mae"]  else "Holt ✓"],
    ["Best Model","—","—", f"★ {best_name}"],
]
tbl = ax_tbl.table(cellText=tbl_data,
                   colLabels=["Metric","Linear Regression","Holt's Smoothing","Winner"],
                   loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.2, 2.0)
ax_tbl.set_title("Overall Model Comparison", fontsize=11, fontweight="bold")

# Stationarity table
ax_stat = axes[n+2]; ax_stat.axis("off")
tbl_s = [[r["unit_type"],
          f"{r['adf_stat']:.2f}" if not np.isnan(r['adf_stat']) else "N/A",
          f"{r['adf_p']:.3f}"   if not np.isnan(r['adf_p'])   else "N/A",
          r["adf_result"], r["kpss_result"]]
         for _, r in stat_df.iterrows()]
tbl2 = ax_stat.table(cellText=tbl_s,
                     colLabels=["Unit","ADF stat","ADF p","ADF Result","KPSS Result"],
                     loc="center", cellLoc="center")
tbl2.auto_set_font_size(False); tbl2.set_fontsize(8); tbl2.scale(1.1, 1.8)
ax_stat.set_title("Stationarity Tests (ADF + KPSS)", fontsize=10, fontweight="bold")

for ax in axes[n+3:]:
    ax.set_visible(False)

plt.tight_layout()
plt.savefig(PLOT[4], dpi=150)
print(f"\n  Plot saved -> {PLOT[4]}")

# ── 8. Save pkl ────────────────────────────────────────────────────
with open(PKL[4], "wb") as fh:
    pickle.dump({
        "results_df"     : best_results.to_dict("records"),
        "forecasts"      : best_fcst,
        "unit_types"     : unit_types,
        "season_order"   : season_order,
        "future_seasons" : FUTURE_SEASONS,
        "stat_df"        : stat_df.to_dict("records"),
        "overall_metrics": best_overall,
        "best_model_name": best_name,
        "comparison": {
            "LinearRegression": {
                "results_df"     : results_lr_df.to_dict("records"),
                "overall_metrics": overall_lr,
            },
            "Holt": {
                "results_df"     : results_holt_df.to_dict("records"),
                "overall_metrics": overall_holt,
            },
        },
    }, fh)
print(f"  Model saved -> {PKL[4]}")
print("\n  05_timeseries.py complete.")
