"""
04_clustering.py — Section E: Unsupervised Clustering
════════════════════════════════════════════════════════════
Model 1 : K-Means Clustering        (k = 3, Elbow + Silhouette selection)
Model 2 : Agglomerative Clustering  (Ward linkage, k = 3, Hierarchical)
Eval.   : Silhouette Score · Davies-Bouldin Index
Best    : Highest Silhouette Score wins
Plots   : 2×3 — Elbow | PCA K-Means | PCA Agglom | Dendogram | Heatmap | Comparison
Output  : models/model3_clustering.pkl
          visuals/model3_clustering.png
════════════════════════════════════════════════════════════
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
import warnings; warnings.filterwarnings("ignore")

import pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

from sqlalchemy import text
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from db_connection import get_engine
from config import PKL, PLOT

SEP = "=" * 60
print(SEP)
print("  04 — CLUSTERING  |  K-Means  vs  Agglomerative (Ward)")
print("  Section E  —  Unit-Type Risk Profiling")
print(SEP)

# ── 1. Load data ───────────────────────────────────────────────────
engine = get_engine()
with engine.connect() as conn:
    reg = pd.read_sql(text("SELECT * FROM fact_registrations"), conn)
    act = pd.read_sql(text("""
        SELECT fk_unit_type,
               AVG(participation_rate)             AS avg_participation_rate,
               AVG(participant_satisfaction_score) AS avg_satisfaction,
               SUM(number_of_camps)  AS total_camps,
               AVG(nb_chefs)         AS avg_chefs,
               AVG(budget_dt)        AS avg_budget
        FROM fact_activity GROUP BY fk_unit_type
    """), conn)
    trn = pd.read_sql(text("""
        SELECT fk_unittype,
               AVG(average_training_level)   AS avg_training_level,
               AVG(average_leadership_level) AS avg_leadership_level,
               AVG(unit_chef_ratio)          AS avg_chef_ratio,
               SUM(training_count)           AS total_training
        FROM fact_training GROUP BY fk_unittype
    """), conn)
    unt = pd.read_sql(text('SELECT "Pk_unittype", unit_type FROM dim_unittype'), conn)
engine.dispose()

# ── 2. Feature engineering ─────────────────────────────────────────
print("\n[A] Feature Engineering")
reg_profile = reg.groupby("fk_unittype").agg(
    avg_members          =("nbr_members_season", "mean"),
    avg_leak_rate        =("leak_rate",          "mean"),
    max_leak_rate        =("leak_rate",          "max"),
    member_trend         =("nbr_members_season",
                           lambda x: (x.iloc[-1]-x.iloc[0]) / max(abs(x.iloc[0]),1) * 100),
    seasons_with_decline =("nbr_members_season",
                           lambda x: int((x.diff().dropna() < 0).sum())),
).reset_index()

profile = (reg_profile
    .merge(act, left_on="fk_unittype", right_on="fk_unit_type", how="left")
    .merge(trn, on="fk_unittype", how="left")
    .merge(unt, left_on="fk_unittype", right_on="Pk_unittype", how="left"))
if "Pk_unittype" in profile.columns:
    profile.rename(columns={"Pk_unittype":"pk_ref"}, inplace=True)
profile = profile[profile["fk_unittype"] != 0].reset_index(drop=True)

CLUSTER_FEATURES = [
    "avg_leak_rate","max_leak_rate","member_trend","seasons_with_decline",
    "avg_participation_rate","avg_satisfaction",
    "avg_training_level","avg_leadership_level",
    "avg_chef_ratio","total_camps","avg_budget",
]
X_raw    = profile[CLUSTER_FEATURES].fillna(0)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

print(f"  Unit profiles : {len(profile)}  |  Features : {len(CLUSTER_FEATURES)}")
print(f"  Scaling       : StandardScaler (required for distance-based clustering)")

# ── 3. K-selection for K-Means (Elbow + Silhouette) ───────────────
print("\n[E] K-selection (Elbow + Silhouette + Davies-Bouldin)")
K_range = range(2, min(6, len(profile)))
inertias, sil_sc, db_sc = [], [], []
for k in K_range:
    km_tmp = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X_scaled)
    lbl    = km_tmp.labels_
    inertias.append(km_tmp.inertia_)
    sil_sc.append(silhouette_score(X_scaled, lbl))
    db_sc.append(davies_bouldin_score(X_scaled, lbl))
    print(f"  k={k}  Inertia={km_tmp.inertia_:>8.2f}  Silhouette={sil_sc[-1]:.4f}  DB={db_sc[-1]:.4f}")

# ── 4. Model 1 — K-Means (k=3) ────────────────────────────────────
print("\n[E] Model 1 — K-Means Clustering  (k=3)")
K = 3
km = KMeans(n_clusters=K, n_init=100, random_state=42)
labels_km = km.fit_predict(X_scaled)
sil_km = silhouette_score(X_scaled, labels_km)
db_km  = davies_bouldin_score(X_scaled, labels_km)
metrics_km = {"silhouette": round(sil_km, 4), "davies_bouldin": round(db_km, 4)}
print(f"  Silhouette Score : {sil_km:.4f}  (higher = better, max=1)")
print(f"  Davies-Bouldin   : {db_km:.4f}  (lower  = better)")

# Assign risk profiles based on avg_leak_rate
leak_by_c_km = profile.copy()
leak_by_c_km["cluster_km"] = labels_km
leak_mean_km  = leak_by_c_km.groupby("cluster_km")["avg_leak_rate"].mean().sort_values(ascending=False)
risk_map_km   = {leak_mean_km.index[0]:"HIGH RISK",
                 leak_mean_km.index[1]:"MEDIUM RISK",
                 leak_mean_km.index[2]:"LOW RISK"}
profile["cluster_km"]      = labels_km
profile["risk_profile_km"] = profile["cluster_km"].map(risk_map_km)

# ── 5. Model 2 — Agglomerative Clustering (Ward, k=3) ─────────────
print("\n[E] Model 2 — Agglomerative Clustering  (Ward linkage, k=3)")
agg = AgglomerativeClustering(n_clusters=K, linkage="ward")
labels_agg = agg.fit_predict(X_scaled)
sil_agg = silhouette_score(X_scaled, labels_agg)
db_agg  = davies_bouldin_score(X_scaled, labels_agg)
metrics_agg = {"silhouette": round(sil_agg, 4), "davies_bouldin": round(db_agg, 4)}
print(f"  Silhouette Score : {sil_agg:.4f}")
print(f"  Davies-Bouldin   : {db_agg:.4f}")

profile["cluster_agg"]      = labels_agg
leak_by_c_agg = profile.groupby("cluster_agg")["avg_leak_rate"].mean().sort_values(ascending=False)
risk_map_agg  = {leak_by_c_agg.index[0]:"HIGH RISK",
                 leak_by_c_agg.index[1]:"MEDIUM RISK",
                 leak_by_c_agg.index[2]:"LOW RISK"}
profile["risk_profile_agg"] = profile["cluster_agg"].map(risk_map_agg)

# ── 6. Comparison & Best Model ─────────────────────────────────────
print("\n[E] Comparison")
print(f"  {'Metric':<18} {'K-Means':>10} {'Agglomerative':>15}  Winner")
print("  " + "-"*50)
for k, vkm, vag in [("Silhouette (↑)", sil_km, sil_agg),
                     ("Davies-Bouldin (↓)", db_km, db_agg)]:
    if "↑" in k:
        w = "KMeans" if vkm >= vag else "Agglom"
    else:
        w = "KMeans" if vkm <= vag else "Agglom"
    print(f"  {k:<18} {vkm:>10.4f} {vag:>15.4f}  {w}")

best_name   = "KMeans" if sil_km >= sil_agg else "AgglomerativeClustering"
best_labels = labels_km  if best_name == "KMeans" else labels_agg
risk_map    = risk_map_km if best_name == "KMeans" else risk_map_agg
best_metrics= metrics_km  if best_name == "KMeans" else metrics_agg
risk_col    = "risk_profile_km" if best_name == "KMeans" else "risk_profile_agg"
print(f"\n  >>> Best Model : {best_name}  (Silhouette = {best_metrics['silhouette']:.4f})")
print("\n  Cluster Assignments:")
print(profile[["unit_type","avg_leak_rate","member_trend",risk_col]].to_string(index=False))

# PCA for visualisation
pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
profile["pca1"], profile["pca2"] = X_pca[:,0], X_pca[:,1]
var = pca.explained_variance_ratio_
print(f"\n  PCA variance: PC1={var[0]:.1%}  PC2={var[1]:.1%}  Total={sum(var):.1%}")

# ── 7. Plots (2 × 3) ──────────────────────────────────────────────
COLORS = {"HIGH RISK":"#d62728","MEDIUM RISK":"#ff7f0e","LOW RISK":"#2ca02c"}
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle(
    "Section E — Clustering: Unit-Type Risk Profiling\n"
    "K-Means (k=3)  vs  Agglomerative Clustering (Ward, k=3)  |  Silhouette + Davies-Bouldin",
    fontsize=12, fontweight="bold"
)

# [0,0] Elbow + Silhouette
ax1b = axes[0,0].twinx()
axes[0,0].plot(list(K_range), inertias, "bo-", lw=2, ms=6, label="Inertia")
ax1b.plot(list(K_range), sil_sc, "rs--", lw=2, ms=6, label="Silhouette")
axes[0,0].axvline(K, color="gray", ls=":", alpha=0.7, label=f"k={K}")
axes[0,0].set_xlabel("k"); axes[0,0].set_ylabel("Inertia", color="blue")
ax1b.set_ylabel("Silhouette", color="red")
axes[0,0].set_title("Elbow Method & Silhouette\n(K-Means k-selection)")
h1,l1 = axes[0,0].get_legend_handles_labels()
h2,l2 = ax1b.get_legend_handles_labels()
axes[0,0].legend(h1+h2, l1+l2, fontsize=8)

# [0,1] PCA scatter — K-Means
for rp, grp in profile.groupby("risk_profile_km"):
    axes[0,1].scatter(grp["pca1"], grp["pca2"], color=COLORS.get(rp,"gray"),
                      label=rp, s=150, zorder=3)
    for _, row in grp.iterrows():
        axes[0,1].annotate(row["unit_type"], (row["pca1"],row["pca2"]),
                           textcoords="offset points", xytext=(6,4), fontsize=8)
axes[0,1].set_xlabel(f"PC1 ({var[0]:.1%})"); axes[0,1].set_ylabel(f"PC2 ({var[1]:.1%})")
axes[0,1].set_title(f"PCA 2-D — K-Means\n(Silhouette={sil_km:.4f})")
axes[0,1].legend(fontsize=8); axes[0,1].grid(True, alpha=0.3)

# [0,2] PCA scatter — Agglomerative
for rp, grp in profile.groupby("risk_profile_agg"):
    axes[0,2].scatter(grp["pca1"], grp["pca2"], color=COLORS.get(rp,"gray"),
                      label=rp, s=150, marker="^", zorder=3)
    for _, row in grp.iterrows():
        axes[0,2].annotate(row["unit_type"], (row["pca1"],row["pca2"]),
                           textcoords="offset points", xytext=(6,4), fontsize=8)
axes[0,2].set_xlabel(f"PC1 ({var[0]:.1%})"); axes[0,2].set_ylabel(f"PC2 ({var[1]:.1%})")
axes[0,2].set_title(f"PCA 2-D — Agglomerative\n(Silhouette={sil_agg:.4f})")
axes[0,2].legend(fontsize=8); axes[0,2].grid(True, alpha=0.3)

# [1,0] Dendrogram (Agglomerative linkage)
unit_labels = profile["unit_type"].tolist()
Z = linkage(X_scaled, method="ward")
dendrogram(Z, labels=unit_labels, ax=axes[1,0], leaf_rotation=30, leaf_font_size=9,
           color_threshold=0.7*max(Z[:,2]))
axes[1,0].set_title("Dendrogram — Agglomerative (Ward)")
axes[1,0].set_ylabel("Distance")

# [1,1] Heatmap — best model profile
disp_f = ["avg_leak_rate","avg_participation_rate","avg_satisfaction",
          "avg_training_level","avg_chef_ratio","total_camps"]
flbls  = ["Leak Rate","Participation","Satisfaction","Training","Chef Ratio","Camps"]
ro     = ["HIGH RISK","MEDIUM RISK","LOW RISK"]
hm     = profile.groupby(risk_col)[disp_f].mean().reindex(
             [r for r in ro if r in profile[risk_col].unique()])
norm = hm.copy()
for c in norm.columns:
    rng = norm[c].max() - norm[c].min()
    norm[c] = (norm[c] - norm[c].min()) / (rng + 1e-9)
im = axes[1,1].imshow(norm.values, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=1)
axes[1,1].set_xticks(range(len(flbls))); axes[1,1].set_xticklabels(flbls, rotation=25, ha="right", fontsize=8)
axes[1,1].set_yticks(range(len(hm))); axes[1,1].set_yticklabels(hm.index, fontsize=9)
plt.colorbar(im, ax=axes[1,1], label="Normalised")
axes[1,1].set_title(f"Cluster Profile Heatmap\n({best_name} ★ Best)")
for i in range(len(hm)):
    for j in range(len(disp_f)):
        axes[1,1].text(j, i, f"{hm.iloc[i,j]:.1f}", ha="center", va="center", fontsize=7)

# [1,2] Comparison bar
m_names = ["Silhouette (↑)", "Davies-Bouldin (↓)"]
x = np.arange(2); w = 0.35
vkm = [metrics_km["silhouette"], metrics_km["davies_bouldin"]]
vag = [metrics_agg["silhouette"], metrics_agg["davies_bouldin"]]
bars_km  = axes[1,2].bar(x-w/2, vkm, w, label="K-Means",        color="#1565C0", alpha=0.85)
bars_agg = axes[1,2].bar(x+w/2, vag, w, label="Agglomerative",  color="#e65100", alpha=0.85)
axes[1,2].set_xticks(x); axes[1,2].set_xticklabels(m_names, fontsize=9)
axes[1,2].legend(fontsize=9)
axes[1,2].set_title("Model Comparison\n(Silhouette & Davies-Bouldin)")
axes[1,2].grid(axis="y", alpha=0.3)
for bar in (bars_km if best_name=="KMeans" else bars_agg):
    axes[1,2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                   "★", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig(PLOT[3], dpi=150)
print(f"\n  Plot saved -> {PLOT[3]}")

# ── 8. Save pkl ────────────────────────────────────────────────────
best_model_col   = "cluster_km"  if best_name == "KMeans" else "cluster_agg"
best_profile_col = "risk_profile_km" if best_name == "KMeans" else "risk_profile_agg"
best_model_obj   = km if best_name == "KMeans" else agg

with open(PKL[3], "wb") as fh:
    pickle.dump({
        "model"           : best_model_obj,
        "risk_map"        : risk_map,
        "scaler"          : scaler,
        "cluster_features": CLUSTER_FEATURES,
        "metrics"         : best_metrics,
        "profile"         : profile[["unit_type", best_profile_col,
                                      "avg_leak_rate","avg_satisfaction",
                                      "pca1","pca2"]].rename(
                                columns={best_profile_col:"risk_profile"}).to_dict("records"),
        "best_model_name" : best_name,
        "comparison": {
            "KMeans": {
                "metrics"        : metrics_km,
                "risk_assignments": profile[["unit_type","risk_profile_km"]].to_dict("records"),
            },
            "AgglomerativeClustering": {
                "metrics"        : metrics_agg,
                "risk_assignments": profile[["unit_type","risk_profile_agg"]].to_dict("records"),
            },
        },
    }, fh)
print(f"  Model saved -> {PKL[3]}")
print("\n  04_clustering.py complete.")
