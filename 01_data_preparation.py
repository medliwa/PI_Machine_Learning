"""
01_data_preparation.py — Data Loading, Cleaning & Feature Engineering
══════════════════════════════════════════════════════════════════════
[A] Section A of the assignment

This script documents all data preparation steps used by the three
ML models. Run it standalone to inspect the dataset.

Steps:
  1. Load raw tables from PostgreSQL (DW_Scouts)
  2. Inspect shape, types, missing values, duplicates
  3. Describe feature engineering choices
  4. Print final feature matrices ready for modelling
══════════════════════════════════════════════════════════════════════
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sqlalchemy import text
from db_connection import get_engine

SEP = "=" * 65

# ══════════════════════════════════════════════════════════════════
# 1. LOAD RAW TABLES
# ══════════════════════════════════════════════════════════════════
print(SEP)
print("  01 — DATA PREPARATION & FEATURE ENGINEERING")
print(SEP)

engine = get_engine()
with engine.connect() as conn:
    reg = pd.read_sql(text("SELECT * FROM fact_registrations"), conn)
    act = pd.read_sql(text("SELECT * FROM fact_activity"),      conn)
    trn = pd.read_sql(text("SELECT * FROM fact_training"),      conn)
    unt = pd.read_sql(text('SELECT * FROM dim_unittype'),        conn)
    dim_time = pd.read_sql(text("SELECT * FROM dim_time"),       conn)
engine.dispose()

tables = {"fact_registrations": reg, "fact_activity": act,
          "fact_training": trn, "dim_unittype": unt, "dim_time": dim_time}

# ══════════════════════════════════════════════════════════════════
# 2. DATA INSPECTION
# ══════════════════════════════════════════════════════════════════
print("\n[A.1] RAW TABLE SHAPES")
print("-" * 40)
for name, df in tables.items():
    print(f"  {name:<25}: {df.shape[0]:>4} rows × {df.shape[1]:>2} cols")

print("\n[A.2] MISSING VALUES")
print("-" * 40)
for name, df in tables.items():
    miss = df.isnull().sum()
    miss = miss[miss > 0]
    if len(miss):
        print(f"  {name}:")
        for col, n in miss.items():
            print(f"    {col:<35}: {n} ({n/len(df)*100:.1f}%)")
    else:
        print(f"  {name:<25}: no missing values")

print("\n[A.3] DUPLICATE ROWS")
print("-" * 40)
for name, df in tables.items():
    n_dup = df.duplicated().sum()
    print(f"  {name:<25}: {n_dup} duplicates")

print("\n[A.4] UNIT TYPES")
print("-" * 40)
print(unt[["Pk_unittype","unit_type"]].to_string(index=False))

print("\n[A.5] SEASONS IN REGISTRATIONS")
print("-" * 40)
seasons = reg["season"].value_counts().sort_index()
print(seasons.to_string())

# ══════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING — CLASSIFICATION (Model 1)
# ══════════════════════════════════════════════════════════════════
print("\n[A.6] FEATURE ENGINEERING — Classification (Section C)")
print("-" * 55)

act_agg = act.groupby(["fk_unit_type","season"]).agg(
    avg_participation_rate =("participation_rate",             "mean"),
    avg_satisfaction       =("participant_satisfaction_score", "mean"),
    total_camps            =("number_of_camps",                "sum"),
    total_trips            =("number_of_trips",                "sum"),
    avg_chefs              =("nb_chefs",                       "mean"),
    avg_duration_days      =("duration_days",                  "mean"),
    avg_budget             =("budget_dt",                      "mean"),
    holiday_acts           =("school_holidays",                "sum"),
    ramadan_acts           =("ramadan_period",                 "sum"),
).reset_index()

trn_agg = trn.groupby(["fk_unittype","saison"]).agg(
    avg_training_level   =("average_training_level",   "mean"),
    avg_leadership_level =("average_leadership_level", "mean"),
    avg_chef_ratio       =("unit_chef_ratio",           "mean"),
    total_training       =("training_count",            "sum"),
).reset_index().rename(columns={"saison":"season"})

df_cls = (reg
    .merge(act_agg, left_on=["fk_unittype","season"], right_on=["fk_unit_type","season"], how="left")
    .merge(trn_agg, on=["fk_unittype","season"], how="left")
    .merge(unt[["Pk_unittype","unit_type"]], left_on="fk_unittype", right_on="Pk_unittype", how="left")
)
df_cls = df_cls[df_cls["nbr_members_previous_season"] > 0].copy()

# Derived features
df_cls["pct_change"]       = (df_cls["nbr_members_season"] - df_cls["nbr_members_previous_season"]) / df_cls["nbr_members_previous_season"] * 100
df_cls["retention_rate"]   = df_cls["retained_members_count"] / df_cls["nbr_members_previous_season"].clip(1) * 100
df_cls["members_per_chef"] = df_cls["nbr_members_season"] / df_cls["avg_chefs"].clip(1)
df_cls["at_risk"]          = ((df_cls["leak_rate"] > 30) | (df_cls["pct_change"] < -20)).astype(int)

print(f"  Samples after filter : {len(df_cls)}")
print(f"  At-risk label dist.  : {df_cls['at_risk'].value_counts().to_dict()}")
print(f"  Derived features     : pct_change, retention_rate, members_per_chef")
print(f"  Target               : at_risk = 1 if leak_rate>30% OR pct_change<-20%")

# ══════════════════════════════════════════════════════════════════
# 4. FEATURE ENGINEERING — CLUSTERING (Model 2)
# ══════════════════════════════════════════════════════════════════
print("\n[A.7] FEATURE ENGINEERING — Clustering (Section E)")
print("-" * 55)

act_unit = act.groupby("fk_unit_type").agg(
    avg_participation_rate=("participation_rate",             "mean"),
    avg_satisfaction      =("participant_satisfaction_score", "mean"),
    total_camps           =("number_of_camps",                "sum"),
    avg_chefs             =("nb_chefs",                       "mean"),
    avg_budget            =("budget_dt",                      "mean"),
).reset_index()

trn_unit = trn.groupby("fk_unittype").agg(
    avg_training_level   =("average_training_level",   "mean"),
    avg_leadership_level =("average_leadership_level", "mean"),
    avg_chef_ratio       =("unit_chef_ratio",           "mean"),
    total_training       =("training_count",            "sum"),
).reset_index()

reg_profile = reg.groupby("fk_unittype").agg(
    avg_members         =("nbr_members_season", "mean"),
    avg_leak_rate       =("leak_rate",          "mean"),
    max_leak_rate       =("leak_rate",          "max"),
    member_trend        =("nbr_members_season", lambda x: (x.iloc[-1]-x.iloc[0]) / max(abs(x.iloc[0]),1) * 100),
    seasons_with_decline=("nbr_members_season", lambda x: int((x.diff().dropna()<0).sum())),
).reset_index()

profile = (reg_profile
    .merge(act_unit, left_on="fk_unittype", right_on="fk_unit_type", how="left")
    .merge(trn_unit, on="fk_unittype", how="left")
    .merge(unt[["Pk_unittype","unit_type"]], left_on="fk_unittype", right_on="Pk_unittype", how="left")
)
profile = profile[profile["fk_unittype"] != 0]
print(f"  Unit profiles built  : {len(profile)}")
print(f"  Clustering features  : 11 (leak rate, trends, participation, training…)")
print(f"  Scaling              : StandardScaler (zero mean, unit variance)")

# ══════════════════════════════════════════════════════════════════
# 5. FEATURE ENGINEERING — TIME SERIES (Model 3)
# ══════════════════════════════════════════════════════════════════
print("\n[A.8] FEATURE ENGINEERING — Time Series (Section F)")
print("-" * 55)

season_order = reg["season"].dropna().drop_duplicates().sort_values().tolist()
reg["t"]     = reg["season"].map({s:i for i,s in enumerate(season_order)})

print(f"  Seasons mapped to ordinal t: {dict(enumerate(season_order))}")
print(f"  Feature X: time index t (0, 1, 2, …)")
print(f"  Target  y: nbr_members_season")
print(f"  Train split: t=0,1  |  Test split: t=2")
print(f"  Forecast   : t=3 (2026/2027), t=4 (2027/2028)")

print("\n" + SEP)
print("  Data preparation complete. Proceed to model scripts.")
print(SEP)
