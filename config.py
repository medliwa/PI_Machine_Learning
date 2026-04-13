"""
config.py — Centralised paths and settings for Scouts ML project.
4 sections: C (Classification), D (Regression), E (Clustering), F (Time Series)
"""
import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
STATIC_DIR  = os.path.join(BASE_DIR, "static")

for _d in (MODELS_DIR, VISUALS_DIR, STATIC_DIR):
    os.makedirs(_d, exist_ok=True)

# Section → model number
# 1 = C (Classification), 2 = D (Regression), 3 = E (Clustering), 4 = F (Time Series)
PKL = {
    1: os.path.join(MODELS_DIR,  "model1_classification.pkl"),
    2: os.path.join(MODELS_DIR,  "model2_regression.pkl"),
    3: os.path.join(MODELS_DIR,  "model3_clustering.pkl"),
    4: os.path.join(MODELS_DIR,  "model4_timeseries.pkl"),
}

PLOT = {
    1: os.path.join(VISUALS_DIR, "model1_classification.png"),
    2: os.path.join(VISUALS_DIR, "model2_regression.png"),
    3: os.path.join(VISUALS_DIR, "model3_clustering.png"),
    4: os.path.join(VISUALS_DIR, "model4_timeseries.png"),
}
