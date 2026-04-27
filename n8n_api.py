"""
n8n_api.py — FastAPI wrapper for Scouts ML models
Exposes endpoints that n8n calls via HTTP Request nodes.

Run with:  uvicorn n8n_api:app --host 0.0.0.0 --port 8000 --reload
"""

import subprocess, sys, os, pickle, logging, time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import PKL, BASE_DIR, MODELS_DIR

# ── Logging ────────────────────────────────────────────────────────
LOG_FILE = os.path.join(BASE_DIR, "n8n_api.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("n8n_api")

app = FastAPI(
    title="Scouts ML — n8n API",
    description="Inference, training, and monitoring endpoints for n8n automation",
    version="1.0.0",
)

SCRIPTS = {
    1: os.path.join(BASE_DIR, "02_classification.py"),
    2: os.path.join(BASE_DIR, "03_regression.py"),
    3: os.path.join(BASE_DIR, "04_clustering.py"),
    4: os.path.join(BASE_DIR, "05_timeseries.py"),
}

SECTION_NAMES = {
    1: "classification",
    2: "regression",
    3: "clustering",
    4: "timeseries",
}

# In-memory job store (per process lifetime)
jobs: dict = {}


# ── Helpers ────────────────────────────────────────────────────────
def _load_pkl(n: int):
    path = PKL[n]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model {n} not trained yet. POST /train/{n} first.")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _run_script(n: int, job_id: str):
    """Background task: run a training script and record result."""
    jobs[job_id] = {"status": "running", "started": datetime.utcnow().isoformat(), "error": ""}
    log.info(f"Job {job_id}: starting script {SCRIPTS[n]}")
    try:
        r = subprocess.run(
            [sys.executable, SCRIPTS[n]],
            capture_output=True, text=True, cwd=BASE_DIR,
            timeout=600, encoding="utf-8", errors="replace",
        )
        status = "done" if r.returncode == 0 else "error"
        jobs[job_id].update(
            status=status,
            returncode=r.returncode,
            stdout=r.stdout[-3000:],   # keep last 3 000 chars
            error=r.stderr[-1000:] if r.returncode != 0 else "",
            finished=datetime.utcnow().isoformat(),
        )
        log.info(f"Job {job_id}: finished with status={status}")
    except subprocess.TimeoutExpired:
        jobs[job_id].update(status="error", error="Script timed out (600 s).")
        log.error(f"Job {job_id}: timeout")
    except Exception as e:
        jobs[job_id].update(status="error", error=str(e))
        log.error(f"Job {job_id}: exception — {e}")


# ══════════════════════════════════════════════════════════════════
# Health & Status
# ══════════════════════════════════════════════════════════════════
@app.get("/health")
def health():
    """n8n pings this to confirm the API is alive."""
    trained = {SECTION_NAMES[n]: os.path.exists(PKL[n]) for n in range(1, 5)}
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat(), "models_trained": trained}


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, f"Job '{job_id}' not found.")
    return jobs[job_id]


# ══════════════════════════════════════════════════════════════════
# Training (Execute Command equivalent)
# ══════════════════════════════════════════════════════════════════
# NOTE: /train/all MUST be defined before /train/{n} so FastAPI
# does not try to parse "all" as an integer.
@app.post("/train/all")
def train_all(background_tasks: BackgroundTasks):
    """Retrain all 4 models sequentially (used by retraining workflow)."""
    results = []
    for n in range(1, 5):
        job_id = f"train_{SECTION_NAMES[n]}_{int(time.time())}"
        background_tasks.add_task(_run_script, n, job_id)
        results.append({"job_id": job_id, "model": SECTION_NAMES[n]})
    return {"queued": results}


@app.post("/train/{n}")
def train(n: int, background_tasks: BackgroundTasks):
    """Trigger training for a single model n (1–4)."""
    if n not in SCRIPTS:
        raise HTTPException(400, "Model number must be 1–4.")
    job_id = f"train_{SECTION_NAMES[n]}_{int(time.time())}"
    background_tasks.add_task(_run_script, n, job_id)
    log.info(f"Training triggered: model={n}, job_id={job_id}")
    return {"job_id": job_id, "model": SECTION_NAMES[n], "status": "queued"}


# ══════════════════════════════════════════════════════════════════
# Inference — Classification (Section C)
# ══════════════════════════════════════════════════════════════════
class PredictClassRequest(BaseModel):
    unit_type: str
    season: str = ""

@app.post("/predict/classification")
def predict_classification(req: PredictClassRequest):
    try:
        art   = _load_pkl(1)
        preds = [p for p in art["predictions"] if p["unit_type"] == req.unit_type]
        if not preds:
            raise HTTPException(400, f"Unknown unit_type '{req.unit_type}'")
        res  = next((p for p in preds if p["season"] == req.season), preds[-1])
        top3 = sorted(art["importances"].items(), key=lambda x: x[1], reverse=True)[:3]
        result = {
            "section"   : "C — Classification",
            "unit_type" : res["unit_type"],
            "season"    : res["season"],
            "label"     : "AT RISK" if res["prediction"] == 1 else "SAFE",
            "probability": round(res["probability"], 3),
            "actual"    : "AT RISK" if res["at_risk"] == 1 else "SAFE",
            "leak_rate" : round(res.get("leak_rate", 0), 1),
            "pct_change": round(res.get("pct_change", 0), 1),
            "top_features": [{"name": k, "importance": round(v, 4)} for k, v in top3],
            "best_model": art.get("best_model_name", ""),
        }
        log.info(f"Classification predict: {req.unit_type}/{req.season} → {result['label']}")
        return result
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))


# ══════════════════════════════════════════════════════════════════
# Inference — Regression (Section D)
# ══════════════════════════════════════════════════════════════════
class PredictRegRequest(BaseModel):
    unit_type: str
    season: str = ""

@app.post("/predict/regression")
def predict_regression(req: PredictRegRequest):
    try:
        art   = _load_pkl(2)
        preds = [p for p in art["predictions"] if p["unit_type"] == req.unit_type]
        if not preds:
            raise HTTPException(400, f"Unknown unit_type '{req.unit_type}'")
        res = next((p for p in preds if p["season"] == req.season), preds[-1])
        result = {
            "section"   : "D — Regression",
            "unit_type" : res["unit_type"],
            "season"    : res.get("season", ""),
            "actual"    : res["nbr_members_season"],
            "predicted" : round(res["reg_prediction"], 1),
            "error"     : round(abs(res["nbr_members_season"] - res["reg_prediction"]), 1),
            "metrics"   : art["metrics"],
            "best_model": art.get("best_model_name", ""),
        }
        log.info(f"Regression predict: {req.unit_type}/{req.season} → predicted={result['predicted']}")
        return result
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))


# ══════════════════════════════════════════════════════════════════
# Inference — Clustering (Section E)
# ══════════════════════════════════════════════════════════════════
class PredictClusterRequest(BaseModel):
    unit_type: str

@app.post("/predict/clustering")
def predict_clustering(req: PredictClusterRequest):
    try:
        art   = _load_pkl(3)
        match = next((p for p in art["profile"] if p["unit_type"] == req.unit_type), None)
        if not match:
            raise HTTPException(400, f"Unknown unit_type '{req.unit_type}'")
        result = {
            "section"          : "E — Clustering",
            "unit_type"        : match["unit_type"],
            "risk_profile"     : match["risk_profile"],
            "avg_leak_rate"    : round(match.get("avg_leak_rate", 0), 1),
            "avg_satisfaction" : round(match.get("avg_satisfaction", 0), 2),
            "metrics"          : art["metrics"],
            "best_model"       : art.get("best_model_name", ""),
        }
        log.info(f"Clustering predict: {req.unit_type} → {result['risk_profile']}")
        return result
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))


# ══════════════════════════════════════════════════════════════════
# Inference — Time Series (Section F)
# ══════════════════════════════════════════════════════════════════
class PredictTSRequest(BaseModel):
    unit_type: str

@app.post("/predict/timeseries")
def predict_timeseries(req: PredictTSRequest):
    try:
        art = _load_pkl(4)
        if req.unit_type not in art["unit_types"]:
            raise HTTPException(400, f"Unknown unit_type '{req.unit_type}'")
        res = next(r for r in art["results_df"] if r["unit_type"] == req.unit_type)
        fs  = art["future_seasons"]
        fc  = art["forecasts"].get(req.unit_type, {})
        result = {
            "section"     : "F — Time Series",
            "unit_type"   : req.unit_type,
            "last_members": res["last_members"],
            "at_risk"     : res["at_risk"],
            "forecast"    : [
                {"season": fs[0], "members": res["fc_Y1"]},
                {"season": fs[1], "members": res["fc_Y2"]},
            ],
            "metrics"     : {"mape": res["mape"], "rmse": res["rmse"], "mae": res["mae"]},
            "best_model"  : art.get("best_model_name", ""),
            "history"     : [
                {"season": art["season_order"][i], "members": int(v)}
                for i, v in enumerate(fc.get("y_obs", []))
            ],
        }
        log.info(f"TimeSeries predict: {req.unit_type} → at_risk={result['at_risk']}")
        return result
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))


# ══════════════════════════════════════════════════════════════════
# Monitoring — full at-risk summary (used by Cron workflow)
# ══════════════════════════════════════════════════════════════════
@app.get("/monitor/at-risk")
def monitor_at_risk():
    """
    Returns all at-risk units across classification + time series.
    n8n checks this on a schedule and sends alerts if any are found.
    """
    alerts = []
    try:
        art1 = _load_pkl(1)
        for p in art1["predictions"]:
            if p["prediction"] == 1:
                alerts.append({
                    "source"    : "classification",
                    "unit_type" : p["unit_type"],
                    "season"    : p["season"],
                    "probability": round(p["probability"], 3),
                    "leak_rate" : round(p.get("leak_rate", 0), 1),
                })
    except FileNotFoundError:
        pass

    try:
        art4 = _load_pkl(4)
        for r in art4["results_df"]:
            if r["at_risk"]:
                alerts.append({
                    "source"    : "timeseries",
                    "unit_type" : r["unit_type"],
                    "last_members": r["last_members"],
                    "forecast_Y1" : r["fc_Y1"],
                })
    except FileNotFoundError:
        pass

    log.info(f"Monitor /at-risk → {len(alerts)} alerts")
    return {
        "timestamp" : datetime.utcnow().isoformat(),
        "alert_count": len(alerts),
        "alerts"    : alerts,
    }


# ══════════════════════════════════════════════════════════════════
# Logging endpoints (replaces fs.writeFileSync in n8n Code nodes)
# ══════════════════════════════════════════════════════════════════
def _append_log(path: str, entry: dict, max_entries: int = 500):
    existing = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
        except Exception:
            existing = []
    existing.append(entry)
    if len(existing) > max_entries:
        existing = existing[-max_entries:]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(existing, fh, ensure_ascii=False, indent=2)
    return len(existing)


import json as _json_mod

@app.post("/log/inference")
def log_inference(payload: dict):
    """Called by n8n Code node instead of fs.writeFileSync."""
    log_path = os.path.join(BASE_DIR, "n8n_inference_log.json")
    entry = {"timestamp": datetime.utcnow().isoformat(), "run_type": "cron", "data": payload}
    count = _append_log(log_path, entry)
    log.info(f"Inference log written — {count} entries total")
    return {"logged": True, "entry_count": count, "timestamp": entry["timestamp"]}


@app.post("/log/retrain")
def log_retrain(payload: dict):
    """Called by n8n Code node instead of fs.writeFileSync."""
    log_path = os.path.join(BASE_DIR, "n8n_retrain_log.json")
    entry = {"timestamp": datetime.utcnow().isoformat(), **payload}
    count = _append_log(log_path, entry)
    log.info(f"Retrain log written — {count} entries total")
    return {"logged": True, "entry_count": count, "timestamp": entry["timestamp"]}


# ══════════════════════════════════════════════════════════════════
# Webhook entry point (n8n Webhook node posts here)
# ══════════════════════════════════════════════════════════════════
@app.post("/webhook/infer")
def webhook_infer(payload: dict):
    """
    Generic webhook: n8n posts {"section": 1-4, "unit_type": "...", "season": "..."}
    Returns inference result from the correct model.
    """
    section   = payload.get("section")
    unit_type = payload.get("unit_type", "")
    season    = payload.get("season", "")

    if section == 1:
        return predict_classification(PredictClassRequest(unit_type=unit_type, season=season))
    elif section == 2:
        return predict_regression(PredictRegRequest(unit_type=unit_type, season=season))
    elif section == 3:
        return predict_clustering(PredictClusterRequest(unit_type=unit_type))
    elif section == 4:
        return predict_timeseries(PredictTSRequest(unit_type=unit_type))
    else:
        raise HTTPException(400, "Payload must include 'section' (1–4).")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("n8n_api:app", host="0.0.0.0", port=8000, reload=True)
