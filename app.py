"""
app.py — Scouts ML Web Dashboard (Flask)
4 Sections: C=Classification, D=Regression, E=Clustering, F=Time Series
Each section has 2 models with comparison.
"""

import base64, os, pickle, subprocess, sys, threading, time
from flask import Flask, jsonify, render_template, request, send_file
from config import PKL, PLOT, BASE_DIR

app = Flask(__name__)

SCRIPTS = {
    1: os.path.join(BASE_DIR, "02_classification.py"),
    2: os.path.join(BASE_DIR, "03_regression.py"),
    3: os.path.join(BASE_DIR, "04_clustering.py"),
    4: os.path.join(BASE_DIR, "05_timeseries.py"),
}

MODEL_META = {
    1: {
        "title"    : "Classification",
        "subtitle" : "At-Risk Unit Detection",
        "model1"   : "Random Forest Classifier",
        "model2"   : "Logistic Regression",
        "validation": "Leave-One-Out CV",
        "metrics"  : "Accuracy · Precision · Recall · F1 · ROC-AUC",
    },
    2: {
        "title"    : "Regression",
        "subtitle" : "Membership Volume Prediction",
        "model1"   : "Ridge Regression",
        "model2"   : "Random Forest Regressor",
        "validation": "KFold CV (k=3)",
        "metrics"  : "MSE · RMSE · MAE · R²",
    },
    3: {
        "title"    : "Clustering",
        "subtitle" : "Unit-Type Risk Profiling",
        "model1"   : "K-Means (k=3)",
        "model2"   : "Agglomerative (Ward, k=3)",
        "validation": "Silhouette + Davies-Bouldin + Elbow",
        "metrics"  : "Silhouette · Davies-Bouldin",
    },
    4: {
        "title"    : "Time Series",
        "subtitle" : "Membership Trend Forecasting",
        "model1"   : "Linear Regression (trend)",
        "model2"   : "Holt's Exponential Smoothing",
        "validation": "Train t=0,1 / Test t=2",
        "metrics"  : "MAPE · RMSE · MAE",
    },
}

jobs: dict = {}


# ── Background runner ──────────────────────────────────────────────
def _run(model_num: int, job_id: str):
    jobs[job_id] = {"status":"running","output":"","error":"","returncode":None}
    try:
        r = subprocess.run(
            [sys.executable, SCRIPTS[model_num]],
            capture_output=True, text=True, cwd=BASE_DIR,
            timeout=600, encoding="utf-8", errors="replace",
        )
        jobs[job_id].update(output=r.stdout, error=r.stderr,
                            returncode=r.returncode,
                            status="done" if r.returncode==0 else "error")
    except subprocess.TimeoutExpired:
        jobs[job_id].update(status="error", error="Timed out (600 s).")
    except Exception as e:
        jobs[job_id].update(status="error", error=str(e))


def _load_pkl(num: int):
    path = PKL[num]
    if not os.path.exists(path):
        raise FileNotFoundError(f"Section {'CDEF'[num-1]} not trained yet — click Run Analysis first.")
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ══════════════════════════════════════════════════════════════════
# Pages
# ══════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    trained = {n: os.path.exists(PKL[n]) for n in (1, 2, 3, 4)}
    return render_template("index.html", models=MODEL_META, trained=trained)


# ══════════════════════════════════════════════════════════════════
# Run + Status
# ══════════════════════════════════════════════════════════════════
@app.route("/api/run/<int:n>", methods=["POST"])
def api_run(n):
    if n not in SCRIPTS:
        return jsonify({"error": "Invalid model"}), 400
    jid = f"m{n}_{int(time.time())}"
    threading.Thread(target=_run, args=(n, jid), daemon=True).start()
    return jsonify({"job_id": jid})


@app.route("/api/status/<jid>")
def api_status(jid):
    if jid not in jobs:
        return jsonify({"status": "not_found"}), 404
    job = dict(jobs[jid])
    if job["status"] == "done":
        n = int(jid[1])
        if n in PLOT and os.path.exists(PLOT[n]):
            with open(PLOT[n], "rb") as fh:
                job["image_b64"] = base64.b64encode(fh.read()).decode()
    return jsonify(job)


# ══════════════════════════════════════════════════════════════════
# Image serving
# ══════════════════════════════════════════════════════════════════
@app.route("/api/image/<int:n>")
def api_image(n):
    if n not in PLOT:
        return jsonify({"error": "Invalid model"}), 400
    if not os.path.exists(PLOT[n]):
        return jsonify({"error": "Plot not found — run analysis first"}), 404
    return send_file(PLOT[n], mimetype="image/png")


# ══════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════
@app.route("/api/metrics/<int:n>")
def api_metrics(n):
    try:
        art = _load_pkl(n)
        base = {
            "best_model_name": art.get("best_model_name", ""),
            "comparison"     : art.get("comparison", {}),
        }
        if n == 1:
            return jsonify({**base,
                "metrics"    : art["metrics"],
                "best_params": art["best_params"],
                "n_samples"  : art["n_samples"],
                "predictions": art.get("predictions", []),
            })
        if n == 2:
            return jsonify({**base,
                "metrics"    : art["metrics"],
                "best_params": art["best_params"],
                "n_samples"  : art["n_samples"],
                "predictions": art.get("predictions", []),
            })
        if n == 3:
            return jsonify({**base,
                "metrics": art["metrics"],
                "profile": art.get("profile", []),
            })
        if n == 4:
            res = art["results_df"]
            return jsonify({**base,
                "results"        : res,
                "overall_metrics": art["overall_metrics"],
                "at_risk"        : [r["unit_type"] for r in res if r["at_risk"]],
                "stable"         : [r["unit_type"] for r in res if not r["at_risk"]],
            })
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════════════════════════
# Unit types list (for predict dropdowns)
# ══════════════════════════════════════════════════════════════════
@app.route("/api/units")
def api_units():
    for n in (4, 3, 1):
        try:
            art = _load_pkl(n)
            if n == 4:
                units   = art["unit_types"]
                seasons = art["season_order"]
            elif n == 3:
                units   = [p["unit_type"] for p in art["profile"]]
                seasons = []
            else:
                units   = sorted(set(p["unit_type"] for p in art["predictions"]))
                seasons = sorted(set(p["season"]    for p in art["predictions"]))
            return jsonify({"unit_types": units, "seasons": seasons})
        except FileNotFoundError:
            continue
    return jsonify({"error": "No models trained yet — run at least one analysis first"}), 400


# ══════════════════════════════════════════════════════════════════
# Predictions (unit-type lookup — results from stored pkl)
# ══════════════════════════════════════════════════════════════════
@app.route("/api/predict/1", methods=["POST"])
def predict_1():
    try:
        art    = _load_pkl(1)
        data   = request.get_json(force=True)
        unit   = data.get("unit_type", "")
        season = data.get("season", "")
        preds  = [p for p in art["predictions"] if p["unit_type"] == unit]
        if not preds:
            return jsonify({"error": f"Unknown unit type '{unit}'"}), 400
        res  = next((p for p in preds if p["season"] == season), preds[-1])
        top3 = sorted(art["importances"].items(), key=lambda x: x[1], reverse=True)[:3]
        return jsonify({
            "label"     : "AT RISK" if res["prediction"] == 1 else "SAFE",
            "proba"     : round(res["probability"], 3),
            "actual"    : "AT RISK" if res["at_risk"] == 1 else "SAFE",
            "leak_rate" : round(res.get("leak_rate", 0), 1),
            "pct_change": round(res.get("pct_change", 0), 1),
            "season"    : res["season"],
            "unit_type" : res["unit_type"],
            "top3"      : [{"name": k, "val": round(v, 4)} for k, v in top3],
            "best_model": art.get("best_model_name", ""),
        })
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/2", methods=["POST"])
def predict_2():
    try:
        art    = _load_pkl(2)
        data   = request.get_json(force=True)
        unit   = data.get("unit_type", "")
        season = data.get("season", "")
        preds  = [p for p in art["predictions"] if p["unit_type"] == unit]
        if not preds:
            return jsonify({"error": f"Unknown unit type '{unit}'"}), 400
        res = next((p for p in preds if p["season"] == season), preds[-1])
        return jsonify({
            "unit_type"    : res["unit_type"],
            "season"       : res.get("season", ""),
            "actual"       : res["nbr_members_season"],
            "predicted"    : round(res["reg_prediction"], 1),
            "error"        : round(abs(res["nbr_members_season"] - res["reg_prediction"]), 1),
            "metrics"      : art["metrics"],
            "best_model"   : art.get("best_model_name", ""),
        })
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/3", methods=["POST"])
def predict_3():
    try:
        art  = _load_pkl(3)
        unit = request.get_json(force=True).get("unit_type", "")
        match = next((p for p in art["profile"] if p["unit_type"] == unit), None)
        if not match:
            return jsonify({"error": f"Unknown unit type '{unit}'"}), 400
        return jsonify({
            "risk"            : match["risk_profile"],
            "unit_type"       : match["unit_type"],
            "avg_leak_rate"   : round(match.get("avg_leak_rate", 0), 1),
            "avg_satisfaction": round(match.get("avg_satisfaction", 0), 2),
            "metrics"         : art["metrics"],
            "best_model"      : art.get("best_model_name", ""),
        })
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/4", methods=["POST"])
def predict_4():
    try:
        art = _load_pkl(4)
        ut  = request.get_json(force=True).get("unit_type", "")
        if ut not in art["unit_types"]:
            return jsonify({"error": f"Unknown unit type '{ut}'"}), 400
        res = next(r for r in art["results_df"] if r["unit_type"] == ut)
        fc  = art["forecasts"].get(ut, {})
        fs  = art["future_seasons"]
        return jsonify({
            "unit_type"   : ut,
            "last_members": res["last_members"],
            "coef"        : res.get("coef", 0),
            "r2"          : res.get("r2", 0),
            "at_risk"     : res["at_risk"],
            "forecast"    : [{"season": fs[0], "members": res["fc_Y1"]},
                              {"season": fs[1], "members": res["fc_Y2"]}],
            "metrics"     : {"mape": res["mape"], "rmse": res["rmse"], "mae": res["mae"]},
            "history"     : [{"season": art["season_order"][i], "members": int(v)}
                              for i, v in enumerate(fc.get("y_obs", []))],
            "best_model"  : art.get("best_model_name", ""),
        })
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n  Scouts ML Dashboard  ->  http://localhost:5000\n")
    app.run(debug=False, port=5000, threaded=True)
