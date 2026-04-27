"""
train_pipeline.py — Automated end-to-end ML pipeline with MLflow experiment tracking.

Runs all 4 model sections sequentially and logs every run to MLflow:
  Step 1 — Classification  (02_classification.py)  → Section C
  Step 2 — Regression      (03_regression.py)       → Section D
  Step 3 — Clustering      (04_clustering.py)       → Section E
  Step 4 — Time Series     (05_timeseries.py)       → Section F

Each step produces one MLflow run with:
  • params   — best hyperparameters, dataset size, n_features
  • metrics  — model-specific evaluation metrics (F1, RMSE, Silhouette, MAPE…)
  • artifacts — trained .pkl file, training log, plot image

Usage:
    python train_pipeline.py
    set MLFLOW_TRACKING_URI=http://localhost:5000 && python train_pipeline.py
"""

import sys
import os
import subprocess
import pickle
import time

sys.stdout.reconfigure(encoding="utf-8")

import mlflow

from config import PKL, PLOT, BASE_DIR

# ── Configuration ──────────────────────────────────────────────────────────────

EXPERIMENT_NAME = "scouts_ml"

SECTIONS = {
    1: {
        "name"   : "classification",
        "script" : os.path.join(BASE_DIR, "02_classification.py"),
        "section": "C",
        "task"   : "binary_classification",
    },
    2: {
        "name"   : "regression",
        "script" : os.path.join(BASE_DIR, "03_regression.py"),
        "section": "D",
        "task"   : "regression",
    },
    3: {
        "name"   : "clustering",
        "script" : os.path.join(BASE_DIR, "04_clustering.py"),
        "section": "E",
        "task"   : "clustering",
    },
    4: {
        "name"   : "timeseries",
        "script" : os.path.join(BASE_DIR, "05_timeseries.py"),
        "section": "F",
        "task"   : "forecasting",
    },
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def _clean(name: str) -> str:
    """Sanitise a string to be a valid MLflow metric/param key."""
    return (
        name.lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("²", "2")
        .replace("(", "")
        .replace(")", "")
        .replace("↑", "up")
        .replace("↓", "down")
    )


def _log_params_from_artifact(n: int, art: dict):
    """Log training params extracted from the pkl artifact."""
    params = {
        "best_model"   : str(art.get("best_model_name", "unknown")),
        "n_samples"    : str(art.get("n_samples", "N/A")),
        "n_features"   : str(len(art.get("feature_cols", art.get("cluster_features", [])))),
    }
    best_params = art.get("best_params", {})
    for k, v in best_params.items():
        params[f"best__{_clean(k)}"] = str(v)

    if n == 4:
        params["future_seasons"] = str(art.get("future_seasons", []))
        params["season_order"]   = str(art.get("season_order", []))

    mlflow.log_params(params)


def _log_metrics_from_artifact(n: int, art: dict):
    """Log evaluation metrics from the pkl artifact to MLflow."""
    # Best model metrics
    best_metrics = art.get("metrics", {})
    for k, v in best_metrics.items():
        if v is not None:
            try:
                mlflow.log_metric(_clean(k), float(v))
            except (ValueError, TypeError):
                pass

    # Per-model comparison metrics (prefixed by model abbreviation)
    for model_name, info in art.get("comparison", {}).items():
        prefix = _clean(model_name)[:4]
        for k, v in info.get("metrics", {}).items():
            if v is not None:
                try:
                    mlflow.log_metric(f"{prefix}__{_clean(k)}", float(v))
                except (ValueError, TypeError):
                    pass

    # Time-series overall metrics live at a different key
    if n == 4:
        for k, v in art.get("overall_metrics", {}).items():
            try:
                mlflow.log_metric(f"overall_{_clean(k)}", float(v))
            except (ValueError, TypeError):
                pass


def _log_artifacts(n: int, stdout: str):
    """Log pkl model file, training log, and plot image as MLflow artifacts."""
    # Training log (stdout of the script)
    log_path = os.path.join(BASE_DIR, f"_pipeline_log_{SECTIONS[n]['name']}.txt")
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(stdout)
    mlflow.log_artifact(log_path, "logs")
    os.remove(log_path)

    # Pkl model file
    if os.path.exists(PKL[n]):
        mlflow.log_artifact(PKL[n], "models")

    # Plot image
    if n in PLOT and os.path.exists(PLOT[n]):
        mlflow.log_artifact(PLOT[n], "plots")


# ── Per-section runner ─────────────────────────────────────────────────────────

def run_section(n: int) -> bool:
    """
    Execute training script n, then open an MLflow run and log everything.
    Returns True on success, False on failure.
    """
    meta = SECTIONS[n]
    sep  = "=" * 60

    print(f"\n{sep}")
    print(f"  PIPELINE STEP {n}/4 — {meta['name'].upper()}  (Section {meta['section']})")
    print(sep)

    t0     = time.time()
    result = subprocess.run(
        [sys.executable, meta["script"]],
        capture_output=True,
        text=True,
        cwd=BASE_DIR,
        timeout=900,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.time() - t0, 1)

    if result.returncode != 0:
        print(f"  FAILED  ({elapsed}s)")
        print(f"  --- stderr (last 600 chars) ---")
        print(result.stderr[-600:])
        return False

    print(f"  Training complete in {elapsed}s")

    # Load the saved artifact to extract metrics / params
    try:
        with open(PKL[n], "rb") as fh:
            art = pickle.load(fh)
    except Exception as exc:
        print(f"  WARNING — could not read pkl: {exc}")
        art = {}

    # ── MLflow run ─────────────────────────────────────────────────
    with mlflow.start_run(run_name=meta["name"]) as run:
        # Tags
        mlflow.set_tag("section",      meta["section"])
        mlflow.set_tag("task",         meta["task"])
        mlflow.set_tag("best_model",   str(art.get("best_model_name", "")))
        mlflow.set_tag("pipeline_step", str(n))

        # Training duration
        mlflow.log_param("training_time_s", elapsed)

        # Params, metrics, artifacts
        _log_params_from_artifact(n, art)
        _log_metrics_from_artifact(n, art)
        _log_artifacts(n, result.stdout)

        print(f"  MLflow run_id  : {run.info.run_id}")
        print(f"  Best model     : {art.get('best_model_name', 'N/A')}")
        metrics = art.get("metrics", {})
        if metrics:
            for k, v in list(metrics.items())[:3]:   # print first 3 metrics
                print(f"  {k:<14}: {v}")

    return True


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # Default to the Docker MLflow service on host port 5001.
    # Override with MLFLOW_TRACKING_URI env var if needed.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(EXPERIMENT_NAME)

    sep = "=" * 60
    print(f"\n{sep}")
    print("  SCOUTS ML — AUTOMATED TRAINING PIPELINE")
    print(f"  Experiment      : {EXPERIMENT_NAME}")
    print(f"  MLflow URI      : {mlflow.get_tracking_uri()}")
    print(f"  Steps           : 4  (Classification · Regression · Clustering · TimeSeries)")
    print(sep)

    results  = {}
    t_total  = time.time()

    for n in range(1, 5):
        results[n] = run_section(n)

    total_elapsed = round(time.time() - t_total, 1)

    print(f"\n{sep}")
    print(f"  PIPELINE COMPLETE — {total_elapsed}s total")
    print(sep)
    for n, ok in results.items():
        status = "✓ OK    " if ok else "✗ FAILED"
        print(f"  Step {n} — {SECTIONS[n]['name']:<20} {status}")

    failed = sum(1 for ok in results.values() if not ok)
    if failed:
        print(f"\n  {failed} step(s) failed. Check errors above.")
        sys.exit(1)
    else:
        print(f"\n  All steps complete. Next:")
        print(f"  • View runs  →  http://localhost:5001  (MLflow UI in Docker)")
        print(f"  • Start API  →  http://localhost:8000  (FastAPI in Docker)")


if __name__ == "__main__":
    main()
