# Scouts ML — n8n Automation Setup Guide

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  n8n Workflow                                                   │
│                                                                 │
│  [Cron 24h] ──┐                                                 │
│               ├──► [Health Check] ──► [IF healthy?]            │
│  [Webhook]  ──┘         │                    │                  │
│                      API down             API ok                │
│                         │                    │                  │
│                   [Email Alert]    [GET /monitor/at-risk]       │
│                                         │                       │
│                                   [IF alerts > 0]               │
│                                    │         │                  │
│                            [Format Msg]  [Log: clean run]       │
│                                 │                               │
│                        [Email Alert] + [Log to file]            │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  FastAPI  (n8n_api.py — port 8000)                              │
│                                                                 │
│  GET  /health                   → API status + model inventory  │
│  GET  /monitor/at-risk          → All at-risk units (all models)│
│  POST /predict/classification   → Section C inference           │
│  POST /predict/regression       → Section D inference           │
│  POST /predict/clustering       → Section E inference           │
│  POST /predict/timeseries       → Section F inference           │
│  POST /train/{1-4}              → Trigger single model retrain  │
│  POST /train/all                → Trigger all 4 models          │
│  POST /webhook/infer            → Generic: {section, unit_type} │
│  GET  /jobs/{job_id}            → Poll training job status      │
└─────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Python ML Scripts (existing)                                   │
│  02_classification.py  → models/model1_classification.pkl       │
│  03_regression.py      → models/model2_regression.pkl           │
│  04_clustering.py      → models/model3_clustering.pkl           │
│  05_timeseries.py      → models/model4_timeseries.pkl           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Step 1 — Start the FastAPI Server

```bash
cd c:/Users/LENOVO/scouts_ml
uvicorn n8n_api:app --host 0.0.0.0 --port 8000 --reload
```

Verify it works: open http://localhost:8000/docs in your browser.

---

## Step 2 — Import Workflows into n8n

1. Open n8n (usually http://localhost:5678)
2. Click **+ New Workflow** → **Import from file**
3. Import `n8n_workflow.json`  (main inference + monitoring)
4. Import `n8n_retrain.json`   (bonus retraining pipeline)

---

## Step 3 — Configure Email Credentials

Both workflows use the **Email Send** node. Set up SMTP credentials:

1. In n8n → **Credentials** → **+ New** → search **SMTP**
2. Fill in your SMTP details (e.g. Gmail: smtp.gmail.com, port 587)
3. In each Email node → select your credential → set **To** address

---

## Step 4 — Activate Workflows

1. Open each imported workflow
2. Click the toggle (top right) → **Active**
3. The Cron trigger will fire automatically on schedule

---

## Manual Testing (without waiting for Cron)

### Test health check
```bash
curl http://localhost:8000/health
```

### Test monitoring endpoint
```bash
curl http://localhost:8000/monitor/at-risk
```

### Test classification inference
```bash
curl -X POST http://localhost:8000/predict/classification \
  -H "Content-Type: application/json" \
  -d '{"unit_type": "Louveteaux", "season": "2023/2024"}'
```

### Trigger manual retraining
```bash
curl -X POST http://localhost:8000/train/1
```

### Test the n8n Webhook (after activating workflow)
```bash
curl -X POST http://localhost:5678/webhook/scouts-infer \
  -H "Content-Type: application/json" \
  -d '{"section": 1, "unit_type": "Louveteaux", "season": "2023/2024"}'
```

---

## Rubric Coverage

| Criterion | How it's met |
|-----------|-------------|
| **A — Pipeline Design** | trigger → data retrieval → model execution → output storage. Cron + Webhook → Health Check → Inference/Monitor → Log + Alert |
| **A — Documentation** | All nodes labelled with notes. This README + workflow JSON exported. |
| **B — Model Integration** | FastAPI (`n8n_api.py`) wraps all 4 models. Inputs/outputs handled end-to-end. |
| **B — Node Types** | HTTP Request, Webhook, Cron (Schedule), Code (Execute equivalent). |
| **C — Inference Automation** | Cron runs every 24 h. Webhook for event-driven. Results logged to `n8n_inference_log.json`. |
| **C — Retraining (Bonus)** | `n8n_retrain.json`: weekly Cron (Mon 02:00) or on-demand Webhook retrains all 4 models. New PKL versions stored. Logged to `n8n_retrain_log.json`. |
| **D — Error Handling** | Health check with 3 retries. IF node gates on API status. Email alerts on API down + on at-risk detection. All runs logged. |

---

## Log Files

| File | Contents |
|------|----------|
| `n8n_api.log` | All FastAPI requests, training starts/completions, errors |
| `n8n_inference_log.json` | Timestamped record of every monitoring run + alert count |
| `n8n_retrain_log.json` | Timestamped record of every retraining run + post-retrain results |
