# Medical AI Microservices Platform

A production-grade, containerised microservices platform that implements core
techniques from the **DeepLearning.AI _AI for Medicine_ Specialization**:
medical imaging classification, survival analysis, clinical risk scoring,
clinical NLP, and model interpretability — all behind a single authenticated,
rate-limited, observable API Gateway.

---

## Architecture

```
                         ┌────────────────────────────────────────────┐
                         │              API Gateway (8000)             │
   client ── JWT ──────▶ │  auth · Redis rate-limit · asyncio.gather   │
                         │           /metrics (Prometheus)             │
                         └───┬───────┬───────┬───────┬───────┬─────────┘
                             │       │       │       │       │
                  ┌──────────┘  ┌────┘   ┌───┘   ┌───┘   └────────┐
                  ▼             ▼        ▼        ▼                ▼
            Imaging(8001) Risk(8002) Survival(8003) NLP(8004) Interpret(8005)
                  │             │        │        │                │
                  └──────── MLflow (5000) · PostgreSQL (5432) · Redis (6379) ─┘

            Prometheus (9090)  ──scrapes──▶  Grafana (3000)
```

| Component        | Port | Purpose                                             |
|------------------|------|-----------------------------------------------------|
| API Gateway      | 8000 | JWT auth, rate limiting, orchestration, metrics     |
| Imaging          | 8001 | DenseNet-121 chest X-ray classifier + Grad-CAM      |
| Risk Scoring     | 8002 | Cox PH model, Random Forest, C-index                |
| Survival         | 8003 | Kaplan-Meier, Random Survival Forest                |
| Clinical NLP     | 8004 | BERT tokenisation, NegBio-style negation, BioC      |
| Interpretability | 8005 | Permutation importance, SHAP, T-learner             |
| PostgreSQL       | 5432 | Data + MLflow backend store                         |
| Redis            | 6379 | Sliding-window rate limiting                        |
| MLflow           | 5000 | Model registry / experiment tracking                |
| Prometheus       | 9090 | Metrics scraping                                    |
| Grafana          | 3000 | Dashboards (admin / admin)                          |

---

## The 5 services

### 1. Imaging Service — `:8001`
DenseNet-121 (14 CheXpert pathologies) with Grad-CAM explainability.
- `POST /predict` — multipart image upload → per-pathology probabilities.
- `POST /gradcam` — multipart image upload → base64 PNG heatmap overlay.

### 2. Risk Scoring Service — `:8002`
- `POST /predict` — Cox Proportional Hazards risk scores (lifelines).
- `POST /predict_rf` — Random Forest classifier with missing-value imputation.
- `POST /cindex` — Harrell's concordance index for supplied risk scores.

### 3. Survival Analysis Service — `:8003`
- `POST /kaplan-meier` — non-parametric survival curve.
- `POST /rsf` — Random Survival Forest (log-rank splits, Nelson-Aalen leaves),
  returns ensemble-mortality risk, train C-index and permissible-pair count.

### 4. Clinical NLP Service — `:8004`
- `POST /extract` — dictionary entity extraction with character offsets in
  **BioC** structure.
- `POST /negate` — NegBio-style rule-based negation detection.
- `POST /tokenize` — BERT tokenisation (deterministic offline fallback).

### 5. Interpretability Service — `:8005`
- `POST /importance` — permutation feature importance.
- `POST /shap` — SHAP values for a fitted model.
- `POST /tlearner` — T-learner CATE estimates for causal inference.

---

## Quick start (Docker)

```bash
docker compose up --build
```

This builds the 5 services + gateway and starts PostgreSQL, Redis, MLflow,
Prometheus and Grafana. First build pulls PyTorch/transformers and may take a
while.

Once healthy:

```bash
# 1. Get a token
TOKEN=$(curl -s -X POST localhost:8000/token \
  -H 'Content-Type: application/json' \
  -d '{"username":"clinician","password":"demo"}' | python -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

# 2. Call a service through the gateway
curl -s -X POST "localhost:8000/route/survival/kaplan-meier" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"times":[5,6,6,2,4,4],"events":[1,0,1,1,1,0]}'

# 3. Parallel fan-out across services (asyncio.gather)
curl -s -X POST "localhost:8000/orchestrate" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"calls":{"survival":{"path":"/kaplan-meier","body":{"times":[1,2,3],"events":[1,1,1]}}}}'
```

| Endpoint                              | Auth     |
|---------------------------------------|----------|
| `GET  /health`                        | none     |
| `GET  /metrics`                       | none     |
| `POST /token`                         | none     |
| `POST /route/{service}/{path}`        | Bearer   |
| `POST /orchestrate`                   | Bearer   |

Monitoring UIs: Prometheus at <http://localhost:9090>, Grafana at
<http://localhost:3000> (admin / admin, Prometheus datasource pre-provisioned).

---

## Running the tests (37 unit tests)

The unit suite targets the dependency-light algorithmic cores, so it runs
**without** Docker, PyTorch, transformers, SHAP or MLflow:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
```

Expected:

```
37 passed
```

| File                     | Tests | Covers                                              |
|--------------------------|-------|-----------------------------------------------------|
| `tests/test_survival.py` | 13    | Kaplan-Meier, permissible pairs, C-index, RSF       |
| `tests/test_risk.py`     | 12    | Cox PH, C-index, imputation, Random Forest          |
| `tests/test_nlp.py`      | 12    | tokenisation, negation detection, BioC output       |

---

## Configuration

Gateway behaviour is controlled via environment variables (see
`docker-compose.yml`):

| Variable      | Default                  | Meaning                          |
|---------------|--------------------------|----------------------------------|
| `JWT_SECRET`  | `change-me-in-production`| HS256 signing secret             |
| `RATE_LIMIT`  | `60`                     | requests per window              |
| `RATE_WINDOW` | `60`                     | window length (seconds)          |
| `REDIS_URL`   | `redis://redis:6379/0`   | rate-limiter backend             |
| `*_URL`       | `http://<service>:<port>`| upstream service addresses       |

> **Security note:** the `/token` endpoint issues a token for any non-empty
> credentials for demo purposes. Wire it to a real user store before any real
> deployment, and rotate `JWT_SECRET`.

---

## Tech stack

Python 3.10+ · FastAPI · Uvicorn · PyTorch (DenseNet-121) · scikit-learn ·
lifelines · SHAP · HuggingFace transformers (BERT) · Docker / Compose ·
MLflow · Redis · PostgreSQL · Prometheus · Grafana · pytest.

---

## Project layout

```
medical_ai_platform/
├── docker-compose.yml
├── README.md
├── requirements-dev.txt
├── api_gateway/        main.py · Dockerfile · requirements.txt
├── services/
│   ├── imaging/        main.py · Dockerfile · requirements.txt
│   ├── risk_scoring/   main.py · Dockerfile · requirements.txt
│   ├── survival/       main.py · Dockerfile · requirements.txt
│   ├── nlp/            main.py · Dockerfile · requirements.txt
│   └── interpretability/ main.py · Dockerfile · requirements.txt
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/provisioning/datasources/datasource.yml
└── tests/
    ├── conftest.py
    ├── test_survival.py
    ├── test_risk.py
    └── test_nlp.py
```
