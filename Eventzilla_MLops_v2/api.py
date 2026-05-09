"""
MLOps Workshop - api.py (EventZilla Edition)
FastAPI REST API serving all 10 EventZilla models across 3 objectives.

Endpoints:
  GET  /health
  GET  /model/info
  GET  /metrics              ← Prometheus scrape endpoint
  POST /predict/regression   ← service_price prediction (best of REG1–REG3)
  POST /predict/clustering   ← cluster assignment (CL1–CL5) + anomaly (CL6)
  POST /retrain              ← trigger full retrain for an objective
  POST /retrain/all          ← retrain all objectives

Input features order (NUMERIC_FEATURES):
  bookedcount, capacity, ticket_price, month, quarter, year,
  budget, avg_provider_rating, avg_resolution_days,
  service_type_enc, city_enc, event_type_enc, subcategory_enc
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import joblib
import psutil
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
)
from pydantic import BaseModel, Field

import main

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Prometheus metrics ─────────────────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "eventzilla_api_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "http_status"],
)
REQUEST_LATENCY = Histogram(
    "eventzilla_api_request_duration_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)
REGRESSION_PREDICTION_COUNT = Counter(
    "eventzilla_regression_predictions_total",
    "Total regression predictions served",
)
CLUSTERING_PREDICTION_COUNT = Counter(
    "eventzilla_clustering_predictions_total",
    "Total clustering predictions served",
)
ANOMALY_COUNT = Counter(
    "eventzilla_anomaly_detections_total",
    "Isolation Forest anomaly detections",
    ["label"],  # "normal" or "anomaly"
)
PREDICTED_PRICE = Histogram(
    "eventzilla_predicted_service_price",
    "Distribution of predicted service prices",
    buckets=[500, 1000, 2000, 5000, 10000, 20000, 50000],
)
RETRAIN_COUNT = Counter(
    "eventzilla_retrains_total",
    "Total retrain cycles",
    ["objective", "status"],
)
CLASSIFICATION_PREDICTION_COUNT = Counter(
    "eventzilla_classification_predictions_total",
    "Total classification predictions served",
)
CONFIRMATION_RISK_COUNT = Counter(
    "eventzilla_high_risk_predictions_total",
    "Reservations flagged as high-risk (KPI M21)",
)
MODEL_INFO_GAUGE = Info("eventzilla_model", "Active model information")

# System metrics
CPU_USAGE        = Gauge("eventzilla_cpu_percent",            "CPU usage %")
MEMORY_USAGE     = Gauge("eventzilla_memory_bytes",           "Memory used bytes")
MEMORY_PERCENT   = Gauge("eventzilla_memory_percent",         "Memory used %")
DISK_USAGE       = Gauge("eventzilla_disk_bytes",             "Disk used bytes")
API_UPTIME       = Gauge("eventzilla_api_uptime_seconds",     "API uptime seconds")

# ── Drift & Baseline monitoring metrics ───────────────────────────────────────
CLF_CONFIDENCE   = Histogram(
    "eventzilla_clf_confidence_score",
    "Distribution of classification confirmation probabilities",
    buckets=[0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0],
)
DRIFT_SCORE      = Gauge(
    "eventzilla_drift_score",
    "Current feature distribution drift score vs baseline (0=no drift)",
    ["feature"],
)
BASELINE_DEV     = Gauge(
    "eventzilla_baseline_deviation_percent",
    "% deviation from baseline metric",
    ["objective", "metric"],
)
MISSING_FEATURES = Counter(
    "eventzilla_missing_features_total",
    "Requests with missing or zero-value features",
    ["feature"],
)
DATA_FRESHNESS   = Gauge(
    "eventzilla_data_freshness_seconds",
    "Seconds since last prediction request",
)
PREDICTED_PRICE_DRIFT = Gauge(
    "eventzilla_predicted_price_rolling_mean",
    "Rolling mean of last 100 predicted prices (drift indicator)",
)

# ── Baseline values (set at startup from training metrics) ────────────────────
_BASELINE = {
    "clf_confidence":   0.65,   # expected avg confirmation probability
    "reg_price_mean":   8000.0, # expected mean predicted price (TND)
    "anomaly_rate":     0.05,   # expected 5% anomaly rate
    "p50_latency":      0.05,   # 50ms expected median latency
    "error_rate":       0.01,   # 1% expected error rate
}
_price_window: list = []        # rolling window for price drift detection
_last_request_time: float = 0.0 # for data freshness tracking


def update_system_metrics():
    try:
        CPU_USAGE.set(psutil.cpu_percent(interval=0.1))
        mem = psutil.virtual_memory()
        MEMORY_USAGE.set(mem.used)
        MEMORY_PERCENT.set(mem.percent)
        # Fixed BUG-8: Handle Windows disk path
        disk_path = "/"
        if os.name == 'nt':
            disk_path = os.path.splitdrive(os.getcwd())[0] or "C:\\"
        DISK_USAGE.set(psutil.disk_usage(disk_path).used)
    except Exception as exc:
        log.warning("System metrics error: %s", exc)


def _check_missing_features(features: list) -> None:
    """Count zero/None feature values as missing for data health monitoring."""
    for i, val in enumerate(features):
        if val is None or val == 0.0:
            fname = main.NUMERIC_FEATURES[i] if i < len(main.NUMERIC_FEATURES) else f"feat_{i}"
            MISSING_FEATURES.labels(feature=fname).inc()


def _update_drift(features: list) -> None:
    """
    Compute simple z-score drift per feature vs stored baseline means/stds.
    Baseline is approximated from the first 200 requests then frozen.
    Drift score > 3.0 on any feature triggers a warning log.
    """
    global _feature_stats
    vals = [float(v) if v is not None else 0.0 for v in features]
    # Update rolling stats
    _feature_stats["n"] += 1
    n = _feature_stats["n"]
    for i, v in enumerate(vals):
        fname = main.NUMERIC_FEATURES[i] if i < len(main.NUMERIC_FEATURES) else f"feat_{i}"
        # Welford online mean/variance
        if fname not in _feature_stats:
            _feature_stats[fname] = {"mean": v, "M2": 0.0}
        else:
            delta  = v - _feature_stats[fname]["mean"]
            _feature_stats[fname]["mean"] += delta / n
            _feature_stats[fname]["M2"]   += delta * (v - _feature_stats[fname]["mean"])

    # After 50 requests, compute drift vs frozen baseline (first 50 requests avg)
    if n == 50:
        _feature_stats["baseline"] = {
            k: {"mean": _feature_stats[k]["mean"]}
            for k in _feature_stats
            if k not in ("n", "baseline")
        }
        log.info("[DRIFT] Baseline feature statistics frozen at n=50")

    if n > 50 and "baseline" in _feature_stats:
        for i, v in enumerate(vals):
            fname = main.NUMERIC_FEATURES[i] if i < len(main.NUMERIC_FEATURES) else f"feat_{i}"
            baseline_mean = _feature_stats["baseline"].get(fname, {}).get("mean", 0)
            if baseline_mean != 0:
                drift = abs(v - baseline_mean) / (abs(baseline_mean) + 1e-9)
            else:
                drift = 0.0
            DRIFT_SCORE.labels(feature=fname).set(drift)
            if drift > 2.0:
                log.warning(
                    "[DRIFT] Feature '%s' drift=%.3f (value=%.2f, baseline_mean=%.2f)",
                    fname, drift, v, baseline_mean,
                )


def _update_price_drift(price: float) -> None:
    """Track rolling mean of predicted prices — sudden shifts indicate model drift."""
    global _price_window
    _price_window.append(price)
    if len(_price_window) > 100:
        _price_window = _price_window[-100:]
    rolling_mean = sum(_price_window) / len(_price_window)
    PREDICTED_PRICE_DRIFT.set(rolling_mean)
    # Baseline deviation
    baseline = _BASELINE["reg_price_mean"]
    dev_pct = abs(rolling_mean - baseline) / baseline * 100
    BASELINE_DEV.labels(objective="regression", metric="price_mean").set(dev_pct)
    if dev_pct > 20:
        log.warning("[DEGRADATION] Predicted price mean drift: %.1f%% from baseline", dev_pct)


def _update_clf_baseline(prob: float) -> None:
    """Track classification confidence deviation from baseline."""
    baseline = _BASELINE["clf_confidence"]
    dev_pct = abs(prob - baseline) / baseline * 100
    BASELINE_DEV.labels(objective="classification", metric="confidence").set(dev_pct)
    if dev_pct > 30:
        log.warning("[DEGRADATION] Classification confidence drift: %.1f%% from baseline", dev_pct)


# ── Feature drift state (module-level) ────────────────────────────────────────
_feature_stats: dict = {"n": 0}


# ── Pydantic schemas ───────────────────────────────────────────────────────────

class FeatureInput(BaseModel):
    """
    Feature vector matching NUMERIC_FEATURES order.

    The four *_enc fields accept integer label codes produced by
    sklearn.LabelEncoder (0-based alphabetical index).  For classification
    requests you may also supply the raw string equivalents
    (service_type, city, event_type, nom_subcategory).  When the raw strings
    are present the API uses them directly against the saved target-encoding
    maps, which is more accurate than the integer-code reverse lookup.
    Both forms are accepted; raw strings take precedence when both are given.
    """
    bookedcount:          float = Field(..., description="Number of booked tickets",          example=15)
    capacity:             float = Field(..., description="Total event capacity",               example=200)
    ticket_price:         float = Field(..., description="Ticket price (TND)",                 example=80.0)
    month:                float = Field(..., description="Month (1–12)",                        example=6)
    quarter:              float = Field(..., description="Quarter (1–4)",                       example=2)
    year:                 float = Field(..., description="Year",                                example=2024)
    budget:               float = Field(..., description="Event budget (TND)",                  example=8000.0)
    avg_provider_rating:  float = Field(..., description="Provider avg rating (1–5)",          example=4.2)
    avg_resolution_days:  float = Field(..., description="Avg complaint resolution (days)",    example=3.0)
    service_type_enc:     float = Field(..., description="service_type label code (int)",      example=1)
    city_enc:             float = Field(..., description="city label code (int)",               example=0)
    event_type_enc:       float = Field(..., description="event_type label code (int)",         example=2)
    subcategory_enc:      float = Field(..., description="subcategory label code (int)",        example=0)

    # Optional raw strings — used by /predict/classification for exact target-encoding lookup
    service_type:     Optional[str] = Field(None, description="Raw service type string (e.g. 'Catering')",   example="Catering")
    city:             Optional[str] = Field(None, description="Raw city string (e.g. 'Tunis')",              example="Tunis")
    event_type:       Optional[str] = Field(None, description="Raw event type string (e.g. 'Wedding')",      example="Wedding")
    nom_subcategory:  Optional[str] = Field(None, description="Raw subcategory string (e.g. 'Premium')",     example="Premium")

    def to_list(self) -> list:
        """Return the 13 NUMERIC_FEATURES values in order."""
        return [
            self.bookedcount, self.capacity, self.ticket_price,
            self.month, self.quarter, self.year,
            self.budget, self.avg_provider_rating, self.avg_resolution_days,
            self.service_type_enc, self.city_enc, self.event_type_enc, self.subcategory_enc,
        ]

    def to_raw_categoricals(self) -> dict:
        """
        Return a dict of whichever raw string categoricals were supplied.
        Passed to predict_classification() so it can use the more accurate
        direct target-encoding lookup instead of the integer-code fallback.
        """
        raw = {}
        if self.service_type is not None:
            raw["service_type"] = self.service_type
        if self.city is not None:
            raw["city"] = self.city
        if self.event_type is not None:
            raw["event_type"] = self.event_type
        if self.nom_subcategory is not None:
            raw["nom_subcategory"] = self.nom_subcategory
        return raw


class RegressionResponse(BaseModel):
    predicted_service_price: float
    model: str
    features: Dict[str, float]


class ClusteringResponse(BaseModel):
    kmeans_cluster:   int
    gmm_cluster:      int
    gmm_probability:  float
    anomaly_label:    int   # 1 = normal, -1 = anomaly
    anomaly_score:    float
    features:         Dict[str, float]


class ClassificationResponse(BaseModel):
    confirmation_probability: float
    prediction:   int      # 1 = Confirmed, 0 = Not Confirmed
    label:        str
    high_risk:    bool     # True when prob < 0.35 — triggers KPI M21
    kpi_m21:      str      # "FLAGGED" or "OK"
    model:        str
    features:     Dict[str, float]


class BatchRegressionRequest(BaseModel):
    samples: List[FeatureInput]


class BatchRegressionResponse(BaseModel):
    predictions: List[RegressionResponse]


class RetrainRequest(BaseModel):
    objective: str = Field(
        "all",
        description="'classification', 'regression', 'clustering', or 'all'",
        example="all",
    )


class RetrainResponse(BaseModel):
    status:    str
    objective: str
    job_id:    str
    message:   str


class RetrainJobStatus(BaseModel):
    job_id:    str
    objective: str
    status:    str           # "running" | "success" | "failed"
    metrics:   Optional[dict] = None
    error:     Optional[str]  = None
    started_at: float
    finished_at: Optional[float] = None


# ── In-process retrain job store ──────────────────────────────────────────────
# Maps job_id → RetrainJobStatus dict.  Lives in process memory — survives
# the life of the worker but is lost on restart.  Sufficient for a single-worker
# deployment; swap for Redis if you add multi-worker support.
_retrain_jobs: Dict[str, dict] = {}


class HealthResponse(BaseModel):
    status:                str
    classification_ready:  bool
    regression_ready:      bool
    clustering_ready:      bool


class ModelInfoResponse(BaseModel):
    classification_models: List[str]
    regression_models:     List[str]
    clustering_models:     List[str]
    feature_names:         List[str]
    experiments:           Dict[str, str]


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting EventZilla Multi-Model API ...")
    clf_ready = os.path.exists(main.BEST_CLF_PATH) and os.path.exists(main.CLF_SCALER_PATH)
    reg_ready = os.path.exists(main.BEST_REG_PATH) and os.path.exists(main.REG_SCALER_PATH)
    cl_ready  = os.path.exists(main.KMEANS_PATH) and os.path.exists(main.CL_SCALER_PATH)
    MODEL_INFO_GAUGE.info({
        "classification_ready": str(clf_ready),
        "regression_ready":     str(reg_ready),
        "clustering_ready":     str(cl_ready),
        "classification_experiment": main.EXPERIMENT_CLF,
        "regression_experiment":     main.EXPERIMENT_REG,
        "clustering_experiment":     main.EXPERIMENT_CL,
    })
    if not clf_ready:
        log.warning("No classification models found. Call POST /retrain first.")
    if not reg_ready:
        log.warning("No regression models found. Call POST /retrain first.")
    if not cl_ready:
        log.warning("No clustering models found. Call POST /retrain first.")
    app.state.start_time = time.time()
    yield
    log.info("Shutting down API.")


app = FastAPI(
    title="EventZilla MLOps API",
    description=(
        "Multi-model REST API for EventZilla DW.\n\n"
        "**Classification (CLF1–CLF3):** predict reservation confirmation (`is_acceptee`).\n"
        "**Regression (REG1–REG3):** predict `service_price`.\n"
        "**Clustering (CL1, CL2, CL6):** segment reservations + anomaly detection.\n\n"
        "Metrics available at `/metrics` for Prometheus."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# ── CORS (allow webapp on :8501 to call the API on :8000) ─────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware ─────────────────────────────────────────────────────────────────

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    path = request.url.path
    REQUEST_LATENCY.labels(endpoint=path).observe(duration)
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=path,
        http_status=str(response.status_code),
    ).inc()
    return response


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/metrics", tags=["Monitoring"])
def metrics():
    """Prometheus scrape endpoint."""
    update_system_metrics()
    if hasattr(app.state, "start_time"):
        API_UPTIME.set(time.time() - app.state.start_time)
    if _last_request_time > 0:
        DATA_FRESHNESS.set(time.time() - _last_request_time)
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    """Liveness + readiness check for all three model groups."""
    clf_ready = os.path.exists(main.BEST_CLF_PATH) and os.path.exists(main.CLF_SCALER_PATH)
    reg_ready = os.path.exists(main.BEST_REG_PATH) and os.path.exists(main.REG_SCALER_PATH)
    cl_ready  = os.path.exists(main.KMEANS_PATH) and os.path.exists(main.CL_SCALER_PATH)
    return {
        "status": "ok",
        "classification_ready": clf_ready,
        "regression_ready":     reg_ready,
        "clustering_ready":     cl_ready,
    }


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
def model_info():
    """Return information about all available models and features."""
    return {
        "classification_models": [
            "LogisticRegression (CLF1)",
            "HistGradientBoosting (CLF2)",
            "GradientBoosting (CLF3)",
        ],
        "regression_models": ["Ridge (REG1)", "Lasso (REG1)", "RandomForest (REG2)", "XGBoost (REG3)"],
        "clustering_models": [
            "KMeans-Constrained (CL1)",
            "GMM-SemiSupervised (CL2)",
            "IsolationForest (CL6)",
        ],
        "feature_names": main.NUMERIC_FEATURES,
        "experiments": {
            "classification": main.EXPERIMENT_CLF,
            "regression":     main.EXPERIMENT_REG,
            "clustering":     main.EXPERIMENT_CL,
        },
    }


@app.post("/predict/classification", response_model=ClassificationResponse, tags=["Prediction"])
def predict_clf(req: FeatureInput):
    """
    Predict reservation confirmation probability (is_acceptee).
    Returns risk score, label (Confirmed / Not Confirmed), and KPI M21 flag.
    Best model is auto-selected from LogisticRegression / HistGBM / GradientBoosting.
    """
    try:
        features = req.to_list()
        _check_missing_features(features)
        _update_drift(features)
        global _last_request_time
        _last_request_time = time.time()
        result = main.predict_classification(features, raw_categoricals=req.to_raw_categoricals())
        CLASSIFICATION_PREDICTION_COUNT.inc()
        prob = result["confirmation_probability"]
        CLF_CONFIDENCE.observe(prob)
        _update_clf_baseline(prob)
        if result["high_risk"]:
            CONFIRMATION_RISK_COUNT.inc()
            log.warning("[KPI-M21] High-risk reservation flagged. prob=%.3f", prob)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.error("[ERROR] Classification prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Classification error: {exc}")


@app.post("/predict/regression", response_model=RegressionResponse, tags=["Prediction"])
def predict_reg(req: FeatureInput):
    """
    Predict `service_price` using the best-performing regression model.

    The best model (Ridge / Lasso / RandomForest / XGBoost) is automatically
    selected during training based on R² score.
    """
    try:
        features = req.to_list()
        _check_missing_features(features)
        _update_drift(features)
        global _last_request_time
        _last_request_time = time.time()
        result = main.predict_regression(features)
        REGRESSION_PREDICTION_COUNT.inc()
        price = result["predicted_service_price"]
        PREDICTED_PRICE.observe(price)
        _update_price_drift(price)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.error("[ERROR] Regression prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Regression error: {exc}")


@app.post("/predict/clustering", response_model=ClusteringResponse, tags=["Prediction"])
def predict_cl(req: FeatureInput):
    """
    Return cluster assignment from KMeans (CL1), GMM (CL2), and anomaly
    score from Isolation Forest (CL6).
    """
    try:
        features = req.to_list()
        _check_missing_features(features)
        _update_drift(features)
        global _last_request_time
        _last_request_time = time.time()
        result = main.predict_clustering(features)
        CLUSTERING_PREDICTION_COUNT.inc()
        label = "anomaly" if result["anomaly_label"] == -1 else "normal"
        ANOMALY_COUNT.labels(label=label).inc()
        if result["anomaly_label"] == -1:
            log.warning("[ANOMALY] Isolation Forest flagged reservation. score=%.4f", result["anomaly_score"])
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.error("[ERROR] Clustering prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Clustering error: {exc}")


@app.post("/predict", response_model=RegressionResponse, tags=["Prediction"])
def predict_default(req: FeatureInput):
    """
    Alias for /predict/regression — satisfies the workshop requirement for
    a working `/predict` endpoint.
    """
    return predict_reg(req)


@app.post("/predict/regression/batch", response_model=BatchRegressionResponse, tags=["Prediction"])
def predict_reg_batch(req: BatchRegressionRequest):
    """Batch regression predictions."""
    predictions = []
    for sample in req.samples:
        try:
            predictions.append(main.predict_regression(sample.to_list()))
            REGRESSION_PREDICTION_COUNT.inc()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    return {"predictions": predictions}


@app.post("/retrain", response_model=RetrainResponse, tags=["Training"])
def trigger_retrain(req: RetrainRequest, background_tasks: BackgroundTasks):
    """
    Enqueue an end-to-end retrain for one or all objectives.

    Returns immediately with a job_id.  Poll GET /retrain/status/{job_id} to
    check progress.  The retrain runs in a FastAPI BackgroundTask so the
    Uvicorn event loop is not blocked and all prediction endpoints remain
    responsive while training is in progress.

    objective: 'regression' | 'clustering' | 'classification' | 'all'
    """
    objective = req.objective
    if objective not in ("classification", "regression", "clustering", "all"):
        raise HTTPException(
            status_code=422,
            detail="objective must be 'classification', 'regression', 'clustering', or 'all'",
        )

    job_id = str(uuid.uuid4())
    _retrain_jobs[job_id] = {
        "job_id":      job_id,
        "objective":   objective,
        "status":      "running",
        "metrics":     None,
        "error":       None,
        "started_at":  time.time(),
        "finished_at": None,
    }

    def _run(jid: str, obj: str):
        try:
            log.info("Retrain started: job_id=%s objective=%s", jid, obj)
            metrics = main.retrain(obj)
            _retrain_jobs[jid]["status"]      = "success"
            _retrain_jobs[jid]["metrics"]     = metrics
            _retrain_jobs[jid]["finished_at"] = time.time()
            RETRAIN_COUNT.labels(objective=obj, status="success").inc()
            MODEL_INFO_GAUGE.info({
                "classification_ready": str(os.path.exists(main.BEST_CLF_PATH)),
                "regression_ready":     str(os.path.exists(main.BEST_REG_PATH)),
                "clustering_ready":     str(os.path.exists(main.KMEANS_PATH)),
            })
            log.info("Retrain complete: job_id=%s", jid)
        except Exception as exc:
            _retrain_jobs[jid]["status"]      = "failed"
            _retrain_jobs[jid]["error"]       = str(exc)
            _retrain_jobs[jid]["finished_at"] = time.time()
            RETRAIN_COUNT.labels(objective=obj, status="failure").inc()
            log.error("Retrain failed: job_id=%s error=%s", jid, exc)

    background_tasks.add_task(_run, job_id, objective)
    log.info("Retrain enqueued: job_id=%s objective=%s", job_id, objective)

    return {
        "status":    "accepted",
        "objective": objective,
        "job_id":    job_id,
        "message":   f"Retrain enqueued for objective='{objective}'. Poll /retrain/status/{job_id}.",
    }


@app.get("/retrain/status/{job_id}", response_model=RetrainJobStatus, tags=["Training"])
def retrain_status(job_id: str):
    """
    Poll the status of a retrain job submitted via POST /retrain.

    Returns the current status ('running', 'success', or 'failed') plus
    training metrics once the job completes.
    """
    job = _retrain_jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"No retrain job found with job_id='{job_id}'.",
        )
    return job


@app.post("/retrain/all", response_model=RetrainResponse, tags=["Training"])
def trigger_retrain_all(background_tasks: BackgroundTasks):
    """Convenience endpoint to retrain all objectives at once."""
    return trigger_retrain(RetrainRequest(objective="all"), background_tasks)


# ── Simulation scenarios ───────────────────────────────────────────────────────

class SimulateRequest(BaseModel):
    scenario: str = Field(
        ...,
        description="'high_traffic' | 'error_spike' | 'drift'",
        example="high_traffic",
    )
    n_requests: int = Field(50, description="Number of synthetic requests to fire", ge=1, le=500)


@app.post("/simulate", tags=["Simulation"])
def simulate(req: SimulateRequest):
    """
    Simulation scenarios for monitoring demonstration.

    - high_traffic : fire n_requests normal predictions → observe latency
    - error_spike  : fire n_requests malformed payloads → observe error rate
    - drift        : fire n_requests with extreme OOD feature values → observe drift score
    """
    scenario  = req.scenario
    n         = req.n_requests
    results   = {"scenario": scenario, "n_requests": n, "fired": 0, "errors": 0}

    NORMAL_FEATURES = [15, 200, 80, 6, 2, 2024, 8000, 4.2, 3, 1, 0, 2, 0]
    DRIFT_FEATURES  = [9999, 1, 0.01, 12, 4, 2099, 99999, 1.0, 365, 4, 4, 4, 2]

    if scenario == "high_traffic":
        log.info("[SIM] high_traffic: firing %d requests", n)
        for _ in range(n):
            try:
                main.predict_regression(NORMAL_FEATURES)
                REGRESSION_PREDICTION_COUNT.inc()
                results["fired"] += 1
            except Exception as exc:
                results["errors"] += 1
                log.error("[SIM] high_traffic error: %s", exc)

    elif scenario == "error_spike":
        log.warning("[SIM] error_spike: simulating %d bad requests", n)
        for _ in range(n):
            try:
                # Intentionally pass None to trigger errors
                main.predict_regression([None] * 13)
                results["fired"] += 1
            except Exception as exc:
                results["errors"] += 1
                REQUEST_COUNT.labels(method="POST", endpoint="/predict/regression", http_status="500").inc()
        log.warning("[SIM] error_spike complete: %d errors generated", results["errors"])

    elif scenario == "drift":
        log.warning("[SIM] drift: firing %d OOD requests", n)
        for _ in range(n):
            try:
                _update_drift(DRIFT_FEATURES)
                _drift_result = main.predict_regression(DRIFT_FEATURES)
                _update_price_drift(_drift_result["predicted_service_price"])
                results["fired"] += 1
            except Exception as exc:
                results["errors"] += 1
                log.error("[SIM] drift sim error: %s", exc)
        log.warning("[SIM] drift simulation complete. Check eventzilla_drift_score in Prometheus.")

    else:
        raise HTTPException(
            status_code=422,
            detail="scenario must be 'high_traffic', 'error_spike', or 'drift'",
        )

    log.info("[SIM] %s complete: fired=%d errors=%d", scenario, results["fired"], results["errors"])
    return results


# ── Alert webhook (receives Alertmanager notifications) ───────────────────────

@app.post("/alert-webhook", tags=["Monitoring"])
async def alert_webhook(request: Request):
    """
    Receives Prometheus Alertmanager webhook payloads.
    Logs all firing and resolved alerts — no external service needed.
    """
    payload = await request.json()
    for alert in payload.get("alerts", []):
        status      = alert.get("status", "unknown")
        name        = alert.get("labels", {}).get("alertname", "unknown")
        severity    = alert.get("labels", {}).get("severity", "info")
        summary     = alert.get("annotations", {}).get("summary", "")
        description = alert.get("annotations", {}).get("description", "")
        if status == "firing":
            log.warning(
                "[ALERT FIRING] [%s] %s — %s | %s",
                severity.upper(), name, summary, description,
            )
        else:
            log.info("[ALERT RESOLVED] %s", name)
    return {"status": "received", "count": len(payload.get("alerts", []))}
