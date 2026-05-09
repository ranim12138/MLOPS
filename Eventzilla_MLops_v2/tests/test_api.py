"""
tests/test_api.py (EventZilla Edition)
Unit tests for the FastAPI REST endpoints (api.py).
Uses synthetic data so no DB connection is required.

Bug fix: _ensure_models() was previously called at module load time, BEFORE
conftest.py's set_env fixture redirected main.MODEL_DIR to a tmp directory.
This caused models to be saved to the real models/ folder while the API read
from the tmp folder — all prediction endpoints returned HTTP 503.

Fix: moved training into an autouse session-scoped fixture so it always
executes AFTER conftest.set_env has patched the path constants.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as pipeline

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


# ── Bootstrap: train models AFTER conftest.set_env redirects MODEL_DIR ────────

@pytest.fixture(scope="session", autouse=True)
def ensure_models():
    """
    Train all 9 models into the tmp dir that conftest.set_env has already
    pointed main.MODEL_DIR / main.BEST_REG_PATH etc. to.

    Must be a fixture (not module-level code) so that conftest fixtures
    execute first and path redirection is in place before training runs.
    """
    pipeline.retrain("all")


# ── Sample payload (13 features matching NUMERIC_FEATURES) ────────────────────

SAMPLE_FEATURES = {
    "bookedcount": 15,
    "capacity": 200,
    "ticket_price": 80.0,
    "month": 6,
    "quarter": 2,
    "year": 2024,
    "budget": 8000.0,
    "avg_provider_rating": 4.2,
    "avg_resolution_days": 3.0,
    "service_type_enc": 1,
    "city_enc": 0,
    "event_type_enc": 2,
    "subcategory_enc": 0,
}


# ── Health ─────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_200(self):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_fields(self):
        data = client.get("/health").json()
        assert "status" in data
        assert "classification_ready" in data
        assert "regression_ready" in data
        assert "clustering_ready" in data
        assert data["status"] == "ok"

    def test_models_ready_after_train(self):
        data = client.get("/health").json()
        assert data["classification_ready"] is True
        assert data["regression_ready"] is True
        assert data["clustering_ready"] is True


# ── Model Info ─────────────────────────────────────────────────────────────────

class TestModelInfo:
    def test_model_info_200(self):
        assert client.get("/model/info").status_code == 200

    def test_model_info_fields(self):
        data = client.get("/model/info").json()
        assert "classification_models" in data
        assert "regression_models" in data
        assert "clustering_models" in data
        assert "feature_names" in data
        assert len(data["feature_names"]) == 13
        assert len(data["classification_models"]) == 3


# ── Regression predict ─────────────────────────────────────────────────────────

class TestPredictRegression:
    def test_predict_regression_200(self):
        r = client.post("/predict/regression", json=SAMPLE_FEATURES)
        assert r.status_code == 200

    def test_predict_regression_fields(self):
        data = client.post("/predict/regression", json=SAMPLE_FEATURES).json()
        assert "predicted_service_price" in data
        assert "model" in data
        assert isinstance(data["predicted_service_price"], float)

    def test_predict_regression_positive_price(self):
        data = client.post("/predict/regression", json=SAMPLE_FEATURES).json()
        assert data["predicted_service_price"] > 0

    def test_predict_alias_endpoint(self):
        """The /predict endpoint must also work (workshop requirement)."""
        r = client.post("/predict", json=SAMPLE_FEATURES)
        assert r.status_code == 200
        assert "predicted_service_price" in r.json()

    def test_predict_batch(self):
        payload = {"samples": [SAMPLE_FEATURES, SAMPLE_FEATURES]}
        r = client.post("/predict/regression/batch", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 2

    def test_missing_field_422(self):
        bad = {k: v for k, v in SAMPLE_FEATURES.items() if k != "budget"}
        r = client.post("/predict/regression", json=bad)
        assert r.status_code == 422


# ── Clustering predict ─────────────────────────────────────────────────────────

class TestPredictClustering:
    def test_predict_clustering_200(self):
        r = client.post("/predict/clustering", json=SAMPLE_FEATURES)
        assert r.status_code == 200

    def test_predict_clustering_fields(self):
        data = client.post("/predict/clustering", json=SAMPLE_FEATURES).json()
        assert "kmeans_cluster" in data
        assert "gmm_cluster" in data
        assert "anomaly_label" in data
        assert "anomaly_score" in data

    def test_anomaly_label_valid(self):
        data = client.post("/predict/clustering", json=SAMPLE_FEATURES).json()
        assert data["anomaly_label"] in (1, -1), "IsolationForest returns 1 or -1"

    def test_gmm_probability_in_range(self):
        data = client.post("/predict/clustering", json=SAMPLE_FEATURES).json()
        assert 0.0 <= data["gmm_probability"] <= 1.0


# ── Classification predict ────────────────────────────────────────────────────

class TestPredictClassification:
    def test_predict_classification_200(self):
        r = client.post("/predict/classification", json=SAMPLE_FEATURES)
        assert r.status_code == 200

    def test_predict_classification_fields(self):
        data = client.post("/predict/classification", json=SAMPLE_FEATURES).json()
        assert "confirmation_probability" in data
        assert "prediction" in data
        assert "label" in data
        assert "high_risk" in data
        assert "kpi_m21" in data
        assert "model" in data

    def test_predict_classification_probability_range(self):
        data = client.post("/predict/classification", json=SAMPLE_FEATURES).json()
        assert 0.0 <= data["confirmation_probability"] <= 1.0

    def test_predict_classification_prediction_binary(self):
        data = client.post("/predict/classification", json=SAMPLE_FEATURES).json()
        assert data["prediction"] in (0, 1)

    def test_predict_classification_kpi_m21_values(self):
        data = client.post("/predict/classification", json=SAMPLE_FEATURES).json()
        assert data["kpi_m21"] in ("OK", "FLAGGED")

    def test_predict_classification_high_risk_consistent(self):
        """high_risk must be True when probability < 0.35."""
        data = client.post("/predict/classification", json=SAMPLE_FEATURES).json()
        if data["confirmation_probability"] < 0.35:
            assert data["high_risk"] is True
            assert data["kpi_m21"] == "FLAGGED"
        else:
            assert data["high_risk"] is False
            assert data["kpi_m21"] == "OK"

    def test_predict_classification_missing_field_422(self):
        bad = {k: v for k, v in SAMPLE_FEATURES.items() if k != "budget"}
        r = client.post("/predict/classification", json=bad)
        assert r.status_code == 422


# ── Retrain ────────────────────────────────────────────────────────────────────

class TestRetrain:
    def test_retrain_regression_202(self):
        r = client.post("/retrain", json={"objective": "regression"})
        assert r.status_code == 200      # FastAPI returns 200 for non-async POST

    def test_retrain_classification_200(self):
        r = client.post("/retrain", json={"objective": "classification"})
        assert r.status_code == 200

    def test_retrain_response_accepted(self):
        """POST /retrain now returns immediately with status='accepted' + job_id."""
        data = client.post("/retrain", json={"objective": "regression"}).json()
        assert data["status"] == "accepted"
        assert "job_id" in data
        assert len(data["job_id"]) == 36    # UUID4 format

    def test_retrain_status_endpoint(self):
        """
        Enqueue a job and poll /retrain/status/{job_id}.
        TestClient runs BackgroundTasks synchronously after the response, so
        the job should be in 'success' or 'failed' state by the time we poll.
        """
        data = client.post("/retrain", json={"objective": "regression"}).json()
        job_id = data["job_id"]
        status_r = client.get(f"/retrain/status/{job_id}")
        assert status_r.status_code == 200
        status_data = status_r.json()
        assert status_data["job_id"] == job_id
        assert status_data["status"] in ("running", "success", "failed")

    def test_retrain_status_not_found(self):
        r = client.get("/retrain/status/nonexistent-job-id")
        assert r.status_code == 404

    def test_retrain_invalid_objective_422(self):
        r = client.post("/retrain", json={"objective": "invalid"})
        assert r.status_code in (422, 500)


# ── Metrics (Prometheus) ───────────────────────────────────────────────────────

class TestMetrics:
    def test_metrics_200(self):
        assert client.get("/metrics").status_code == 200

    def test_metrics_content_type(self):
        r = client.get("/metrics")
        assert "text/plain" in r.headers.get("content-type", "")
