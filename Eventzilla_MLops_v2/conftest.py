"""
conftest.py
Shared pytest configuration for the EventZilla MLOps test suite.

Key responsibility: patch main._load_raw() so tests never need a live DB.
The synthetic data fallback is already built into main.py, but patching
_load_raw directly ensures tests are fully deterministic and fast.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make root importable regardless of where pytest is invoked from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── Synthetic data fixture (module-scoped = generated once per session) ────────

@pytest.fixture(scope="session", autouse=True)
def patch_db(monkeypatch=None):
    """
    Replace _load_raw with a function that returns deterministic synthetic data.
    This means tests never require a PostgreSQL connection.

    The patch is applied at session scope via the 'session_mocker' pattern:
    we directly replace the function on the module object.
    """
    import main

    def _fake_load_raw():
        rng = np.random.default_rng(42)
        n = 800
        service_types = ["Catering", "Photography", "Music", "Decoration", "Security"]
        cities        = ["Tunis", "Sfax", "Sousse", "Bizerte", "Nabeul"]
        event_types   = ["Wedding", "Corporate", "Birthday", "Gala", "Conference"]
        subcats       = ["Premium", "Standard", "Budget"]
        return pd.DataFrame({
            "bookedcount":         rng.integers(1, 200, n),
            "capacity":            rng.integers(50, 500, n),
            "ticket_price":        rng.uniform(10, 300, n),
            "month":               rng.integers(1, 13, n),
            "quarter":             rng.integers(1, 5, n),
            "year":                rng.integers(2020, 2025, n),
            "service_price":       rng.uniform(500, 15000, n),
            "budget":              rng.uniform(1000, 50000, n),
            "avg_provider_rating": rng.uniform(1, 5, n),
            "avg_resolution_days": rng.uniform(0, 30, n),
            "service_type":        rng.choice(service_types, n),
            "city":                rng.choice(cities, n),
            "event_type":          rng.choice(event_types, n),
            "nom_subcategory":     rng.choice(subcats, n),
            "prestataire_id":      rng.integers(1, 100, n),
            "is_acceptee":         rng.integers(0, 2, n),
        })

    # Patch at module level — affects all callers of main._load_raw()
    main._load_raw = _fake_load_raw
    yield
    # No teardown needed — patch is session-scoped


# ── Model dir fixture ──────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Temporary model directory shared across the test session."""
    return str(tmp_path_factory.mktemp("models"))


# ── Environment ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session", autouse=True)
def set_env(model_dir):
    """Point MODEL_DIR and ARTIFACT_DIR to temp dirs for tests."""
    import main
    original_model_dir    = main.MODEL_DIR
    original_artifact_dir = main.ARTIFACT_DIR
    artifact_dir = os.path.join(model_dir, "artifacts")
    os.makedirs(artifact_dir, exist_ok=True)

    # Patch module-level constants used by save helpers
    main.MODEL_DIR    = model_dir
    main.ARTIFACT_DIR = artifact_dir

    # Re-derive all path constants from new MODEL_DIR
    main.RIDGE_PATH          = os.path.join(model_dir, "ridge.pkl")
    main.LASSO_PATH          = os.path.join(model_dir, "lasso.pkl")
    main.RF_REG_PATH         = os.path.join(model_dir, "rf_regressor.pkl")
    main.XGB_PATH            = os.path.join(model_dir, "xgb_regressor.pkl")
    main.REG_SCALER_PATH     = os.path.join(model_dir, "reg_scaler.pkl")
    main.BEST_REG_PATH       = os.path.join(model_dir, "best_reg_model.pkl")
    main.LR_PATH             = os.path.join(model_dir, "clf_lr.pkl")
    main.HGB_PATH            = os.path.join(model_dir, "clf_hgb.pkl")
    main.GBM_PATH            = os.path.join(model_dir, "clf_gbm.pkl")
    main.CLF_SCALER_PATH     = os.path.join(model_dir, "clf_scaler.pkl")
    main.BEST_CLF_PATH       = os.path.join(model_dir, "best_clf_model.pkl")
    main.CLF_ENCODING_PATH   = os.path.join(model_dir, "clf_encoding.pkl")
    main.KMEANS_PATH         = os.path.join(model_dir, "kmeans.pkl")
    main.GMM_PATH            = os.path.join(model_dir, "gmm.pkl")
    main.IF_PATH             = os.path.join(model_dir, "isolation_forest.pkl")
    main.CL_SCALER_PATH      = os.path.join(model_dir, "cl_scaler.pkl")

    yield

    main.MODEL_DIR    = original_model_dir
    main.ARTIFACT_DIR = original_artifact_dir
