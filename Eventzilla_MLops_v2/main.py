"""
MLOps Workshop - main.py (EventZilla Edition)
Multi-model pipeline: 3 Classification + 4 Regression + 3 Clustering models.

Objectives:
  CLASSIFICATION  (target: is_acceptee — reservation confirmation)
    CLF1 — Logistic Regression
    CLF2 — HistGradientBoosting
    CLF3 — GradientBoosting

  REGRESSION  (target: service_price)
    REG1 — Ridge & Lasso
    REG2 — Random Forest Regressor
    REG3 — XGBoost Regressor

  CLUSTERING  (target: reservation segmentation / anomaly detection)
    CL1 — Constrained K-Means (Semi-Supervised)
    CL2 — Semi-Supervised GMM
    CL6 — Isolation Forest (Anomaly Detection)

Public surface:
  preprocess()               -> data splits + scaler
  predict_classification(f)  -> confirm/risk prediction (best saved clf model)
  predict_regression(f)      -> regression inference (best saved reg model)
  predict_clustering(f)      -> cluster assignment (best saved cl model)
  retrain(objective)         -> full cycle for one objective
  retrain_all()              -> full cycle for every objective
"""

import argparse
import json
import logging
import os
import socket
import warnings
from pathlib import Path
from urllib.parse import urlparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Config from env ────────────────────────────────────────────────────────────
TEST_SIZE    = float(os.getenv("TEST_SIZE", 0.2))
RANDOM_STATE = 42
MODEL_DIR    = os.getenv("MODEL_DIR", "models")
ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "artifacts")
DB_URI       = os.getenv("DB_URI")
if not DB_URI:
    raise RuntimeError(
        "DB_URI environment variable is not set. "
        "Copy .env.example to .env, fill in DB_PASSWORD, then retry. "
        "If you are running tests or a demo without a real database, "
        "the synthetic-data fallback in _load_raw() will handle it — "
        "but DB_URI must still be present (set it to any non-empty string)."
    )

# Ridge / Lasso
RIDGE_ALPHA = float(os.getenv("RIDGE_ALPHA", 1.0))
LASSO_ALPHA = float(os.getenv("LASSO_ALPHA", 0.01))

# Random Forest
RF_N_ESTIMATORS  = int(os.getenv("RF_N_ESTIMATORS", 100))
RF_MAX_DEPTH     = int(os.getenv("RF_MAX_DEPTH", 10))

# XGBoost
XGB_N_ESTIMATORS = int(os.getenv("XGB_N_ESTIMATORS", 100))
XGB_MAX_DEPTH    = int(os.getenv("XGB_MAX_DEPTH", 6))
XGB_LR           = float(os.getenv("XGB_LR", 0.1))

# Clustering
KMEANS_K      = int(os.getenv("KMEANS_K", 3))
GMM_K         = int(os.getenv("GMM_K", 3))
IF_CONTAM     = float(os.getenv("IF_CONTAMINATION", 0.05))
# Max rows for memory-heavy clustering
CLUSTERING_MAX_SAMPLES = int(os.getenv("CLUSTERING_MAX_SAMPLES", 5000))

# ── Experiment names ───────────────────────────────────────────────────────────
EXPERIMENT_CLF = "eventzilla-classification"
EXPERIMENT_REG = "eventzilla-regression"
EXPERIMENT_CL  = "eventzilla-clustering"

# ── Model paths ────────────────────────────────────────────────────────────────
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)
os.makedirs("mlruns-local", exist_ok=True)

# Regression
RIDGE_PATH  = os.path.join(MODEL_DIR, "ridge.pkl")
LASSO_PATH  = os.path.join(MODEL_DIR, "lasso.pkl")
RF_REG_PATH = os.path.join(MODEL_DIR, "rf_regressor.pkl")
XGB_PATH    = os.path.join(MODEL_DIR, "xgb_regressor.pkl")
REG_SCALER_PATH = os.path.join(MODEL_DIR, "reg_scaler.pkl")
# We track the "best" regression model path for the /predict endpoint
BEST_REG_PATH   = os.path.join(MODEL_DIR, "best_reg_model.pkl")

# Classification
LR_PATH        = os.path.join(MODEL_DIR, "clf_lr.pkl")
HGB_PATH       = os.path.join(MODEL_DIR, "clf_hgb.pkl")
GBM_PATH       = os.path.join(MODEL_DIR, "clf_gbm.pkl")
CLF_SCALER_PATH = os.path.join(MODEL_DIR, "clf_scaler.pkl")
CLF_ENCODING_PATH = os.path.join(MODEL_DIR, "clf_encoding.pkl")  # Fixed BUG-1 (persist encoding)
BEST_CLF_PATH  = os.path.join(MODEL_DIR, "best_clf_model.pkl")

# Clustering
KMEANS_PATH    = os.path.join(MODEL_DIR, "kmeans.pkl")
GMM_PATH       = os.path.join(MODEL_DIR, "gmm.pkl")
IF_PATH        = os.path.join(MODEL_DIR, "isolation_forest.pkl")
CL_SCALER_PATH = os.path.join(MODEL_DIR, "cl_scaler.pkl")

# ── MLflow helpers ─────────────────────────────────────────────────────────────

def _artifact_path(filename: str) -> str:
    return str(Path(ARTIFACT_DIR).joinpath(filename).resolve())


def _local_mlflow_uri() -> str:
    return f"file:{Path('mlruns-local').resolve().as_posix()}"


def _is_tracking_server_reachable(uri: str, timeout: float = 1.5) -> bool:
    parsed = urlparse(uri)
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _resolve_mlflow_tracking_uri() -> str:
    configured = os.getenv("MLFLOW_TRACKING_URI")
    local = _local_mlflow_uri()
    if not configured:
        log.info("MLflow: no MLFLOW_TRACKING_URI set, using local backend at %s", local)
        return local
    parsed = urlparse(configured)
    if parsed.scheme in {"http", "https"} and not _is_tracking_server_reachable(configured):
        log.warning("MLflow server unreachable at %s, falling back to %s", configured, local)
        return local
    return configured

# ── SQL query (shared by both objectives) ─────────────────────────────────────

_SQL = """
SELECT
    fr.prestataire_id, fr.evenement_id,
    fr.bookedcount, fr.count AS capacity,
    fr.ticket_price, fr.is_acceptee, fr.is_annulee, fr.isavailable,
    dd.month, dd.quarter, dd.year,
    dp.service_type, dp.city,
    de.type AS event_type,
    ds.nom_subcategory,
    COALESCE(ff.service_price, 0) AS service_price,
    COALESCE(ff.budget, 0)        AS budget,
    COALESCE(fb.avg_rating, 0)    AS avg_provider_rating,
    COALESCE(fb.avg_resolution, 0) AS avg_resolution_days
FROM public.fact_reservation fr
JOIN public.dim_date dd        ON fr.date_id        = dd.date_id
JOIN public.dim_prestataire dp ON fr.prestataire_id = dp.prestataire_id
JOIN public.dim_evenement de   ON fr.evenement_id   = de.evenement_id
JOIN public.dim_subcategorie ds ON dp.subcategory_id = ds.subcategory_id
LEFT JOIN public.fact_finance ff
    ON fr.evenement_id=ff.evenement_id AND fr.prestataire_id=ff.prestataire_id
LEFT JOIN (
    SELECT prestataire_id,
           AVG(rating)           AS avg_rating,
           AVG(delai_resolution) AS avg_resolution
    FROM public.fact_feedback GROUP BY prestataire_id
) fb ON fr.prestataire_id = fb.prestataire_id
WHERE ff.service_price IS NOT NULL AND ff.service_price > 0
LIMIT 20000
"""

# Feature columns (numeric after encoding)
NUMERIC_FEATURES = [
    "bookedcount", "capacity", "ticket_price", "month", "quarter", "year",
    "budget", "avg_provider_rating", "avg_resolution_days",
    "service_type_enc", "city_enc", "event_type_enc", "subcategory_enc",
]

REG_TARGET = "service_price"

# ── Data loading & feature engineering ────────────────────────────────────────

def _load_raw() -> pd.DataFrame:
    """Load raw data from PostgreSQL DW."""
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(DB_URI, echo=False)
        with engine.connect() as conn:
            df = pd.read_sql(text(_SQL), conn)
        log.info("Loaded %d rows from DW", len(df))
    except Exception as exc:
        log.warning("DB unavailable (%s), generating synthetic data for demo.", exc)
        df = _synthetic_data()
    return df


def _synthetic_data(n: int = 2000) -> pd.DataFrame:
    """Synthetic EventZilla-like data for offline testing."""
    rng = np.random.default_rng(RANDOM_STATE)
    service_types = ["Catering", "Photography", "Music", "Decoration", "Security"]
    cities        = ["Tunis", "Sfax", "Sousse", "Bizerte", "Nabeul"]
    event_types   = ["Wedding", "Corporate", "Birthday", "Gala", "Conference"]
    subcats       = ["Premium", "Standard", "Budget"]

    return pd.DataFrame({
        "bookedcount":        rng.integers(1, 200, n),
        "capacity":           rng.integers(50, 500, n),
        "ticket_price":       rng.uniform(10, 300, n),
        "month":              rng.integers(1, 13, n),
        "quarter":            rng.integers(1, 5, n),
        "year":               rng.integers(2020, 2025, n),
        "service_price":      rng.uniform(500, 15000, n),
        "budget":             rng.uniform(1000, 50000, n),
        "avg_provider_rating":rng.uniform(1, 5, n),
        "avg_resolution_days":rng.uniform(0, 30, n),
        "service_type":       rng.choice(service_types, n),
        "city":               rng.choice(cities, n),
        "event_type":         rng.choice(event_types, n),
        "nom_subcategory":    rng.choice(subcats, n),
        "is_acceptee":        rng.integers(0, 2, n),
    })


def _encode(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode categorical columns in-place and return df."""
    for col, enc_col in [
        ("service_type",   "service_type_enc"),
        ("city",           "city_enc"),
        ("event_type",     "event_type_enc"),
        ("nom_subcategory","subcategory_enc"),
    ]:
        if col in df.columns:
            le = LabelEncoder()
            df[enc_col] = le.fit_transform(df[col].astype(str))
        else:
            df[enc_col] = 0
    return df

# ── Preprocess ─────────────────────────────────────────────────────────────────

def preprocess():
    """
    Load, encode, scale data.

    Returns:
        X_train_reg, X_test_reg, y_train_reg, y_test_reg,
        X_cl_scaled,                   (full dataset for clustering)
        labels_partial,                (partial labels for SSL, -1 = unknown)
        reg_scaler, cl_scaler,
        df_raw
    """
    df = _load_raw()
    df = _encode(df)
    df.dropna(subset=NUMERIC_FEATURES + [REG_TARGET], inplace=True)

    X_reg = df[NUMERIC_FEATURES].values.astype(float)
    y_reg = df[REG_TARGET].values.astype(float)

    # Regression split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_reg, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    reg_scaler = StandardScaler()
    X_tr = reg_scaler.fit_transform(X_tr)
    X_te = reg_scaler.transform(X_te)

    # Clustering (full dataset scaled, then capped to avoid OOM on Spectral)
    cl_scaler  = StandardScaler()
    X_cl       = cl_scaler.fit_transform(X_reg)

    # Partial labels for SSL (use is_acceptee when present, else -1)
    if "is_acceptee" in df.columns:
        labels_partial = df["is_acceptee"].fillna(-1).astype(int).values
        # Mask ~65% as unknown to simulate semi-supervised setting
        rng = np.random.default_rng(RANDOM_STATE)
        mask = rng.random(len(labels_partial)) < 0.65
        labels_partial[mask] = -1
    else:
        labels_partial = np.full(len(X_reg), -1, dtype=int)

    log.info(
        "Preprocess done: reg train=%d test=%d | clustering n=%d",
        len(X_tr), len(X_te), len(X_cl),
    )

    # ── Cap clustering set to avoid OOM (SpectralClustering builds N×N matrix) ──
    if len(X_cl) > CLUSTERING_MAX_SAMPLES:
        rng_sub = np.random.default_rng(RANDOM_STATE + 1)
        idx_sub = rng_sub.choice(len(X_cl), CLUSTERING_MAX_SAMPLES, replace=False)
        X_cl = X_cl[idx_sub]
        labels_partial = labels_partial[idx_sub]
        log.info("Clustering dataset capped to %d rows (OOM guard)", CLUSTERING_MAX_SAMPLES)

    return X_tr, X_te, y_tr, y_te, X_cl, labels_partial, reg_scaler, cl_scaler, df

# ── Classification training ───────────────────────────────────────────────────

CLF_TARGET = "is_acceptee"

# All 17 features used by the notebooks (same as ALL_FEATURES in Model1/2/3)
CLF_FEATURES = [
    "log_service_price", "log_budget", "log_ticket_price",
    "price_budget_ratio", "fill_rate", "capacity_clipped",
    "month", "season", "quarter",
    "event_type_enc", "subcat_enc", "svctype_enc", "city_enc",
    "prov_confirm_hist", "avg_provider_rating", "avg_resolution_days",
    "has_finance_data",
]


def _enc_code_to_target(enc_col_values: pd.Series, enc_map: dict) -> pd.Series:
    """
    Convert integer LabelEncoder codes back to target-encoded floats.

    During training the pipeline runs two separate encoding passes:
      1. _encode()          — LabelEncoder on raw strings  → integer codes
                              (these become NUMERIC_FEATURES columns like city_enc)
      2. _build_clf_features() — target-encoding on raw strings → float rates
                              (these become CLF_FEATURES columns like city_enc/svctype_enc)

    At inference the API receives the integer codes from step 1 but
    _build_clf_features() needs the float rates from step 2.  When raw
    string columns are absent we build a reverse map:
        integer_code → mean_target_rate
    by inverting the saved target-encoding map via a one-time scan.

    The inverse is constructed as:
        { label_code: mean_rate }
    where label_code is the LabelEncoder integer assigned alphabetically
    (sklearn LabelEncoder sorts classes).  We reconstruct this by sorting
    the target-map keys and assigning 0-based integer indices — matching
    exactly what LabelEncoder.fit_transform() would produce on those
    same sorted string values.
    """
    if not enc_map:
        return pd.Series(0.37, index=enc_col_values.index)
    # Sort keys as LabelEncoder does (alphabetical), build int→float reverse map
    sorted_keys = sorted(enc_map.keys())
    int_to_rate = {i: enc_map[k] for i, k in enumerate(sorted_keys)}
    return enc_col_values.map(int_to_rate).fillna(0.37)


def _build_clf_features(df: pd.DataFrame, encoding_maps: dict = None, return_maps: bool = False) -> np.ndarray:
    """
    Build the 17-feature matrix.
    If encoding_maps is None (training), computes target-encoding maps from data.
    If provided (inference), applies them — preferring raw string columns when
    present, falling back to integer label codes via _enc_code_to_target() when
    only NUMERIC_FEATURES columns (service_type_enc, city_enc, etc.) are supplied.
    This fixes the silent 0.37 fallback that occurred whenever the API received
    numeric-encoded inputs without raw string columns.
    """
    out = df.copy()

    # Fixed BUG-3: Handle missing service_price more robustly at inference
    if "service_price" not in out.columns or (out["service_price"] == 0).all():
        # If we have ticket_price and bookedcount, we can guestimate service_price better than 1:1
        if "ticket_price" in out.columns and "bookedcount" in out.columns:
            out["service_price"] = out["ticket_price"] * out["bookedcount"] * 1.5

    # Log transforms
    for col in ["service_price", "budget", "ticket_price"]:
        if col in out.columns:
            out[f"log_{col}"] = np.log1p(out[col].clip(lower=0))
        else:
            out[f"log_{col}"] = 0.0

    # Derived
    svc_price  = out.get("service_price", pd.Series(0, index=out.index))
    budget_col = out.get("budget",        pd.Series(1, index=out.index))
    capacity   = out.get("capacity",      pd.Series(200, index=out.index))
    booked     = out.get("bookedcount",   pd.Series(0, index=out.index))
    out["price_budget_ratio"] = svc_price / budget_col.clip(lower=1)
    out["fill_rate"]          = booked / capacity.clip(lower=1)

    # Avoid quantile on single rows
    cap_q = capacity.quantile(0.99) if len(capacity) > 1 else 1000
    out["capacity_clipped"] = capacity.clip(upper=cap_q)

    out["season"] = out["month"].map({
        12: 4, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2,
        6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4,
    })
    out["has_finance_data"] = (budget_col > 0).astype(int)

    # Target-encode categoricals (Fixed BUG-1, BUG-4, BUG-INFERENCE)
    # Each tuple: (raw_string_col, integer_code_col_from_NUMERIC_FEATURES, clf_feature_col)
    target_cols = [
        ("service_type",    "service_type_enc", "svctype_enc"),
        ("city",            "city_enc",          "city_enc"),
        ("event_type",      "event_type_enc",    "event_type_enc"),
        ("nom_subcategory", "subcategory_enc",   "subcat_enc"),
    ]

    new_maps = {}

    for raw, int_col, enc in target_cols:
        if encoding_maps is not None:
            # ── Inference path ──────────────────────────────────────────────
            if raw in out.columns:
                # Best case: caller supplied raw string → direct target-encode lookup
                out[enc] = out[raw].map(encoding_maps.get(enc, {})).fillna(0.37)
            elif int_col in out.columns:
                # Fallback: caller supplied integer label code (from NUMERIC_FEATURES)
                # → reverse-map through sorted target-encoding keys (fixes the bug)
                out[enc] = _enc_code_to_target(out[int_col], encoding_maps.get(enc, {}))
            else:
                out[enc] = 0.37
        else:
            # ── Training path ───────────────────────────────────────────────
            if raw in out.columns and CLF_TARGET in out.columns:
                m = out.groupby(raw)[CLF_TARGET].mean().to_dict()
                new_maps[enc] = m
                out[enc] = out[raw].map(m)
            else:
                out[enc] = 0.37
                new_maps[enc] = {}

    # Provider historical confirm rate
    if encoding_maps is not None:
        if "prestataire_id" in out.columns:
            out["prov_confirm_hist"] = (
                out["prestataire_id"]
                .map(encoding_maps.get("prov_confirm_hist", {}))
                .fillna(0.37)
            )
        else:
            out["prov_confirm_hist"] = 0.37
    else:
        if "prestataire_id" in out.columns and CLF_TARGET in out.columns:
            m = out.groupby("prestataire_id")[CLF_TARGET].mean().to_dict()
            new_maps["prov_confirm_hist"] = m
            out["prov_confirm_hist"] = out["prestataire_id"].map(m)
        else:
            out["prov_confirm_hist"] = 0.37
            new_maps["prov_confirm_hist"] = {}

    X = out[CLF_FEATURES].fillna(0).values.astype(float)
    if return_maps:
        return X, new_maps
    return X


def _train_classification(X_tr, y_tr, log_mlflow: bool = True) -> dict:
    """Train LogisticRegression, HistGBM, and GradientBoosting classifiers."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_sample_weight

    models = {}
    sw = compute_sample_weight("balanced", y_tr)

    # CLF1 — Logistic Regression (needs scaling)
    clf_scaler = StandardScaler()
    X_scaled = clf_scaler.fit_transform(X_tr)
    lr = LogisticRegression(
        C=0.1, solver="liblinear",
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE,
    )
    lr.fit(X_scaled, y_tr)
    models["lr"] = (lr, clf_scaler)   # tuple: (model, scaler)
    if log_mlflow:
        mlflow.log_param("lr_C", 0.1)
        mlflow.log_param("lr_penalty", "l2")
    log.info("CLF1 — Logistic Regression trained")

    # CLF2 — HistGradientBoosting (no scaling needed)
    hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=5, learning_rate=0.05,
        random_state=RANDOM_STATE,
    )
    hgb.fit(X_tr, y_tr, sample_weight=sw)
    models["hgb"] = hgb
    if log_mlflow:
        mlflow.log_param("hgb_max_iter", 200)
        mlflow.log_param("hgb_max_depth", 5)
    log.info("CLF2 — HistGradientBoosting trained")

    # CLF3 — GradientBoosting
    gbm = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        random_state=RANDOM_STATE,
    )
    gbm.fit(X_tr, y_tr, sample_weight=sw)
    models["gbm"] = gbm
    if log_mlflow:
        mlflow.log_param("gbm_n_estimators", 100)
        mlflow.log_param("gbm_max_depth", 4)
    log.info("CLF3 — GradientBoosting trained")

    return models, clf_scaler


def _eval_classification(models_bundle: tuple, X_te, y_te, log_mlflow: bool = True) -> dict:
    """Evaluate all classifiers; returns metrics dict with _best key."""
    models, clf_scaler = models_bundle
    metrics: dict = {}
    best_name, best_auc = None, -1.0

    for name, model_obj in models.items():
        # LR is a (model, scaler) tuple
        if isinstance(model_obj, tuple):
            model, scaler = model_obj
            X_in = scaler.transform(X_te)
        else:
            model, X_in = model_obj, X_te

        y_prob = model.predict_proba(X_in)[:, 1]
        y_pred = model.predict(X_in)
        auc   = float(roc_auc_score(y_te, y_prob))
        acc   = float(accuracy_score(y_te, y_pred))
        f1    = float(f1_score(y_te, y_pred, zero_division=0))
        metrics[name] = {"roc_auc": round(auc, 4), "accuracy": round(acc, 4), "f1": round(f1, 4)}
        log.info("[%s] ROC-AUC=%.4f  Acc=%.4f  F1=%.4f", name, auc, acc, f1)

        if log_mlflow:
            mlflow.log_metric(f"{name}_roc_auc", auc)
            mlflow.log_metric(f"{name}_accuracy", acc)
            mlflow.log_metric(f"{name}_f1", f1)

        if auc > best_auc:
            best_auc, best_name = auc, name

    metrics["_best"] = best_name
    log.info("Best classification model: %s (ROC-AUC=%.4f)", best_name, best_auc)
    return metrics


def _save_classification_models(models_bundle: tuple, best_name: str):
    """Persist all classifiers and the shared scaler."""
    models, clf_scaler = models_bundle
    path_map = {"lr": LR_PATH, "hgb": HGB_PATH, "gbm": GBM_PATH}
    for name, model_obj in models.items():
        # For LR, save only the model part (scaler saved separately)
        obj = model_obj[0] if isinstance(model_obj, tuple) else model_obj
        joblib.dump(obj, path_map[name])
        log.info("Saved %s -> %s", name, path_map[name])
    joblib.dump(clf_scaler, CLF_SCALER_PATH)
    log.info("Saved clf_scaler -> %s", CLF_SCALER_PATH)
    best_obj = models[best_name]
    best_model = best_obj[0] if isinstance(best_obj, tuple) else best_obj
    joblib.dump(best_model, BEST_CLF_PATH)
    log.info("Best classification model (%s) saved -> %s", best_name, BEST_CLF_PATH)


# ── Regression training ────────────────────────────────────────────────────────


def _train_regression(X_tr, y_tr, log_mlflow: bool = True) -> dict:
    """Train Ridge, Lasso, RandomForest (and XGBoost if available)."""
    models = {}

    # --- Ridge ---
    ridge = Ridge(alpha=RIDGE_ALPHA)
    ridge.fit(X_tr, y_tr)
    models["ridge"] = ridge
    if log_mlflow:
        mlflow.log_param("ridge_alpha", RIDGE_ALPHA)

    # --- Lasso ---
    lasso = Lasso(alpha=LASSO_ALPHA, max_iter=5000)
    lasso.fit(X_tr, y_tr)
    models["lasso"] = lasso
    if log_mlflow:
        mlflow.log_param("lasso_alpha", LASSO_ALPHA)

    # --- Random Forest ---
    rf = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    models["rf"] = rf
    if log_mlflow:
        mlflow.log_param("rf_n_estimators", RF_N_ESTIMATORS)
        mlflow.log_param("rf_max_depth", RF_MAX_DEPTH)

    # --- XGBoost (optional) ---
    if _HAS_XGB:
        xgb_model = xgb.XGBRegressor(
            n_estimators=XGB_N_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LR,
            random_state=RANDOM_STATE,
            verbosity=0,
        )
        xgb_model.fit(X_tr, y_tr)
        models["xgb"] = xgb_model
        if log_mlflow:
            mlflow.log_param("xgb_n_estimators", XGB_N_ESTIMATORS)
            mlflow.log_param("xgb_max_depth", XGB_MAX_DEPTH)
            mlflow.log_param("xgb_lr", XGB_LR)

    log.info("Regression models trained: %s", list(models.keys()))
    return models


def _eval_regression(models: dict, X_te, y_te, log_mlflow: bool = True) -> dict:
    """Evaluate all regression models, return metrics dict."""
    results = {}
    best_r2 = -np.inf
    best_name = None

    for name, model in models.items():
        y_pred = model.predict(X_te)
        rmse   = np.sqrt(mean_squared_error(y_te, y_pred))
        mae    = mean_absolute_error(y_te, y_pred)
        r2     = r2_score(y_te, y_pred)
        results[name] = {"rmse": rmse, "mae": mae, "r2": r2}
        log.info("[%s] RMSE=%.2f  MAE=%.2f  R²=%.4f", name, rmse, mae, r2)

        if log_mlflow:
            mlflow.log_metric(f"{name}_rmse", rmse)
            mlflow.log_metric(f"{name}_mae",  mae)
            mlflow.log_metric(f"{name}_r2",   r2)

        if r2 > best_r2:
            best_r2   = r2
            best_name = name

    results["_best"] = best_name
    log.info("Best regression model: %s (R²=%.4f)", best_name, best_r2)
    return results

# ── Clustering training ────────────────────────────────────────────────────────

def _train_clustering(X_cl, labels_partial, log_mlflow: bool = True) -> dict:
    """Train CL1 (KMeans), CL2 (GMM), CL6 (IsolationForest)."""
    models = {}

    # ── CL1: Constrained K-Means (label-seeded init) ──
    labeled_0 = X_cl[(labels_partial == 0)]
    labeled_1 = X_cl[(labels_partial == 1)]
    seeds = []
    if len(labeled_0) > 0:
        seeds.append(labeled_0.mean(axis=0))
    if len(labeled_1) > 0:
        seeds.append(labeled_1.mean(axis=0))
    n_extra = max(0, KMEANS_K - len(seeds))
    rng = np.random.default_rng(RANDOM_STATE)
    extra = X_cl[rng.choice(len(X_cl), n_extra, replace=False)]
    init = np.vstack(seeds + [extra]) if seeds else "k-means++"
    kmeans = KMeans(n_clusters=KMEANS_K, init=init, n_init=1, random_state=RANDOM_STATE)
    kmeans.fit(X_cl)
    models["kmeans"] = kmeans
    if log_mlflow:
        mlflow.log_param("kmeans_k", KMEANS_K)

    # ── CL2: Semi-Supervised GMM (label-seeded means_init) ──
    means_init = None
    if len(seeds) >= 2:
        n_extra_g = max(0, GMM_K - len(seeds))
        extra_g   = X_cl[rng.choice(len(X_cl), n_extra_g, replace=False)] if n_extra_g > 0 else np.empty((0, X_cl.shape[1]))
        means_init = np.vstack(seeds[:GMM_K] + ([extra_g] if n_extra_g > 0 else []))[:GMM_K]
    gmm_kwargs = dict(n_components=GMM_K, covariance_type="full",
                      random_state=RANDOM_STATE, max_iter=200, n_init=3)
    if means_init is not None and len(means_init) == GMM_K:
        gmm_kwargs["means_init"] = means_init
    gmm = GaussianMixture(**gmm_kwargs)
    gmm.fit(X_cl)
    models["gmm"] = gmm
    if log_mlflow:
        mlflow.log_param("gmm_k", GMM_K)

    # ── CL6: Isolation Forest (Anomaly Detection) ──
    iso = IsolationForest(contamination=IF_CONTAM, random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_cl)
    models["isolation_forest"] = iso
    if log_mlflow:
        mlflow.log_param("if_contamination", IF_CONTAM)

    log.info("Clustering models trained: %s", list(models.keys()))
    return models


def _eval_clustering(models: dict, X_cl, log_mlflow: bool = True) -> dict:
    """
    Evaluate clustering models.

    KMeans and GMM use Silhouette score + Davies-Bouldin index — both require
    meaningful cluster labels (0, 1, 2 …) to measure inter-/intra-cluster
    separation.

    IsolationForest is an anomaly detector, not a clustering model.  Its
    predict() returns 1 (inlier) / -1 (outlier) — binary inlier/outlier flags,
    not cluster labels.  Feeding those into silhouette_score() would treat the
    anomaly split as two clusters and produce a number that looks valid but
    means nothing about reservation segmentation.  Instead we report:
      - observed_anomaly_rate: fraction of points flagged as anomalies
      - contamination_param:   the IF_CONTAM setting used at training time
    These are directly interpretable and correctly reflect model behaviour.
    """
    results = {}
    sample_n = min(5000, len(X_cl))
    idx = np.random.default_rng(RANDOM_STATE).choice(len(X_cl), sample_n, replace=False)
    X_s = X_cl[idx]

    def _cluster_metrics(model, name):
        """Silhouette + Davies-Bouldin for true clustering models (KMeans, GMM)."""
        if hasattr(model, "predict"):
            l = model.predict(X_s)
        elif hasattr(model, "labels_") and len(model.labels_) == len(X_cl):
            l = model.labels_[idx]
        else:
            return {}

        unique = np.unique(l[l != -1])
        if len(unique) < 2:
            log.warning("[%s] Less than 2 clusters, skipping metrics.", name)
            return {}
        sil = silhouette_score(X_s, l, metric="euclidean")
        db  = davies_bouldin_score(X_s, l)
        log.info("[%s] Silhouette=%.4f  Davies-Bouldin=%.4f", name, sil, db)
        if log_mlflow:
            mlflow.log_metric(f"{name}_silhouette", sil)
            mlflow.log_metric(f"{name}_davies_bouldin", db)
        return {"silhouette": sil, "davies_bouldin": db}

    def _anomaly_metrics(model, name):
        """
        Contamination-rate metrics for IsolationForest.

        Silhouette / Davies-Bouldin are not used here: they measure cluster
        cohesion and separation, which is meaningless for a binary inlier/outlier
        flag.  The relevant question for an anomaly detector is whether the
        observed anomaly rate matches the expected contamination parameter.
        """
        preds = model.predict(X_s)           # 1 = inlier, -1 = anomaly
        n_anomaly = int((preds == -1).sum())
        observed_rate = round(n_anomaly / len(preds), 4)
        expected_rate = float(getattr(model, "contamination", IF_CONTAM))
        log.info(
            "[%s] observed_anomaly_rate=%.4f  expected(contamination)=%.4f",
            name, observed_rate, expected_rate,
        )
        if log_mlflow:
            mlflow.log_metric(f"{name}_observed_anomaly_rate", observed_rate)
            mlflow.log_metric(f"{name}_contamination_param",   expected_rate)
        return {
            "observed_anomaly_rate": observed_rate,
            "contamination_param":   expected_rate,
        }

    results["kmeans"]           = _cluster_metrics(models["kmeans"],           "kmeans")
    results["gmm"]              = _cluster_metrics(models["gmm"],               "gmm")
    results["isolation_forest"] = _anomaly_metrics(models["isolation_forest"],  "isolation_forest")

    return results

# ── Save helpers ───────────────────────────────────────────────────────────────

def _save_regression_models(models: dict, reg_scaler, best_name: str):
    mapping = {"ridge": RIDGE_PATH, "lasso": LASSO_PATH,
               "rf": RF_REG_PATH, "xgb": XGB_PATH}
    for name, model in models.items():
        if name in mapping:
            joblib.dump(model, mapping[name])
            log.info("Saved %s -> %s", name, mapping[name])
    joblib.dump(reg_scaler, REG_SCALER_PATH)
    if best_name and best_name in models:
        joblib.dump(models[best_name], BEST_REG_PATH)
        log.info("Best regression model (%s) saved -> %s", best_name, BEST_REG_PATH)


def _save_clustering_models(models: dict, cl_scaler):
    mapping = {
        "kmeans":           KMEANS_PATH,
        "gmm":              GMM_PATH,
        "isolation_forest": IF_PATH,
    }
    for name, path in mapping.items():
        if name in models:
            joblib.dump(models[name], path)
            log.info("Saved %s -> %s", name, path)
    joblib.dump(cl_scaler, CL_SCALER_PATH)

# ── Public API: retrain ────────────────────────────────────────────────────────

def retrain(objective: str = "all"):
    """
    Full retrain cycle for 'classification', 'regression', 'clustering', or 'all'.
    Returns dict with metrics for the objective(s) trained.
    """
    assert objective in ("classification", "regression", "clustering", "all"), \
        f"objective must be 'classification', 'regression', 'clustering', or 'all', got '{objective}'"

    mlflow.set_tracking_uri(_resolve_mlflow_tracking_uri())
    results = {}

    X_tr, X_te, y_tr, y_te, X_cl, labels_partial, reg_scaler, cl_scaler, df_raw = preprocess()

    # ── Classification ──
    if objective in ("classification", "all"):
        # Fixed BUG-2: Use train_test_split for classification
        df_clf_train, df_clf_test = train_test_split(
            df_raw, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        
        # Build classification feature matrix (Fixed BUG-1: pass encoding maps)
        clf_features_tr, encoding_maps = _build_clf_features(df_clf_train, return_maps=True)
        clf_features_te = _build_clf_features(df_clf_test, encoding_maps=encoding_maps)
        
        y_clf_tr = df_clf_train[CLF_TARGET].astype(int).values
        y_clf_te = df_clf_test[CLF_TARGET].astype(int).values

        mlflow.set_experiment(EXPERIMENT_CLF)
        with mlflow.start_run(run_name="classification-retrain"):
            mlflow.log_param("objective", "classification")
            mlflow.log_param("test_size", TEST_SIZE)
            clf_bundle = _train_classification(clf_features_tr, y_clf_tr, log_mlflow=True)
            clf_metrics = _eval_classification(clf_bundle, clf_features_te, y_clf_te, log_mlflow=True)

            best_clf = clf_metrics["_best"]
            # Save models and the encoding maps (Fixed BUG-1)
            _save_classification_models(clf_bundle, best_clf)
            joblib.dump(encoding_maps, CLF_ENCODING_PATH)
            mlflow.log_artifact(CLF_ENCODING_PATH, artifact_path="models")

            # Log best model artifact
            models_dict, _ = clf_bundle
            best_obj = models_dict[best_clf]
            best_model_obj = best_obj[0] if isinstance(best_obj, tuple) else best_obj
            mlflow.sklearn.log_model(best_model_obj, f"best_clf_{best_clf}")
            run_id = mlflow.active_run().info.run_id
            log.info("Classification MLflow run_id: %s", run_id)
            try:
                mv = mlflow.register_model(
                    f"runs:/{run_id}/best_clf_{best_clf}", "eventzilla-classification"
                )
                log.info("Registered classification model version %s", mv.version)
            except Exception as exc:
                log.warning("Classification model registration skipped: %s", exc)
        results["classification"] = clf_metrics

    # ── Regression ──
    if objective in ("regression", "all"):
        mlflow.set_experiment(EXPERIMENT_REG)
        with mlflow.start_run(run_name=f"regression-retrain"):
            mlflow.log_param("objective", "regression")
            mlflow.log_param("test_size", TEST_SIZE)
            reg_models = _train_regression(X_tr, y_tr, log_mlflow=True)
            reg_metrics = _eval_regression(reg_models, X_te, y_te, log_mlflow=True)

            # Artifact: residual plot for best model
            best = reg_metrics["_best"]
            y_pred = reg_models[best].predict(X_te)
            plt.figure(figsize=(7, 4))
            plt.scatter(y_te, y_pred - y_te, alpha=0.3, s=10)
            plt.axhline(0, color="red", linewidth=1)
            plt.xlabel("Actual service_price")
            plt.ylabel("Residual")
            plt.title(f"Residuals — {best}")
            rp = _artifact_path("residuals.png")
            plt.savefig(rp, dpi=80, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(rp, artifact_path="plots")

            _save_regression_models(reg_models, reg_scaler, best)
            for name, path in [("ridge", RIDGE_PATH), ("lasso", LASSO_PATH),
                                ("rf", RF_REG_PATH), ("xgb", XGB_PATH),
                                ("scaler", REG_SCALER_PATH)]:
                if os.path.exists(path):
                    mlflow.log_artifact(path, artifact_path="models")

            mlflow.sklearn.log_model(reg_models[best], f"best_reg_{best}")
            run_id = mlflow.active_run().info.run_id
            log.info("Regression MLflow run_id: %s", run_id)
            # ── Model versioning via MLflow Model Registry ──────────────────
            try:
                model_uri = f"runs:/{run_id}/best_reg_{best}"
                mv = mlflow.register_model(model_uri, "eventzilla-regression")
                log.info("Registered model version %s (run %s)", mv.version, run_id)
            except Exception as exc:
                log.warning("Model registration skipped: %s", exc)
        results["regression"] = reg_metrics

    # ── Clustering ──
    if objective in ("clustering", "all"):
        mlflow.set_experiment(EXPERIMENT_CL)
        with mlflow.start_run(run_name=f"clustering-retrain"):
            mlflow.log_param("objective", "clustering")
            mlflow.log_param("n_samples", len(X_cl))
            cl_models  = _train_clustering(X_cl, labels_partial, log_mlflow=True)
            cl_metrics = _eval_clustering(cl_models, X_cl, log_mlflow=True)

            # Artifact: cluster label distribution plot
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            for ax, (name, labels) in zip(
                axes,
                [("KMeans", cl_models["kmeans"].labels_),
                 ("GMM", cl_models["gmm"].predict(X_cl)),
                 ("IsolationForest", cl_models["isolation_forest"].predict(X_cl))],
            ):
                unique, counts = np.unique(labels, return_counts=True)
                ax.bar([str(u) for u in unique], counts)
                ax.set_title(name)
                ax.set_xlabel("Cluster")
                ax.set_ylabel("Count")
            plt.tight_layout()
            cp = _artifact_path("cluster_distributions.png")
            plt.savefig(cp, dpi=80, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(cp, artifact_path="plots")

            _save_clustering_models(cl_models, cl_scaler)
            # Log KMeans as the representative clustering model
            mlflow.sklearn.log_model(cl_models["kmeans"], "best_cl_kmeans")
            run_id = mlflow.active_run().info.run_id
            log.info("Clustering MLflow run_id: %s", run_id)
            # ── Model versioning via MLflow Model Registry ──────────────────
            try:
                model_uri = f"runs:/{run_id}/best_cl_kmeans"
                mv = mlflow.register_model(model_uri, "eventzilla-clustering")
                log.info("Registered clustering model version %s (run %s)", mv.version, run_id)
            except Exception as exc:
                log.warning("Clustering model registration skipped: %s", exc)
        results["clustering"] = cl_metrics

    log.info("=== Retrain complete for objective='%s' ===", objective)
    return results


def retrain_all():
    return retrain("all")

# ── Public API: predict ────────────────────────────────────────────────────────

def predict_classification(features: list, raw_categoricals: dict = None) -> dict:
    """
    Predict reservation confirmation probability using the best saved classifier.

    Args:
        features: list of floats matching NUMERIC_FEATURES order (same as regression).
        raw_categoricals: optional dict with any of the raw string keys:
            {"service_type": "Catering", "city": "Tunis",
             "event_type": "Wedding", "nom_subcategory": "Premium"}
            When supplied, these are merged into the feature row so that
            _build_clf_features() can look them up directly in the saved
            target-encoding maps — giving exact per-category rates instead of
            the integer-code reverse-lookup approximation.
            Omitting this argument is safe: the integer code fallback via
            _enc_code_to_target() will be used automatically.

    Internally converts to the 17-feature CLF_FEATURES space.
    """
    if not os.path.exists(BEST_CLF_PATH):
        raise FileNotFoundError(
            f"No classification model at {BEST_CLF_PATH}. Run retrain first."
        )
    model = joblib.load(BEST_CLF_PATH)

    # Build a single-row DataFrame from NUMERIC_FEATURES
    row = dict(zip(NUMERIC_FEATURES, features))

    # Merge in any raw categorical strings so _build_clf_features can use them
    # directly for target-encoding (most accurate path)
    if raw_categoricals:
        row.update({k: v for k, v in raw_categoricals.items() if v is not None})

    df_row = pd.DataFrame([row])

    # Load encoding maps if available (Fixed BUG-1)
    enc_maps = None
    if os.path.exists(CLF_ENCODING_PATH):
        enc_maps = joblib.load(CLF_ENCODING_PATH)

    # _build_clf_features now handles both paths:
    #   • raw string columns present  → direct target-encoding lookup
    #   • only integer code columns   → _enc_code_to_target() reverse lookup
    X = _build_clf_features(df_row, encoding_maps=enc_maps)

    # LogisticRegression needs the saved scaler; tree-based models don't
    if os.path.exists(CLF_SCALER_PATH) and type(model).__name__ == "LogisticRegression":
        scaler = joblib.load(CLF_SCALER_PATH)
        try:
            X_in = scaler.transform(X)
        except Exception as exc:
            log.warning("Scaling failed for LogisticRegression: %s", exc)
            X_in = X
    else:
        X_in = X

    prob = float(model.predict_proba(X_in)[0, 1])
    prediction = int(model.predict(X_in)[0])
    high_risk = prob < 0.35
    return {
        "confirmation_probability": round(prob, 4),
        "prediction": prediction,
        "label": "Confirmed" if prediction == 1 else "Not Confirmed",
        "high_risk": high_risk,
        "kpi_m21": "FLAGGED" if high_risk else "OK",
        "model": type(model).__name__,
        "features": dict(zip(NUMERIC_FEATURES, features)),
    }


def predict_regression(features: list) -> dict:
    """
    Inference with the best saved regression model.
    features: list of floats matching NUMERIC_FEATURES order.
    """
    if not os.path.exists(BEST_REG_PATH):
        raise FileNotFoundError(
            f"No regression model at {BEST_REG_PATH}. Run retrain first."
        )
    model  = joblib.load(BEST_REG_PATH)
    scaler = joblib.load(REG_SCALER_PATH)
    X = np.array(features, dtype=float).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = float(model.predict(X_scaled)[0])
    return {
        "predicted_service_price": round(prediction, 2),
        "model": type(model).__name__,
        "features": dict(zip(NUMERIC_FEATURES, features)),
    }


def predict_clustering(features: list) -> dict:
    """
    Cluster assignment from all saved clustering models.
    features: list of floats matching NUMERIC_FEATURES order.
    """
    if not os.path.exists(KMEANS_PATH):
        raise FileNotFoundError(
            f"No clustering models at {MODEL_DIR}. Run retrain first."
        )
    scaler = joblib.load(CL_SCALER_PATH)
    X = np.array(features, dtype=float).reshape(1, -1)
    X_s = scaler.transform(X)

    result: dict = {"features": dict(zip(NUMERIC_FEATURES, features))}

    # KMeans
    result["kmeans_cluster"]  = int(joblib.load(KMEANS_PATH).predict(X_s)[0])
    # GMM (Fixed BUG-5: load once)
    gmm = joblib.load(GMM_PATH)
    result["gmm_cluster"]     = int(gmm.predict(X_s)[0])
    result["gmm_probability"] = float(gmm.predict_proba(X_s).max())
    # Isolation Forest
    iso = joblib.load(IF_PATH)
    result["anomaly_label"]   = int(iso.predict(X_s)[0])   # 1=normal, -1=anomaly
    result["anomaly_score"]   = round(float(iso.score_samples(X_s)[0]), 4)

    return result

# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EventZilla MLOps Pipeline")
    parser.add_argument(
        "command",
        choices=["preprocess", "retrain", "retrain-all",
                 "predict-classification", "predict-regression", "predict-clustering"],
    )
    parser.add_argument("--objective", default="all",
                        choices=["classification", "regression", "clustering", "all"])
    parser.add_argument(
        "--features",
        type=str,
        default="10,100,50,6,2,2023,5000,4.2,3.0,1,0,2,0",
        help="Comma-separated feature values in NUMERIC_FEATURES order",
    )
    args = parser.parse_args()

    if args.command == "preprocess":
        preprocess()
    elif args.command == "retrain":
        retrain(args.objective)
    elif args.command == "retrain-all":
        retrain_all()
    elif args.command == "predict-classification":
        # Fixed BUG-9: Add missing CLI handler
        feats = [float(v) for v in args.features.split(",")]
        print(json.dumps(predict_classification(feats), indent=2))
    elif args.command == "predict-regression":
        feats = [float(v) for v in args.features.split(",")]
        print(json.dumps(predict_regression(feats), indent=2))
    elif args.command == "predict-clustering":
        feats = [float(v) for v in args.features.split(",")]
        print(json.dumps(predict_clustering(feats), indent=2))
