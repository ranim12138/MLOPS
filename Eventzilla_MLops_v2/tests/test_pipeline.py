"""
tests/test_pipeline.py (EventZilla Edition)
Unit tests for the EventZilla multi-model pipeline (main.py).
Uses synthetic data — no DB required.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as pipeline


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def preprocessed():
    """Run preprocess once and share across all tests in the module."""
    return pipeline.preprocess()


@pytest.fixture(scope="module")
def reg_models(preprocessed):
    X_tr, X_te, y_tr, y_te, X_cl, labels, reg_sc, cl_sc, df = preprocessed
    return pipeline._train_regression(X_tr, y_tr, log_mlflow=False)


@pytest.fixture(scope="module")
def cl_models(preprocessed):
    X_tr, X_te, y_tr, y_te, X_cl, labels, reg_sc, cl_sc, df = preprocessed
    return pipeline._train_clustering(X_cl, labels, log_mlflow=False)


# ── Preprocess ─────────────────────────────────────────────────────────────────

class TestPreprocess:
    def test_returns_9_items(self, preprocessed):
        assert len(preprocessed) == 9

    def test_train_test_have_same_features(self, preprocessed):
        X_tr, X_te = preprocessed[0], preprocessed[1]
        assert X_tr.shape[1] == X_te.shape[1]

    def test_feature_count(self, preprocessed):
        X_tr = preprocessed[0]
        assert X_tr.shape[1] == len(pipeline.NUMERIC_FEATURES)

    def test_clustering_data_scaled(self, preprocessed):
        X_cl = preprocessed[4]
        # StandardScaler: mean ~0, std ~1 per feature
        assert abs(X_cl.mean()) < 1.0

    def test_labels_partial_correct_shape(self, preprocessed):
        X_cl, labels = preprocessed[4], preprocessed[5]
        assert len(labels) == len(X_cl)

    def test_labels_contain_minus_one(self, preprocessed):
        labels = preprocessed[5]
        # At least some unlabeled samples expected
        assert (labels == -1).sum() > 0


# ── Regression models ──────────────────────────────────────────────────────────

class TestRegressionTraining:
    def test_returns_dict(self, reg_models):
        assert isinstance(reg_models, dict)

    def test_required_keys_present(self, reg_models):
        for key in ("ridge", "lasso", "rf"):
            assert key in reg_models, f"Missing model key: {key}"

    def test_models_have_predict(self, reg_models):
        for name, model in reg_models.items():
            assert hasattr(model, "predict"), f"{name} has no predict()"


class TestRegressionEval:
    def test_metrics_dict_keys(self, preprocessed, reg_models):
        X_te, y_te = preprocessed[1], preprocessed[3]
        metrics = pipeline._eval_regression(reg_models, X_te, y_te, log_mlflow=False)
        for name in reg_models:
            assert name in metrics
            assert "r2" in metrics[name]
            assert "rmse" in metrics[name]

    def test_best_key_present(self, preprocessed, reg_models):
        X_te, y_te = preprocessed[1], preprocessed[3]
        metrics = pipeline._eval_regression(reg_models, X_te, y_te, log_mlflow=False)
        assert "_best" in metrics
        assert metrics["_best"] in reg_models


# ── Clustering models ──────────────────────────────────────────────────────────

class TestClusteringTraining:
    def test_returns_dict(self, cl_models):
        assert isinstance(cl_models, dict)

    def test_required_keys(self, cl_models):
        for key in ("kmeans", "gmm", "isolation_forest"):
            assert key in cl_models

    def test_removed_models_absent(self, cl_models):
        """DBSCAN, HAC, Spectral were removed — must NOT be present."""
        for key in ("dbscan", "hac", "spectral"):
            assert key not in cl_models, f"{key} should have been removed"

    def test_kmeans_labels_count(self, preprocessed, cl_models):
        X_cl = preprocessed[4]
        assert len(cl_models["kmeans"].labels_) == len(X_cl)

    def test_isolation_forest_can_predict(self, preprocessed, cl_models):
        X_cl = preprocessed[4]
        preds = cl_models["isolation_forest"].predict(X_cl[:10])
        assert set(preds).issubset({1, -1})


class TestClusteringEval:
    def test_eval_returns_dict(self, preprocessed, cl_models):
        X_cl = preprocessed[4]
        metrics = pipeline._eval_clustering(cl_models, X_cl, log_mlflow=False)
        assert isinstance(metrics, dict)

    def test_silhouette_in_range(self, preprocessed, cl_models):
        X_cl = preprocessed[4]
        metrics = pipeline._eval_clustering(cl_models, X_cl, log_mlflow=False)
        for name, m in metrics.items():
            if "silhouette" in m:
                assert -1.0 <= m["silhouette"] <= 1.0, \
                    f"{name} silhouette out of range: {m['silhouette']}"


# ── Classification models ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def clf_models(preprocessed):
    """Train classification models using the _build_clf_features path."""
    X_tr, X_te, y_tr, y_te, X_cl, labels, reg_sc, cl_sc, df = preprocessed
    clf_features_tr = pipeline._build_clf_features(
        df.iloc[:int(len(df) * 0.8)]
    )
    y_clf_tr = df[pipeline.CLF_TARGET].iloc[:int(len(df) * 0.8)].astype(int).values
    bundle, scaler = pipeline._train_classification(clf_features_tr, y_clf_tr, log_mlflow=False)
    return bundle, scaler


class TestClassificationTraining:
    def test_returns_tuple(self, clf_models):
        bundle, scaler = clf_models
        assert isinstance(bundle, dict)

    def test_required_keys(self, clf_models):
        bundle, _ = clf_models
        for key in ("lr", "hgb", "gbm"):
            assert key in bundle, f"Missing classifier: {key}"

    def test_lr_is_tuple_with_scaler(self, clf_models):
        bundle, _ = clf_models
        assert isinstance(bundle["lr"], tuple), "LR should be (model, scaler) tuple"

    def test_hgb_has_predict_proba(self, clf_models):
        bundle, _ = clf_models
        assert hasattr(bundle["hgb"], "predict_proba")

    def test_gbm_has_predict_proba(self, clf_models):
        bundle, _ = clf_models
        assert hasattr(bundle["gbm"], "predict_proba")


class TestClassificationEval:
    def test_metrics_dict_keys(self, preprocessed, clf_models):
        X_tr, X_te, y_tr, y_te, X_cl, labels, reg_sc, cl_sc, df = preprocessed
        bundle, _ = clf_models
        clf_features_te = pipeline._build_clf_features(
            df.iloc[int(len(df) * 0.8):]
        )
        y_clf_te = df[pipeline.CLF_TARGET].iloc[int(len(df) * 0.8):].astype(int).values
        metrics = pipeline._eval_classification((bundle, _), clf_features_te, y_clf_te, log_mlflow=False)
        for name in ("lr", "hgb", "gbm"):
            assert name in metrics
            assert "roc_auc" in metrics[name]
            assert "accuracy" in metrics[name]
            assert "f1" in metrics[name]

    def test_best_key_present(self, preprocessed, clf_models):
        X_tr, X_te, y_tr, y_te, X_cl, labels, reg_sc, cl_sc, df = preprocessed
        bundle, _ = clf_models
        clf_features_te = pipeline._build_clf_features(df.iloc[int(len(df)*0.8):])
        y_clf_te = df[pipeline.CLF_TARGET].iloc[int(len(df)*0.8):].astype(int).values
        metrics = pipeline._eval_classification((bundle, _), clf_features_te, y_clf_te, log_mlflow=False)
        assert "_best" in metrics
        assert metrics["_best"] in ("lr", "hgb", "gbm")

    def test_roc_auc_in_range(self, preprocessed, clf_models):
        X_tr, X_te, y_tr, y_te, X_cl, labels, reg_sc, cl_sc, df = preprocessed
        bundle, _ = clf_models
        clf_features_te = pipeline._build_clf_features(df.iloc[int(len(df)*0.8):])
        y_clf_te = df[pipeline.CLF_TARGET].iloc[int(len(df)*0.8):].astype(int).values
        metrics = pipeline._eval_classification((bundle, _), clf_features_te, y_clf_te, log_mlflow=False)
        for name in ("lr", "hgb", "gbm"):
            assert 0.0 <= metrics[name]["roc_auc"] <= 1.0


# ── Inference ──────────────────────────────────────────────────────────────────

class TestInference:
    """These tests require saved models (run retrain first or call retrain fixture)."""

    @pytest.fixture(scope="class", autouse=True)
    def ensure_saved_models(self):
        """Ensure models are saved before inference tests."""
        pipeline.retrain("all")

    def test_predict_regression_returns_dict(self):
        feats = [15, 200, 80.0, 6, 2, 2024, 8000.0, 4.2, 3.0, 1, 0, 2, 0]
        result = pipeline.predict_regression(feats)
        assert "predicted_service_price" in result
        assert isinstance(result["predicted_service_price"], float)

    def test_predict_regression_positive(self):
        feats = [15, 200, 80.0, 6, 2, 2024, 8000.0, 4.2, 3.0, 1, 0, 2, 0]
        result = pipeline.predict_regression(feats)
        assert result["predicted_service_price"] > 0

    def test_predict_clustering_returns_dict(self):
        feats = [15, 200, 80.0, 6, 2, 2024, 8000.0, 4.2, 3.0, 1, 0, 2, 0]
        result = pipeline.predict_clustering(feats)
        assert "kmeans_cluster" in result
        assert "anomaly_label" in result

    def test_anomaly_label_is_valid(self):
        feats = [15, 200, 80.0, 6, 2, 2024, 8000.0, 4.2, 3.0, 1, 0, 2, 0]
        result = pipeline.predict_clustering(feats)
        assert result["anomaly_label"] in (1, -1)

    def test_predict_classification_returns_dict(self):
        feats = [15, 200, 80.0, 6, 2, 2024, 8000.0, 4.2, 3.0, 1, 0, 2, 0]
        result = pipeline.predict_classification(feats)
        assert "confirmation_probability" in result
        assert "prediction" in result
        assert "kpi_m21" in result

    def test_predict_classification_probability_range(self):
        feats = [15, 200, 80.0, 6, 2, 2024, 8000.0, 4.2, 3.0, 1, 0, 2, 0]
        result = pipeline.predict_classification(feats)
        assert 0.0 <= result["confirmation_probability"] <= 1.0

    def test_predict_classification_prediction_binary(self):
        feats = [15, 200, 80.0, 6, 2, 2024, 8000.0, 4.2, 3.0, 1, 0, 2, 0]
        result = pipeline.predict_classification(feats)
        assert result["prediction"] in (0, 1)
