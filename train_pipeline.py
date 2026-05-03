# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore")
import os, argparse
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import xgboost as xgb

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH    = os.path.join(BASE_DIR, "mlflow.db").replace("\\", "/")
MLFLOW_URI = "sqlite:///" + DB_PATH
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURES_CLF   = ["taux_reclamation_hist","taux_acceptation_prest","taux_annulation_hist","nb_reservations_total","qualite_score","month","quarter"]
FEATURES_REG   = ["taux_reclamation_hist","taux_acceptation_prest","taux_annulation_hist","nb_reservations_total","qualite_score","bookedcount","month","quarter"]
FEATURES_CLUST = ["rating","is_resolue","delai_resolution","is_annulee","is_acceptee","qualite_score","taux_acceptation_prest"]

def generate_data(n=1500, seed=42):
    print("[1/5] Generation des donnees simulees...")
    np.random.seed(seed)
    df = pd.DataFrame({
        "taux_reclamation_hist":  np.random.beta(2, 10, n),
        "taux_acceptation_prest": np.random.beta(8, 2, n),
        "taux_annulation_hist":   np.random.beta(2, 8, n),
        "nb_reservations_total":  np.random.randint(5, 300, n),
        "qualite_score":          np.random.beta(5, 2, n),
        "bookedcount":            np.random.randint(1, 50, n),
        "month":                  np.random.randint(1, 13, n),
        "quarter":                np.random.randint(1, 5, n),
        "rating":                 np.random.uniform(1, 5, n),
        "is_resolue":             np.random.randint(0, 2, n),
        "delai_resolution":       np.random.randint(0, 30, n),
        "is_annulee":             np.random.randint(0, 2, n),
        "is_acceptee":            np.random.randint(0, 2, n),
    })
    score = df["taux_acceptation_prest"]*0.4 + df["qualite_score"]*0.4 - df["taux_reclamation_hist"]*0.2
    df["prestataire_fiable"] = (score > 0.55).astype(int)
    gravite = df["taux_reclamation_hist"]*3 + df["taux_annulation_hist"]*2 + np.random.normal(0,0.3,n)
    df["gravite_reclamation"] = np.clip(gravite + 1, 1, 5)
    print("   -> {} lignes generees | fiable: {:.1%}".format(n, df["prestataire_fiable"].mean()))
    return df

def preprocess(df):
    print("[2/5] Preprocessing...")
    X_clf = df[FEATURES_CLF].fillna(0)
    y_clf = df["prestataire_fiable"]
    X_reg = df[FEATURES_REG].fillna(0)
    y_reg = df["gravite_reclamation"]
    scaler_reg = RobustScaler()
    X_reg_scaled = scaler_reg.fit_transform(X_reg)
    X_clust = df[FEATURES_CLUST].fillna(0)
    scaler_clust = RobustScaler()
    X_clust_scaled = scaler_clust.fit_transform(X_clust)
    print("   -> Preprocessing OK")
    return (X_clf, y_clf, X_reg, X_reg_scaled, y_reg, scaler_reg, X_clust, X_clust_scaled, scaler_clust)

def run_pipeline(run_name="eventzilla_run", data_size=1500):
    print("=" * 60)
    print("  EventZilla MLOps Pipeline -- " + run_name)
    print("=" * 60)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("EventZilla_Qualite_ML")

    with mlflow.start_run(run_name=run_name) as parent_run:
        mlflow.log_param("pipeline_version", "2.0")
        mlflow.log_param("run_name", run_name)
        mlflow.log_param("data_size", data_size)
        mlflow.log_param("responsable", "Responsable Qualite")

        df = generate_data(n=data_size)
        (X_clf, y_clf, X_reg, X_reg_sc, y_reg, sc_reg, X_clust, X_clust_sc, sc_clust) = preprocess(df)

        # === CLASSIFICATION ===
        print("[3/5] Entrainement Classification (Random Forest)...")
        X_tr, X_te, y_tr, y_te = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
        clf = RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=42)
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))
        f1  = f1_score(y_te, clf.predict(X_te))
        auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:,1])
        mlflow.log_param("clf_model", "RandomForestClassifier")
        mlflow.log_param("clf_n_estimators", 100)
        mlflow.log_param("clf_max_depth", 8)
        mlflow.log_param("clf_min_samples_leaf", 5)
        mlflow.log_metric("accuracy", round(acc, 4))
        mlflow.log_metric("f1_score", round(f1, 4))
        mlflow.log_metric("roc_auc",  round(auc, 4))
        mlflow.sklearn.log_model(clf, "model_classification")
        joblib.dump(clf, os.path.join(MODELS_DIR, "model_classification.pkl"))
        print("   OK  Accuracy={:.3f} | F1={:.3f} | AUC={:.3f}".format(acc, f1, auc))

        # === REGRESSION ===
        print("[4/5] Entrainement Regression (XGBoost)...")
        X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_reg_sc, y_reg, test_size=0.2, random_state=42)
        reg = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, subsample=0.8, random_state=42)
        reg.fit(X_tr2, y_tr2, eval_set=[(X_te2, y_te2)], verbose=False)
        y_pred2 = reg.predict(X_te2)
        rmse = float(np.sqrt(mean_squared_error(y_te2, y_pred2)))
        mae  = float(mean_absolute_error(y_te2, y_pred2))
        r2   = float(r2_score(y_te2, y_pred2))
        mlflow.log_param("reg_model", "XGBRegressor")
        mlflow.log_param("reg_n_estimators", 100)
        mlflow.log_param("reg_max_depth", 5)
        mlflow.log_param("reg_learning_rate", 0.1)
        mlflow.log_param("reg_scaler", "RobustScaler")
        mlflow.log_metric("rmse", round(rmse, 4))
        mlflow.log_metric("mae",  round(mae, 4))
        mlflow.log_metric("r2",   round(r2, 4))
        mlflow.xgboost.log_model(reg, "model_regression")
        joblib.dump(reg,    os.path.join(MODELS_DIR, "model_regression.pkl"))
        joblib.dump(sc_reg, os.path.join(MODELS_DIR, "scaler_reg.pkl"))
        print("   OK  RMSE={:.3f} | MAE={:.3f} | R2={:.3f}".format(rmse, mae, r2))

        # === CLUSTERING ===
        print("[5/5] Entrainement Clustering (KMeans K=8)...")
        km = KMeans(n_clusters=8, init="k-means++", n_init=10, random_state=42)
        labels  = km.fit_predict(X_clust_sc)
        sil     = float(silhouette_score(X_clust_sc, labels))
        inertia = float(km.inertia_)
        mlflow.log_param("clust_model", "KMeans")
        mlflow.log_param("clust_n_clusters", 8)
        mlflow.log_param("clust_scaler", "RobustScaler")
        mlflow.log_metric("silhouette_score", round(sil, 4))
        mlflow.log_metric("inertia", round(inertia, 2))
        mlflow.sklearn.log_model(km, "model_clustering")
        joblib.dump(km,       os.path.join(MODELS_DIR, "model_clustering.pkl"))
        joblib.dump(sc_clust, os.path.join(MODELS_DIR, "scaler_clust.pkl"))
        print("   OK  Silhouette={:.3f} | Inertia={:.0f}".format(sil, inertia))

        mlflow.log_param("status", "SUCCESS")
        print("")
        print("=" * 60)
        print("  DONE! Run ID: " + parent_run.info.run_id)
        print("  Modeles sauves dans: " + MODELS_DIR)
        print("  mlflow ui --backend-store-uri " + MLFLOW_URI + " --port 5001")
        print("=" * 60)
    return parent_run.info.run_id

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name",  default="eventzilla_run_v1")
    parser.add_argument("--data-size", default=1500, type=int)
    args = parser.parse_args()
    run_pipeline(run_name=args.run_name, data_size=args.data_size)