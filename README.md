# EventZilla MLOps — Guide Complet (Windows)
## Responsable Qualité — 3 modèles ML industrialisés

---

## Structure du projet

```
eventzilla_mlops/
├── train_pipeline.py        ← Pipeline MLflow (ÉTAPE 1 + 2)
├── app.py                   ← API Flask (ÉTAPE 3) — déjà OK !
├── Dockerfile               ← Containerisation (ÉTAPE 4)
├── docker-compose.yml       ← Flask API + MLflow UI ensemble
├── requirements.txt
├── features_info.json
└── models/
    ├── model_classification.pkl
    ├── model_regression.pkl
    ├── model_clustering.pkl
    ├── scaler_reg.pkl
    └── scaler_clust.pkl
```

---

## ÉTAPE 1 — Installer les dépendances

Ouvre un **terminal Windows (cmd ou PowerShell)** dans le dossier du projet :

```bash
pip install -r requirements.txt
```

---

## ÉTAPE 2 — Lancer le pipeline MLflow (Experiment Tracking)

```bash
# Premier run
python train_pipeline.py --run-name "eventzilla_run_v1"

# Deuxième run (pour comparaison)
python train_pipeline.py --run-name "eventzilla_run_v2" --data-size 1500
```

Tu verras dans le terminal :
- ✓ Accuracy, F1, AUC pour la classification
- ✓ RMSE, MAE, R² pour la régression
- ✓ Silhouette score pour le clustering

---

## ÉTAPE 3 — Voir les runs dans MLflow UI

```bash
mlflow ui --backend-store-uri file:///CHEMIN_ABSOLU/mlruns --port 5001
```

> **Remplace CHEMIN_ABSOLU** par le vrai chemin de ton dossier.
> Exemple Windows : `file:///C:/Users/ton_nom/eventzilla_mlops/mlruns`

Puis ouvre ton navigateur : **http://localhost:5001**

Tu verras les 2 runs comparables avec toutes les métriques ✅

---

## ÉTAPE 4 — Lancer l'API Flask (sans Docker)

```bash
python app.py
```

Tester dans ton navigateur : **http://localhost:5000**

Tester les endpoints :
```bash
# Health check
curl http://localhost:5000/health

# Classification
curl -X POST http://localhost:5000/predict/classification ^
  -H "Content-Type: application/json" ^
  -d "{\"taux_reclamation_hist\":0.15,\"taux_acceptation_prest\":0.85,\"taux_annulation_hist\":0.05,\"nb_reservations_total\":120,\"qualite_score\":0.72,\"month\":6,\"quarter\":2}"
```

---

## ÉTAPE 5 — Docker (containerisation)

### Prérequis : installer Docker Desktop sur Windows
https://www.docker.com/products/docker-desktop/

### Lancer avec Docker Compose (recommandé)

```bash
# Construire et lancer les 2 services
docker compose up --build

# En arrière-plan
docker compose up --build -d
```

Cela lance :
- **Flask API** → http://localhost:5000
- **MLflow UI** → http://localhost:5001

### Commandes utiles Docker

```bash
# Voir les containers qui tournent
docker ps

# Arrêter tout
docker compose down

# Voir les logs
docker compose logs flask-api
docker compose logs mlflow-ui

# Reconstruire après modification
docker compose up --build
```

---

## ÉTAPE 6 — Intégration Web App

Dans ton frontend (React, Angular, etc.), appelle l'API depuis JavaScript :

```javascript
// Exemple : appel classification depuis ton web app
const response = await fetch('http://localhost:5000/predict/classification', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    taux_reclamation_hist: 0.15,
    taux_acceptation_prest: 0.85,
    taux_annulation_hist: 0.05,
    nb_reservations_total: 120,
    qualite_score: 0.72,
    month: 6,
    quarter: 2
  })
});
const result = await response.json();
console.log(result); // { prestataire_fiable: 1, label: "Fiable", probability: 0.92 }
```

---

## Checklist Validation Prof ✅

| Critère | Statut | Fichier |
|---|---|---|
| Experiment Tracking MLflow | ✅ | `train_pipeline.py` |
| 2 runs comparables | ✅ | MLflow UI port 5001 |
| Pipeline automatisé end-to-end | ✅ | `train_pipeline.py` |
| Modèles sauvegardés/versionnés | ✅ | `models/*.pkl` + MLflow artifacts |
| API fonctionnelle | ✅ | `app.py` + `/predict/classification` etc. |
| Containerisation Docker | ✅ | `Dockerfile` + `docker-compose.yml` |
| Web App → API | ✅ | fetch() depuis ton frontend |

---

## Endpoints API disponibles

| Endpoint | Méthode | Description |
|---|---|---|
| `/health` | GET | Vérifier que l'API tourne |
| `/` | GET | Interface web interactive |
| `/predict/classification` | POST | Prestataire fiable ou non |
| `/predict/regression` | POST | Gravité réclamation (1-5) |
| `/predict/clustering` | POST | Segment prestataire (A→H) |
| `/predict/all` | POST | Les 3 prédictions en une fois |
