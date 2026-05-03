# EventZilla MLOps — Monitoring S13
## Prometheus + Grafana — Guide Complet

---

## Structure des fichiers ajoutés

```
eventzilla_mlops/
├── app.py                        ← API Flask avec métriques Prometheus (/metrics)
├── Dockerfile                    ← Mis à jour avec prometheus-client
├── docker-compose.yml            ← 5 services: Flask + MLflow + Prometheus + Grafana + Alertmanager
├── prometheus.yml                ← Config scraping (toutes les 10s)
├── alerting_rules.yml            ← Règles d'alertes (latence, erreurs, drift, accuracy)
├── alertmanager.yml              ← Routing des alertes
├── requirements.txt              ← Mis à jour avec prometheus-client
├── simulate_scenarios.py         ← 4 scénarios de simulation obligatoires
├── logs/                         ← Logs application (erreurs, anomalies, retrain triggers)
└── grafana/
    ├── dashboards/
    │   └── eventzilla_dashboard.json   ← Dashboard Grafana complet (auto-chargé)
    └── provisioning/
        ├── datasources/
        │   └── prometheus.yml          ← Connexion auto Prometheus → Grafana
        └── dashboards/
            └── dashboards.yml          ← Auto-load du dashboard
```

---

## ÉTAPE 1 — Copier les fichiers dans ton projet

Copie tous les fichiers dans ton dossier `eventzilla_mlops/`.
Garde ton dossier `models/` intact.

```
eventzilla_mlops/
├── models/          ← TON dossier models existant (ne pas toucher)
├── app.py           ← REMPLACER par le nouveau
├── Dockerfile       ← REMPLACER par le nouveau
├── docker-compose.yml  ← REMPLACER
├── ... (tous les nouveaux fichiers)
```

---

## ÉTAPE 2 — Lancer tout avec Docker Compose

```bash
# Dans le dossier eventzilla_mlops/
docker compose up --build
```

### Services lancés :
| Service | URL | Description |
|---|---|---|
| Flask API | http://localhost:5000 | API ML avec /metrics |
| Métriques | http://localhost:5000/metrics | Prometheus endpoint |
| MLflow | http://localhost:5001 | Experiment tracking |
| **Prometheus** | http://localhost:9090 | Collecte métriques |
| **Grafana** | http://localhost:3000 | Dashboard monitoring |
| **Alertmanager** | http://localhost:9093 | Gestion alertes |

---

## ÉTAPE 3 — Accéder à Grafana

1. Ouvre http://localhost:3000
2. Login: **admin** / **eventzilla123**
3. Le dashboard **"EventZilla MLOps — Production Monitoring"** est chargé automatiquement

### Sections du dashboard :
- **📊 TRAFFIC** — Request Rate, Total Requests, Latency p50/p95/p99
- **🤖 MODEL HEALTH** — Accuracy vs Baseline, Confidence, Predictions par modèle
- **🌊 DATA HEALTH** — Drift Score par feature, Missing Values, Freshness
- **🚨 STABILITY** — Error Rate, Erreurs par endpoint

---

## ÉTAPE 4 — Vérifier Prometheus

1. Ouvre http://localhost:9090
2. Va dans **Status → Targets** → vérifie que `eventzilla_flask_api` est **UP**
3. Teste une requête : `eventzilla_requests_total`
4. Va dans **Alerts** → tes règles d'alertes sont listées

---

## ÉTAPE 5 — Simuler les 4 scénarios

Dans un **second terminal**, lance le script de simulation :

```bash
# Tous les scénarios en séquence (recommandé pour la démo)
python simulate_scenarios.py --scenario all

# Ou individuellement :
python simulate_scenarios.py --scenario traffic   # High traffic
python simulate_scenarios.py --scenario errors    # API errors
python simulate_scenarios.py --scenario drift     # Model drift
python simulate_scenarios.py --scenario reset     # Reset baseline
```

### Ce que tu verras dans Grafana :

**Scénario 1 — High Traffic**
- Panel "Request Rate" monte (15-20 req/s)
- Panel "P95 Latency" augmente
- Alerte `HighTraffic` se déclenche si > 50 req/min

**Scénario 2 — API Errors**
- Panel "HTTP Error Rate" monte (> 10%)
- Panel "Error Rate by Endpoint" montre les pics
- Alertes `HighErrorRate` ou `CriticalErrorRate` se déclenchent

**Scénario 3 — Model Drift**
- Panel "Drift Score by Feature" monte (rouge > 0.7)
- Panel "Accuracy Drop" monte
- Alertes `DataDriftDetected`, `HighDataDrift`, `ModelAccuracyDrop`

**Scénario 4 — Reset**
- Tout revient à la normale (vert)
- Alertes se résolvent automatiquement

---

## ÉTAPE 6 — Voir les alertes dans Alertmanager

1. Ouvre http://localhost:9093
2. Les alertes actives s'affichent en temps réel
3. Prometheus → http://localhost:9090/alerts

---

## Métriques Prometheus exposées

| Métrique | Type | Description |
|---|---|---|
| `eventzilla_requests_total` | Counter | Requêtes totales (par endpoint, méthode, status) |
| `eventzilla_request_duration_seconds` | Histogram | Latence des requêtes |
| `eventzilla_errors_total` | Counter | Erreurs (par endpoint, type) |
| `eventzilla_predictions_total` | Counter | Prédictions (par modèle, label) |
| `eventzilla_model_confidence` | Histogram | Confiance des prédictions |
| `eventzilla_model_accuracy_current` | Gauge | Accuracy courante vs baseline |
| `eventzilla_model_accuracy_baseline` | Gauge | Valeur baseline de référence |
| `eventzilla_accuracy_drop` | Gauge | % drop d'accuracy |
| `eventzilla_drift_score` | Gauge | Score de drift par feature (0-1) |
| `eventzilla_missing_values_total` | Counter | Valeurs manquantes dans les inputs |
| `eventzilla_active_requests` | Gauge | Requêtes en cours |
| `eventzilla_last_request_timestamp` | Gauge | Fraîcheur des données |

---

## Règles d'alertes configurées

| Alerte | Seuil | Sévérité |
|---|---|---|
| `HighLatency` | p95 > 1s | warning |
| `CriticalLatency` | p95 > 3s | critical |
| `HighTraffic` | > 50 req/min | warning |
| `HighErrorRate` | > 10% erreurs | warning |
| `CriticalErrorRate` | > 25% erreurs | critical |
| `APIDown` | Pas de requêtes 2min | critical |
| `ModelAccuracyDrop` | > 5% drop | warning |
| `ModelAccuracyCritical` | > 10% drop | critical |
| `LowModelConfidence` | médiane < 0.55 | warning |
| `DataDriftDetected` | score > 0.4 | warning |
| `HighDataDrift` | score > 0.7 | critical |
| `DataQualityIssue` | missing values > 0.5/s | warning |

---

## Logs générés

Les logs sont dans `./logs/eventzilla.log` :
- `[ERROR]` — Erreurs API et exceptions
- `[DRIFT]` — Détection de drift sur les features
- `[DEGRADATION]` — Chute d'accuracy > seuil
- `[LATENCY]` — Requêtes lentes (> 1s)
- `[DATA QUALITY]` — Features manquantes
- `[SIMULATION]` — Scénarios injectés

---

## Checklist Validation Prof ✅

| Critère | Statut | Détail |
|---|---|---|
| Prometheus monitoring `/metrics` | ✅ | 12+ métriques exposées |
| Scraping toutes les 10s | ✅ | `prometheus.yml` |
| Dashboard Grafana complet | ✅ | 4 sections, auto-chargé |
| Trafic (request evolution) | ✅ | Panel Request Rate + timeseries |
| Performance (latency) | ✅ | p50/p95/p99 histogrammes |
| Stabilité (error rate) | ✅ | 5xx rate + error counters |
| Model health (accuracy vs baseline) | ✅ | Gauges + accuracy drop |
| Data health (missing, freshness) | ✅ | Drift score + missing values |
| Drift & degradation detection | ✅ | `update_drift_scores()` + `update_model_accuracy()` |
| Règles d'alertes | ✅ | 12 règles dans `alerting_rules.yml` |
| Logs erreurs/anomalies | ✅ | `logs/eventzilla.log` |
| Scénario high traffic | ✅ | `simulate_scenarios.py --scenario traffic` |
| Scénario API errors | ✅ | `simulate_scenarios.py --scenario errors` |
| Scénario model drift | ✅ | `simulate_scenarios.py --scenario drift` |
| Baseline comparison | ✅ | `BASELINES` dict + gauges séparées |
| Observabilité metrics+logs | ✅ | Prometheus (what) + logs (why) |