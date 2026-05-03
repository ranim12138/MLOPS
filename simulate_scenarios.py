#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EventZilla MLOps — Simulation Scenarios
Simule les 4 scénarios obligatoires pour le monitoring:
  1. High traffic  → latency impact
  2. API errors    → error rate spikes
  3. Model drift   → performance degradation
  4. Reset         → back to baseline

Usage:
  python simulate_scenarios.py --scenario all
  python simulate_scenarios.py --scenario traffic
  python simulate_scenarios.py --scenario errors
  python simulate_scenarios.py --scenario drift
  python simulate_scenarios.py --scenario reset
"""
import requests
import time
import random
import argparse
import threading
import json
from datetime import datetime

API_BASE = "http://localhost:5000"

# ============================================================
# Sample payloads
# ============================================================
NORMAL_CLF_PAYLOAD = {
    "taux_reclamation_hist": 0.15,
    "taux_acceptation_prest": 0.85,
    "taux_annulation_hist": 0.05,
    "nb_reservations_total": 120,
    "qualite_score": 0.72,
    "month": 6,
    "quarter": 2
}

DRIFTED_CLF_PAYLOAD = {
    "taux_reclamation_hist": 0.90,  # extreme drift
    "taux_acceptation_prest": 0.10,
    "taux_annulation_hist": 0.85,
    "nb_reservations_total": 1,
    "qualite_score": 0.05,
    "month": 6,
    "quarter": 2
}

NORMAL_REG_PAYLOAD = {
    "taux_reclamation_hist": 0.2,
    "taux_acceptation_prest": 0.75,
    "taux_annulation_hist": 0.1,
    "nb_reservations_total": 80,
    "qualite_score": 0.65,
    "bookedcount": 15,
    "month": 4,
    "quarter": 2
}

NORMAL_CLUST_PAYLOAD = {
    "rating": 4.2,
    "is_resolue": 1,
    "delai_resolution": 2,
    "is_annulee": 0,
    "is_acceptee": 1,
    "qualite_score": 0.80,
    "taux_acceptation_prest": 0.85
}

FINANCE_PAYLOAD = {"revenue": 50000, "marketing_spend": 10000}

# ============================================================
# Helper
# ============================================================
def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    symbols = {"INFO": "ℹ️", "OK": "✅", "WARN": "⚠️", "ERROR": "❌", "START": "🚀"}
    print(f"[{ts}] {symbols.get(level, '')} {msg}")

def post(endpoint, payload, timeout=5):
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=timeout)
        return r.status_code, r.json()
    except requests.exceptions.ConnectionError:
        return 0, {"error": "Connection refused — is the API running?"}
    except Exception as e:
        return 0, {"error": str(e)}

def check_api():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except:
        return False

# ============================================================
# SCENARIO 1: HIGH TRAFFIC
# ============================================================
def scenario_high_traffic(duration=60, rps=20, workers=5):
    log("=" * 55, "START")
    log("SCENARIO 1: HIGH TRAFFIC", "START")
    log(f"Duration: {duration}s | Target: {rps} req/s | Workers: {workers}", "INFO")
    log("Watch Grafana: Request Rate & P95 Latency panels", "INFO")
    log("=" * 55, "START")

    stop_event = threading.Event()
    stats = {"success": 0, "errors": 0, "total_time": 0}
    lock = threading.Lock()

    endpoints = [
        ("/predict/classification", NORMAL_CLF_PAYLOAD),
        ("/predict/regression", NORMAL_REG_PAYLOAD),
        ("/predict/clustering", NORMAL_CLUST_PAYLOAD),
        ("/audit", FINANCE_PAYLOAD),
    ]

    def worker():
        while not stop_event.is_set():
            endpoint, payload = random.choice(endpoints)
            t0 = time.time()
            status, resp = post(endpoint, payload)
            elapsed = time.time() - t0
            with lock:
                if status == 200:
                    stats["success"] += 1
                else:
                    stats["errors"] += 1
                stats["total_time"] += elapsed
            time.sleep(1.0 / rps * workers)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads: t.start()

    start = time.time()
    while time.time() - start < duration:
        elapsed = time.time() - start
        total = stats["success"] + stats["errors"]
        if total > 0:
            avg_lat = stats["total_time"] / total
            err_rate = stats["errors"] / total * 100
            log(f"  t={elapsed:.0f}s | Requests: {total} | Avg latency: {avg_lat:.3f}s | Errors: {err_rate:.1f}%", "OK")
        time.sleep(5)

    stop_event.set()
    for t in threads: t.join(timeout=2)
    log(f"SCENARIO 1 DONE — {stats['success']} success, {stats['errors']} errors", "OK")
    return stats

# ============================================================
# SCENARIO 2: API ERRORS
# ============================================================
def scenario_api_errors(n_requests=50):
    log("=" * 55, "START")
    log("SCENARIO 2: API ERRORS — Injecting bad requests", "START")
    log("Watch Grafana: Error Rate & Error Count panels", "INFO")
    log("=" * 55, "START")

    bad_payloads = [
        {},                                           # empty payload
        {"taux_reclamation_hist": "not_a_number"},   # wrong type
        {"qualite_score": None},                      # null value
        {"taux_reclamation_hist": float('inf')},      # infinity
    ]

    endpoints = ["/predict/classification", "/predict/regression", "/predict/clustering"]
    errors = 0
    success = 0

    for i in range(n_requests):
        endpoint = random.choice(endpoints)
        payload = random.choice(bad_payloads) if random.random() < 0.6 else NORMAL_CLF_PAYLOAD

        status, resp = post(endpoint, payload)
        if status == 500 or status == 0:
            errors += 1
            log(f"  [{i+1}/{n_requests}] ERROR {status} on {endpoint}: {str(resp.get('error',''))[:50]}", "ERROR")
        else:
            success += 1

        # Mix with normal requests to show contrast on dashboard
        if i % 5 == 0:
            post("/predict/classification", NORMAL_CLF_PAYLOAD)

        time.sleep(0.3)

    log(f"SCENARIO 2 DONE — {success} success, {errors} errors (error rate: {errors/(errors+success)*100:.1f}%)", "WARN")
    return {"success": success, "errors": errors}

# ============================================================
# SCENARIO 3: MODEL DRIFT
# ============================================================
def scenario_model_drift(n_requests=80):
    log("=" * 55, "START")
    log("SCENARIO 3: MODEL DRIFT — Injecting drifted data", "START")
    log("Watch Grafana: Drift Score, Accuracy Drop panels", "INFO")
    log("=" * 55, "START")

    # Phase 1: Inject drift via /simulate/drift endpoint
    log("Phase 1: Injecting data drift via API...", "WARN")
    status, resp = post("/simulate/drift", {"type": "data_drift", "intensity": 0.85})
    log(f"  Drift injection: {resp}", "WARN")
    time.sleep(2)

    # Phase 2: Send drifted payloads
    log("Phase 2: Sending drifted feature payloads...", "WARN")
    for i in range(n_requests):
        # Gradually increase drift
        drift_factor = i / n_requests
        drifted = {
            "taux_reclamation_hist": min(0.95, 0.15 + drift_factor * 0.80),
            "taux_acceptation_prest": max(0.05, 0.85 - drift_factor * 0.80),
            "taux_annulation_hist": min(0.90, 0.05 + drift_factor * 0.85),
            "nb_reservations_total": max(1, int(120 - drift_factor * 115)),
            "qualite_score": max(0.05, 0.72 - drift_factor * 0.67),
            "month": 6,
            "quarter": 2
        }
        status, resp = post("/predict/classification", drifted)
        if i % 10 == 0:
            log(f"  [{i+1}/{n_requests}] drift_factor={drift_factor:.2f} | status={status}", "WARN")
        time.sleep(0.2)

    # Phase 3: Inject accuracy drop
    log("Phase 3: Simulating accuracy degradation...", "ERROR")
    status, resp = post("/simulate/drift", {"type": "accuracy_drop", "intensity": 0.8})
    log(f"  Accuracy drop injection: {resp}", "ERROR")

    log("SCENARIO 3 DONE — Check Grafana drift_score & accuracy_drop panels", "WARN")
    log("  Expected alerts: DataDriftDetected, ModelAccuracyDrop", "WARN")

# ============================================================
# SCENARIO 4: RESET TO BASELINE
# ============================================================
def scenario_reset():
    log("=" * 55, "START")
    log("SCENARIO 4: RESET — Restoring baseline metrics", "START")
    log("=" * 55, "START")

    status, resp = post("/simulate/drift", {"type": "reset"})
    log(f"  Reset: {resp}", "OK")
    time.sleep(2)

    log("Sending normal healthy traffic to restore metrics...", "INFO")
    for i in range(30):
        post("/predict/classification", NORMAL_CLF_PAYLOAD)
        post("/predict/regression", NORMAL_REG_PAYLOAD)
        if i % 5 == 0:
            log(f"  Sent {i+1}/30 healthy requests", "OK")
        time.sleep(0.5)

    log("SCENARIO 4 DONE — Metrics restored to baseline", "OK")

# ============================================================
# ALL SCENARIOS — Demonstration sequence
# ============================================================
def run_all():
    log("EventZilla MLOps — Full Simulation Demo", "START")
    log(f"API: {API_BASE}", "INFO")
    log("Make sure Grafana is open at http://localhost:3000", "INFO")
    log("Dashboard: EventZilla MLOps — Production Monitoring", "INFO")
    print()

    if not check_api():
        log("API not reachable! Start with: docker compose up --build", "ERROR")
        return

    log("API is reachable ✓", "OK")
    print()

    log("STEP 1/4 — Starting HIGH TRAFFIC scenario (30s)...", "START")
    scenario_high_traffic(duration=30, rps=15, workers=4)
    print()
    time.sleep(5)

    log("STEP 2/4 — Starting API ERRORS scenario...", "START")
    scenario_api_errors(n_requests=40)
    print()
    time.sleep(5)

    log("STEP 3/4 — Starting MODEL DRIFT scenario...", "START")
    scenario_model_drift(n_requests=60)
    print()
    time.sleep(10)

    log("STEP 4/4 — RESET to baseline...", "START")
    scenario_reset()
    print()

    log("ALL SCENARIOS COMPLETE", "OK")
    log("Check Grafana dashboards at http://localhost:3000", "OK")
    log("  admin / eventzilla123", "INFO")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EventZilla Monitoring Simulation")
    parser.add_argument("--scenario", choices=["all", "traffic", "errors", "drift", "reset"],
                        default="all", help="Which scenario to run")
    parser.add_argument("--api", default="http://localhost:5000", help="API base URL")
    args = parser.parse_args()
    API_BASE = args.api

    if args.scenario == "all":
        run_all()
    elif args.scenario == "traffic":
        scenario_high_traffic(duration=60, rps=20, workers=5)
    elif args.scenario == "errors":
        scenario_api_errors(n_requests=60)
    elif args.scenario == "drift":
        scenario_model_drift(n_requests=80)
    elif args.scenario == "reset":
        scenario_reset()