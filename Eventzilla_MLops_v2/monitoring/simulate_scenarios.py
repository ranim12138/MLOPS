"""
monitoring/simulate_scenarios.py
EventZilla MLOps  Production incident simulation script.

Usage (run from project root with stack running):
  python monitoring/simulate_scenarios.py --scenario high_traffic
  python monitoring/simulate_scenarios.py --scenario error_spike
  python monitoring/simulate_scenarios.py --scenario drift
  python monitoring/simulate_scenarios.py --scenario all

Each scenario fires requests against the live API and produces visible
changes in Prometheus metrics and the Grafana dashboard.
"""

import argparse
import json
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

API_BASE = "http://localhost:8000"

NORMAL_PAYLOAD = {
    "bookedcount": 15, "capacity": 200, "ticket_price": 80,
    "month": 6, "quarter": 2, "year": 2024, "budget": 8000,
    "avg_provider_rating": 4.2, "avg_resolution_days": 3,
    "service_type_enc": 1, "city_enc": 0, "event_type_enc": 2, "subcategory_enc": 0,
}

# Out-of-distribution payload for drift simulation
DRIFT_PAYLOAD = {
    "bookedcount": 9999, "capacity": 1, "ticket_price": 0.01,
    "month": 12, "quarter": 4, "year": 2099, "budget": 999999,
    "avg_provider_rating": 1.0, "avg_resolution_days": 365,
    "service_type_enc": 4, "city_enc": 4, "event_type_enc": 4, "subcategory_enc": 2,
}

# High-risk payload for classification
HIGH_RISK_PAYLOAD = {
    "bookedcount": 1, "capacity": 500, "ticket_price": 5,
    "month": 1, "quarter": 1, "year": 2020, "budget": 100,
    "avg_provider_rating": 1.0, "avg_resolution_days": 60,
    "service_type_enc": 0, "city_enc": 4, "event_type_enc": 0, "subcategory_enc": 2,
}


def post(endpoint: str, payload: dict, timeout: int = 5) -> tuple[int, dict]:
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(
        f"{API_BASE}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception:
        return 0, {}


def banner(text: str):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


#  Scenario 1: High Traffic 
def scenario_high_traffic(n: int = 200):
    banner(f"SCENARIO 1  HIGH TRAFFIC ({n} concurrent requests)")
    print(" Fires rapid regression predictions. Watch latency rise in Grafana.")
    print("  Expected: p95 latency increases, request rate spikes\n")

    success = errors = 0
    start   = time.time()

    def fire(_):
        status, _ = post("/predict/regression", NORMAL_PAYLOAD)
        return status

    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = [pool.submit(fire, i) for i in range(n)]
        for i, f in enumerate(as_completed(futures), 1):
            s = f.result()
            if s == 200: success += 1
            else:        errors  += 1
            if i % 50 == 0:
                print(f"  [{i}/{n}] success={success} errors={errors} elapsed={time.time()-start:.1f}s")

    elapsed = time.time() - start
    rps     = n / elapsed
    print(f"\n  Done: {success} OK / {errors} ERR | {rps:.1f} req/s | {elapsed:.1f}s total")
    print("   Check Grafana: Request Rate + Latency Percentiles panels")


#  Scenario 2: Error Spike 
def scenario_error_spike(n: int = 50):
    banner(f"SCENARIO 2  ERROR SPIKE ({n} malformed requests)")
    print(" Sends invalid payloads. Watch 4xx/5xx error rate rise in Grafana.")
    print("  Expected: error rate >5%, HighErrorRate alert fires\n")

    errors_422 = errors_500 = success = 0

    bad_payloads = [
        {},                                    # missing all fields
        {"bookedcount": "abc"},                # wrong type
        {"bookedcount": -999, "capacity": -1}, # extreme negatives
        {k: None for k in NORMAL_PAYLOAD},     # all None
    ]

    for i in range(n):
        payload = bad_payloads[i % len(bad_payloads)]
        status, _ = post("/predict/regression", payload, timeout=3)
        if   status == 422: errors_422 += 1
        elif status == 500: errors_500 += 1
        elif status == 200: success    += 1
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{n}] 422={errors_422} 500={errors_500} 200={success}")
        time.sleep(0.05)

    print(f"\n  Done: 422={errors_422} 500={errors_500} 200={success}")
    print("   Check Grafana: API Success Rate + Error Rate panels")
    print("   Check Prometheus: HighErrorRate alert should be pending/firing")


#  Scenario 3: Model Drift 
def scenario_drift(n: int = 100):
    banner(f"SCENARIO 3  MODEL DRIFT ({n} OOD requests)")
    print(" Sends extreme out-of-distribution features.")
    print("  Expected: drift_score spikes, baseline deviation >20%, alert fires\n")

    success = errors = 0

    for i in range(n):
        # Alternate between regression (price drift) and classification (confidence drop)
        if i % 3 == 0:
            status, resp = post("/predict/classification", HIGH_RISK_PAYLOAD)
        else:
            status, resp = post("/predict/regression", DRIFT_PAYLOAD)

        if status == 200: success += 1
        else:             errors  += 1

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{n}] success={success} errors={errors}")
        time.sleep(0.02)

    print(f"\n  Done: {success} OK / {errors} ERR")
    print("   Check Grafana: Drift Score + Baseline Deviation panels")
    print("   Check Prometheus: FeatureDriftDetected / RegressionPriceDrift alerts")
    print("   Check API logs: [DRIFT] and [DEGRADATION] warnings")


#  All scenarios 
def run_all():
    banner("RUNNING ALL 3 SIMULATION SCENARIOS")
    print("Total estimated time: ~60 seconds\n")

    scenario_high_traffic(200)
    print("\nCooling down 10s...")
    time.sleep(10)

    scenario_error_spike(50)
    print("\nCooling down 10s...")
    time.sleep(10)

    scenario_drift(100)

    banner("ALL SCENARIOS COMPLETE")
    print("Open Grafana at http://localhost:3000 to review all panels.")
    print("Open Prometheus at http://localhost:9090/alerts to see alert states.")
    print("Run: docker compose logs api | grep -E 'DRIFT|ANOMALY|DEGRADATION|ALERT|SIM'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EventZilla MLOps simulation scenarios")
    parser.add_argument(
        "--scenario",
        choices=["high_traffic", "error_spike", "drift", "all"],
        default="all",
        help="Which scenario to run (default: all)",
    )
    parser.add_argument("--api", default="http://localhost:8000", help="API base URL")
    args = parser.parse_args()

    API_BASE = args.api

    # Quick connectivity check
    try:
        with urllib.request.urlopen(f"{API_BASE}/health", timeout=3) as r:
            health = json.loads(r.read())
            print(f"[OK] API is online: {health}")
    except Exception as e:
        print(f"[ERROR] Cannot reach API at {API_BASE}: {e}")
        print("   Make sure docker compose is running first.")
        raise SystemExit(1)

    if   args.scenario == "high_traffic": scenario_high_traffic()
    elif args.scenario == "error_spike":  scenario_error_spike()
    elif args.scenario == "drift":        scenario_drift()
    else:                                 run_all()
