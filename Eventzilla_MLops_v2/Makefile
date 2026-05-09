# ══════════════════════════════════════════════════════════════════════════════
#  MLOps Workshop — Makefile (EventZilla Edition)
# ══════════════════════════════════════════════════════════════════════════════

PYTHON      := python
UVICORN     := uvicorn
IMAGE_NAME  := eventzilla-mlops
API_PORT    := 8000
MLFLOW_PORT := 5000

# ── Install ────────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

# ── Training ───────────────────────────────────────────────────────────────────
train:
	$(PYTHON) main.py retrain --objective all

train-regression:
	$(PYTHON) main.py retrain --objective regression

train-clustering:
	$(PYTHON) main.py retrain --objective clustering

# ── Inference (local smoke test) ───────────────────────────────────────────────
predict-regression:
	$(PYTHON) main.py predict-regression --features "15,200,80.0,6,2,2024,8000.0,4.2,3.0,1,0,2,0"

predict-clustering:
	$(PYTHON) main.py predict-clustering --features "15,200,80.0,6,2,2024,8000.0,4.2,3.0,1,0,2,0"

# ── API (local) ────────────────────────────────────────────────────────────────
api:
	$(UVICORN) api:app --host 0.0.0.0 --port $(API_PORT) --reload

# ── MLflow (local) ─────────────────────────────────────────────────────────────
mlflow:
	mlflow server \
		--backend-store-uri sqlite:///mlruns-local/mlflow.db \
		--default-artifact-root ./mlruns-local \
		--host 0.0.0.0 --port $(MLFLOW_PORT)

# ── Docker ─────────────────────────────────────────────────────────────────────
docker-build:
	docker build -t $(IMAGE_NAME):latest .

compose-up:
	docker compose up --build -d

compose-down:
	docker compose down

compose-logs:
	docker compose logs -f api

compose-train:
	docker compose run --rm trainer

# ── Tests ──────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=. --cov-report=term-missing --tb=short

# ── Code quality ───────────────────────────────────────────────────────────────
lint:
	flake8 main.py api.py tests/
	black --check main.py api.py tests/
	isort --check-only main.py api.py tests/

format:
	black main.py api.py tests/
	isort main.py api.py tests/

# ── Cleanup ────────────────────────────────────────────────────────────────────
clean:
	rm -rf models/ artifacts/ mlruns-local/ __pycache__/ .pytest_cache/
	find . -name "*.pyc" -delete

.PHONY: install train train-regression train-clustering predict-regression \
        predict-clustering api mlflow docker-build compose-up compose-down \
        compose-logs compose-train test test-cov lint format clean
