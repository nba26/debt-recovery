PYTHON ?= python
export PYTHONPATH := src

.PHONY: help install data train train-fast benchmark drift test lint format typecheck check serve app compose compose-down docker clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install:  ## Install pinned app + dev dependencies and the package (editable)
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps

data:  ## Generate the simulated portfolio (data/dataset_bank_recovery.csv)
	$(PYTHON) -m bank_recovery.data_generation

train:  ## Full training: CV comparison, calibration, reports/metrics.json and figures
	$(PYTHON) -m bank_recovery.train

train-fast:  ## Train the production model only (no CV, no figures)
	$(PYTHON) -m bank_recovery.train --fast

benchmark:  ## Real-data benchmark on the Taiwan credit default dataset (downloads from OpenML)
	$(PYTHON) benchmarks/taiwan_credit.py

drift:  ## PSI drift report on a freshly generated batch vs. the training data
	$(PYTHON) -m bank_recovery.data_generation -n 1000 --seed 2026 -o /tmp/new_batch.csv
	$(PYTHON) -m bank_recovery.monitoring /tmp/new_batch.csv

test:  ## Run the test suite
	$(PYTHON) -m pytest

lint:  ## Ruff lint + format check
	ruff check .
	ruff format --check .

format:  ## Auto-fix lint issues and format
	ruff check --fix .
	ruff format .

typecheck:  ## Mypy on the package
	mypy

check: lint typecheck test  ## Everything CI runs

serve:  ## Run the API on :8000 with auto-reload
	uvicorn bank_recovery.api:app --reload --port 8000

app:  ## Run the Streamlit app on :8501 (uses the API if it is up)
	streamlit run app/Home.py

compose:  ## Build and start API + app with Docker Compose
	docker compose up --build

compose-down:  ## Stop the Compose stack
	docker compose down

docker:  ## Build the API and app images
	docker build --target api -t bank-recovery-api .
	docker build --target app -t bank-recovery-app .

clean:  ## Remove caches and local build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -not -path './venv/*' -exec rm -rf {} +
