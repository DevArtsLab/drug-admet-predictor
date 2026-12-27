.PHONY: install download-data preprocess train check test validate serve

PYTHON = .venv/bin/python
PY_ENV = PYTHONPATH=src

install:
	uv sync --locked

download-data:
	$(PY_ENV) $(PYTHON) scripts/download_data.py --output-dir data/raw

preprocess:
	$(PY_ENV) $(PYTHON) scripts/preprocess_data.py --raw-dir data/raw --output-dir data/processed

train:
	$(PY_ENV) $(PYTHON) scripts/train.py \
		--config configs/model/attentivefp_base.yaml \
		--data-dir data/processed \
		--output-dir outputs/

check:
	$(PY_ENV) .venv/bin/ruff check .
	$(PY_ENV) .venv/bin/mypy src

test:
	$(PY_ENV) .venv/bin/pytest tests/ -v --tb=short

validate: check test

serve:
	$(PY_ENV) .venv/bin/uvicorn admet_predictor.api.main:app --host 0.0.0.0 --port 8000 --reload
