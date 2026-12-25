.PHONY: install install-ml check test integration-test lint typecheck format run demo eval db-setup seed-demo

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e '.[dev,postgres]'

install-ml:
	.venv/bin/python -m pip install -e '.[ml]'

check: lint typecheck test

test:
	.venv/bin/pytest --cov=mosaic --cov-report=term-missing

integration-test:
	.venv/bin/pytest -m integration

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

typecheck:
	.venv/bin/mypy src/mosaic

format:
	.venv/bin/ruff check --fix .
	.venv/bin/ruff format .

run:
	.venv/bin/uvicorn mosaic.api.app:create_app --factory --reload

demo:
	.venv/bin/mosaic demo

eval:
	.venv/bin/mosaic eval evals/golden/smoke.jsonl
	.venv/bin/mosaic eval-claims evals/golden/claims_v1.json

db-setup:
	.venv/bin/mosaic db-setup

seed-demo:
	.venv/bin/mosaic seed-demo
