.PHONY: install check test lint format run demo eval

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e '.[dev]'

check: lint test

test:
	.venv/bin/pytest --cov=mosaic --cov-report=term-missing

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

format:
	.venv/bin/ruff check --fix .
	.venv/bin/ruff format .

run:
	.venv/bin/uvicorn mosaic.api.app:create_app --factory --reload

demo:
	.venv/bin/mosaic demo

eval:
	.venv/bin/mosaic eval evals/golden/smoke.jsonl

