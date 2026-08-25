.PHONY: setup check test lint validate smoke

setup:
	uv sync --python 3.10 --extra dev

validate:
	uv run safety-router validate-data
	uv run safety-router validate-v2

smoke:
	uv run safety-router smoke-defense

test:
	uv run pytest

lint:
	uv run ruff check .

check: lint test validate smoke
