.PHONY: install build test lint clean

install:
	uv sync --all-extras || pip install -e ".[dev]"

build:
	uv build || python3 -m compileall src tests

test:
	uv run pytest -q || pytest -q

lint:
	uv run ruff check src tests && uv run mypy src || python3 -m compileall -q src tests

clean:
	rm -rf dist build .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
