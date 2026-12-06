.PHONY: help install install-dev format lint typecheck test test-fast test-dist cov doctest docs docs-build bench clean

PY ?= python
PKG := src/saeflow

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package
	$(PY) -m pip install -e .

install-dev:  ## Install with dev extras and pre-commit hooks
	$(PY) -m pip install -e ".[dev,docs]"
	pre-commit install

format:  ## Auto-format
	ruff format $(PKG) tests benchmarks examples
	ruff check --fix $(PKG) tests benchmarks examples

lint:  ## Lint without fixing
	ruff format --check $(PKG) tests benchmarks examples
	ruff check $(PKG) tests benchmarks examples

typecheck:  ## Static type check the public package
	pyright

test:  ## Full CPU test suite (includes the 1-minute soak)
	pytest

doctest:  ## Run the examples embedded in docstrings
	pytest --doctest-modules src/saeflow

test-fast:  ## Skip slow / distributed tests
	pytest -m "not slow and not distributed and not gpu"

test-dist:  ## Distributed (gloo, multi-process) tests
	pytest -m distributed

cov:  ## Coverage report
	pytest --cov=saeflow --cov-report=term-missing --cov-report=xml

docs:  ## Serve the documentation locally at http://127.0.0.1:8010
	mkdocs serve --dev-addr 127.0.0.1:8010

docs-build:  ## Build the static documentation into site/
	mkdocs build --strict
	@echo "built site/ — serve it with: python -m http.server -d site 8010"

bench:  ## Run the throughput benchmark suite
	$(PY) -m benchmarks.run --suite smoke

clean:
	rm -rf build dist .pytest_cache .ruff_cache .coverage coverage.xml htmlcov
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
