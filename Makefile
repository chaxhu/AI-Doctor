# AI Doctor - common developer tasks.
# Windows users: run these through Git Bash, WSL, or copy the command bodies.

.PHONY: help install install-dev ui serve test cov lint format typecheck check clean

help:  ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the app and its runtime extras.
	pip install -e ".[app]"

install-dev:  ## Install everything needed for development.
	pip install -e ".[app,dev]"

ui:  ## Launch the Gradio web interface.
	ai-doctor ui

serve:  ## Launch the FastAPI service with autoreload.
	uvicorn ai_doctor.api.main:app --reload

test:  ## Run the unit test suite.
	pytest -m "not integration"

cov:  ## Run tests with a coverage report.
	pytest -m "not integration" --cov=ai_doctor --cov-report=term-missing

lint:  ## Check formatting and lint rules.
	ruff check src tests training scripts eval
	ruff format --check src tests training scripts eval

format:  ## Auto-format and auto-fix.
	ruff format src tests training scripts eval
	ruff check --fix src tests training scripts eval

typecheck:  ## Run static type checking.
	mypy

check: lint typecheck test  ## Run every gate (what CI runs).

clean:  ## Remove build and cache artefacts.
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
