COMPOSE ?= docker compose
.PHONY: setup up down run ingest test check

setup:
	uv sync --locked

up:
	$(COMPOSE) -f docker/docker-compose.yml up -d

down:
	$(COMPOSE) -f docker/docker-compose.yml down

run:
	uv run --locked rag-ops run

ingest:
	uv run --locked --extra knowledge rag-ops ingest "$(PATH_TO_DOCUMENT)"

test:
	uv run --locked --extra knowledge pytest

check:
	uv run --locked --extra knowledge ruff check .
	uv run --locked --extra knowledge ruff format --check .
	uv run --locked --extra knowledge mypy
	$(MAKE) test
