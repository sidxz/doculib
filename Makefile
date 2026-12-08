# The checks CI runs, in one command. Each target runs wherever the project's Python is.
.PHONY: check lint typecheck imports test openapi

check: lint typecheck imports test

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

imports:
	uv run lint-imports

test:
	uv run pytest -q

# the API's contract, on stdout: make openapi > openapi.json
openapi:
	@uv run python -m doculib.web.openapi
