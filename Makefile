.PHONY: lint test mutants bench check

lint:
	ruff check .
	ruff format --check .

test:
	pytest -q

mutants:
	python scripts/mutants.py

bench:
	python -m surrogate_ga.bench --out results

check: lint test
