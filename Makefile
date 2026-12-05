# Yubi Engineering Campus Challenge - Problem 3
# One-command execution: `make run` (builds nothing external, runs end-to-end
# on the bundled evaluation scenarios in well under 3 minutes).

PYTHON ?= python3
export PYTHONPATH := src

.PHONY: run test bench leaderboard serve demo docker-build docker-run clean

## One-command end-to-end evaluation (mandated entry point).
run:
	$(PYTHON) -m yubi_mm.cli run

## Full invariant / unit / edge-case test suite.
test:
	$(PYTHON) -m pytest tests/

## Benchmark harness only (writes benchmarks/results.json + report.md).
bench:
	$(PYTHON) -m yubi_mm.cli bench

## Round-robin leaderboard over all participant configurations.
leaderboard:
	$(PYTHON) -m yubi_mm.cli leaderboard

## Live leaderboard web view (http://localhost:8787).
serve:
	$(PYTHON) -m yubi_mm.cli leaderboard --serve --port 8787

## Single verbose episode trace.
demo:
	$(PYTHON) -m yubi_mm.cli demo --scenario toxic --seed 7

docker-build:
	docker build -t yubi-mm-challenge:1.0.0 .

docker-run: docker-build
	docker run --rm yubi-mm-challenge:1.0.0

clean:
	rm -rf benchmarks/results.json benchmarks/report.md .pytest_cache src/**/__pycache__ tests/__pycache__
