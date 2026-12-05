.PHONY: run test bench docker docker-test

run:            ## one-command end-to-end run (100k bonds, invariants, benchmarks)
	uv run --locked bondengine run

test:           ## full automated suite (unit, reference parity, invariants, edge, property, e2e)
	uv run --locked pytest

bench:          ## larger stress run, 300k bonds, different seed
	uv run --locked bondengine run --n 300000 --seed 2026 --out output/stress

docker:
	docker build -t yubi-bondengine . && docker run --rm yubi-bondengine

docker-test:
	docker build -t yubi-bondengine . && docker run --rm yubi-bondengine uv run --locked pytest
