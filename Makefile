IMAGE ?= yubi-challenge-mm

.PHONY: run build test bench quick local-test local-run serve clean

run: build ## ONE COMMAND: build image, run test suite + held-out benchmark, write results/
	@mkdir -p results
	docker run --rm -v "$(CURDIR)/results:/app/results" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build ## test suite only, in the container
	docker run --rm $(IMAGE) test

bench: build ## benchmark only, in the container
	@mkdir -p results
	docker run --rm -v "$(CURDIR)/results:/app/results" $(IMAGE) bench

quick: build ## ~10s smoke benchmark
	docker run --rm $(IMAGE) bench --seeds 3 --random 6 --steps 1000

serve: build ## Sentinel as a JSON-lines agent on stdin/stdout
	docker run --rm -i $(IMAGE) serve

local-test: ## without Docker (requires uv)
	uv run --frozen pytest -q

local-run:
	uv run --frozen python -m yubimm bench

clean:
	rm -rf results/*.md results/*.html results/*.json .pytest_cache .hypothesis
