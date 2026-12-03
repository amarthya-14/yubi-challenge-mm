IMAGE ?= yubi-challenge-mm

.PHONY: run build test bench bench-full quick ui local-ui local-test local-run serve clean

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

bench-full: build ## full held-out benchmark quoted in SUBMISSION.md: arena + solo, 12 seeds, 24 random (~30s on 8 cores)
	@mkdir -p results
	docker run --rm -v "$(CURDIR)/results:/app/results" $(IMAGE) bench --seeds 12 --random 24 --modes arena,solo

quick: build ## ~10s smoke benchmark
	docker run --rm $(IMAGE) bench --seeds 3 --random 6 --steps 1000

ui: build ## live dashboard -> http://localhost:8000
	docker run --rm --init -p 127.0.0.1:8000:8000 $(IMAGE) ui --host 0.0.0.0 --port 8000

local-ui: ## live dashboard without Docker (opens a browser tab)
	uv run --frozen python -m yubimm ui --open

serve: build ## Sentinel as a JSON-lines agent on stdin/stdout
	docker run --rm -i $(IMAGE) serve

local-test: ## without Docker (requires uv)
	uv run --frozen pytest -q

local-run:
	uv run --frozen python -m yubimm bench

clean:
	rm -rf results/*.md results/*.html results/*.json .pytest_cache .hypothesis
