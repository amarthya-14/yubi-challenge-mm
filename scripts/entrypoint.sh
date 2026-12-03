#!/bin/sh
# Container entrypoint.
#   (no args)  invariant + unit test suite, then the held-out benchmark (the evaluation run)
#   test       test suite only
#   <other>    passed to the CLI, e.g. `bench --seeds 30`, `serve`, `replay data/sample_feed.jsonl`
set -e
cd /app
case "${1:-}" in
  "")
    echo "== [1/2] test suite: unit, edge-case, property-based invariants, adversarial =="
    python -m pytest -q -p no:cacheprovider
    echo "== [2/2] held-out benchmark =="
    exec python -m yubimm bench
    ;;
  test)
    shift
    exec python -m pytest -q -p no:cacheprovider "$@"
    ;;
  *)
    exec python -m yubimm "$@"
    ;;
esac
