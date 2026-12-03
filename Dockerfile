# Reproducible build: base image pinned by digest, every dependency pinned by version AND hash.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so code edits do not invalidate this layer.
# --require-hashes fails the build if any artefact differs from the lockfile.
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY scripts/entrypoint.sh ./entrypoint.sh

# 8000: live dashboard (`make ui`); the default command does not start it
EXPOSE 8000

ENTRYPOINT ["sh", "/app/entrypoint.sh"]
