# Reproducible container: Python 3.12 + uv-locked dependency graph (uv.lock pins every
# transitive package with hashes; `--locked` fails the build if the lock is stale).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=python3.12 \
    PYTHONHASHSEED=0

WORKDIR /app

# Dependency layer first (cached unless the lockfile changes).
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-install-project

COPY src ./src
COPY data ./data
COPY tests ./tests
RUN uv sync --locked

# One command, end to end: generate out-of-sample book -> price 100k bonds -> verify invariants -> benchmark.
CMD ["uv", "run", "--locked", "bondengine", "run"]
