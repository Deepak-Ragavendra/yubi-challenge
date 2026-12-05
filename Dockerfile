# Production container definition - Yubi Engineering Campus Challenge (Problem 3)
# Base image pinned to an exact CPython patch release.
FROM python:3.12.3-slim

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LANG=C.UTF-8

WORKDIR /app

# Pinned dependency manifest first for layer caching.
COPY requirements.txt /app/requirements.txt

# The runtime path is pure standard library: no third-party install is required
# for `docker run` to succeed (zero network dependencies beyond the base image).
# Set INSTALL_DEV=1 to add the pinned test tooling for in-container `pytest`.
ARG INSTALL_DEV=0
RUN if [ "$INSTALL_DEV" = "1" ]; then \
        pip install --no-cache-dir -r /app/requirements.txt; \
    fi

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY tests /app/tests
COPY benchmarks /app/benchmarks

# End-to-end evaluation on the bundled sample evaluation data.
CMD ["python", "-m", "yubi_mm.cli", "run"]
