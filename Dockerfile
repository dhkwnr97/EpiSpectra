# Multi-stage Dockerfile for EpiSpectra MCP server (CPU-only).
#
# Stage 1 (builder): install uv + sync the pinned environment.
# Stage 2 (runtime): copy the venv + source + canonical configs/manifests,
# expose port 8765 for the FastMCP HTTP transport.
#
# Build:
#   docker build -t epispectra:0.5.0 .
#
# Run (mount your epispectra_data so the container sees raw + interim + processed):
#   docker run --rm -p 8765:8765 \
#       -v $(pwd)/epispectra_data:/app/epispectra_data \
#       -e ALPHAGENOME_API_KEY=$ALPHAGENOME_API_KEY \
#       epispectra:0.5.0
#
# CPU-only on purpose — AlphaGenome batch lives outside the container. Per
# docs/v2_05 §6: all scientific-core inference except L2 (AlphaGenome) is CPU.

ARG PYTHON_VERSION=3.11

# ----- builder -----
FROM python:${PYTHON_VERSION}-slim AS builder

ARG UV_VERSION=0.5.5

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_PREFERENCE=managed-only

# uv via the official installer; avoids pip in the image entirely.
ADD https://astral.sh/uv/install.sh /uv-install.sh
RUN sh /uv-install.sh && rm /uv-install.sh
ENV PATH="/root/.local/bin:${PATH}"

# Genomics native deps (pysam / cooler / pyBigWig need libcurl, zlib, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libcurl4-openssl-dev \
        libssl-dev \
        zlib1g-dev \
        libbz2-dev \
        liblzma-dev \
        libffi-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock* ./
# Sync without the package itself (project not yet copied); use --frozen if uv.lock exists.
RUN uv venv /app/.venv && \
    UV_PROJECT_ENVIRONMENT=/app/.venv uv sync --frozen --no-install-project || \
    UV_PROJECT_ENVIRONMENT=/app/.venv uv sync --no-install-project

# Now copy the source and install the package itself.
COPY src ./src
COPY README.md ./
RUN UV_PROJECT_ENVIRONMENT=/app/.venv uv pip install --no-deps -e .

# ----- runtime -----
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    EPISPECTRA_DATA_ROOT=/app/epispectra_data \
    EPISPECTRA_ARTIFACTS_DIR=/app/epispectra_data/artifacts

# Runtime native libs (no -dev variants; smaller image)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libcurl4 \
        zlib1g \
        libbz2-1.0 \
        liblzma5 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY configs /app/configs
COPY README.md /app/

# `epispectra_data` is a volume mount in production; create a stub so the
# image is well-formed even when run without --volume.
RUN mkdir -p /app/epispectra_data/raw /app/epispectra_data/artifacts

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/health', timeout=3)" \
        || exit 1

# Default: HTTP transport on 0.0.0.0:8765
CMD ["python", "-m", "epispectra.shell.mcp_server", "--host", "0.0.0.0", "--port", "8765"]
