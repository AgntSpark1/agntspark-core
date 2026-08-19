# ── AgntSpark Core Runtime Image ──────────────────────────────────────
# Production container for hosting AI agents managed by AgntSpark Core.
# ─────────────────────────────────────────────────────────────────────

FROM python:3.12-slim AS base

LABEL org.opencontainers.image.title="AgntSpark Core"
LABEL org.opencontainers.image.description="Agent runtime engine for the AgntSpark AI Agent hosting platform"
LABEL org.opencontainers.image.authors="dev@agntspark.com"
LABEL org.opencontainers.image.source="https://github.com/AgntSpark1/agntspark-core"
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AGNTSPARK_DOCKER_SOCKET=unix:///var/run/docker.sock

# ── System dependencies ───────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ──────────────────────────────────────────────
WORKDIR /app

COPY pyproject.toml LICENSE ./
COPY agntspark_core/ ./agntspark_core/

RUN pip install --upgrade pip && \
    pip install -e "." && \
    pip cache purge

# ── Non-root user ─────────────────────────────────────────────────────
RUN useradd -m -u 1000 -s /bin/bash agntspark && \
    chown -R agntspark:agntspark /app
USER agntspark

EXPOSE 8080 9090

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "from agntspark_core import export_metrics; exit(0)" || exit(1)

ENTRYPOINT ["python", "-m", "agntspark_core"]
CMD ["version"]
