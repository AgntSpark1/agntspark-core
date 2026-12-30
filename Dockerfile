# ── AgntSpark Agent Runtime Image (agntspark/agent-runtime) ───────────
# Base image for every agent the platform hosts. It serves runtime contract
# v1 (GET /, GET /health, POST /invoke — see agntspark_core/server.py) on $PORT.
# Official templates build FROM this image and add agent.yaml plus their tool
# modules under /template.
# ─────────────────────────────────────────────────────────────────────

FROM python:3.12-slim

LABEL org.opencontainers.image.title="AgntSpark Agent Runtime"
LABEL org.opencontainers.image.description="Runs an AgntSpark agent behind the platform's runtime contract (GET /health, POST /invoke)"
LABEL org.opencontainers.image.authors="dev@agntspark.com"
LABEL org.opencontainers.image.source="https://github.com/AgntSpark1/agntspark-core"
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY agntspark_core/ ./agntspark_core/
RUN pip install ".[llm,server]"

RUN useradd -m -u 1000 -s /bin/bash agntspark
USER agntspark

EXPOSE 8080

# 503 (agent not configured, e.g. no LLM API key) counts as unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8080'), timeout=4)" || exit 1

ENTRYPOINT ["python", "-m", "agntspark_core", "serve"]
