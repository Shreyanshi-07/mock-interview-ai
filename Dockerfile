# ──────────────────────────────────────────────────────────────────────────────
# Stage 1: Builder — install Python dependencies into a clean prefix
# Using slim-bullseye for a minimal attack surface. We do NOT use alpine because
# PyMuPDF and reportlab require C extensions that are painful to compile on musl.
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim-bullseye AS builder

# Prevent Python from writing .pyc files and enable unbuffered stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /install

# Copy only the lockfile first — maximises Docker layer cache reuse and guarantees
# reproducible dependency versions.
COPY requirements.lock .

RUN pip install --upgrade pip \
 && pip install --prefix=/runtime --no-cache-dir -r requirements.lock

# ──────────────────────────────────────────────────────────────────────────────
# Stage 2: Runtime — lean image with only what is needed to run the application
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim-bullseye AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Allow the app to receive DATABASE_URL / GEMINI_API_KEY / USE_MOCK_DATA
    # from the host environment or a Docker secret; no defaults are baked in here.
    DATABASE_URL="sqlite:////app/data/interviews.db" \
    USE_MOCK_DATA="False" \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    # Disable Streamlit's browser-auto-open and telemetry in containers
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

# ── Security: run as a non-root application user ──────────────────────────────
# This restricts what a compromised process can do inside the container.
RUN groupadd --gid 1001 appgroup \
 && useradd --uid 1001 --gid appgroup --no-create-home --shell /bin/false appuser

WORKDIR /app

# Copy the pre-built Python packages from the builder stage
COPY --from=builder /runtime /usr/local

# Copy application source (respects .dockerignore — venv, __pycache__, .env, *.db excluded)
COPY . .

# Create the data directory that SQLite will write to, and set correct ownership.
# This directory will be overridden by a mounted volume at runtime, but we create
# it here so the image works even without a volume (ephemeral/dev use).
RUN mkdir -p /app/data \
 && chown -R appuser:appgroup /app

# Switch to non-root user for all subsequent commands
USER appuser

EXPOSE 8501

# ── Health check ──────────────────────────────────────────────────────────────
# Polls the Streamlit healthz endpoint every 30s.
# Does NOT require GEMINI_API_KEY — the app runs in mock mode without it.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" \
    || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
CMD ["python", "-m", "streamlit", "run", "main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
