# Production Dockerfile for Hugging Face Docker Spaces (Moon AI FastAPI Backend)
FROM python:3.11-slim

# Fail-closed production runtime defaults & clean container behavior
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=7860 \
    HOME=/home/user \
    MOON_ENV=production

# Minimal OS runtime dependencies for healthchecks & image/video codecs (no build-essential or compilers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged runtime user required by Hugging Face Docker Spaces
RUN useradd -m -u 1000 user && \
    mkdir -p /home/user/app && \
    chown -R user:user /home/user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /home/user/app

# Copy production runtime requirements first for layer caching
COPY --chown=user:user requirements-webapp.txt .

# Install CPU-only PyTorch wheels first, then audited FastAPI runtime dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" && \
    pip install --no-cache-dir -r requirements-webapp.txt

# Copy filtered backend source & public metadata (controlled by .dockerignore)
COPY --chown=user:user . .

# Prepare unprivileged writable runtime directories without world-writable 777 permissions
RUN mkdir -p \
    webapp/static/generated \
    data/documents \
    data/sandbox \
    data/reports \
    datasets/sources \
    outputs \
    models && \
    chmod 755 \
    webapp/static/generated \
    data \
    data/documents \
    data/sandbox \
    data/reports \
    datasets/sources \
    outputs \
    models

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/api/health || exit 1

# Run sovereign FastAPI backend via Uvicorn on Space port 7860
CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
