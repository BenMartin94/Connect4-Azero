# Multi-stage build: build frontend with Node, run backend with Python

# ----- Frontend build stage -----
FROM node:20-alpine AS frontend
WORKDIR /app/frontend

# Install deps
COPY frontend/package*.json ./
RUN npm ci || npm install

# Build
COPY frontend/ ./
RUN npm run build

# ----- Backend runtime stage -----
FROM python:3.12-slim AS backend
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

# System deps for SSL (curl no longer needed since uv is installed via pip)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv with pip
RUN pip install --no-cache-dir uv

# Copy project manifests for dependency resolution
COPY pyproject.toml uv.lock ./

# Create project venv and install deps from lockfile
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
RUN uv venv && uv sync --frozen

# Install torch CPU wheels via PyTorch index (separate step as requested)
RUN uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# Copy backend source and model files
COPY backend/ ./backend/

# Copy built frontend from the previous stage where the backend expects it
COPY --from=frontend /app/frontend/dist ./frontend/dist

EXPOSE 8000

# Use uv to run uvicorn within the project venv
CMD ["uv", "run", "--no-sync", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
