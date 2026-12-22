# ChromaFlow container image: multi-stage build (frontend assets + Python runtime).
FROM node:22-bookworm-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CHROMAFLOW_DATA_DIR=/data
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY chromaflow ./chromaflow
COPY --from=frontend /app/frontend/dist ./frontend/dist
RUN pip install --no-cache-dir .
VOLUME ["/data"]
EXPOSE 8090
# Non-loopback binding requires CHROMAFLOW_API_TOKEN (set at runtime).
# Pass --host 127.0.0.1 to use only a host reverse proxy / local browser.
ENV CHROMAFLOW_API_TOKEN=""
CMD ["chromaflow", "serve", "--host", "0.0.0.0", "--port", "8090", "--data-dir", "/data"]
