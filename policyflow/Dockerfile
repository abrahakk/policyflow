# --- build stage: install deps into a venv, keep the runtime image slim ---
FROM python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt


# --- runtime stage ---
FROM python:3.11-slim AS runtime

RUN groupadd -r appuser && useradd -r -g appuser appuser

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY agent/ ./agent/
COPY env/ ./env/
COPY serving/ ./serving/
COPY models/ ./models/

ENV MODEL_PATH=/app/models/dqn_trading.pt
ENV MODEL_VERSION=dev

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
