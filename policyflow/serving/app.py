"""
FastAPI serving layer for the trained DQN trading policy.

Run locally:
    MODEL_PATH=models/dqn_trading.pt uvicorn serving.app:app --reload --port 8000

Design choices, per Phase 5 of the roadmap:
- Model is loaded once at startup via a lifespan event, not per-request.
- /predict-equivalent endpoint is named /act (RL convention: policy acts,
  it doesn't "predict" a label) and validates input via Pydantic.
- /health and /metrics are separate from /act so k8s liveness/readiness
  probes and Prometheus scraping don't compete with inference traffic.
- Inference is CPU-bound but a single forward pass through a small MLP is
  fast enough (<5ms typically) to run inline in the async handler without
  a thread pool; revisit this if you move to a bigger network.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from agent.dqn import DQNAgent
from serving.schemas import ActRequest, ActResponse, HealthResponse

MODEL_PATH = os.environ.get("MODEL_PATH", "models/dqn_trading.pt")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")

ACTION_NAMES = {0: "hold", 1: "buy", 2: "sell"}

# --- lightweight Prometheus-style metrics (no extra dependency required) ---
_metrics = {
    "requests_total": 0,
    "requests_failed_total": 0,
    "inference_latency_seconds_sum": 0.0,
    "inference_latency_seconds_count": 0,
    "action_hold_total": 0,
    "action_buy_total": 0,
    "action_sell_total": 0,
}

state = {"agent": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.path.exists(MODEL_PATH):
        state["agent"] = DQNAgent.load(MODEL_PATH, device="cpu")
        print(f"Loaded model from {MODEL_PATH}")
    else:
        state["agent"] = None
        print(f"WARNING: no model found at {MODEL_PATH}; /act will 503 until one is loaded")
    yield
    state["agent"] = None


app = FastAPI(title="PolicyFlow Serving", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health():
    agent = state["agent"]
    return HealthResponse(
        status="ok" if agent is not None else "degraded",
        model_loaded=agent is not None,
        model_version=MODEL_VERSION if agent is not None else None,
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    """
    Minimal hand-rolled Prometheus exposition format. For real deployments,
    swap this for `prometheus-fastapi-instrumentator` (Phase 8 of the
    roadmap), which auto-instruments latency histograms and status codes.
    """
    lines = []
    for key, value in _metrics.items():
        metric_name = f"policyflow_{key}"
        lines.append(f"# TYPE {metric_name} counter")
        lines.append(f"{metric_name} {value}")
    return "\n".join(lines) + "\n"


@app.post("/act", response_model=ActResponse)
async def act(request: ActRequest):
    agent = state["agent"]
    if agent is None:
        _metrics["requests_failed_total"] += 1
        raise HTTPException(status_code=503, detail="Model not loaded")

    expected_dim = agent.cfg.obs_dim
    if len(request.features) != expected_dim:
        _metrics["requests_failed_total"] += 1
        raise HTTPException(
            status_code=422,
            detail=f"Expected {expected_dim} features, got {len(request.features)}",
        )

    start = time.perf_counter()
    obs = np.array(request.features, dtype=np.float32)

    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        q_values = agent.q_net(obs_t).squeeze(0)
        action = int(torch.argmax(q_values).item())

    elapsed = time.perf_counter() - start

    _metrics["requests_total"] += 1
    _metrics["inference_latency_seconds_sum"] += elapsed
    _metrics["inference_latency_seconds_count"] += 1
    _metrics[f"action_{ACTION_NAMES[action]}_total"] += 1

    return ActResponse(
        action=action,
        action_name=ACTION_NAMES[action],
        q_values=[float(v) for v in q_values.tolist()],
        model_version=MODEL_VERSION,
    )
