# PolicyFlow — RL Trading Agent, End-to-End

A DQN trading agent taken all the way from synthetic/streamed data through
training, MLflow tracking, FastAPI serving, Docker, Kubernetes, and
Prometheus/Grafana monitoring — following the 9-phase roadmap this repo was
scaffolded from.

Everything in this repo has been run and passes locally: data generation,
environment, training loop, evaluation, the FastAPI server, and the unit
test suite.

## Why this project

You already have DQN experience (Webots maze navigation), a Kafka streaming
pipeline, Docker/K8s/Prometheus exposure, and an in-progress PySpark crypto
pipeline. This project is designed to plug all four of those into one
system rather than teaching any of them from scratch — the genuinely new
territory here is Phase 5 (FastAPI serving) and Phase 9 (the retrain/promote
loop).

## Architecture

```
Kafka producer (reuse yours) → MinIO bronze → PySpark clean/feature (reuse yours)
    → gold-layer CSV/parquet → TradingEnv (gymnasium) → DQNAgent (torch)
    → MLflow tracking → checkpoint → FastAPI /act → Docker → K8s
    → Prometheus /metrics → Grafana → evaluate.py promotion gate → retrain
```

## Repo layout

```
policyflow/
├── data/
│   └── generate_synthetic_data.py   # stand-in for your Kafka->Spark gold layer
├── env/
│   └── trading_env.py               # gymnasium.Env: state/action/reward
├── agent/
│   └── dqn.py                       # QNetwork, ReplayBuffer, DQNAgent
├── serving/
│   ├── app.py                       # FastAPI: /act, /health, /metrics
│   └── schemas.py                   # Pydantic request/response models
├── train.py                         # training loop + MLflow logging
├── evaluate.py                      # eval + candidate-vs-incumbent promotion gate
├── tests/
│   └── test_env_and_api.py
├── Dockerfile                       # multi-stage, non-root, slim runtime
├── docker-compose.yml               # api + postgres + redis + prometheus + grafana
├── monitoring/prometheus.yml
├── k8s/deployment.yaml              # Deployment + Service + HPA + ConfigMap
└── .github/workflows/ci.yml         # lint, smoke test, unit test, docker build
```

## Quickstart

```bash
pip install -r requirements.txt

# Phase 1-3: generate gold-layer data (swap for your real Spark pipeline output later)
python data/generate_synthetic_data.py --out data/gold_btc_usdt.csv --rows 20000

# Phase 4: train (add --no-mlflow if you don't have an mlflow server running)
python train.py --data data/gold_btc_usdt.csv --episodes 300 --out models/dqn_trading.pt

# Evaluate
python evaluate.py --data data/gold_btc_usdt.csv --model models/dqn_trading.pt --episodes 50

# Phase 5: serve
MODEL_PATH=models/dqn_trading.pt uvicorn serving.app:app --reload --port 8000
curl http://127.0.0.1:8000/health

# Phase 6-8: full local stack (api + postgres + redis + prometheus + grafana)
docker compose up --build
```

## What to watch for while training

RL reward signals for trading are noisier and more delayed than a dense
navigation reward like your maze project used. Two failure modes to watch
in the `train.py` logs (it prints action distribution every 10 episodes
specifically so you can catch these):

- **Degenerate "always hold"**: `pct_hold` near 1.0 and reward stuck near
  zero. Usually means `holding_penalty` is too small relative to
  `transaction_cost`, so the agent never learns trading is worth the fee.
- **Overtrading**: `pct_buy`/`pct_sell` both high, reward consistently
  negative. Usually means `transaction_cost` is too small, so noise looks
  profitable to the Q-function.

## Next steps to make this production-real

1. Replace `data/generate_synthetic_data.py`'s output with your actual
   PySpark gold-layer job output (same column schema).
2. Point `train.py` at a real MLflow tracking server instead of running
   with `--no-mlflow`.
3. Wire the CI workflow's Docker build step to push to a registry and
   deploy `k8s/deployment.yaml` on merge.
4. Build the retrain trigger described in Phase 9: a scheduled job that
   pulls new gold-layer data, runs `train.py`, then runs `evaluate.py
   --compare-to <currently-served model>` and only promotes on a win.
5. Add drift detection (Evidently AI) comparing live `/act` input
   distributions against the training distribution — the `/metrics`
   endpoint already tracks action distribution as an early proxy signal.
