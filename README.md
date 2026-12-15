# CostAware-PAS: Multivariate LSTM-Based Predictive Auto-Scaling for Kubernetes

Implementation and live Kubernetes evaluation of the research paper:  
**"Multivariate LSTM-Based Predictive Auto-Scaling for Kubernetes (CostAware-PAS): A Cost- and SLA-Aware Approach"**  
*Shaik Abdullah, Sirangi Aryan, Dr. B. Ramana Reddy (Department of CSE, Chaitanya Bharathi Institute of Technology, Hyderabad, India)*

---

## 1. Overview & Problem Formulation

Standard Kubernetes **Horizontal Pod Autoscaler (HPA)** is reactive: it monitors average utilization (typically CPU) and scales only after utilization crosses a fixed threshold (e.g., 70%):
$$r_{\text{target}} = \left\lceil r_{\text{cur}} \times \frac{u_{\text{obs}}}{u_{\text{target}}} \right\rceil$$

### CostAware-PAS Architecture
- **Multivariate LSTM Forecaster**: Jointly models 4 signals $\mathbf{x}_t = [c_t, m_t, n_t, q_t]^T$ (per-pod CPU utilization, per-pod Memory utilization, per-pod Network I/O, and Request Queue Depth) over sliding window $W=20$ intervals ($5\text{ min}$ at $\Delta=15\text{ s}$) to predict $H=4$ future intervals ($1\text{ min}$).
  - Pure NumPy from-scratch implementation ([models/lstm_from_scratch.py](models/lstm_from_scratch.py)) implementing Equations (1)–(6).
  - PyTorch training implementation ([models/lstm_pytorch.py](models/lstm_pytorch.py)): LSTM(64) $\to$ Dropout(0.2) $\to$ LSTM(32) $\to$ Dense($H \times 4 = 16$).
- **Cost- and SLA-Aware Decision Engine** ([decision_engine/cost_sla_policy.py](decision_engine/cost_sla_policy.py)):
  - Utilization constraints for CPU, Memory, and Network ($u_{\text{target}} = 0.70$).
  - M/M/c queueing SLA constraint:
    $$r_{\text{sla}} = \left\lceil \frac{\hat{q}}{\mu (L_{\text{SLA}} - s_{\text{svc}})} \right\rceil, \quad L_{\text{SLA}} = 500\text{ ms}$$
  - Minimum pod-hour cost selection:
    $$r^* = \text{clip}\left(\max(r_{\text{cpu}}, r_{\text{mem}}, r_{\text{net}}, r_{\text{sla}}),\, r_{\min}=1,\, r_{\max}=10\right)$$
- **Stability Filter** ([decision_engine/stability_filter.py](decision_engine/stability_filter.py)):
  - Scale-up requires $k=2$ consecutive cycles (capped at $+3$ pods/action).
  - Scale-down requires $k=10$ consecutive cycles (capped at $-1$ pod/action).
  - $60\text{ s}$ cooldown after every scaling action.
- **Live Kubernetes Controller & Target Stack**:
  - FastAPI benchmark microservice exposing `/work` and Prometheus `/metrics` ([target_service/app.py](target_service/app.py)).
  - Bursty Locust load profile with ramp, sudden spike, step change, and repeated bursts ([locust/locustfile.py](locust/locustfile.py)).
  - Live Kubernetes `/scale` subresource controller & SLA/cost evaluator ([controller/k8s_controller.py](controller/k8s_controller.py)).

---

## 2. Repository Structure

```
major_project/
├── README.md
├── requirements.txt
├── setup_ubuntu.sh                    <- One-command Ubuntu k3s + Docker + Prometheus setup
├── data/
│   ├── generator.py                   <- Offline synthetic bursty telemetry generator
│   └── preprocessor.py                <- Zero-leakage MinMax scaler, CSV loader, windowing (W=20, H=4)
├── models/
│   ├── lstm_from_scratch.py           <- Pure NumPy LSTM cell & 2-layer network (Eq. 1-6)
│   ├── test_lstm_scratch.py           <- Scratch LSTM verification script
│   ├── lstm_pytorch.py                <- PyTorch Multivariate & Univariate LSTM models
│   └── trainer.py                     <- MSE, Adam (lr=0.001), Early Stopping (patience=10)
├── decision_engine/
│   ├── cost_sla_policy.py             <- Cost & Queueing SLA replica solver (Eq. 9-10)
│   └── stability_filter.py            <- Persistence filter (2 up / 10 down) & 60s cooldown
├── controller/
│   ├── k8s_controller.py              <- Live K8s /scale controller & real-time evaluator
│   └── k8s_scaler_simulator.py        <- Offline closed-loop cluster simulator
├── target_service/
│   ├── app.py                         <- FastAPI microservice with /work and Prometheus /metrics
│   ├── Dockerfile
│   └── requirements.txt
├── k8s/
│   ├── deployment.yaml                <- Target Deployment + NodePort Service (:30080)
│   └── hpa-baseline.yaml              <- Native Kubernetes HPA (used only during HPA baseline run)
├── locust/
│   └── locustfile.py                  <- 30-min bursty traffic replay (ramp, spike, step, bursts)
├── telemetry/
│   ├── queries.py                     <- Shared PromQL definitions (CPU, Mem, Net, Queue, p95)
│   └── collect_telemetry.py           <- Prometheus query_range exporter to CSV
├── experiments/
│   ├── run_training.py                <- Train & evaluate LSTM (--csv for real data)
│   └── run_comparison.py              <- Offline simulation benchmark & ablation study
└── tests/
    └── test_pipeline.py               <- Unit & integration tests
```

---

## 3. Running Offline Verification (Windows or Ubuntu)

```bash
# 1. Verify the from-scratch NumPy LSTM
python -m models.test_lstm_scratch

# 2. Run offline training & simulation benchmark
python -m experiments.run_training
python -m experiments.run_comparison

# 3. Run unit & integration test suite
pytest -v
```

---

## 4. Running the Real Kubernetes Experiment on Ubuntu (Dual Boot)

> **Agent-Ready Runbook:** See [UBUNTU_AGENT_RUNBOOK.md](UBUNTU_AGENT_RUNBOOK.md) for the complete, step-by-step checklist (with verification checks, calibration, and troubleshooting) that you can hand directly to an agent on Ubuntu.

### Step A: Sync Project to Ubuntu
Push this repository to GitHub from Windows, boot into **Ubuntu**, and clone it:
```bash
git clone <your-github-repo-url> major_project
cd major_project
```

### Step B: Set Up `k3s`, Target Service & Prometheus
```bash
chmod +x setup_ubuntu.sh
./setup_ubuntu.sh
source .venv/bin/activate
```
This installs `k3s`, builds and imports `target-service:latest`, deploys it on `http://localhost:30080`, deploys Prometheus with a `15s` scrape interval, and port-forwards Prometheus to `http://localhost:9090`.

### Step C: Collect Real Cluster Telemetry & Train LSTM
Run two consecutive 30-minute bursty Locust replays (60 minutes total so the 15% validation/test splits exceed $W+H=24$ samples):
```bash
locust -f locust/locustfile.py --headless -H http://localhost:30080
locust -f locust/locustfile.py --headless -H http://localhost:30080
```
Once complete, export the 60 minutes of real Prometheus metrics and train both LSTM models:
```bash
python3 -m telemetry.collect_telemetry --url http://localhost:9090 --duration 60 --output data/real_cluster_telemetry.csv
python3 -m experiments.run_training --csv data/real_cluster_telemetry.csv
```
This saves:
- `models/multivariate_lstm_weights.pt`
- `models/univariate_lstm_weights.pt`
- `models/scaler_params.json`

### Step D: Benchmark All 3 Scalers Live on Kubernetes
Run each experiment for 30 minutes alongside `locust -f locust/locustfile.py --headless -H http://localhost:30080`:

1. **Baseline 1 — Native Kubernetes HPA**:
   ```bash
   kubectl apply -f k8s/hpa-baseline.yaml
   python3 -m controller.k8s_controller --mode monitor --duration-minutes 30 --log-csv results/live_hpa.csv
   kubectl delete -f k8s/hpa-baseline.yaml
   ```

2. **Baseline 2 — Univariate (CPU-only) LSTM**:
   ```bash
   kubectl scale deployment/target-service --replicas=2
   python3 -m controller.k8s_controller --mode univariate --duration-minutes 30 --log-csv results/live_univariate.csv
   ```

3. **Proposed — CostAware-PAS (Full)**:
   ```bash
   kubectl scale deployment/target-service --replicas=2
   python3 -m controller.k8s_controller --mode costaware --duration-minutes 30 --log-csv results/live_costaware.csv
   ```

Each run automatically logs every 15s interval and prints the real observed **Mean p95 Latency (ms)**, **SLA Violation Rate (%)**, **Mean Scaling Latency (s)**, and **Cost (Replica-Hours)**.
