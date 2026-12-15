# CostAware-PAS — Ubuntu Execution Runbook (Agent-Ready)

> **Instructions for the Agent on Ubuntu:**
> Execute this runbook sequentially in the cloned `major_project` directory on Ubuntu. Do **not** skip verification checks, and **do not** fabricate or extrapolate any metrics—record only actual observed values from tool outputs, Prometheus queries, training logs, and `results/*.csv`. Stop and report if any prerequisite (`sudo`, Docker, `k3s`, Helm, or Prometheus scraping) fails and cannot be resolved.

---

## Goal
Run the complete **CostAware-PAS** live Kubernetes experiment on Ubuntu (`k3s` + Docker + Prometheus + Locust) to generate genuine empirical results for the research paper:
1. Forecasting accuracy (**MAE**, **RMSE**) on real Prometheus telemetry (`Univariate LSTM` vs `Multivariate CostAware-PAS`).
2. Live cluster auto-scaling comparison across identical 30-minute bursty Locust replays:
   - **Baseline 1**: Native Kubernetes HPA (`k8s/hpa-baseline.yaml`)
   - **Baseline 2**: Univariate CPU-only LSTM (`--mode univariate`)
   - **Proposed**: Full CostAware-PAS (`--mode costaware`)
3. Real hardware/cluster environment details to fill Section IV.A of the paper.

---

## Phase 0 — Environment & Repository Check

1. Confirm you are in the project root on Ubuntu (inside the Linux filesystem, e.g. `~/major_project`, **not** an NTFS `/mnt/...` or `/media/...` Windows mount):
   ```bash
   pwd
   uname -a
   ls -la
   ```
2. Record hardware and OS metadata for Section IV.A of the paper:
   ```bash
   lscpu | grep -E "Model name|CPU\(s\):"
   free -h
   lsb_release -a
   ```
3. Ensure shell scripts have Unix (`LF`) line endings and execute permissions:
   ```bash
   sed -i 's/\r$//' setup_ubuntu.sh
   chmod +x setup_ubuntu.sh
   ```

---

## Phase 1 — Bootstrap `k3s`, Target Microservice & Prometheus

1. Run the setup script (requires `sudo` for Docker/`k3s` setup):
   ```bash
   ./setup_ubuntu.sh
   ```
2. Activate the Python virtual environment and set `KUBECONFIG`:
   ```bash
   source .venv/bin/activate
   export KUBECONFIG=~/.kube/config
   ```
3. Verify cluster, `metrics-server` (needed by Native HPA), target pods, and NodePort (`30080`):
   ```bash
   kubectl version
   k3s --version
   kubectl get nodes
   kubectl get pods -A
   kubectl top pods
   curl -sf http://localhost:30080/
   ```
   - *Note*: If `kubectl top pods` says metrics are not ready yet, wait 30–60s and retry until `metrics-server` reports CPU/memory for `target-service-*` pods.
   - *Note*: Make sure Native HPA is **not** deployed yet (`kubectl delete -f k8s/hpa-baseline.yaml --ignore-not-found`).

---

## Phase 2 — Verify Prometheus Scraping & Calibrate Service Parameters

1. Verify Prometheus is healthy and reachable on `http://localhost:9090`:
   ```bash
   curl -sf http://localhost:9090/-/ready
   ```
   If unreachable, restart the port-forward:
   ```bash
   pkill -f "kubectl port-forward -n monitoring svc/prometheus-server" || true
   nohup kubectl port-forward -n monitoring svc/prometheus-server 9090:80 > /tmp/prometheus-pf.log 2>&1 &
   sleep 3
   curl -sf http://localhost:9090/-/ready
   ```
2. Send a few test requests to `/work` and verify all 5 PromQL queries in `telemetry/queries.py` return non-empty data:
   ```bash
   for i in $(seq 1 10); do curl -sf "http://localhost:30080/work?iterations=15000"; echo ""; done
   sleep 20
   python3 -c '
   import requests
   from telemetry.queries import build_prometheus_queries
   for k, q in build_prometheus_queries().items():
       r = requests.get("http://localhost:9090/api/v1/query", params={"query": q}, timeout=5).json()
       print(k, "->", r["data"]["result"])
   '
   ```
   - **Check**: `cpu`, `mem`, `net`, `queue`, and `p95_latency_ms` should return valid results (note: `queue` may be `0` when idle, which is normal).
   - **Troubleshooting cAdvisor labels on k3s**: If `cpu` or `mem` returns `[]` even after 30–60s, inspect the raw metric labels in Prometheus (`curl -s "http://localhost:9090/api/v1/query?query=container_cpu_usage_seconds_total" | head -c 1000`) and update `telemetry/queries.py` if `container` or `pod` label names differ on your k3s version.
3. **Calibrate $s_{\text{svc}}$ and $\mu$** (Paper Section III.E):
   - Observe `elapsed_seconds` from the `/work?iterations=15000` JSON responses above (e.g., if `elapsed_seconds` averages `0.08` s, then $s_{\text{svc}} = 80\text{ ms}$ and single-pod service capacity $\mu \approx 1 / s_{\text{svc}}$ adjusted for `250m` CPU request).
   - If the observed single-request service time differs significantly from `80 ms` (e.g., `20 ms` or `200 ms`), update the default `s_svc_ms` and `mu_per_pod_rps` in `CostAwareK8sController.__init__` in `controller/k8s_controller.py`, and document the calibrated values for the paper.

---

## Phase 3 — Collect Real Telemetry & Train LSTM Models

1. Ensure `target-service` is at `2` replicas with **no HPA** attached:
   ```bash
   kubectl delete -f k8s/hpa-baseline.yaml --ignore-not-found
   kubectl scale deployment/target-service --replicas=2
   kubectl wait --for=condition=ready pod -l app=target-service --timeout=90s
   ```
2. Run the 30-minute bursty Locust replay (`BurstyPaperLoadShape`, 1800 seconds):
   ```bash
   locust -f locust/locustfile.py --headless -H http://localhost:30080
   ```
3. **Immediately after Locust finishes**, scrape the 30 minutes of Prometheus metrics into CSV (`15s` step):
   ```bash
   python3 -m telemetry.collect_telemetry \
       --url http://localhost:9090 \
       --duration 30 \
       --step 15 \
       --output data/real_cluster_telemetry.csv
   ```
   - Verify `data/real_cluster_telemetry.csv` has ~120 rows (or run a 60-minute Locust/collection loop if you want ~240+ samples so the 70/15/15 split has larger val/test windows — **recommended**: if 120 samples is too small for `W=20, H=4` in the 15% validation/test split since `0.15 * 120 = 18 < 24`, run two back-to-back 30-min Locust passes or extend `BurstyPaperLoadShape` to 60–90 min so `len(val) >= 35` and `len(test) >= 35`!).
   - **Important Check**: Let $N$ be the number of rows in `data/real_cluster_telemetry.csv`. `TelemetryPreprocessor.prepare_dataset` splits chronologically 70% / 15% / 15%, and `create_sliding_windows` requires at least `W + H = 24` rows in the 15% validation and test splits! That means you need at least $N \ge \lceil 24 / 0.15 \rceil = 160$ rows ($\ge 40$ minutes at `15s` steps; **60 minutes / ~240+ rows is ideal**).
     - To collect 60 minutes easily: run `locust -f locust/locustfile.py --headless -H http://localhost:30080` twice in a row (60 min total), then immediately run `collect_telemetry --duration 60`.
4. Train both the Univariate (CPU-only) and Multivariate CostAware-PAS LSTM models on the real CSV:
   ```bash
   python3 -m experiments.run_training --csv data/real_cluster_telemetry.csv
   ```
   - Verify it creates/updates:
     - `models/multivariate_lstm_weights.pt`
     - `models/univariate_lstm_weights.pt`
     - `models/scaler_params.json`
   - Record the real Test **MAE** and **RMSE** for both models from stdout.
5. Also run the scratch LSTM verification and unit tests on Ubuntu:
   ```bash
   python3 -m models.test_lstm_scratch
   pytest -v
   ```

---

## Phase 4 — Live Cluster Benchmark (3 Runs, 30 Minutes Each)

> **Rule for Fair Comparison:** Before **each** of the 3 runs, verify Prometheus port-forward is alive (`curl -sf http://localhost:9090/-/ready`), reset deployment to `2` replicas, wait for pods Ready, and wait `60s` so Prometheus `[1m]` rate windows settle. Run Locust (`locust -f locust/locustfile.py --headless -H http://localhost:30080`) concurrently with the controller for 30 minutes (`--duration-minutes 30`).

Make sure the `results/` directory exists:
```bash
mkdir -p results
```

### Run A: Baseline 1 — Native Kubernetes HPA
1. Reset replicas and apply Native HPA:
   ```bash
   kubectl scale deployment/target-service --replicas=2
   kubectl apply -f k8s/hpa-baseline.yaml
   kubectl wait --for=condition=ready pod -l app=target-service --timeout=90s
   sleep 60
   ```
2. Start Locust in one terminal (or background) and the passive monitor in parallel:
   ```bash
   locust -f locust/locustfile.py --headless -H http://localhost:30080 > results/locust_hpa.log 2>&1 &
   LOCUST_PID=$!
   python3 -m controller.k8s_controller \
       --mode monitor \
       --prometheus http://localhost:9090 \
       --duration-minutes 30 \
       --log-csv results/live_hpa.csv
   wait $LOCUST_PID || true
   ```
3. Clean up Native HPA before Run B:
   ```bash
   kubectl delete -f k8s/hpa-baseline.yaml
   ```
4. Record the printed summary (`Mean p95 Latency`, `SLA Violation Rate`, `Mean Scaling Latency`, `Cost (Replica-Hrs)`).

### Run B: Baseline 2 — Univariate (CPU-only) LSTM
1. Reset replicas (ensure HPA is deleted):
   ```bash
   kubectl scale deployment/target-service --replicas=2
   kubectl wait --for=condition=ready pod -l app=target-service --timeout=90s
   sleep 60
   ```
2. Run Locust + Univariate LSTM controller concurrently for 30 minutes:
   ```bash
   locust -f locust/locustfile.py --headless -H http://localhost:30080 > results/locust_univariate.log 2>&1 &
   LOCUST_PID=$!
   python3 -m controller.k8s_controller \
       --mode univariate \
       --prometheus http://localhost:9090 \
       --duration-minutes 30 \
       --log-csv results/live_univariate.csv
   wait $LOCUST_PID || true
   ```
3. Record the printed summary.

### Run C: Proposed — Full CostAware-PAS
1. Reset replicas:
   ```bash
   kubectl scale deployment/target-service --replicas=2
   kubectl wait --for=condition=ready pod -l app=target-service --timeout=90s
   sleep 60
   ```
2. Run Locust + CostAware-PAS controller concurrently for 30 minutes:
   ```bash
   locust -f locust/locustfile.py --headless -H http://localhost:30080 > results/locust_costaware.log 2>&1 &
   LOCUST_PID=$!
   python3 -m controller.k8s_controller \
       --mode costaware \
       --prometheus http://localhost:9090 \
       --duration-minutes 30 \
       --log-csv results/live_costaware.csv
   wait $LOCUST_PID || true
   ```
3. Record the printed summary.

---

## Phase 5 — Generate Final Paper Report (`results/PAPER_RESULTS.md`)

After all three runs complete, compute and write `results/PAPER_RESULTS.md` summarizing **only directly observed outputs** from this session:
1. **Cluster & Testbed Specs (for Section IV.A)**: OS, CPU model/cores, RAM, Kubernetes (`k3s`) version, application name (`FastAPI /work microservice`), calibrated $s_{\text{svc}}$ & $\mu$, training sample count and duration.
2. **Table — Forecasting Accuracy (on `data/real_cluster_telemetry.csv`)**: Univariate LSTM vs. CostAware-PAS (MAE, RMSE, % improvement).
3. **Table — Live Kubernetes Scaling Results**: Native HPA vs. Univariate LSTM vs. CostAware-PAS (`Mean p95 Latency (ms)`, `SLA Violation (%)`, `Scaling Latency (s)`, `Cost (Replica-Hours)`), referencing `results/live_hpa.csv`, `results/live_univariate.csv`, and `results/live_costaware.csv`.
4. **Optional Plots**: Generate latency-over-time and replica-count-over-time plots from the three CSVs in `results/` using `matplotlib` for Figures 3 & 4 of the paper.

