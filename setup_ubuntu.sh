#!/usr/bin/env bash
# ==============================================================================
# CostAware-PAS: Ubuntu Real Cluster Setup Script
# Run this on the Ubuntu side of your dual boot to set up the live experiment.
# ==============================================================================

set -euo pipefail

# Helper to run docker even if current shell hasn't picked up docker group yet
run_docker() {
    if docker info > /dev/null 2>&1; then
        docker "$@"
    else
        sudo docker "$@"
    fi
}

echo "=== [1/6] Checking Prerequisites on Ubuntu ==="
sudo apt-get update -qq
sudo apt-get install -y -qq curl ca-certificates python3-venv python3-pip

if ! command -v docker &> /dev/null; then
    echo "Installing Docker..."
    sudo apt-get install -y -qq docker.io
    sudo usermod -aG docker "$USER" || true
fi

if ! command -v helm &> /dev/null; then
    echo "Installing Helm..."
    curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
fi

echo "=== [2/6] Setting up Local Kubernetes (k3s) ==="
if ! command -v k3s &> /dev/null; then
    echo "Installing k3s (Lightweight Kubernetes for Linux)..."
    curl -sfL https://get.k3s.io | sh -
fi

mkdir -p ~/.kube
sudo cp /etc/rancher/k3s/k3s.yaml ~/.kube/config
sudo chown "$USER:$USER" ~/.kube/config
chmod 600 ~/.kube/config
export KUBECONFIG=~/.kube/config
echo "kubectl client: $(kubectl version --client | head -n 1)"

echo "=== [3/6] Creating Python Virtual Environment ==="
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt

echo "=== [4/6] Building & Deploying Benchmark Target Microservice ==="
run_docker build -t target-service:latest ./target_service
run_docker save target-service:latest | sudo k3s ctr images import -

kubectl apply -f k8s/deployment.yaml
echo "Waiting for target-service pods to report Ready..."
kubectl wait --for=condition=ready pod -l app=target-service --timeout=120s

echo "=== [5/6] Deploying Prometheus Monitoring (15s scrape interval) ==="
kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts || true
helm repo update
helm upgrade --install prometheus prometheus-community/prometheus \
    --namespace monitoring \
    --set server.global.scrape_interval=15s \
    --set server.global.evaluation_interval=15s \
    --set alertmanager.enabled=false \
    --set kube-state-metrics.enabled=false \
    --set prometheus-pushgateway.enabled=false \
    --set server.persistentVolume.enabled=false

echo "Waiting for Prometheus server pod to be Ready..."
kubectl wait --for=condition=ready pod -l app.kubernetes.io/component=server,app.kubernetes.io/instance=prometheus -n monitoring --timeout=180s

echo "=== [6/6] Port Forwarding Prometheus (localhost:9090) ==="
pkill -f "kubectl port-forward -n monitoring svc/prometheus-server" || true
nohup kubectl port-forward -n monitoring svc/prometheus-server 9090:80 > /tmp/prometheus-pf.log 2>&1 &
sleep 2

echo ""
echo "=============================================================================="
echo "Setup Complete! Live Kubernetes testbed is running on Ubuntu."
echo "Target Service URL : http://localhost:30080"
echo "Prometheus URL     : http://localhost:9090"
echo "=============================================================================="
echo "Activate venv before running commands:  source .venv/bin/activate"
echo ""
echo "Step 1 - Collect real training data (run Locust + wait 30m):"
echo "  locust -f locust/locustfile.py --headless -H http://localhost:30080"
echo "  python3 -m telemetry.collect_telemetry --url http://localhost:9090 --duration 30 --output data/real_cluster_telemetry.csv"
echo ""
echo "Step 2 - Train LSTM models on the real Prometheus CSV:"
echo "  python3 -m experiments.run_training --csv data/real_cluster_telemetry.csv"
echo ""
echo "Step 3 - Run live comparative benchmarks (30m each with Locust running):"
echo "  # (A) Native HPA Baseline:"
echo "  kubectl apply -f k8s/hpa-baseline.yaml"
echo "  python3 -m controller.k8s_controller --mode monitor --duration-minutes 30 --log-csv results/live_hpa.csv"
echo "  kubectl delete -f k8s/hpa-baseline.yaml"
echo ""
echo "  # (B) Univariate CPU-only LSTM Baseline:"
echo "  kubectl scale deployment/target-service --replicas=2"
echo "  python3 -m controller.k8s_controller --mode univariate --duration-minutes 30 --log-csv results/live_univariate.csv"
echo ""
echo "  # (C) CostAware-PAS (Full):"
echo "  kubectl scale deployment/target-service --replicas=2"
echo "  python3 -m controller.k8s_controller --mode costaware --duration-minutes 30 --log-csv results/live_costaware.csv"
echo "=============================================================================="
