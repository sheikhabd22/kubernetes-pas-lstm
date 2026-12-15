"""
Live Kubernetes Custom Scaling Controller & Evaluator for CostAware-PAS.

Connects to a live Kubernetes cluster (k3s, minikube, MicroK8s, or cloud K8s)
and implements the closed-loop control cycle (Figure 2):
1. Prometheus Acquisition (every Delta = 15s)
2. Zero-leakage Min-Max Normalization using saved training scaler stats
3. Multivariate (or Univariate) LSTM Online Inference + Inverse Transform
4. Cost- and SLA-Aware Policy Solver (Eq. 9-10)
5. Persistence Filter & Cooldown
6. Deployment /scale Subresource Patch via Kubernetes API
7. Live SLA Violation, p95 Latency, Scaling Latency, and Replica-Hour Cost Tracking
"""

import csv
import time
import math
import argparse
from pathlib import Path
from typing import Optional, Tuple, Dict
import numpy as np
import requests
import torch

try:
    from kubernetes import client, config
    K8S_AVAILABLE = True
except ImportError:
    K8S_AVAILABLE = False

from models.lstm_pytorch import MultivariateCostAwareLSTM, UnivariateLSTM
from data.preprocessor import TelemetryPreprocessor
from decision_engine.cost_sla_policy import CostSLADecisionPolicy
from decision_engine.stability_filter import StabilityFilter
from telemetry.queries import build_prometheus_queries


class CostAwareK8sController:
    def __init__(
        self,
        deployment_name: str = "target-service",
        namespace: str = "default",
        prometheus_url: str = "http://localhost:9090",
        model_weights_path: str = "models/multivariate_lstm_weights.pt",
        univariate_weights_path: str = "models/univariate_lstm_weights.pt",
        scaler_path: str = "models/scaler_params.json",
        mode: str = "costaware",
        sla_threshold_ms: float = 500.0,
        mu_per_pod_rps: float = 30.0,
        s_svc_ms: float = 80.0,
        in_cluster: bool = False,
        dry_run: bool = False,
        log_csv: Optional[str] = None,
    ):
        if mode not in ("costaware", "univariate", "monitor"):
            raise ValueError(f"Invalid mode '{mode}'. Choose from: costaware, univariate, monitor.")

        self.deployment_name = deployment_name
        self.namespace = namespace
        self.prometheus_url = prometheus_url.rstrip("/")
        self.mode = mode
        self.sla_threshold_ms = sla_threshold_ms
        self.dry_run = dry_run
        self.log_csv = log_csv
        self._dry_run_replicas = 2

        # Shared PromQL definitions matching training telemetry
        self.queries = build_prometheus_queries(pod_regex=f"{deployment_name}.*", container_name=deployment_name)

        # Initialize K8s client
        if not dry_run:
            if not K8S_AVAILABLE:
                raise ImportError("kubernetes package not installed. Run: pip install kubernetes")
            if in_cluster:
                config.load_incluster_config()
            else:
                config.load_kube_config()
            self.apps_v1 = client.AppsV1Api()
        else:
            print("[DRY-RUN MODE] Kubernetes API calls will be simulated.")
            self.apps_v1 = None

        # Load training normalization statistics
        self.preprocessor: Optional[TelemetryPreprocessor] = None
        if Path(scaler_path).exists():
            self.preprocessor = TelemetryPreprocessor.load_scaler(scaler_path)
            print(f"Loaded scaler statistics from {scaler_path}")
        elif mode != "monitor":
            print(
                f"Warning: Scaler file '{scaler_path}' not found. "
                "Run experiments/run_training.py first so live inputs match training scale."
            )

        # Load forecasting model according to mode
        self.model = None
        if mode == "costaware":
            self.model = MultivariateCostAwareLSTM(input_dim=4, seq_len=20, horizon=4)
            self._load_weights(self.model, model_weights_path)
        elif mode == "univariate":
            self.model = UnivariateLSTM(seq_len=20, horizon=4)
            self._load_weights(self.model, univariate_weights_path)

        # Decision Engine & Stability Filter
        self.policy = CostSLADecisionPolicy(
            u_target=0.70,
            l_sla_ms=sla_threshold_ms,
            s_svc_ms=s_svc_ms,
            mu_per_pod_rps=mu_per_pod_rps,
            r_min=1,
            r_max=10,
        )
        self.stability_filter = StabilityFilter(
            scale_up_cycles=2,
            scale_down_cycles=10,
            max_scale_up_step=3,
            max_scale_down_step=1,
            cooldown_seconds=60.0,
            cycle_delta_seconds=15.0,
        )

        # Sliding window buffer: stores last 20 time steps of raw [cpu, mem, net, queue]
        self.history_buffer = []

        # Live evaluation metrics accumulators
        self.records = []
        self._pending_scale_start_ts: Optional[float] = None
        self.scaling_latencies = []

    @staticmethod
    def _load_weights(model: torch.nn.Module, path: str):
        if Path(path).exists():
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            print(f"Loaded trained LSTM weights from {path}")
        else:
            print(f"Warning: Weights file '{path}' not found. Using uninitialized weights.")
        model.eval()

    def get_deployment_replicas(self) -> Tuple[int, int]:
        """Returns (desired_replicas, ready_replicas) from Deployment /scale subresource."""
        if self.dry_run:
            return self._dry_run_replicas, self._dry_run_replicas

        scale = self.apps_v1.read_namespaced_deployment_scale(
            name=self.deployment_name, namespace=self.namespace
        )
        desired = int(scale.spec.replicas or 1)
        ready = int(scale.status.replicas or desired)
        return desired, ready

    def patch_deployment_replicas(self, target_replicas: int):
        if self.dry_run:
            self._dry_run_replicas = target_replicas
            print(f"  [DRY-RUN] Patched {self.deployment_name} to {target_replicas} replicas.")
            return

        body = {"spec": {"replicas": int(target_replicas)}}
        self.apps_v1.patch_namespaced_deployment_scale(
            name=self.deployment_name, namespace=self.namespace, body=body
        )
        print(f"  -> Patched {self.deployment_name} replicas to {target_replicas}")

    def _query_instant(self, promql: str) -> Optional[float]:
        try:
            resp = requests.get(
                f"{self.prometheus_url}/api/v1/query",
                params={"query": promql},
                timeout=5,
            )
            resp.raise_for_status()
            data = resp.json()["data"]["result"]
            if not data:
                return None
            val = float(data[0]["value"][1])
            return None if np.isnan(val) or np.isinf(val) else val
        except Exception:
            return None

    def fetch_live_metrics(self) -> Tuple[Optional[np.ndarray], float]:
        """
        Fetches instantaneous [cpu, mem, net, queue] and observed p95 latency (ms).
        Returns (metrics_array_or_None, p95_latency_ms).
        """
        if self.dry_run:
            rng = np.random.default_rng()
            sample = np.array([
                float(rng.uniform(0.25, 0.75)),
                float(rng.uniform(0.30, 0.65)),
                float(rng.uniform(0.10, 0.50)),
                float(rng.uniform(0.0, 25.0)),
            ], dtype=np.float32)
            return sample, float(rng.uniform(110.0, 420.0))

        cpu = self._query_instant(self.queries["cpu"])
        mem = self._query_instant(self.queries["mem"])
        net = self._query_instant(self.queries["net"])
        queue = self._query_instant(self.queries["queue"])
        p95_ms = self._query_instant(self.queries["p95_latency_ms"])

        # Fallback indicator if core CPU metric is completely unavailable
        if cpu is None and mem is None and net is None:
            return None, float(p95_ms or 0.0)

        vec = np.array([
            float(cpu or 0.0),
            float(mem or 0.0),
            float(net or 0.0),
            float(queue or 0.0),
        ], dtype=np.float32)
        return vec, float(p95_ms or 0.0)

    def _predict_denormalized(self, window: np.ndarray) -> Dict[str, float]:
        """
        Normalizes window using saved training scaler, runs inference,
        and maps predictions back to physical scale.
        """
        if self.preprocessor is not None and self.preprocessor.is_fitted:
            norm_window = self.preprocessor.transform(window)
        else:
            norm_window = window

        if self.mode == "univariate":
            x_in = torch.tensor(norm_window[np.newaxis, :, :1], dtype=torch.float32)
            with torch.no_grad():
                pred_norm = self.model(x_in).squeeze(0).numpy()  # (4, 1)
            if self.preprocessor is not None and self.preprocessor.is_fitted:
                c_min, c_max = self.preprocessor.min_vals[0], self.preprocessor.max_vals[0]
                pred_cpu = pred_norm[:, 0] * (c_max - c_min) + c_min
            else:
                pred_cpu = pred_norm[:, 0]
            return {"cpu": float(np.max(pred_cpu)), "mem": 0.0, "net": 0.0, "queue": 0.0}

        x_in = torch.tensor(norm_window[np.newaxis, :, :], dtype=torch.float32)
        with torch.no_grad():
            pred_norm = self.model(x_in).squeeze(0).numpy()  # (4, 4)

        if self.preprocessor is not None and self.preprocessor.is_fitted:
            forecasts = self.preprocessor.inverse_transform(pred_norm)
        else:
            forecasts = pred_norm

        return {
            "cpu": max(0.0, float(np.max(forecasts[:, 0]))),
            "mem": max(0.0, float(np.max(forecasts[:, 1]))),
            "net": max(0.0, float(np.max(forecasts[:, 2]))),
            "queue": max(0.0, float(np.max(forecasts[:, 3]))),
        }

    def _update_scaling_latency_tracker(self, desired_replicas: int, ready_replicas: int, now_ts: float):
        if desired_replicas > ready_replicas:
            if self._pending_scale_start_ts is None:
                self._pending_scale_start_ts = now_ts
        elif self._pending_scale_start_ts is not None and ready_replicas >= desired_replicas:
            self.scaling_latencies.append(now_ts - self._pending_scale_start_ts)
            self._pending_scale_start_ts = None

    def run_step(self, interval_seconds: float = 15.0) -> Dict[str, float]:
        now_ts = time.time()
        desired_replicas, ready_replicas = self.get_deployment_replicas()
        current_metrics, p95_ms = self.fetch_live_metrics()
        self._update_scaling_latency_tracker(desired_replicas, ready_replicas, now_ts)

        r_star = desired_replicas
        target_replicas = desired_replicas
        peak_forecasts = {"cpu": 0.0, "mem": 0.0, "net": 0.0, "queue": 0.0}

        if current_metrics is not None:
            self.history_buffer.append(current_metrics)
            if len(self.history_buffer) > 20:
                self.history_buffer.pop(0)

        if self.mode == "monitor":
            print(
                f"[{time.strftime('%X')}] [MONITOR/HPA] Ready={ready_replicas}/{desired_replicas} "
                f"| p95={p95_ms:.1f}ms | CPU={current_metrics[0] if current_metrics is not None else 0:.2f} "
                f"| Q={current_metrics[3] if current_metrics is not None else 0:.1f}"
            )
        elif current_metrics is None:
            print(f"[{time.strftime('%X')}] Metrics unavailable; holding {desired_replicas} replicas.")
        elif len(self.history_buffer) < 20:
            print(f"[{time.strftime('%X')}] Warming up history buffer ({len(self.history_buffer)}/20 steps)...")
        else:
            window = np.array(self.history_buffer, dtype=np.float64)
            peak_forecasts = self._predict_denormalized(window)

            if self.mode == "univariate":
                target_replicas = max(
                    1,
                    min(10, math.ceil(desired_replicas * (peak_forecasts["cpu"] / 0.70))),
                )
                r_star = target_replicas
                print(
                    f"[{time.strftime('%X')}] [UNIVARIATE] Cur={desired_replicas} (Ready={ready_replicas}) "
                    f"| PredCPU={peak_forecasts['cpu']:.2f} | Target={target_replicas} | p95={p95_ms:.1f}ms"
                )
            else:
                r_star, breakdown = self.policy.compute_target_replicas(desired_replicas, peak_forecasts)
                target_replicas = self.stability_filter.step(
                    desired_replicas, r_star, fallback_cpu=float(current_metrics[0])
                )
                print(
                    f"[{time.strftime('%X')}] [COSTAWARE] Cur={desired_replicas} (Ready={ready_replicas}) "
                    f"| Pred(CPU={peak_forecasts['cpu']:.2f}, Q={peak_forecasts['queue']:.1f}) "
                    f"| r*={r_star} (rcpu={breakdown['r_cpu']}, rsla={breakdown['r_sla']}) "
                    f"| Filtered={target_replicas} | p95={p95_ms:.1f}ms"
                )

            if target_replicas != desired_replicas:
                self.patch_deployment_replicas(target_replicas)
                if target_replicas > ready_replicas and self._pending_scale_start_ts is None:
                    self._pending_scale_start_ts = now_ts

        sla_violation = 1 if p95_ms > self.sla_threshold_ms else 0
        record = {
            "timestamp": now_ts,
            "mode": self.mode,
            "ready_replicas": ready_replicas,
            "desired_replicas": target_replicas if self.mode != "monitor" else desired_replicas,
            "cpu": float(current_metrics[0]) if current_metrics is not None else 0.0,
            "mem": float(current_metrics[1]) if current_metrics is not None else 0.0,
            "net": float(current_metrics[2]) if current_metrics is not None else 0.0,
            "queue": float(current_metrics[3]) if current_metrics is not None else 0.0,
            "p95_latency_ms": p95_ms,
            "sla_violation": sla_violation,
            "r_star": r_star,
        }
        self.records.append(record)
        return record

    def save_and_print_summary(self, interval_seconds: float = 15.0):
        if not self.records:
            print("No control cycles recorded.")
            return

        if self.log_csv:
            out_path = Path(self.log_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.records[0].keys()))
                writer.writeheader()
                writer.writerows(self.records)
            print(f"\nSaved live run trace ({len(self.records)} intervals) -> {out_path}")

        hours_per_step = interval_seconds / 3600.0
        replica_hours = sum(r["ready_replicas"] for r in self.records) * hours_per_step
        sla_viol_pct = (sum(r["sla_violation"] for r in self.records) / len(self.records)) * 100.0
        mean_p95 = float(np.mean([r["p95_latency_ms"] for r in self.records]))
        mean_scale_lat = float(np.mean(self.scaling_latencies)) if self.scaling_latencies else 0.0

        print("\n" + "=" * 68)
        print(f"LIVE CLUSTER EVALUATION SUMMARY ({self.mode.upper()})")
        print("=" * 68)
        print(f"  Intervals observed : {len(self.records)} ({len(self.records) * interval_seconds / 60.0:.1f} min)")
        print(f"  Mean p95 Latency   : {mean_p95:.1f} ms (SLA <= {self.sla_threshold_ms:.0f} ms)")
        print(f"  SLA Violation Rate : {sla_viol_pct:.2f}%")
        print(f"  Mean Scaling Lat.  : {mean_scale_lat:.1f} s ({len(self.scaling_latencies)} scale-up events)")
        print(f"  Cost (Replica-Hrs) : {replica_hours:.3f}")
        print("=" * 68)

    def run_control_loop(
        self,
        interval_seconds: float = 15.0,
        duration_minutes: Optional[float] = None,
        max_steps: Optional[int] = None,
    ):
        print(
            f"Starting CostAware-PAS [{self.mode.upper()}] loop for deployment "
            f"'{self.deployment_name}' (interval={interval_seconds}s)..."
        )
        if duration_minutes is not None:
            max_steps = int((duration_minutes * 60.0) / interval_seconds)
            print(f"Configured to run for {duration_minutes} min ({max_steps} intervals).")

        step_idx = 0
        try:
            while max_steps is None or step_idx < max_steps:
                cycle_start = time.time()
                try:
                    self.run_step(interval_seconds=interval_seconds)
                except Exception as e:
                    print(f"Error in control cycle: {e}")
                step_idx += 1
                if max_steps is not None and step_idx >= max_steps:
                    break
                elapsed = time.time() - cycle_start
                time.sleep(max(0.0, interval_seconds - elapsed))
        except KeyboardInterrupt:
            print("\nStopping control loop...")
        finally:
            self.save_and_print_summary(interval_seconds=interval_seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CostAware-PAS Live K8s Controller & Evaluator")
    parser.add_argument("--deployment", default="target-service")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--prometheus", default="http://localhost:9090")
    parser.add_argument("--model", default="models/multivariate_lstm_weights.pt")
    parser.add_argument("--univariate-model", default="models/univariate_lstm_weights.pt")
    parser.add_argument("--scaler", default="models/scaler_params.json")
    parser.add_argument("--mode", choices=["costaware", "univariate", "monitor"], default="costaware")
    parser.add_argument("--interval", type=float, default=15.0, help="Control interval in seconds")
    parser.add_argument("--duration-minutes", type=float, default=None, help="Optional duration before stopping")
    parser.add_argument("--log-csv", default=None, help="Optional CSV path to save live evaluation trace")
    parser.add_argument("--in-cluster", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Simulate without real K8s API calls")
    args = parser.parse_args()

    controller = CostAwareK8sController(
        deployment_name=args.deployment,
        namespace=args.namespace,
        prometheus_url=args.prometheus,
        model_weights_path=args.model,
        univariate_weights_path=args.univariate_model,
        scaler_path=args.scaler,
        mode=args.mode,
        in_cluster=args.in_cluster,
        dry_run=args.dry_run,
        log_csv=args.log_csv,
    )
    controller.run_control_loop(
        interval_seconds=args.interval,
        duration_minutes=args.duration_minutes,
    )
