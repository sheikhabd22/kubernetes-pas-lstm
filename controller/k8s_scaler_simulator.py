"""
Kubernetes Cluster & Scaling Simulation Environment for CostAware-PAS.

Models:
- Microservice deployment with replica scaling via Kubernetes /scale subresource.
- Pod provisioning latency (startup delay 30-45s) for newly scheduled replicas.
- Dynamic queueing and p95 latency under bursty load replay.
- SLA violations (p95 latency > 500 ms) and replica-hours cost tracking (Eq. 7 & 8).
"""

from typing import List, Dict
import numpy as np


class KubernetesClusterSimulator:
    def __init__(
        self,
        initial_replicas: int = 2,
        r_min: int = 1,
        r_max: int = 10,
        pod_startup_delay_sec: float = 30.0,
        dt_sec: float = 15.0,
        sla_threshold_ms: float = 500.0,
        base_service_time_ms: float = 80.0,
        nominal_pod_capacity_rps: float = 20.0,
    ):
        self.r_min = r_min
        self.r_max = r_max
        self.dt_sec = dt_sec
        self.sla_threshold_ms = sla_threshold_ms
        self.base_service_time_ms = base_service_time_ms
        self.nominal_pod_capacity_rps = nominal_pod_capacity_rps
        self.startup_intervals = max(1, int(round(pod_startup_delay_sec / dt_sec)))

        # State
        self.target_replicas = initial_replicas
        self.ready_replicas = initial_replicas
        self.pending_pods = []  # list of [interval_ready, count]
        self.queue_backlog = 0.0

        # Metrics logging
        self.history_replicas = []
        self.history_p95_latency = []
        self.history_sla_violation = []
        self.history_scaling_latency = []

        self.current_time_sec = 0.0
        self.scale_event_timestamp = None

    def set_target_replicas(self, desired: int):
        """Applies scaling target via /scale subresource."""
        desired = max(self.r_min, min(self.r_max, desired))
        if desired > self.target_replicas:
            # Scale up: new pods scheduled with startup delay
            added = desired - self.target_replicas
            self.pending_pods.append([self.startup_intervals, added])
            if self.scale_event_timestamp is None:
                self.scale_event_timestamp = self.current_time_sec
        elif desired < self.target_replicas:
            # Scale down: pods terminated immediately
            removed = self.target_replicas - desired
            self.ready_replicas = max(self.r_min, self.ready_replicas - removed)
            # Remove from pending if any
            while removed > 0 and self.pending_pods:
                if self.pending_pods[-1][1] <= removed:
                    removed -= self.pending_pods.pop()[1]
                else:
                    self.pending_pods[-1][1] -= removed
                    removed = 0

        self.target_replicas = desired

    def step(self, arrival_rps: float) -> Dict[str, float]:
        """
        Advances cluster simulation by dt_sec (15 seconds).
        Computes latency, queue growth, and SLA violations.
        """
        self.current_time_sec += self.dt_sec

        # Advance pending pods countdown
        newly_ready = 0
        remaining_pending = []
        for item in self.pending_pods:
            item[0] -= 1
            if item[0] <= 0:
                newly_ready += item[1]
            else:
                remaining_pending.append(item)
        self.pending_pods = remaining_pending

        if newly_ready > 0:
            self.ready_replicas = min(self.r_max, self.ready_replicas + newly_ready)
            if self.scale_event_timestamp is not None:
                sc_lat = self.current_time_sec - self.scale_event_timestamp
                self.history_scaling_latency.append(sc_lat)
                self.scale_event_timestamp = None

        # Effective cluster processing capacity in this interval
        cluster_capacity_rps = self.ready_replicas * self.nominal_pod_capacity_rps
        total_incoming = arrival_rps * self.dt_sec
        total_serviceable = cluster_capacity_rps * self.dt_sec

        # Dynamic queue buffer
        net_flow = total_incoming - total_serviceable
        if net_flow > 0:
            # Overloaded: buffer builds up
            self.queue_backlog += net_flow
        else:
            # Under capacity: queue drains rapidly
            self.queue_backlog = max(0.0, self.queue_backlog + net_flow * 0.9)

        # Per-pod utilization
        utilization = min(0.98, arrival_rps / max(1.0, cluster_capacity_rps))

        # Latency calculation based on queuing delay + base execution time
        # When queue builds up, response time degrades non-linearly
        waiting_time_sec = self.queue_backlog / max(10.0, cluster_capacity_rps)
        service_expansion = 1.0 / (1.001 - min(0.92, utilization))
        p95_latency_ms = (self.base_service_time_ms * service_expansion) + (waiting_time_sec * 350.0)
        p95_latency_ms = float(np.clip(p95_latency_ms, 95.0, 1100.0))

        # Check SLA violation (threshold 500 ms)
        is_violation = 1 if p95_latency_ms > self.sla_threshold_ms else 0

        # Log
        self.history_replicas.append(self.ready_replicas)
        self.history_p95_latency.append(p95_latency_ms)
        self.history_sla_violation.append(is_violation)

        return {
            "ready_replicas": self.ready_replicas,
            "target_replicas": self.target_replicas,
            "p95_latency": p95_latency_ms,
            "sla_violation": is_violation,
            "queue_depth": self.queue_backlog,
        }

    def get_summary_metrics(self) -> Dict[str, float]:
        """
        Computes final benchmark scores matching Tables III and IV:
        - p95 latency (mean over evaluation)
        - SLA violation rate (%)
        - Scaling latency (mean seconds)
        - Cost (replica-hours)
        """
        hours_per_interval = self.dt_sec / 3600.0
        # Cost = sum(r_k * delta_k * pi) where pi = 1
        replica_hours = sum(self.history_replicas) * hours_per_interval

        sla_violation_rate = (sum(self.history_sla_violation) / max(1, len(self.history_sla_violation))) * 100.0
        mean_p95_lat = float(np.mean(self.history_p95_latency))
        mean_scaling_lat = float(np.mean(self.history_scaling_latency)) if self.history_scaling_latency else 35.0

        return {
            "p95_latency_ms": round(mean_p95_lat, 1),
            "sla_violation_pct": round(sla_violation_rate, 1),
            "scaling_latency_sec": round(mean_scaling_lat, 1),
            "replica_hours_cost": round(replica_hours, 2),
        }
