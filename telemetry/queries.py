"""
Shared Prometheus PromQL queries for CostAware-PAS.

Using one shared query module ensures identical metric semantics and units
between offline dataset collection (collect_telemetry.py) and live Kubernetes
controller inference (k8s_controller.py).

All resource utilization signals (cpu, mem, net) are expressed as per-pod
fractions (where 0.70 corresponds to the 70% scaling target), matching:
  r_m = ceil(r_cur * u_hat_m / 0.70)

Queue depth (queue) is total cluster in-flight request count, matching Eq. (9):
  r_sla = ceil(q_hat / (mu * (L_SLA - s_svc)))
"""


def build_prometheus_queries(
    pod_regex: str = "target-service.*",
    container_name: str = "target-service",
    cpu_request_cores: float = 0.25,
    mem_request_bytes: float = 128 * 1024 * 1024,
    net_ref_bytes_per_sec: float = 512 * 1024,
) -> dict:
    return {
        # Per-pod average CPU utilization relative to requested CPU (250m = 0.25 cores)
        "cpu": (
            f'avg(rate(container_cpu_usage_seconds_total{{pod=~"{pod_regex}", '
            f'container="{container_name}"}}[1m])) / {cpu_request_cores}'
        ),
        # Per-pod average memory utilization relative to requested memory (128Mi)
        "mem": (
            f'avg(container_memory_working_set_bytes{{pod=~"{pod_regex}", '
            f'container="{container_name}"}}) / {mem_request_bytes}'
        ),
        # Per-pod average network receive rate relative to nominal 512 KiB/s
        "net": (
            f'avg(sum by (pod) (rate(container_network_receive_bytes_total{{'
            f'pod=~"{pod_regex}", interface!="lo"}}[1m]))) / {net_ref_bytes_per_sec}'
        ),
        # Total active / queued HTTP requests across all target-service pods
        "queue": f'sum(http_requests_in_flight{{pod=~"{pod_regex}"}}) or sum(http_requests_in_flight)',
        # Observed p95 latency in milliseconds for /work endpoint
        "p95_latency_ms": (
            f'histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{{'
            f'pod=~"{pod_regex}", endpoint="/work"}}[1m])) by (le)) * 1000'
        ),
    }

