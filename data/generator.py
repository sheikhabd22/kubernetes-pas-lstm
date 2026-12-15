"""
Workload Telemetry Generator for CostAware-PAS.
Simulates realistic Prometheus telemetry from Locust microservice load tests:
- Four signals: CPU utilization, Memory usage, Network I/O, Request queue depth
- Interval: Delta = 15 s
- Load profiles (Section IV.A):
  1. Gradual ramp-up / ramp-down (diurnal cycle)
  2. Sudden spikes (flash sales / external triggers)
  3. Step changes (sudden shift in baseline traffic)
  4. Repeated bursts (periodic batch jobs / bursty API callers)
"""

import numpy as np


def generate_bursty_telemetry(
    total_steps: int = 4000,
    dt_seconds: int = 15,
    seed: int = 42,
) -> dict:
    """
    Generates multi-metric time series matching Kubernetes microservice behavior.

    Returns dict containing:
      - 'time_seconds': array of timestamps (15s intervals)
      - 'cpu': CPU utilization (0.0 to 1.0)
      - 'mem': Memory usage fraction (0.0 to 1.0)
      - 'net': Network I/O normalized (0.0 to 1.0)
      - 'queue': Request queue depth (raw integer count of pending requests)
      - 'rps': Request arrival rate (requests/sec)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(total_steps)

    # 1. Base Diurnal traffic curve (gradual ramp)
    diurnal = 0.35 + 0.25 * np.sin(2 * np.pi * t / 800)

    # 2. Step changes (shifts in baseline traffic)
    step_pattern = np.zeros(total_steps)
    step_pattern[1000:1500] += 0.20
    step_pattern[2600:3200] += 0.25

    # 3. Repeated bursts (periodic high-frequency bursts)
    burst_pattern = np.zeros(total_steps)
    for b in range(200, total_steps, 350):
        burst_len = rng.integers(15, 30)
        burst_pattern[b : min(total_steps, b + burst_len)] += rng.uniform(0.25, 0.45)

    # 4. Sudden spikes (narrow spikes lasting 2-5 intervals)
    spike_pattern = np.zeros(total_steps)
    if total_steps > 250:
        num_spikes = min(20, total_steps // 100)
        spike_locs = rng.choice(np.arange(50, total_steps - 50), size=num_spikes, replace=False)
        for loc in spike_locs:
            width = rng.integers(2, 6)
            spike_pattern[loc : min(total_steps, loc + width)] += rng.uniform(0.40, 0.60)

    # Combined load demand profile
    raw_demand = diurnal + step_pattern + burst_pattern + spike_pattern + rng.normal(0, 0.03, total_steps)
    raw_demand = np.clip(raw_demand, 0.05, 1.0)

    # Compute correlated signals:
    # Requests per second (RPS) directly scales with demand
    rps = raw_demand * 120.0 + rng.normal(0, 2.0, total_steps)
    rps = np.clip(rps, 5.0, 150.0)

    # CPU utilization reflects processing load with brief smoothing
    cpu = 0.10 + 0.80 * raw_demand + rng.normal(0, 0.02, total_steps)
    cpu = np.clip(cpu, 0.05, 0.98)

    # Memory utilization builds up and holds with gradual garbage collection
    mem = np.zeros(total_steps)
    curr_mem = 0.25
    for i in range(total_steps):
        target_mem = 0.20 + 0.65 * raw_demand[i]
        curr_mem = 0.96 * curr_mem + 0.04 * target_mem + rng.normal(0, 0.005)
        mem[i] = np.clip(curr_mem, 0.15, 0.95)

    # Network I/O correlates tightly with RPS and transfer payloads
    net = 0.08 + 0.82 * (rps / 120.0) + rng.normal(0, 0.03, total_steps)
    net = np.clip(net, 0.05, 0.98)

    # Request Queue Depth:
    # When load exceeds typical per-pod capacity or during spikes, queue backlog surges nonlinear
    queue = np.zeros(total_steps)
    curr_queue = 0.0
    for i in range(total_steps):
        # Service capacity for baseline replicas
        nominal_capacity = 60.0  # requests per interval
        load_incoming = rps[i] * dt_seconds / 2.0
        backlog = load_incoming - nominal_capacity
        if backlog > 0:
            curr_queue = curr_queue * 0.4 + backlog * 1.5 + rng.poisson(3)
        else:
            curr_queue = max(0.0, curr_queue * 0.3 - 5.0)

        # Spikes directly pump queue
        if spike_pattern[i] > 0.1:
            curr_queue += spike_pattern[i] * 50.0

        queue[i] = np.clip(curr_queue, 0.0, 250.0)

    return {
        "time_seconds": t * dt_seconds,
        "cpu": cpu,
        "mem": mem,
        "net": net,
        "queue": queue,
        "rps": rps,
    }
