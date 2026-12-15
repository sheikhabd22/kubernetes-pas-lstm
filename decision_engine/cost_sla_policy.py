"""
Cost- and SLA-Aware Decision Engine for CostAware-PAS.

Implements Section III.E of the research paper:
- Target utilization scaling for CPU, Memory, and Network I/O (target 70%)
- M/M/c analytical queueing model for SLA compliance (L_SLA <= 500 ms) (Eq. 9)
- Constrained optimization minimizing pod-hour cost (Eq. 10)
"""

import math
from typing import Dict, Tuple


class CostSLADecisionPolicy:
    def __init__(
        self,
        u_target: float = 0.70,
        l_sla_ms: float = 500.0,
        s_svc_ms: float = 80.0,
        mu_per_pod_rps: float = 30.0,
        r_min: int = 1,
        r_max: int = 10,
    ):
        """
        Parameters:
            u_target: Target utilization for CPU, memory, and network (default 70% = 0.70)
            l_sla_ms: Target SLA p95 latency threshold in milliseconds (500 ms)
            s_svc_ms: Mean pod service time in milliseconds calibrated from load tests (e.g. 80 ms)
            mu_per_pod_rps: Service rate capacity per pod in requests/second
            r_min: Minimum replica bound (1)
            r_max: Maximum replica bound (10)
        """
        self.u_target = u_target
        self.l_sla_ms = l_sla_ms
        self.s_svc_ms = s_svc_ms
        self.mu_per_pod_rps = mu_per_pod_rps
        self.r_min = r_min
        self.r_max = r_max

    def compute_target_replicas(
        self,
        current_replicas: int,
        peak_forecasts: Dict[str, float],
    ) -> Tuple[int, Dict[str, any]]:
        """
        Computes optimal replica count satisfying cost and SLA constraints.

        Parameters:
            current_replicas: Current replica count r_cur
            peak_forecasts: Dict with keys ['cpu', 'mem', 'net', 'queue']
                            containing peak predicted values over forecast horizon H=4

        Returns:
            r_star: Optimal replica count (int)
            info: Breakdown of individual requirements (rcpu, rmem, rnet, rsla, risk_flag)
        """
        u_cpu = max(0.0, peak_forecasts["cpu"])
        u_mem = max(0.0, peak_forecasts["mem"])
        u_net = max(0.0, peak_forecasts["net"])
        q_peak = max(0.0, peak_forecasts["queue"])

        # Utilization-driven replicas: r_m = ceil(r_cur * u_hat_m / u_target)
        r_cpu = math.ceil(current_replicas * (u_cpu / self.u_target))
        r_mem = math.ceil(current_replicas * (u_mem / self.u_target))
        r_net = math.ceil(current_replicas * (u_net / self.u_target))

        # Analytical Queueing SLA constraint (Eq. 9):
        # r_sla = ceil( q_hat / (mu * (L_SLA - s_svc)) )
        # Convert latencies from ms to seconds:
        l_sla_sec = self.l_sla_ms / 1000.0
        s_svc_sec = self.s_svc_ms / 1000.0
        denom = self.mu_per_pod_rps * max(0.01, l_sla_sec - s_svc_sec)
        r_sla = math.ceil(q_peak / denom) if q_peak > 0 else 1

        # Constrained minimization (Eq. 10):
        # Since cost grows linearly in r, the optimal replica count is the smallest integer
        # satisfying max(rcpu, rmem, rnet, rsla) <= r <= rmax
        r_required = max(r_cpu, r_mem, r_net, r_sla, self.r_min)

        sla_risk_flag = False
        if r_required > self.r_max:
            sla_risk_flag = True
            r_star = self.r_max
        else:
            r_star = max(self.r_min, min(r_required, self.r_max))

        breakdown = {
            "r_cpu": r_cpu,
            "r_mem": r_mem,
            "r_net": r_net,
            "r_sla": r_sla,
            "r_required": r_required,
            "sla_risk": sla_risk_flag,
        }

        return r_star, breakdown

