"""
Locust Workload Generator for CostAware-PAS.

Implements the four traffic load profiles described in Section IV.A:
1. Gradual ramp-up / ramp-down (diurnal cycle)
2. Sudden spikes (flash sales / sudden traffic surges)
3. Step changes (shifts in baseline traffic)
4. Repeated bursts (periodic high-frequency load)
"""

import math
from locust import HttpUser, task, between, LoadTestShape


class MicroserviceUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(5)
    def call_work_endpoint(self):
        """Simulates CPU & memory bound request."""
        self.client.get("/work?iterations=15000", name="/work")

    @task(1)
    def call_health(self):
        """Lightweight check."""
        self.client.get("/", name="/health")


class BurstyPaperLoadShape(LoadTestShape):
    """
    Custom Locust load shape replicating Section IV.A load dynamics:
    Total run time: 30 minutes (1800 seconds).
    """

    stages = [
        # Stage 1: Initial Warmup (0 - 180s)
        {"duration": 180, "users": 15, "spawn_rate": 2},

        # Stage 2: Gradual Ramp-Up (180s - 480s)
        {"duration": 480, "users": 65, "spawn_rate": 3},

        # Stage 3: Sudden Spike (Flash Crowd) (480s - 660s)
        {"duration": 660, "users": 150, "spawn_rate": 25},

        # Stage 4: Drop back to baseline (660s - 840s)
        {"duration": 840, "users": 35, "spawn_rate": 10},

        # Stage 5: Step Change Up (840s - 1140s)
        {"duration": 1140, "users": 90, "spawn_rate": 5},

        # Stage 6: Repeated Bursts (1140s - 1500s)
        {"duration": 1500, "users": 130, "spawn_rate": 15},

        # Stage 7: Cool Down (1500s - 1800s)
        {"duration": 1800, "users": 20, "spawn_rate": 5},
    ]

    def tick(self):
        run_time = self.get_run_time()

        for stage in self.stages:
            if run_time < stage["duration"]:
                # Introduce rapid oscillations during the burst stage (1140s - 1500s)
                if 1140 <= run_time < 1500:
                    oscillation = 25 * math.sin(run_time / 15.0)
                    target_users = max(10, int(stage["users"] + oscillation))
                else:
                    target_users = stage["users"]

                tick_data = (target_users, stage["spawn_rate"])
                return tick_data

        return None

