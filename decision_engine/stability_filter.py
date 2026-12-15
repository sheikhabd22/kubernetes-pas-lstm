"""
Stability Controls and Persistence Filter for CostAware-PAS.

Implements Section III.E:
- Scale-up filter: requires r* > r_cur for k = 2 consecutive cycles. Max +3 replicas per cycle.
- Scale-down filter: requires r* < r_cur for k = 10 consecutive cycles. Max -1 replica per cycle.
- Cooldown period: 60 seconds freeze following any scaling change.
- Hard replica clamps: [r_min, r_max] = [1, 10].
- Fallback: Reactive HPA rule if metrics or forecasts are missing.
"""

import math
from typing import Optional


class StabilityFilter:
    def __init__(
        self,
        scale_up_cycles: int = 2,
        scale_down_cycles: int = 10,
        max_scale_up_step: int = 3,
        max_scale_down_step: int = 1,
        cooldown_seconds: float = 60.0,
        cycle_delta_seconds: float = 15.0,
        r_min: int = 1,
        r_max: int = 10,
    ):
        self.scale_up_cycles = scale_up_cycles
        self.scale_down_cycles = scale_down_cycles
        self.max_scale_up_step = max_scale_up_step
        self.max_scale_down_step = max_scale_down_step
        self.cooldown_seconds = cooldown_seconds
        self.cycle_delta_seconds = cycle_delta_seconds
        self.r_min = r_min
        self.r_max = r_max

        # State tracking
        self.consecutive_up_count = 0
        self.consecutive_down_count = 0
        self.cooldown_remaining = 0.0

    def step(
        self,
        current_replicas: int,
        r_star: Optional[int],
        fallback_cpu: Optional[float] = None,
    ) -> int:
        """
        Processes candidate decision r_star through stability rules.
        """
        # Decrease cooldown timer
        if self.cooldown_remaining > 0:
            self.cooldown_remaining = max(0.0, self.cooldown_remaining - self.cycle_delta_seconds)

        # Fallback to reactive HPA if forecast/metrics unavailable
        if r_star is None:
            if fallback_cpu is not None:
                # Standard reactive HPA rule: ceil(r_cur * u_obs / 0.70)
                r_star = math.ceil(current_replicas * (fallback_cpu / 0.70))
            else:
                return current_replicas

        # Clamp candidate within absolute bounds
        r_star = max(self.r_min, min(self.r_max, r_star))

        # Check if in cooldown period
        if self.cooldown_remaining > 0:
            # Hold current count during cooldown
            self.consecutive_up_count = 0
            self.consecutive_down_count = 0
            return current_replicas

        # Scale-Up Logic
        if r_star > current_replicas:
            self.consecutive_up_count += 1
            self.consecutive_down_count = 0

            if self.consecutive_up_count >= self.scale_up_cycles:
                # Apply scale-up limited to max step (+3)
                desired_delta = r_star - current_replicas
                actual_delta = min(desired_delta, self.max_scale_up_step)
                new_replicas = current_replicas + actual_delta
                new_replicas = min(self.r_max, new_replicas)

                # Reset counters and initiate cooldown
                self.consecutive_up_count = 0
                self.cooldown_remaining = self.cooldown_seconds
                return new_replicas

            return current_replicas

        # Scale-Down Logic
        elif r_star < current_replicas:
            self.consecutive_down_count += 1
            self.consecutive_up_count = 0

            if self.consecutive_down_count >= self.scale_down_cycles:
                # Apply scale-down limited to max step (-1)
                desired_delta = current_replicas - r_star
                actual_delta = min(desired_delta, self.max_scale_down_step)
                new_replicas = current_replicas - actual_delta
                new_replicas = max(self.r_min, new_replicas)

                # Reset counters and initiate cooldown
                self.consecutive_down_count = 0
                self.cooldown_remaining = self.cooldown_seconds
                return new_replicas

            return current_replicas

        # Hold Logic (r_star == current_replicas)
        else:
            self.consecutive_up_count = 0
            self.consecutive_down_count = 0
            return current_replicas

