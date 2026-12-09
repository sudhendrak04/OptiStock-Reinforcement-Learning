"""Single-product warehouse with configurable replenishment delays."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

Observation = NDArray[np.int64]
StepInfo = dict[str, int | float]


@dataclass(frozen=True)
class InventoryConfig:
    """Warehouse settings for one simulation."""

    initial_stock: int = 5
    capacity: int = 10
    max_order: int = 8
    max_demand: int = 8
    episode_days: int = 30
    ordering_cost: float = 1.0
    holding_cost: float = 1.0
    shortage_cost: float = 3.0
    lead_time_days: int = 1
    max_lead_time_days: int | None = None

    def __post_init__(self) -> None:
        upper_bound = int(np.iinfo(np.int64).max) - 1
        for name in (
            "initial_stock", "capacity", "max_order", "max_demand", "episode_days", "lead_time_days"
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= upper_bound:
                raise ValueError(f"{name} must be a whole number between 0 and {upper_bound}.")
            object.__setattr__(self, name, int(value))

        if self.episode_days == 0:
            raise ValueError("episode_days must be positive.")
        if self.lead_time_days == 0:
            raise ValueError("lead_time_days must be positive.")
        if self.max_lead_time_days is not None:
            max_delay = self.max_lead_time_days
            if (
                isinstance(max_delay, bool)
                or not isinstance(max_delay, Integral)
                or not self.lead_time_days <= max_delay <= upper_bound
            ):
                raise ValueError("max_lead_time_days must be a whole number at least as large as lead_time_days.")
            max_delay = int(max_delay)
            if self.max_order * (max_delay - self.lead_time_days + 1) > upper_bound:
                raise ValueError("The maximum combined delivery must fit within the observation space.")
            object.__setattr__(self, "max_lead_time_days", max_delay)
        if self.initial_stock > self.capacity:
            raise ValueError("initial_stock must fit within capacity.")

        for name in ("ordering_cost", "holding_cost", "shortage_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= np.finfo(float).max:
                raise ValueError(f"{name} must be a finite, nonnegative number.")
            object.__setattr__(self, name, float(value))

        max_daily_cost = (
            self.ordering_cost * self.max_order
            + self.holding_cost * self.capacity
            + self.shortage_cost * self.max_demand
        )
        if not isfinite(max_daily_cost):
            raise ValueError("The configured cost bounds must yield a finite reward.")


class InventoryEnv(gym.Env[Observation, int]):
    """Choose an order each day before observing demand."""

    def __init__(self, config: InventoryConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else InventoryConfig()
        self.action_space = spaces.Discrete(self.config.max_order + 1)
        self._max_lead_time = self.config.max_lead_time_days or self.config.lead_time_days
        # Orders placed on different days can be due on the same morning.
        possible_arrivals = self._max_lead_time - self.config.lead_time_days + 1
        max_delivery = self.config.max_order * possible_arrivals
        delivery_bounds = [max_delivery + 1] * (self._max_lead_time - 1)
        self._supplier_rng: np.random.Generator | None = None
        self.observation_space = spaces.MultiDiscrete(
            [self.config.capacity + 1, self.config.episode_days + 1, *delivery_bounds]
        )
        self._scheduled_deliveries: deque[int] = deque()
        self._stock = 0
        self._days_remaining = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, StepInfo]:
        """Start a fresh episode and report stock, days left, and pending deliveries."""
        super().reset(seed=seed)
        if self._max_lead_time > self.config.lead_time_days:
            if seed is not None or self._supplier_rng is None:
                demand_seed = self.np_random_seed
                supplier_seed = np.random.SeedSequence(None if demand_seed < 0 else demand_seed).spawn(1)[0]
                self._supplier_rng = np.random.default_rng(supplier_seed)
        self._stock = self.config.initial_stock
        self._days_remaining = self.config.episode_days
        self._clear_delivery_schedule()
        return self._observation(), {}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, StepInfo]:
        """Process one day and report what happened before the next decision."""
        if self._days_remaining == 0:
            raise gym.error.ResetNeeded("Call reset() before starting a new episode.")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"Order must be a whole number from 0 to {self.config.max_order}.")

        order = int(action)
        lead_time = self.config.lead_time_days
        if self._supplier_rng is not None:
            # Draw for every day so policies that skip orders still face matched scenarios.
            lead_time = int(self._supplier_rng.integers(lead_time, self._max_lead_time + 1))
        demand = int(self.np_random.integers(self.config.max_demand + 1))
        sales = min(self._stock, demand)
        ending_stock = self._stock - sales
        unmet_demand = demand - sales

        ordering_cost = self.config.ordering_cost * order
        holding_cost = self.config.holding_cost * ending_stock
        shortage_cost = self.config.shortage_cost * unmet_demand
        reward = -(ordering_cost + holding_cost + shortage_cost)

        self._days_remaining -= 1
        terminated = self._days_remaining == 0
        self._scheduled_deliveries.append(0)
        self._scheduled_deliveries[lead_time - 1] += order
        # Advance to the next opening only if another day remains.
        due = 0 if terminated else self._scheduled_deliveries.popleft()
        in_transit = sum(self._scheduled_deliveries)
        if terminated:
            self._clear_delivery_schedule()
        received = min(due, self.config.capacity - ending_stock)
        discarded = due - received
        self._stock = ending_stock + received

        info = {
            "order": order,
            "demand": demand,
            "sales": sales,
            "unmet_demand": unmet_demand,
            "ending_stock": ending_stock,
            "ordering_cost": ordering_cost,
            "holding_cost": holding_cost,
            "shortage_cost": shortage_cost,
            "received": received,
            "discarded": discarded,
            "in_transit": in_transit,
        }
        if self._supplier_rng is not None:
            info["supplier_delay"] = lead_time
        return self._observation(), reward, terminated, False, info

    def _clear_delivery_schedule(self) -> None:
        self._scheduled_deliveries = deque([0] * (self._max_lead_time - 1))

    def _observation(self) -> Observation:
        return np.array(
            [self._stock, self._days_remaining, *self._scheduled_deliveries], dtype=np.int64
        )
