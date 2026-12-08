"""Single-product warehouse with a one-day replenishment delay."""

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

    def __post_init__(self) -> None:
        upper_bound = int(np.iinfo(np.int64).max) - 1
        for name in ("initial_stock", "capacity", "max_order", "max_demand", "episode_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= upper_bound:
                raise ValueError(f"{name} must be a whole number between 0 and {upper_bound}.")
            object.__setattr__(self, name, int(value))

        if self.episode_days == 0:
            raise ValueError("episode_days must be positive.")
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
        self.observation_space = spaces.MultiDiscrete(
            [self.config.capacity + 1, self.config.episode_days + 1]
        )
        self._stock = 0
        self._days_remaining = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, StepInfo]:
        """Start a fresh episode and return stock and days remaining."""
        super().reset(seed=seed)
        self._stock = self.config.initial_stock
        self._days_remaining = self.config.episode_days
        return self._observation(), {}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, StepInfo]:
        """Process one day and report what happened before the next decision."""
        if self._days_remaining == 0:
            raise gym.error.ResetNeeded("Call reset() before starting a new episode.")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"Order must be a whole number from 0 to {self.config.max_order}.")

        order = int(action)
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
        # On the final day the order is paid for but is still in transit.
        received = 0 if terminated else min(order, self.config.capacity - ending_stock)
        in_transit = order if terminated else 0
        discarded = order - received - in_transit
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
        return self._observation(), reward, terminated, False, info

    def _observation(self) -> Observation:
        return np.array([self._stock, self._days_remaining], dtype=np.int64)
