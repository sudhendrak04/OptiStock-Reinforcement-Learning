"""Replenish stock toward a target within the daily order limit."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class OrderUpToPolicy:
    """Order the gap between opening stock and a target.

    Set max_order to the simulator's configured order limit. With the current
    next-morning delivery schedule, opening stock includes all prior orders.
    """

    target_stock: int
    max_order: int

    def __post_init__(self) -> None:
        for name in ("target_stock", "max_order"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative whole number.")

    def __call__(self, observation: NDArray[np.int64]) -> int:
        """Return an order for the observation [available_stock, days_remaining]."""
        available_stock = int(observation[0])
        shortfall = max(0, int(self.target_stock) - available_stock)
        return int(min(shortfall, self.max_order))
