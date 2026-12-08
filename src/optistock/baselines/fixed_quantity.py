"""Order a fixed quantity when available stock falls below a threshold."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FixedQuantityReorderPolicy:
    """Use the stock entry of the simulator observation to choose an order.

    Set max_order to the simulator's configured order limit.
    """

    reorder_point: int
    order_quantity: int
    max_order: int

    def __post_init__(self) -> None:
        for name in ("reorder_point", "order_quantity", "max_order"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative whole number.")

        if self.order_quantity > self.max_order:
            raise ValueError("order_quantity must fit within max_order.")

    def __call__(self, observation: NDArray[np.int64]) -> int:
        """Return an order for the observation [available_stock, days_remaining]."""
        available_stock = observation[0]
        return int(self.order_quantity) if available_stock < self.reorder_point else 0
