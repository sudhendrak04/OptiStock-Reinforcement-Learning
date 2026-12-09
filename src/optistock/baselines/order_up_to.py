"""Replenish stock toward a target within the daily order limit."""

from dataclasses import dataclass
from numbers import Integral

from optistock.environments.inventory import Observation

from .inventory_position import inventory_position


@dataclass(frozen=True)
class OrderUpToPolicy:
    """Order the gap between the inventory position and a target.

    Set max_order to the simulator's configured order limit. The inventory
    position includes both on-hand and scheduled stock.
    """

    target_stock: int
    max_order: int

    def __post_init__(self) -> None:
        for name in ("target_stock", "max_order"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative whole number.")

    def __call__(self, observation: Observation) -> int:
        """Return an order using the warehouse observation."""
        position = inventory_position(observation)
        shortfall = max(0, int(self.target_stock) - position)
        return int(min(shortfall, self.max_order))
