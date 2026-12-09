"""Order a fixed quantity when the inventory position falls below a threshold."""

from dataclasses import dataclass
from numbers import Integral

from optistock.environments.inventory import Observation

from .inventory_position import inventory_position


@dataclass(frozen=True)
class FixedQuantityReorderPolicy:
    """Use on-hand and scheduled stock to decide whether to reorder.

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

    def __call__(self, observation: Observation) -> int:
        """Return an order using the warehouse observation."""
        position = inventory_position(observation)
        return int(self.order_quantity) if position < self.reorder_point else 0
