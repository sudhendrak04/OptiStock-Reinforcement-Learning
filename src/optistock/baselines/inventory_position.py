"""Read the inventory position shared by traditional ordering rules."""

from optistock.environments.inventory import Observation


def inventory_position(observation: Observation) -> int:
    """Add on-hand and scheduled units. The middle entry counts days, not stock."""
    return int(observation[0]) + sum(int(quantity) for quantity in observation[2:])
