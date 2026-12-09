"""Checks shared by the reinforcement learning training scripts."""

from optistock.environments import InventoryConfig, InventoryEnv
from optistock.evaluation.baselines import Policy


def verify_matching_orders(
    original: Policy, reloaded: Policy, config: InventoryConfig, *, seed: int
) -> None:
    """Run the reloaded policy and compare both policies' orders on each day."""
    env = InventoryEnv(config)
    try:
        observation, _ = env.reset(seed=seed)
        for day in range(1, config.episode_days + 1):
            order = reloaded(observation)
            if not env.action_space.contains(order):
                raise RuntimeError(f"The reloaded model returned an invalid order on day {day}: {order}")
            if order != original(observation):
                raise RuntimeError(f"The models disagreed on the order for day {day}.")
            observation, _, terminated, truncated, _ = env.step(order)
            if truncated or terminated != (day == config.episode_days):
                raise RuntimeError(f"The verification episode ended incorrectly on day {day}.")
    finally:
        env.close()
