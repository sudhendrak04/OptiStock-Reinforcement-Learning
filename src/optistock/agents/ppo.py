"""Connect Stable-Baselines3 PPO to the OptiStock warehouse."""

from stable_baselines3 import PPO

from optistock.environments import InventoryEnv
from optistock.environments.inventory import Observation


def create_ppo(
    env: InventoryEnv, *, seed: int, n_steps: int = 2_048, batch_size: int = 64
) -> PPO:
    """Initialize a CPU model for the warehouse's whole-unit orders."""
    return PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=n_steps, batch_size=batch_size)


def most_likely_order(model: PPO, observation: Observation) -> int:
    """Return the order with the highest probability for one observation."""
    action, _ = model.predict(observation, deterministic=True)
    return int(action.item())
