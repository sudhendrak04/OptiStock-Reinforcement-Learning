"""Connect Stable-Baselines3 DQN to the OptiStock warehouse."""

from stable_baselines3 import DQN

from optistock.environments import InventoryEnv
from optistock.environments.inventory import Observation


def create_dqn(env: InventoryEnv, *, seed: int) -> DQN:
    """Initialize a CPU model for the warehouse's discrete order quantities."""
    return DQN("MlpPolicy", env, seed=seed, device="cpu")


def greedy_order(model: DQN, observation: Observation) -> int:
    """Return the highest-scoring order for one warehouse observation."""
    action, _ = model.predict(observation, deterministic=True)
    return int(action.item())
