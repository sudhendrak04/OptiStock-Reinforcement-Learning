"""Compare stateless ordering rules on matched warehouse scenarios."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from optistock.environments import InventoryConfig, InventoryEnv

Policy = Callable[[NDArray[np.int64]], int]


@dataclass(frozen=True)
class EpisodeResult:
    """Warehouse totals for one policy and demand seed."""

    seed: int
    total_cost: float
    total_demand: int
    unmet_demand: int


def evaluate_baselines(
    policies: Mapping[str, Policy],
    config: InventoryConfig,
    seeds: Iterable[int],
) -> dict[str, list[EpisodeResult]]:
    """Run each named stateless policy on the same ordered list of seeds."""
    scenario_seeds = tuple(seeds)
    if not scenario_seeds:
        raise ValueError("Provide at least one evaluation seed.")

    results = {}
    env = InventoryEnv(config)
    try:
        for name, policy in policies.items():
            results[name] = [_run_episode(env, policy, seed) for seed in scenario_seeds]
    finally:
        env.close()
    return results


def _run_episode(env: InventoryEnv, policy: Policy, seed: int) -> EpisodeResult:
    observation, _ = env.reset(seed=seed)
    total_cost = 0.0
    total_demand = 0
    unmet_demand = 0

    while True:
        observation, reward, terminated, truncated, info = env.step(policy(observation))
        total_cost -= reward
        total_demand += int(info["demand"])
        unmet_demand += int(info["unmet_demand"])

        if terminated or truncated:
            return EpisodeResult(seed, total_cost, total_demand, unmet_demand)
