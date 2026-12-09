"""Check the untrained PPO model's warehouse interface."""

import pytest

from optistock.environments import InventoryConfig, InventoryEnv

pytest.importorskip("stable_baselines3")

import torch

from optistock.agents.ppo import create_ppo, most_likely_order


def test_ppo_assigns_probabilities_and_returns_a_valid_order():
    env = InventoryEnv(InventoryConfig(initial_stock=3, episode_days=10, max_order=5))
    try:
        model = create_ppo(env, seed=33)
        observation, _ = env.reset(seed=33)
        assert observation.tolist() == [3, 10]

        observation_tensor, _ = model.policy.obs_to_tensor(observation)
        with torch.no_grad():
            distribution = model.policy.get_distribution(observation_tensor)
            probabilities = distribution.distribution.probs
        assert probabilities.shape == (1, 6)
        assert torch.all(probabilities >= 0)
        assert probabilities.sum().item() == pytest.approx(1.0)

        order = most_likely_order(model, observation)
        assert isinstance(order, int)
        assert order == probabilities.argmax().item()
        assert env.action_space.contains(order)

        next_observation, _, terminated, truncated, info = env.step(order)
        assert info["order"] == order
        assert env.observation_space.contains(next_observation)
        assert next_observation[1] == 9
        assert not terminated and not truncated
        assert model.num_timesteps == 0
    finally:
        env.close()
