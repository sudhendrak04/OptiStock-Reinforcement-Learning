"""Check the untrained DQN model's warehouse interface."""

import numpy as np
import pytest

from optistock.environments import InventoryConfig, InventoryEnv

pytest.importorskip("stable_baselines3")

from optistock.agents.dqn import create_dqn, greedy_order


def test_dqn_scores_each_order_and_can_step_the_warehouse():
    env = InventoryEnv(InventoryConfig(initial_stock=3, episode_days=10, max_order=5))
    try:
        model = create_dqn(env, seed=33)
        observation, _ = env.reset(seed=33)
        assert observation.tolist() == [3, 10]

        observation_tensor, _ = model.policy.obs_to_tensor(observation)
        scores = model.q_net(observation_tensor).detach().cpu().numpy()
        assert scores.shape == (1, 6)
        assert np.isfinite(scores).all()

        order = greedy_order(model, observation)
        assert isinstance(order, int)
        assert order == int(np.argmax(scores[0]))
        assert env.action_space.contains(order)

        next_observation, _, terminated, truncated, info = env.step(order)
        assert info["order"] == order
        assert env.observation_space.contains(next_observation)
        assert next_observation[1] == 9
        assert not terminated and not truncated
        assert model.num_timesteps == 0
    finally:
        env.close()
