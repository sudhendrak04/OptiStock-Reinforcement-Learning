"""Verify the warehouse rules through the public Gymnasium interface."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from optistock.environments import InventoryConfig, InventoryEnv


def test_gymnasium_api():
    check_env(InventoryEnv(), skip_render_check=True)


def test_lesson_trajectory():
    env = InventoryEnv(InventoryConfig(episode_days=2))
    observation, info = env.reset(seed=33)
    assert observation.tolist() == [5, 2]
    assert info == {}

    observation, reward, terminated, truncated, info = env.step(4)
    assert observation.tolist() == [4, 1]
    assert reward == -10
    assert not terminated and not truncated
    assert info["sales"] == 5
    assert info["unmet_demand"] == 2
    assert info["ending_stock"] == 0
    assert info["received"] == 4

    observation, reward, terminated, truncated, info = env.step(0)
    assert observation.tolist() == [1, 0]
    assert reward == -1
    assert terminated and not truncated
    assert info["sales"] == 3


def test_capacity_and_holding_cost_before_receipt():
    env = InventoryEnv(InventoryConfig(initial_stock=9))
    env.reset(seed=11)
    observation, reward, _, _, info = env.step(4)
    assert observation.tolist() == [10, 29]
    assert reward == -12
    assert info["ending_stock"] == 8
    assert info["holding_cost"] == 8
    assert info["received"] == 2
    assert info["discarded"] == 2


def test_terminal_order_remains_in_transit():
    env = InventoryEnv(InventoryConfig(episode_days=1, max_demand=0))
    with pytest.raises(gym.error.ResetNeeded):
        env.step(4)

    env.reset()
    observation, reward, terminated, truncated, info = env.step(4)
    assert observation.tolist() == [5, 0]
    assert reward == -9
    assert terminated and not truncated
    assert (info["received"], info["discarded"], info["in_transit"]) == (0, 0, 4)

    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)
    assert env.reset()[0].tolist() == [5, 1]


def test_seed_replays_demand_without_exposing_it_before_ordering():
    env = InventoryEnv(InventoryConfig(episode_days=3))

    def run(seed, orders):
        observation, info = env.reset(seed=seed)
        assert observation.tolist() == [5, 3]
        assert info == {}
        demands = []
        for order in orders:
            observation, _, _, _, info = env.step(order)
            assert env.observation_space.contains(observation)
            demands.append(info["demand"])
        return demands

    same_seed = run(33, [0, 0, 0])
    assert run(33, [8, 8, 8]) == same_seed
    assert run(11, [0, 0, 0]) != same_seed


@pytest.mark.parametrize("invalid_order", [-1, 9, 1.5, True])
def test_invalid_order_does_not_advance_the_simulator(invalid_order):
    env = InventoryEnv()
    env.reset(seed=33)
    with pytest.raises(ValueError):
        env.step(invalid_order)
    observation, _, _, _, info = env.step(np.int64(0))
    assert observation.tolist() == [0, 29]
    assert info["demand"] == 7


@pytest.mark.parametrize(
    "invalid_settings",
    [{"capacity": 4}, {"episode_days": 0}, {"max_demand": 1.5}, {"shortage_cost": float("nan")}],
)
def test_invalid_configuration(invalid_settings):
    with pytest.raises(ValueError):
        InventoryConfig(**invalid_settings)


def test_full_episode_conserves_stock_and_replays_exactly():
    config = InventoryConfig()
    env = InventoryEnv(config)
    orders = [0, 8, 8, 0, 4] * 6

    def run_episode():
        observation, _ = env.reset(seed=33)
        assert observation.tolist() == [config.initial_stock, config.episode_days]
        trace = []
        for day, order in enumerate(orders, start=1):
            opening_stock = int(observation[0])
            observation, reward, terminated, truncated, info = env.step(order)
            days_left = config.episode_days - day

            assert info["sales"] == min(opening_stock, info["demand"])
            assert info["sales"] + info["unmet_demand"] == info["demand"]
            assert info["ending_stock"] + info["sales"] == opening_stock
            assert info["received"] + info["discarded"] + info["in_transit"] == order
            assert observation.tolist() == [info["ending_stock"] + info["received"], days_left]
            assert env.observation_space.contains(observation)

            expected_cost = (
                order * config.ordering_cost
                + info["ending_stock"] * config.holding_cost
                + info["unmet_demand"] * config.shortage_cost
            )
            assert reward == -expected_cost
            assert not truncated
            assert terminated == (days_left == 0)
            if terminated:
                assert (info["received"], info["discarded"], info["in_transit"]) == (0, 0, order)
            else:
                assert info["in_transit"] == 0
                # Discarding is allowed only after the warehouse is full.
                assert info["discarded"] == 0 or observation[0] == config.capacity
            trace.append((observation.tolist(), reward, terminated, truncated, info))
        return trace

    first_run = run_episode()
    assert any(info["discarded"] > 0 for _, _, _, _, info in first_run)
    assert any(info["unmet_demand"] > 0 for _, _, _, _, info in first_run)
    assert run_episode() == first_run
