"""Verify the warehouse rules through the public Gymnasium interface."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from optistock.environments import InventoryConfig, InventoryEnv


@pytest.mark.parametrize("lead_time_days, max_lead_time_days", [(1, None), (3, None), (1, 3)])
def test_gymnasium_api(lead_time_days, max_lead_time_days):
    env = InventoryEnv(InventoryConfig(lead_time_days=lead_time_days, max_lead_time_days=max_lead_time_days))
    check_env(env, skip_render_check=True)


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


def test_two_day_delivery_follows_the_worked_example():
    env = InventoryEnv(InventoryConfig(lead_time_days=2, episode_days=4))
    observation, _ = env.reset(seed=33)
    assert observation.tolist() == [5, 4, 0]

    steps = [
        (4, 7, [0, 3, 4], -10, 0, 4),
        (3, 3, [4, 2, 3], -12, 4, 3),
        (0, 3, [4, 1, 0], -1, 3, 0),
    ]
    for order, demand, next_observation, expected_reward, receipt, in_transit in steps:
        observation, reward, terminated, truncated, info = env.step(order)
        assert observation.tolist() == next_observation
        assert info["demand"] == demand
        assert reward == expected_reward
        assert (info["received"], info["discarded"], info["in_transit"]) == (receipt, 0, in_transit)
        assert not terminated and not truncated


def test_three_day_schedule_applies_capacity_at_delivery():
    config = InventoryConfig(lead_time_days=3, initial_stock=9, max_demand=0, episode_days=4)
    env = InventoryEnv(config)
    env.reset()

    observation, _, _, _, _ = env.step(4)
    assert observation.tolist() == [9, 3, 0, 4]
    observation, _, _, _, _ = env.step(3)
    assert observation.tolist() == [9, 2, 4, 3]
    observation, reward, _, _, info = env.step(0)
    assert observation.tolist() == [10, 1, 3, 0]
    assert reward == -9
    assert (info["received"], info["discarded"], info["in_transit"]) == (1, 3, 3)
    assert env.reset()[0].tolist() == [9, 4, 0, 0]


def test_two_day_final_order_accounts_for_all_pending_deliveries():
    env = InventoryEnv(InventoryConfig(lead_time_days=2, episode_days=2))
    env.reset(seed=33)
    env.step(4)

    observation, reward, terminated, truncated, info = env.step(3)
    assert observation.tolist() == [0, 0, 0]
    assert reward == -12
    assert terminated and not truncated
    assert (info["received"], info["discarded"], info["in_transit"]) == (0, 0, 7)


@pytest.mark.parametrize("lead_time_days", [0, -1, 1.5, True])
def test_invalid_delivery_lead_time(lead_time_days):
    with pytest.raises(ValueError, match="lead_time_days"):
        InventoryConfig(lead_time_days=lead_time_days)


@pytest.mark.parametrize("episode_days, expected_receipt, expected_discarded, expected_in_transit", [
    (4, 6, 3, 0),
    (3, 0, 0, 9),
])
def test_variable_delays_combine_orders_due_on_the_same_morning(
    episode_days, expected_receipt, expected_discarded, expected_in_transit
):
    config = InventoryConfig(
        lead_time_days=1, max_lead_time_days=3, initial_stock=4,
        max_order=4, max_demand=0, episode_days=episode_days,
    )
    env = InventoryEnv(config)
    observation, _ = env.reset(seed=49)
    assert observation.tolist() == [4, episode_days, 0, 0]

    observation, _, _, _, info = env.step(4)
    assert info["supplier_delay"] == 3
    assert observation.tolist() == [4, episode_days - 1, 0, 4]

    observation, _, _, _, info = env.step(3)
    assert info["supplier_delay"] == 2
    assert observation.tolist() == [4, episode_days - 2, 7, 0]
    assert env.observation_space.contains(observation)

    observation, reward, terminated, truncated, info = env.step(2)
    assert info["supplier_delay"] == 1
    assert info["received"] == expected_receipt
    assert info["discarded"] == expected_discarded
    assert info["in_transit"] == expected_in_transit
    assert observation.tolist() == [4 + expected_receipt, episode_days - 3, 0, 0]
    assert reward == -6
    assert terminated == (episode_days == 3)
    assert not truncated


def test_supplier_delays_and_demand_are_matched_across_order_choices():
    variable = InventoryEnv(InventoryConfig(episode_days=4, max_lead_time_days=3))
    fixed = InventoryEnv(InventoryConfig(episode_days=4))

    def replay(env, orders):
        env.reset(seed=33)
        return [env.step(order)[4] for order in orders]

    no_orders = replay(variable, (0, 0, 0, 0))
    mixed_orders = replay(variable, (4, 0, 2, 8))
    fixed_orders = replay(fixed, (4, 0, 2, 8))
    assert [day["demand"] for day in no_orders] == [day["demand"] for day in fixed_orders]
    assert [day["demand"] for day in mixed_orders] == [day["demand"] for day in fixed_orders]
    assert [day["supplier_delay"] for day in no_orders] == [day["supplier_delay"] for day in mixed_orders]


def test_equal_delay_bounds_replay_the_fixed_delay():
    fixed = InventoryEnv(InventoryConfig(lead_time_days=2))
    equal_bounds = InventoryEnv(InventoryConfig(lead_time_days=2, max_lead_time_days=2))
    for env in (fixed, equal_bounds):
        env.reset(seed=33)
    for order in (4, 3, 0):
        fixed_observation, *fixed_result = fixed.step(order)
        equal_observation, *equal_result = equal_bounds.step(order)
        np.testing.assert_array_equal(equal_observation, fixed_observation)
        assert equal_result == fixed_result


@pytest.mark.parametrize("max_delay", [1, 2.5, True])
def test_invalid_maximum_lead_time(max_delay):
    with pytest.raises(ValueError, match="max_lead_time_days"):
        InventoryConfig(lead_time_days=2, max_lead_time_days=max_delay)


def test_rejects_observation_bound_overflow_for_combined_arrivals():
    with pytest.raises(ValueError, match="combined delivery"):
        InventoryConfig(max_order=int(np.iinfo(np.int64).max) // 2, max_lead_time_days=3)
