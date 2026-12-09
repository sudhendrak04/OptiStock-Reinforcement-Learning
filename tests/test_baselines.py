"""Check traditional ordering rules and their simulator integration."""

import numpy as np
import pytest

from optistock.baselines import FixedQuantityReorderPolicy, OrderUpToPolicy
from optistock.environments import InventoryConfig, InventoryEnv


@pytest.mark.parametrize("stock, expected_order", [(0, 5), (3, 5), (4, 0), (9, 0)])
def test_fixed_quantity_reorder_boundary(stock, expected_order):
    policy = FixedQuantityReorderPolicy(reorder_point=4, order_quantity=5, max_order=8)
    observation = np.array([stock, 5], dtype=np.int64)
    assert policy(observation) == expected_order


@pytest.mark.parametrize("settings", [(4, 9, 8), (-1, 5, 8), (4, 2.5, 8), (4, 5, -1)])
def test_invalid_policy_settings(settings):
    with pytest.raises(ValueError):
        FixedQuantityReorderPolicy(*settings)


def test_fixed_quantity_on_a_seeded_warehouse_scenario():
    env = InventoryEnv(InventoryConfig(episode_days=3, max_order=5))
    policy = FixedQuantityReorderPolicy(reorder_point=4, order_quantity=5, max_order=env.config.max_order)

    def run_episode():
        observation, _ = env.reset(seed=33)
        trace = []
        for _ in range(3):
            order = policy(observation)
            assert env.action_space.contains(order)
            observation, reward, terminated, truncated, info = env.step(order)
            trace.append((order, info["demand"], observation.tolist(), reward, terminated, truncated))
        return trace

    expected = [
        (0, 7, [0, 2], -6.0, False, False),
        (5, 3, [5, 1], -14.0, False, False),
        (0, 3, [2, 0], -2.0, True, False),
    ]
    assert run_episode() == expected
    assert run_episode() == expected
    env.close()


@pytest.mark.parametrize(
    "stock, max_order, expected_order",
    [(0, 5, 5), (3, 5, 4), (6, 5, 1), (7, 5, 0), (8, 5, 0), (3, 0, 0)],
)
def test_order_up_to_respects_target_and_order_limit(stock, max_order, expected_order):
    policy = OrderUpToPolicy(target_stock=7, max_order=max_order)
    observation = np.array([stock, 5], dtype=np.int64)
    assert policy(observation) == expected_order


@pytest.mark.parametrize("settings", [(-1, 5), (7, -1), (7.5, 5), (7, True)])
def test_invalid_order_up_to_settings(settings):
    with pytest.raises(ValueError):
        OrderUpToPolicy(*settings)


def test_order_up_to_on_a_seeded_warehouse_scenario():
    env = InventoryEnv(InventoryConfig(episode_days=3, max_order=5))
    policy = OrderUpToPolicy(target_stock=7, max_order=env.config.max_order)
    observation, _ = env.reset(seed=33)

    expected = [
        (2, 7, [2, 2], -8.0, False),
        (5, 3, [5, 1], -8.0, False),
        (2, 3, [2, 0], -4.0, True),
    ]
    for order, demand, next_observation, expected_reward, expected_terminated in expected:
        action = policy(observation)
        assert action == order
        observation, reward, terminated, truncated, info = env.step(action)
        assert info["demand"] == demand
        assert observation.tolist() == next_observation
        assert reward == expected_reward
        assert terminated == expected_terminated
        assert not truncated
    assert info["in_transit"] == 2
    env.close()


@pytest.mark.parametrize(
    "observation, expected_fixed, expected_order_up_to",
    [
        ([0, 30, 1, 2], 5, 4),
        ([0, 30, 2, 2], 0, 3),
        ([0, 30, 5], 0, 2),
        ([1, 30, 2, 4], 0, 0),
        ([0, 30, 4, 4], 0, 0),
    ],
)
def test_policies_count_stock_due_on_each_morning(observation, expected_fixed, expected_order_up_to):
    stock = np.array(observation, dtype=np.int64)
    fixed = FixedQuantityReorderPolicy(reorder_point=4, order_quantity=5, max_order=8)
    order_up_to = OrderUpToPolicy(target_stock=7, max_order=8)
    assert fixed(stock) == expected_fixed
    assert order_up_to(stock) == expected_order_up_to


@pytest.mark.parametrize(
    "policy, first_order",
    [(FixedQuantityReorderPolicy(4, 5, 8), 5), (OrderUpToPolicy(7, 8), 7)],
)
def test_policies_wait_for_a_pending_delivery(policy, first_order):
    config = InventoryConfig(initial_stock=0, lead_time_days=2, max_demand=0, episode_days=3)
    env = InventoryEnv(config)
    observation, _ = env.reset(seed=33)

    order = policy(observation)
    assert order == first_order
    observation, _, _, _, info = env.step(order)
    assert observation.tolist() == [0, 2, first_order]
    assert info["received"] == 0

    order = policy(observation)
    assert order == 0
    observation, _, _, _, info = env.step(order)
    assert observation.tolist() == [first_order, 1, 0]
    assert info["received"] == first_order
    assert policy(observation) == 0
    env.close()
