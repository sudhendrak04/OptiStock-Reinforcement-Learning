"""Verify matched demand scenarios and hand-calculated episode totals."""

import pytest

from optistock.baselines import FixedQuantityReorderPolicy, OrderUpToPolicy
from optistock.environments import InventoryConfig
from optistock.evaluation import EpisodeResult, evaluate_baselines


def test_each_policy_replays_the_same_scenarios():
    config = InventoryConfig(episode_days=3, max_order=5)
    policies = {
        "fixed_quantity": FixedQuantityReorderPolicy(4, 5, config.max_order),
        "order_up_to": OrderUpToPolicy(7, config.max_order),
    }

    results = evaluate_baselines(policies, config, iter((33, 11)))

    assert [row.seed for row in results["fixed_quantity"]] == [33, 11]
    assert [row.seed for row in results["order_up_to"]] == [33, 11]
    assert results["fixed_quantity"][0] == EpisodeResult(33, 22.0, 13, 5)
    assert results["order_up_to"][0] == EpisodeResult(33, 20.0, 13, 3)
    assert results["fixed_quantity"][1].total_demand == results["order_up_to"][1].total_demand
    assert results == evaluate_baselines(policies, config, (33, 11))


def test_evaluation_requires_a_scenario():
    with pytest.raises(ValueError, match="at least one evaluation seed"):
        evaluate_baselines({"no_order": lambda observation: 0}, InventoryConfig(), ())
