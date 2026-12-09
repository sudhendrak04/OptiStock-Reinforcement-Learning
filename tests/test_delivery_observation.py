"""Verify fixed-delay observations stay meaningful for longer-delay models."""

import numpy as np
import pytest

from optistock.environments import InventoryConfig, InventoryEnv
from optistock.evaluation.observations import pad_delivery_schedule


def test_pad_delivery_schedule_preserves_stock_days_and_existing_arrivals():
    config = InventoryConfig(lead_time_days=2, max_demand=0)
    env = InventoryEnv(config)
    env.reset(seed=33)
    observation, _, _, _, _ = env.step(4)

    padded = pad_delivery_schedule(observation, expected_size=4)
    assert observation.tolist() == [5, 29, 4]
    assert padded.tolist() == [5, 29, 4, 0]
    training_env = InventoryEnv(InventoryConfig(max_lead_time_days=3))
    assert training_env.observation_space.contains(padded)


def test_pad_delivery_schedule_rejects_removing_arrival_information():
    observation = np.array([5, 29, 4, 3], dtype=np.int64)
    with pytest.raises(ValueError, match="more slots"):
        pad_delivery_schedule(observation, expected_size=3)
