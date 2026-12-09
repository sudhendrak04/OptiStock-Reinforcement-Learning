"""Fit a delivery schedule to the observation width used during training."""

import numpy as np

from optistock.environments.inventory import Observation


def pad_delivery_schedule(observation: Observation, expected_size: int) -> Observation:
    """Fill additional future-morning slots with zero scheduled units."""
    missing_slots = expected_size - len(observation)
    if missing_slots < 0:
        raise ValueError("The warehouse observation has more slots than the trained model.")
    if missing_slots == 0:
        return observation
    return np.pad(observation, (0, missing_slots))
