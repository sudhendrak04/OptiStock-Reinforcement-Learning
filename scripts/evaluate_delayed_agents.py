"""Evaluate trained agents and traditional policies under longer deliveries."""

import json
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO

from optistock.agents.dqn import greedy_order
from optistock.agents.ppo import most_likely_order
from optistock.baselines import FixedQuantityReorderPolicy, OrderUpToPolicy
from optistock.environments.inventory import Observation
from optistock.evaluation import evaluate_baselines
from optistock.evaluation.baselines import Policy
from optistock.evaluation.observations import pad_delivery_schedule
from optistock.evaluation.reporting import print_comparison
from train_delayed_agents import (
    CHECKPOINT_DIR,
    DQN_BUFFER_SIZE,
    DQN_TARGET_INTERVAL,
    PPO_BATCH_SIZE,
    PPO_ROLLOUT_DAYS,
    TRAINING_CONFIG,
    TRAINING_DAYS,
    TRAINING_SEEDS,
    VALIDATION_SEEDS,
)

TEST_SEEDS = tuple(range(6001, 6021))
RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "delayed_robustness.json"


def order_with_delivery_schedule(
    observation: Observation, *, policy: Policy, expected_size: int
) -> int:
    return policy(pad_delivery_schedule(observation, expected_size))


def main() -> None:
    torch.set_num_threads(1)
    fixed = FixedQuantityReorderPolicy(4, 5, TRAINING_CONFIG.max_order)
    order_up_to = OrderUpToPolicy(7, TRAINING_CONFIG.max_order)
    policies: dict[str, Policy] = {"Fixed quantity": fixed, "Order up to": order_up_to}
    checkpoints = {}
    for name, algorithm, choose_order in (("DQN", DQN, greedy_order), ("PPO", PPO, most_likely_order)):
        for seed in TRAINING_SEEDS:
            checkpoint = CHECKPOINT_DIR / f"{name.lower()}_{seed}.zip"
            if not checkpoint.is_file():
                raise SystemExit(f"Missing {checkpoint.name}. Run python scripts/train_delayed_agents.py first.")
            data = checkpoint.read_bytes()
            model = algorithm.load(BytesIO(data), device="cpu")
            label = f"{name} (seed {seed})"
            policies[label] = partial(
                order_with_delivery_schedule,
                policy=partial(choose_order, model),
                expected_size=model.observation_space.shape[0],
            )
            checkpoints[label] = {
                "file": checkpoint.name,
                "training_seed": seed,
                "training_days": model.num_timesteps,
                "sha256": sha256(data).hexdigest(),
            }

    report = {
        "training_configuration": asdict(TRAINING_CONFIG),
        "training_settings": {
            "days_per_model": TRAINING_DAYS,
            "dqn_buffer_size": DQN_BUFFER_SIZE,
            "dqn_target_update_interval": DQN_TARGET_INTERVAL,
            "ppo_rollout_days": PPO_ROLLOUT_DAYS,
            "ppo_batch_size": PPO_BATCH_SIZE,
        },
        "training_seeds": TRAINING_SEEDS,
        "validation_seeds": VALIDATION_SEEDS,
        "test_seeds": TEST_SEEDS,
        "baselines": {"Fixed quantity": asdict(fixed), "Order up to": asdict(order_up_to)},
        "checkpoints": checkpoints,
        "scenarios": {},
    }
    scenarios = (
        ("Variable delivery", TRAINING_CONFIG),
        ("Two-day delivery", replace(TRAINING_CONFIG, lead_time_days=2, max_lead_time_days=None)),
    )
    for name, config in scenarios:
        results = evaluate_baselines(policies, config, TEST_SEEDS)
        print(f"\n{name}")
        print_comparison(results, episode_days=config.episode_days)
        report["scenarios"][name] = {
            "configuration": asdict(config),
            "episodes": {
                policy: [asdict(episode) for episode in episodes]
                for policy, episodes in results.items()
            },
        }

    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
