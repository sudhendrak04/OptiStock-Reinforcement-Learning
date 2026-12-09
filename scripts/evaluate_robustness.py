"""Stress-test frozen ordering strategies on matched warehouse scenarios."""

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
from optistock.environments import InventoryConfig
from optistock.evaluation import evaluate_baselines
from optistock.evaluation.reporting import print_comparison
from train_dqn import CHECKPOINT as DQN_CHECKPOINT
from train_ppo import CHECKPOINT as PPO_CHECKPOINT

TEST_SEEDS = tuple(range(4001, 4021))
RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "robustness.json"


def main() -> None:
    for name, checkpoint in (("dqn", DQN_CHECKPOINT), ("ppo", PPO_CHECKPOINT)):
        if not checkpoint.is_file():
            raise SystemExit(f"{name.upper()} checkpoint missing. Run python scripts/train_{name}.py first.")

    checkpoint_data = {
        "DQN": DQN_CHECKPOINT.read_bytes(),
        "PPO": PPO_CHECKPOINT.read_bytes(),
    }
    torch.set_num_threads(1)
    standard = InventoryConfig()
    fixed = FixedQuantityReorderPolicy(4, 5, standard.max_order)
    order_up_to = OrderUpToPolicy(7, standard.max_order)
    rules = {"Fixed quantity": fixed, "Order up to": order_up_to}
    one_day_policies = {
        **rules,
        "DQN": partial(greedy_order, DQN.load(BytesIO(checkpoint_data["DQN"]), device="cpu")),
        "PPO": partial(most_likely_order, PPO.load(BytesIO(checkpoint_data["PPO"]), device="cpu")),
    }
    scenarios = (
        ("Standard", standard, one_day_policies),
        ("Higher demand", replace(standard, max_demand=12), one_day_policies),
        ("Two-day delivery", replace(standard, lead_time_days=2), rules),
        ("Variable delivery", replace(standard, max_lead_time_days=3), rules),
    )
    report = {
        "seeds": TEST_SEEDS,
        "baselines": {"Fixed quantity": asdict(fixed), "Order up to": asdict(order_up_to)},
        "checkpoints": {
            name: {"file": checkpoint.name, "sha256": sha256(checkpoint_data[name]).hexdigest()}
            for name, checkpoint in (("DQN", DQN_CHECKPOINT), ("PPO", PPO_CHECKPOINT))
        },
        "scenarios": {},
    }
    for name, config, policies in scenarios:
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

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
