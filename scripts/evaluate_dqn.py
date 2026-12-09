"""Compare the saved DQN with both baselines on matched demand scenarios."""

from functools import partial

import torch
from stable_baselines3 import DQN

from optistock.agents.dqn import greedy_order
from optistock.baselines import FixedQuantityReorderPolicy, OrderUpToPolicy
from optistock.environments import InventoryConfig
from optistock.evaluation import evaluate_baselines
from optistock.evaluation.reporting import print_comparison
from train_dqn import CHECKPOINT

EVALUATION_SEEDS = tuple(range(2001, 2011))


def main() -> None:
    if not CHECKPOINT.is_file():
        raise SystemExit("Checkpoint missing. Run python scripts/train_dqn.py first.")

    torch.set_num_threads(1)
    config = InventoryConfig()
    model = DQN.load(CHECKPOINT, device="cpu")
    max_order = config.max_order
    results = evaluate_baselines(
        {
            "Fixed quantity": FixedQuantityReorderPolicy(4, 5, max_order),
            "Order up to": OrderUpToPolicy(7, max_order),
            "DQN": partial(greedy_order, model),
        },
        config,
        EVALUATION_SEEDS,
    )

    print_comparison(results, episode_days=config.episode_days)


if __name__ == "__main__":
    main()
