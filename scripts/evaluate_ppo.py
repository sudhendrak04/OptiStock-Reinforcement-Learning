"""Compare PPO, DQN, and the traditional baselines on fresh demand scenarios."""

from functools import partial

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

EVALUATION_SEEDS = tuple(range(3001, 3011))


def main() -> None:
    if not DQN_CHECKPOINT.is_file():
        raise SystemExit("DQN checkpoint missing. Run python scripts/train_dqn.py first.")
    if not PPO_CHECKPOINT.is_file():
        raise SystemExit("PPO checkpoint missing. Run python scripts/train_ppo.py first.")

    torch.set_num_threads(1)
    config = InventoryConfig()
    dqn = DQN.load(DQN_CHECKPOINT, device="cpu")
    ppo = PPO.load(PPO_CHECKPOINT, device="cpu")
    results = evaluate_baselines(
        {
            "Fixed quantity": FixedQuantityReorderPolicy(4, 5, config.max_order),
            "Order up to": OrderUpToPolicy(7, config.max_order),
            "DQN": partial(greedy_order, dqn),
            "PPO": partial(most_likely_order, ppo),
        },
        config,
        EVALUATION_SEEDS,
    )
    print_comparison(results, episode_days=config.episode_days)


if __name__ == "__main__":
    main()
