"""Train DQN and PPO with the warehouse's full delivery schedule."""

from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO

from optistock.agents.dqn import create_dqn, greedy_order
from optistock.agents.ppo import create_ppo, most_likely_order
from optistock.environments import InventoryConfig, InventoryEnv
from optistock.evaluation.checkpoint import verify_matching_orders

TRAINING_CONFIG = InventoryConfig(max_lead_time_days=3)
TRAINING_SEEDS = (5001, 5002, 5003)
VALIDATION_SEEDS = (5101, 5102, 5103)
TRAINING_DAYS = 4_000
DQN_BUFFER_SIZE = 4_000
DQN_TARGET_INTERVAL = 250
PPO_ROLLOUT_DAYS = 250
PPO_BATCH_SIZE = 50
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "results" / "delayed_models"


def train_seed(seed: int, validation_seed: int) -> None:
    with InventoryEnv(TRAINING_CONFIG) as env:
        dqn = create_dqn(
            env, seed=seed, buffer_size=DQN_BUFFER_SIZE, target_update_interval=DQN_TARGET_INTERVAL
        )
        dqn.learn(total_timesteps=TRAINING_DAYS)
        checkpoint = CHECKPOINT_DIR / f"dqn_{seed}.zip"
        dqn.save(checkpoint)
        reloaded_dqn = DQN.load(checkpoint, device="cpu")
        verify_matching_orders(
            partial(greedy_order, dqn), partial(greedy_order, reloaded_dqn),
            TRAINING_CONFIG, seed=validation_seed,
        )
        print(f"DQN seed {seed}: {dqn.num_timesteps} training days; reload verified.", flush=True)

    with InventoryEnv(TRAINING_CONFIG) as env:
        ppo = create_ppo(env, seed=seed, n_steps=PPO_ROLLOUT_DAYS, batch_size=PPO_BATCH_SIZE)
        ppo.learn(total_timesteps=TRAINING_DAYS)
        checkpoint = CHECKPOINT_DIR / f"ppo_{seed}.zip"
        ppo.save(checkpoint)
        reloaded_ppo = PPO.load(checkpoint, device="cpu")
        verify_matching_orders(
            partial(most_likely_order, ppo), partial(most_likely_order, reloaded_ppo),
            TRAINING_CONFIG, seed=validation_seed,
        )
        print(f"PPO seed {seed}: {ppo.num_timesteps} training days; reload verified.", flush=True)


def main() -> None:
    torch.set_num_threads(1)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    for seed, validation_seed in zip(TRAINING_SEEDS, VALIDATION_SEEDS, strict=True):
        train_seed(seed, validation_seed)


if __name__ == "__main__":
    main()
