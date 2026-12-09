"""Train PPO briefly and verify that its saved model makes the same orders."""

from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import PPO

from optistock.agents.ppo import create_ppo, most_likely_order
from optistock.environments import InventoryConfig, InventoryEnv
from optistock.evaluation.checkpoint import verify_matching_orders

TRAINING_SEED = 33
CHECK_SEED = 1001
TRAINING_DAYS = 1_000
DAYS_PER_ROLLOUT = 250
BATCH_SIZE = 50
CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "ppo_smoke.zip"


def train_model(config: InventoryConfig) -> PPO:
    """Train on one seed and check that the order-selection weights change."""
    env = InventoryEnv(config)
    try:
        model = create_ppo(
            env, seed=TRAINING_SEED, n_steps=DAYS_PER_ROLLOUT, batch_size=BATCH_SIZE
        )
        action_weights = tuple(model.policy.action_net.parameters())
        initial_weights = [weight.detach().clone() for weight in action_weights]
        model.learn(total_timesteps=TRAINING_DAYS)
        if all(
            torch.equal(before, after)
            for before, after in zip(initial_weights, action_weights, strict=True)
        ):
            raise RuntimeError("PPO training finished without changing the order-selection weights.")
        return model
    finally:
        env.close()


def main() -> None:
    torch.set_num_threads(1)
    config = InventoryConfig()
    model = train_model(config)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    model.save(CHECKPOINT)
    reloaded = PPO.load(CHECKPOINT, device="cpu")
    verify_matching_orders(
        partial(most_likely_order, model),
        partial(most_likely_order, reloaded),
        config,
        seed=CHECK_SEED,
    )
    print(f"Training days: {model.num_timesteps}. Order-selection weights changed.")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Matched valid orders for all {config.episode_days} days with seed {CHECK_SEED}.")


if __name__ == "__main__":
    main()
