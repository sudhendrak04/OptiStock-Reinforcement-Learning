"""Run a short DQN training and checkpoint check on the OptiStock warehouse."""

from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import DQN

from optistock.agents.dqn import create_dqn, greedy_order
from optistock.environments import InventoryConfig, InventoryEnv
from optistock.evaluation.checkpoint import verify_matching_orders

TRAINING_SEED = 33
CHECK_SEED = 1001
TRAINING_DAYS = 1_000
CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "dqn_smoke.zip"


def train_model(config: InventoryConfig) -> DQN:
    """Train on one seed and verify that at least one network weight changes."""
    env = InventoryEnv(config)
    try:
        model = create_dqn(env, seed=TRAINING_SEED)
        initial_weights = [weight.detach().clone() for weight in model.q_net.parameters()]
        model.learn(total_timesteps=TRAINING_DAYS)
        if all(
            torch.equal(before, after)
            for before, after in zip(initial_weights, model.q_net.parameters(), strict=True)
        ):
            raise RuntimeError("Training finished without changing any network weights.")
        return model
    finally:
        env.close()


def verify_checkpoint(model: DQN, reloaded: DQN, config: InventoryConfig) -> None:
    """Compare both models' orders throughout a fresh warehouse episode."""
    verify_matching_orders(
        partial(greedy_order, model), partial(greedy_order, reloaded), config, seed=CHECK_SEED
    )


def main() -> None:
    torch.set_num_threads(1)
    config = InventoryConfig()
    model = train_model(config)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    model.save(CHECKPOINT)
    reloaded = DQN.load(CHECKPOINT, device="cpu")
    verify_checkpoint(model, reloaded, config)
    print(f"Training days: {model.num_timesteps}. Network weights changed.")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Matched valid orders for all {config.episode_days} days with seed {CHECK_SEED}.")


if __name__ == "__main__":
    main()
