"""Save a matched day-by-day replay for the OptiStock dashboard."""

import json
from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO

from optistock.agents.dqn import greedy_order
from optistock.agents.ppo import most_likely_order
from optistock.baselines import OrderUpToPolicy
from optistock.environments import InventoryConfig, InventoryEnv
from optistock.evaluation.baselines import Policy
from evaluate_delayed_agents import TEST_SEEDS, order_with_delivery_schedule
from train_delayed_agents import CHECKPOINT_DIR, TRAINING_CONFIG

TRAINING_SEED = 5002
DEMAND_SEED = TEST_SEEDS[0]
REPLAY_PATH = Path(__file__).resolve().parents[1] / "results" / "agent_replay.json"


def record_episode(config: InventoryConfig, policy: Policy, *, seed: int) -> list[dict]:
    """Record what a policy sees and what happens after each decision."""
    days = []
    with InventoryEnv(config) as env:
        observation, _ = env.reset(seed=seed)
        for _ in range(config.episode_days):
            opening_stock = int(observation[0])
            pending = observation[2:].tolist()
            order = policy(observation)
            observation, reward, _, _, info = env.step(order)
            days.append({
                "opening_stock": opening_stock,
                "pending": pending,
                "order": order,
                "delay": info.get("supplier_delay", config.lead_time_days),
                "demand": info["demand"],
                "sales": info["sales"],
                "unmet_demand": info["unmet_demand"],
                "ending_stock": info["ending_stock"],
                "received": info["received"],
                "discarded": info["discarded"],
                "next_stock": int(observation[0]),
                "cost": -reward,
            })
    return days


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPLAY_PATH, help="Where to save the replay JSON.")
    output = parser.parse_args().output
    dqn_path = CHECKPOINT_DIR / f"dqn_{TRAINING_SEED}.zip"
    ppo_path = CHECKPOINT_DIR / f"ppo_{TRAINING_SEED}.zip"
    if not dqn_path.is_file() or not ppo_path.is_file():
        raise SystemExit("Replay models are missing. Run python scripts/train_delayed_agents.py first.")

    torch.set_num_threads(1)
    dqn = DQN.load(dqn_path, device="cpu")
    ppo = PPO.load(ppo_path, device="cpu")
    policies = {
        "DQN": partial(
            order_with_delivery_schedule,
            policy=partial(greedy_order, dqn),
            expected_size=dqn.observation_space.shape[0],
        ),
        "PPO": partial(
            order_with_delivery_schedule,
            policy=partial(most_likely_order, ppo),
            expected_size=ppo.observation_space.shape[0],
        ),
        "Order up to": OrderUpToPolicy(7, TRAINING_CONFIG.max_order),
    }
    scenarios = {}
    for name, config in (
        ("Variable 1–3 day delivery", TRAINING_CONFIG),
        ("Fixed two-day delivery", replace(TRAINING_CONFIG, lead_time_days=2, max_lead_time_days=None)),
    ):
        scenarios[name] = {
            "capacity": config.capacity,
            "policies": {
                name: record_episode(config, policy, seed=DEMAND_SEED)
                for name, policy in policies.items()
            },
        }
    report = {"training_seed": TRAINING_SEED, "demand_seed": DEMAND_SEED, "scenarios": scenarios}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved the matched replays to {output}.")


if __name__ == "__main__":
    main()
