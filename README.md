# OptiStock — Deep Reinforcement Learning for Dynamic Inventory Optimization

OptiStock explores how a warehouse can decide how much to reorder under uncertain customer demand, supplier lead times, limited storage, and operating costs. Ordering too much ties up money and storage. Ordering too little can mean missed sales or unfilled demand. The project uses simulation to study those trade-offs and learn when reinforcement learning (RL) is worth comparing with simpler policies.

## Features

- A single-product Gymnasium simulator with configurable demand, storage limits, and costs, plus a fixed one-day delivery delay.
- Planned traditional reorder policies and two RL agents, DQN and PPO.
- Planned separate training and evaluation pipelines, robustness experiments, and a Streamlit dashboard for comparing policies.

The planned stack is Python, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Pandas, Matplotlib, and Streamlit. Dependencies will be introduced as the approved milestones need them.

## Roadmap and status

**Phase 1 — Gymnasium Inventory Environment.** The first simulator is implemented. See the progress log for the current milestone.

| Phase | Focus |
| --- | --- |
| 0 | Reinforcement learning fundamentals |
| 1 | Gymnasium inventory environment |
| 2 | Traditional inventory strategies |
| 3 | DQN |
| 4 | PPO |
| 5 | Advanced inventory constraints |
| 6 | Evaluation and robustness testing |
| 7 | Dashboard and final documentation |


## Run the simulator

From a Python environment for this project, install the package and test dependencies:

```powershell
python -m pip install -e ".[test]"
python -m pytest
```

Try the two-day example:

```python
from optistock.environments import InventoryConfig, InventoryEnv

env = InventoryEnv(InventoryConfig(episode_days=2))
observation, info = env.reset(seed=33)
for order in (4, 0):
    observation, reward, terminated, truncated, info = env.step(order)
    print(observation.tolist(), reward, info["demand"])
env.close()
```

The observation is `[available_stock, days_remaining]`. This example gives `[4, 1]` with reward `-10.0`, then `[1, 0]` with reward `-1.0`. See the [simulator design](docs/PHASE_1_SIMULATOR_DESIGN.md) for the daily sequence and costs.
## Planned evaluation

Use separate training, validation, and test scenarios. Tune on training and validation only, then compare frozen policies against traditional baselines on matched held-out demand and supply scenarios across multiple seeds. Report mean and variability for total cost and service measures such as fill rate. Stress tests will vary demand and supplier reliability to show where policies degrade.

## Follow the project

Start with [current progress](docs/PROGRESS.md) and the [project plan](docs/PROJECT_PLAN.md). Review the [planned architecture](docs/ARCHITECTURE.md), follow concepts and examples in the [learning journal](docs/LEARNING_JOURNAL.md), and trace design choices in the [technical decision log](docs/PROJECT_DECISIONS.md). The [experiment log](docs/EXPERIMENT_LOG.md) will track runs, and the [interview notes](docs/INTERVIEW_NOTES.md) will track revision questions.
