# OptiStock — Deep Reinforcement Learning for Dynamic Inventory Optimization

OptiStock explores how a warehouse can decide how much to reorder under uncertain customer demand, supplier lead times, limited storage, and operating costs. Ordering too much ties up money and storage. Ordering too little can mean missed sales or unfilled demand. The project uses simulation to study those trade-offs and learn when reinforcement learning (RL) is worth comparing with simpler policies.

## Planned features

- A Gymnasium inventory simulator with configurable demand, deliveries, storage limits, and costs.
- Traditional reorder policies and two RL agents, DQN and PPO.
- Separate training and evaluation pipelines, robustness experiments, and a Streamlit dashboard for comparing policies.

The planned stack is Python, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Pandas, Matplotlib, and Streamlit. Dependencies will be introduced as the approved milestones need them.

## Roadmap and status

**Phase 0 — Reinforcement Learning Fundamentals | Not Started.** Repository initialization is complete. The simulator, policies, experiment pipelines, and dashboard are planned. Model training and evaluation have not started.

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

## Planned evaluation

Use separate training, validation, and test scenarios. Tune on training and validation only, then compare frozen policies against traditional baselines on matched held-out demand and supply scenarios across multiple seeds. Report mean and variability for total cost and service measures such as fill rate. Stress tests will vary demand and supplier reliability to show where policies degrade.

## Follow the project

Start with [current progress](docs/PROGRESS.md) and the [project plan](docs/PROJECT_PLAN.md). Review the [planned architecture](docs/ARCHITECTURE.md), follow concepts and examples in the [learning journal](docs/LEARNING_JOURNAL.md), and trace design choices in the [technical decision log](docs/PROJECT_DECISIONS.md). The [experiment log](docs/EXPERIMENT_LOG.md) will track runs, and the [interview notes](docs/INTERVIEW_NOTES.md) will track revision questions.
