# OptiStock — Deep Reinforcement Learning for Dynamic Inventory Optimization

OptiStock explores how a warehouse can decide how much to reorder under uncertain customer demand, supplier lead times, limited storage, and operating costs. Ordering too much ties up money and storage. Ordering too little can mean missed sales or unfilled demand. The project uses simulation to study those trade-offs and learn when reinforcement learning (RL) is worth comparing with simpler policies.

## Features

- A single-product Gymnasium simulator with configurable demand, storage limits, and costs, plus a fixed one-day delivery delay.
- Fixed-quantity and order-up-to baselines, plus a DQN connection ready for the training milestone.
- Planned separate training and evaluation pipelines, robustness experiments, and a Streamlit dashboard for comparing policies.

The planned stack is Python, NumPy, Gymnasium, PyTorch, Stable-Baselines3, Pandas, Matplotlib, and Streamlit. Dependencies will be introduced as the approved milestones need them.

## Roadmap and status

**Phase 3 — DQN.** The baseline comparison is complete and DQN can choose valid orders from simulator observations. Training is the next milestone.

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

The observation is `[available_stock, days_remaining]`. This example gives `[4, 1]` with reward `-10.0`, then `[1, 0]` with reward `-1.0`. See the [simulator design](docs/PHASE_1_SIMULATOR_DESIGN.md) for the daily sequence, costs, and five-day walkthrough.


## Try the fixed-quantity baseline

A baseline is a simple ordering rule we can use as a benchmark. This one orders 5 units whenever opening stock is below 4 units.

```python
from optistock.baselines import FixedQuantityReorderPolicy
from optistock.environments import InventoryConfig, InventoryEnv

env = InventoryEnv(InventoryConfig(episode_days=3))
policy = FixedQuantityReorderPolicy(reorder_point=4, order_quantity=5, max_order=env.config.max_order)
observation, _ = env.reset(seed=33)
for _ in range(3):
    order = policy(observation)
    observation, reward, _, _, info = env.step(order)
    print(order, info["demand"], reward)
env.close()
```

The printed columns are order, demand, and reward. This run places orders of 0, 5, and 0, with daily rewards of −6, −14, and −2. The threshold and quantity illustrate the rule and were chosen by hand.


To try the order-up-to rule in the same loop, use the following setup:

```python
from optistock.baselines import OrderUpToPolicy

env = InventoryEnv(InventoryConfig(episode_days=3, max_order=5))
policy = OrderUpToPolicy(target_stock=7, max_order=env.config.max_order)
```

The policy orders enough to bring opening stock plus the new order up to 7, subject to the daily limit. With seed 33, the orders are 2, 5, and 2, and the daily rewards are −8, −8, and −4.


## Compare the baselines

Run both policies on the same demand scenarios by passing the same configuration and seeds to the evaluator:

```python
from optistock.baselines import FixedQuantityReorderPolicy, OrderUpToPolicy
from optistock.environments import InventoryConfig
from optistock.evaluation import evaluate_baselines

config = InventoryConfig(episode_days=3, max_order=5)
policies = {
    "fixed_quantity": FixedQuantityReorderPolicy(4, 5, config.max_order),
    "order_up_to": OrderUpToPolicy(7, config.max_order),
}
for name, episodes in evaluate_baselines(policies, config, seeds=(33, 11)).items():
    for episode in episodes:
        print(name, episode)
```

| Demand seed | Total demand | Fixed quantity cost / missed units | Order-up-to cost / missed units |
| --- | ---: | ---: | ---: |
| 33 | 13 | 22 / 5 | 20 / 3 |
| 11 | 9 | 24 / 4 | 16 / 1 |

These are two short demonstration scenarios with hand-picked settings. The evaluator adds each day's cost and missed units over the episode. A lower total cost and fewer missed units are preferable in this comparison.


## Check the DQN connection

Install the optional DQN and test dependencies in the project environment.

```powershell
python -m pip install -e ".[dqn,test]"
python -m pytest tests/test_dqn.py
```

The example initializes the network and checks that its preferred order can be used for a warehouse step.

```python
from optistock.agents.dqn import create_dqn, greedy_order
from optistock.environments import InventoryConfig, InventoryEnv

env = InventoryEnv(InventoryConfig(initial_stock=3, episode_days=10, max_order=5))
model = create_dqn(env, seed=33)
observation, _ = env.reset(seed=33)
order = greedy_order(model, observation)
next_observation, reward, terminated, truncated, info = env.step(order)
print("Order:", order, "Next observation:", next_observation.tolist())
print("Training steps:", model.num_timesteps)
env.close()
```

The order is between 0 and 5, and the training step count is zero. The initial network's scores only demonstrate that the interface works.

## Planned evaluation

Use separate training, validation, and test scenarios. Tune on training and validation only, then compare frozen policies against traditional baselines on matched held-out demand and supply scenarios across multiple seeds. Report mean and variability for total cost and service measures such as fill rate. Stress tests will vary demand and supplier reliability to show where policies degrade.

## Follow the project

Start with [current progress](docs/PROGRESS.md) and the [project plan](docs/PROJECT_PLAN.md). Review the [planned architecture](docs/ARCHITECTURE.md), follow concepts and examples in the [learning journal](docs/LEARNING_JOURNAL.md), and trace design choices in the [technical decision log](docs/PROJECT_DECISIONS.md). The [experiment log](docs/EXPERIMENT_LOG.md) will track runs, and the [interview notes](docs/INTERVIEW_NOTES.md) will track revision questions.
