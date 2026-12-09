# OptiStock — Deep Reinforcement Learning for Dynamic Inventory Optimization

OptiStock explores how a warehouse can decide how much to reorder under uncertain customer demand, supplier lead times, limited storage, and operating costs. Ordering too much ties up money and storage. Ordering too little can mean missed sales or unfilled demand. The project uses simulation to study those trade-offs and learn when reinforcement learning (RL) is worth comparing with simpler policies.

## Features

- A single-product Gymnasium simulator with configurable demand, storage limits, and costs, and fixed or variable delivery delays. Next-morning delivery is the default.
- Fixed-quantity and order-up-to baselines, plus training and reload checks for DQN and PPO.
- Separate training and evaluation scripts, robustness experiments, and a Streamlit dashboard for comparing saved results.

The simulator uses Python, NumPy, and Gymnasium. DQN and PPO use Stable-Baselines3 and PyTorch. The dashboard uses Streamlit.


## Try the agent replay

From the repository root, install the dashboard dependencies and open Streamlit:

```powershell
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -e ".[dashboard]"
& $projectPython -m streamlit run dashboard/app.py
```

Open **Agent replay**, pick the delivery conditions, and press **Start**. The replay advances one day every 1.5 seconds and loops after Day 30. **Stop** pauses on the current day. You can also use the slider to inspect a particular day.

The repository includes a recorded comparison of DQN, PPO, and order up to. The bundled example runs from a fresh checkout without training or model files.

## Roadmap and status

**Phase 7 — Dashboard and Final Documentation.** The original roadmap is complete. The dashboard and reproduction steps were verified against rebuilt evaluation results.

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



## Reproduce the dashboard from a fresh checkout

Run these commands in PowerShell from the repository root. The project uses a local virtual environment. The published run used Python 3.13.12, Gymnasium 1.4.0, NumPy 2.5.5, Stable-Baselines3 2.9.2, PyTorch 2.15.0 on CPU, and Streamlit 1.68.0.

```powershell
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -e ".[dqn,dashboard,test]"
& $projectPython -m pytest -q

& $projectPython scripts/train_dqn.py
& $projectPython scripts/train_ppo.py
& $projectPython scripts/evaluate_robustness.py

& $projectPython scripts/train_delayed_agents.py
& $projectPython scripts/evaluate_delayed_agents.py
& $projectPython scripts/generate_agent_replay.py

& $projectPython -m streamlit run dashboard/app.py
```

The training commands save the models locally. The evaluation commands create `results/robustness.json` and `results/delayed_robustness.json`, the two files the dashboard reads. The reports contain the settings, seeds, episode results, and model checksums. Generated files under `results/` are ignored by Git.

### Main result

Across the longer-delivery comparison, the hand-written order-up-to policy had the lowest average cost and fewest average missed units. For fixed two-day deliveries, it averaged **254.45 cost** and **56.90 missed units** per 30-day run. The averages for DQN were **292.85** and **83.00**, and for PPO they were **278.78** and **61.33**. The agent figures average three training runs per method. Under variable deliveries, order up to also led on average with a cost of 266.15 and 58.30 missed units. The [evaluation script](scripts/evaluate_delayed_agents.py) reproduces both comparisons and reports results for each model and test seed.

The warehouse simulation covers one product. The supplier confirms an arrival date after each order. These experiments show how the specific trained models handled the tested warehouse conditions. The agents were trained for 4,000 simulated days per run in the longer-delivery experiment. The results apply to the tested models and warehouse settings.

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

The observation is `[available_stock, days_remaining]`. This example gives `[4, 1]` with reward `-10.0`, then `[1, 0]` with reward `-1.0`. The warehouse charges for orders, leftover stock, and missed sales. The [simulator implementation](src/optistock/environments/inventory.py) defines the daily sequence and default costs.


## Try the fixed-quantity baseline

A baseline is a simple ordering rule we can use as a benchmark. This one orders 5 units whenever inventory position is below 4. Inventory position is opening stock plus stock already on the way.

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

The policy subtracts inventory position from 7 and caps the order at the daily limit. It orders zero when the position is at or above 7. With seed 33, the orders are 2, 5, and 2, and the daily rewards are −8, −8, and −4.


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


## Train and reload DQN

With the optional DQN dependencies installed, run:

```powershell
python scripts/train_dqn.py
```

This uses seed 33 to train for 1,000 simulated days, checks that the network weights changed, and writes `results/dqn_smoke.zip`. Run the script again to replace that local checkpoint. The script reloads the saved model and checks its orders against the original model across a 30-day episode with a different seed. The [DQN training script](scripts/train_dqn.py) contains the training and reload settings.


## Evaluate the saved DQN model

After creating the checkpoint with the training script, run:

```powershell
python scripts/evaluate_dqn.py
```

The script uses the saved model and both ordering rules on the same ten 30-day demand scenarios. It prints each scenario's total cost and missed demand, plus an average and sample standard deviation across scenarios.


## Check the PPO connection

PPO uses the same Stable-Baselines3 dependencies as DQN, installed with `python -m pip install -e ".[dqn,test]"`.

```python
from optistock.agents.ppo import create_ppo, most_likely_order
from optistock.environments import InventoryConfig, InventoryEnv

env = InventoryEnv(InventoryConfig(initial_stock=3, episode_days=10, max_order=5))
model = create_ppo(env, seed=33)
observation, _ = env.reset(seed=33)
order = most_likely_order(model, observation)
next_observation, _, _, _, _ = env.step(order)
print("Order:", order, "Next observation:", next_observation.tolist())
print("Training steps:", model.num_timesteps)
env.close()
```

The order is between 0 and 5. The training counter is zero because this checks the connection.


## Train and reload PPO

With the optional reinforcement learning dependencies installed, run:

```powershell
python scripts/train_ppo.py
```

PPO learns from four groups of 250 simulated days using training seed 33. The script checks that the part of the network that chooses orders changed, then saves or replaces the local model at `results/ppo_smoke.zip`. It reloads the model and checks that it chooses the same valid orders as the original model over a 30-day run with seed 1001. The [PPO training script](scripts/train_ppo.py) contains the settings used for this run.


## Compare PPO, DQN, and the ordering rules

After training both agents, run:

```powershell
python scripts/evaluate_ppo.py
```

Both saved agents and the two ordering rules run through the same ten 30-day demand scenarios. The script reports the cost and missed units for each run, plus their averages and sample standard deviations.


## Test policies under harder conditions

After saving both agent checkpoints, run:

```powershell
python scripts/evaluate_robustness.py
```

The script replays 20 matched seeds under standard demand, higher demand, fixed two-day deliveries, and variable one- to three-day deliveries. The saved agents run in the first two cases, which use their original observation format. The traditional rules run in all four cases.

The per-episode results, settings, and checkpoint checksums are saved locally in `results/robustness.json`. The script replaces this report on each run.


## Train and test agents with longer deliveries

With the reinforcement learning dependencies installed, run:

```powershell
python scripts/train_delayed_agents.py
python scripts/evaluate_delayed_agents.py
```

The training script saves three DQN and three PPO models in `results/delayed_models/`. The evaluation runs each saved model and both traditional rules on twenty matched scenarios with variable deliveries and twenty with fixed two-day deliveries. It writes per-episode results and checkpoint checksums to `results/delayed_robustness.json`. Both paths are local and ignored by Git.


## Open the dashboard

Install the optional dashboard dependencies and launch the local Streamlit app:

```powershell
python -m pip install -e ".[dashboard]"
python -m streamlit run dashboard/app.py
```

Choose an experiment and warehouse condition to compare average cost and missed units. For the longer-delivery experiment, expand **See individual training runs** to see how results varied across the three training seeds. If the evaluation files are missing, generate them with the evaluation commands above after training the needed models.


### Rebuild the agent replay

From the repository root, generate the replay after training the longer-delivery models:

```powershell
python scripts/generate_agent_replay.py
```

Open **Agent replay** in the dashboard. Choose variable or fixed two-day delivery, then move the **Day** slider. DQN and PPO trained with seed 5002 face the same 30-day demand sequence as the order-up-to rule. Each panel shows opening stock, already scheduled deliveries, the new order, sales, and next morning's stock.

The dashboard uses `results/agent_replay.json` when available and otherwise opens the bundled replay. To regenerate the public example after retraining, run `python scripts/generate_agent_replay.py --output dashboard/data/agent_replay.json`. Use **Policy comparison** for averages across many scenarios.

## Evaluation protocol

Training, reload checks, and final comparisons use separate seeds. The evaluator compares saved models against traditional baselines on matched demand and supplier scenarios. The reports measure cost and missed units, with averages and variability across runs. The stress tests cover higher demand and longer deliveries.

## Repository layout

| Path | Purpose |
| --- | --- |
| [Simulator](src/optistock/environments/) | Warehouse inventory, demand, costs, and delivery schedules |
| [Ordering rules](src/optistock/baselines/) | Fixed-quantity and order-up-to policies |
| [Learning agents](src/optistock/agents/) | DQN and PPO connections to the simulator |
| [Evaluation](src/optistock/evaluation/) | Replaying matched scenarios and reporting results |
| [Experiment scripts](scripts/) | Training models and generating evaluation reports |
| [Dashboard](dashboard/) | Exploring saved costs and missed sales |
| [Tests](tests/) | Checking simulator behavior, policies, and the dashboard |
