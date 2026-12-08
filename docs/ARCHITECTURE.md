# Planned Architecture

**Inventory Simulator → Traditional Baselines / RL Agents → Evaluation System → Visualization Dashboard**

The single-product simulator, two traditional policies, and a shared baseline evaluator are implemented. An untrained DQN now connects to the simulator. RL training, broader evaluation, and the dashboard are planned.

| Component | Responsibility |
| --- | --- |
| Inventory simulator | Track on-hand stock, process next-day deliveries and demand, enforce capacity, and expose Gymnasium observations and rewards. See the [simulator design](PHASE_1_SIMULATOR_DESIGN.md). |
| Traditional baselines | Map current inventory and incoming orders to replenishment decisions using interpretable rules such as reorder points. |
| RL agents | Learn replenishment policies through simulator interaction. Expose a policy interface for evaluation and save trained checkpoints with their configuration. |
| Evaluation system | Replay matched scenarios for frozen policies, compute cost and service metrics, aggregate across seeds, and store results with their conditions. |
| Visualization dashboard | Load evaluation artifacts and display policy comparisons, variability, and scenario-level results. |

In each simulated period, a policy reads the available observation and submits an order. The simulator applies its event timing and returns the next observation and reward. The evaluator runs this loop for each policy using matched scenarios and passes the saved results to the dashboard. Training uses its own pipeline and scenario split.

The [project plan](PROJECT_PLAN.md) defines the implementation order. The [decision log](PROJECT_DECISIONS.md) tracks proposals and their trade-offs.
