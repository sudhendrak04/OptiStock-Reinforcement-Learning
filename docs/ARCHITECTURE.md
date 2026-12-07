# Planned Architecture

**Inventory Simulator → Traditional Baselines / RL Agents → Evaluation System → Visualization Dashboard**

The simulator, policy implementations, evaluation system, and dashboard are all planned. Initialization has created the documentation and package structure.

| Planned component | Responsibility |
| --- | --- |
| Inventory simulator | Maintain on-hand stock and outstanding orders, process deliveries and demand in documented order, enforce constraints, and expose Gymnasium observations, rewards, and episode boundaries. |
| Traditional baselines | Map current inventory and incoming orders to replenishment decisions using interpretable rules such as reorder points. |
| RL agents | Learn replenishment policies through simulator interaction. Expose a policy interface for evaluation and save trained checkpoints with their configuration. |
| Evaluation system | Replay matched scenarios for frozen policies, compute cost and service metrics, aggregate across seeds, and store results with their conditions. |
| Visualization dashboard | Load evaluation artifacts and display policy comparisons, variability, and scenario-level results. |

In each simulated period, a policy reads the available observation and submits an order. The simulator applies its event timing and returns the next observation and reward. The evaluator runs this loop for each policy using matched scenarios and passes the saved results to the dashboard. Training uses its own pipeline and scenario split.

The [project plan](PROJECT_PLAN.md) defines the implementation order. The [decision log](PROJECT_DECISIONS.md) tracks proposals and their trade-offs.
