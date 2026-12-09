# OptiStock Architecture

**Inventory Simulator → Traditional Baselines / RL Agents → Evaluation System → Visualization Dashboard**

The single-product simulator, two traditional policies, and a shared baseline evaluator are implemented. DQN can train on the simulator, save a model, and run the saved model through the shared evaluator alongside traditional rules. PPO uses the same simulator, reload verification, and comparison report as DQN. Robustness evaluation saves machine-readable episode results and checkpoint checksums. The Streamlit dashboard loads the saved evaluation reports for side-by-side comparison.

| Component | Responsibility |
| --- | --- |
| Inventory simulator | Track on-hand stock, process fixed or variable delivery schedules and demand, enforce capacity, and expose Gymnasium observations and rewards. See the [simulator design](PHASE_1_SIMULATOR_DESIGN.md) and [delivery lead times](PHASE_5_DELIVERY_DESIGN.md). |
| Traditional baselines | Map current inventory and incoming orders to replenishment decisions using interpretable rules such as reorder points. |
| RL agents | Learn replenishment policies through simulator interaction. Expose a policy interface for evaluation and save trained checkpoints with their configuration. |
| Evaluation system | Replay matched scenarios for frozen policies, compute cost and service metrics, aggregate across seeds, and store results with their conditions. |
| Visualization dashboard | Load evaluation artifacts and display policy comparisons, variability, and scenario-level results. |

In each simulated period, a policy reads the available observation and submits an order. The simulator applies its event timing and returns the next observation and reward. The evaluator runs this loop for each policy using matched scenarios and passes the saved results to the dashboard. Training uses its own pipeline and scenario split.

The [project plan](PROJECT_PLAN.md) defines the implementation order. The [decision log](PROJECT_DECISIONS.md) tracks proposals and their trade-offs.
