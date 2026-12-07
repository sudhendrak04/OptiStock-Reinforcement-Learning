# OptiStock Project Plan

**Initial status:** Phase 0 — Reinforcement Learning Fundamentals | Not Started.

## Objective and requirements

Learn how to formulate warehouse replenishment as a sequential decision problem and measure the trade-off between operating cost and service. The simulator will represent uncertain demand, supplier lead times, inventory capacity, and operating costs with reproducible scenarios. Policies will use information available at decision time. Traditional and RL policies will share the same evaluation protocol, with separate training, validation, and test scenarios.

**Planned stack:** Python for the package, NumPy for numerical operations, Gymnasium for the environment, PyTorch and Stable-Baselines3 for RL, Pandas and Matplotlib for evaluation, and Streamlit for the dashboard.

Each phase contains milestones that need explicit approval before work begins. The approval process is defined in [AGENTS.md](../AGENTS.md).

## Phase 0 — Reinforcement Learning Fundamentals

- **Learning objectives:** Define agents, environments, observations, actions, rewards, returns, and Markov decision processes (MDPs).
- **Implementation objectives:** Work through paper examples and draft a candidate inventory MDP.
- **Expected deliverables:** Lesson notes, hand-worked examples, and a draft MDP for Phase 1.
- **Required tests:** Check hand-calculated inventory transitions and discounted returns against the lesson examples.
- **Completion criteria:** Explain a warehouse decision cycle and compute its return independently.
- **Approval checkpoint:** Obtain approval for the first lesson, each later sub-step, and the transition to Phase 1.

## Phase 1 — Gymnasium Inventory Environment

- **Learning objectives:** Understand the Gymnasium reset and step API, stochastic transitions, and replenishment delays.
- **Implementation objectives:** Build a seeded single-item simulator with explicit event timing, inventory balances, and configurable ordering, holding, and shortage costs.
- **Expected deliverables:** Environment, initial configuration, interface documentation, and simulator tests.
- **Required tests:** Check API compliance, reset reproducibility, inventory conservation, delivery timing, capacity boundaries, reward arithmetic, and observations for demand leakage.
- **Completion criteria:** Seeded and hand-calculated trajectories agree with the documented rules, including episode boundaries.
- **Approval checkpoint:** Review simulator behavior and test evidence before requesting Phase 2 approval.

## Phase 2 — Traditional Inventory Strategies

- **Learning objectives:** Understand inventory position, reorder points, and order-up-to levels.
- **Implementation objectives:** Implement a simple reference policy and traditional reorder policies through a common evaluation interface.
- **Expected deliverables:** Baseline policies, documented parameters, and reproducible reference runs.
- **Required tests:** Check threshold boundaries, outstanding orders in inventory position, feasible quantities, and repeatability on fixed scenarios.
- **Completion criteria:** Baselines behave as expected on hand-worked examples and run on the tested simulator.
- **Approval checkpoint:** Review baseline evidence before requesting approval to start DQN work.

## Phase 3 — DQN

- **Learning objectives:** Understand Q-values, Bellman targets, experience replay, target networks, and discrete actions.
- **Implementation objectives:** Define feasible discrete order quantities and build seeded DQN training and separate evaluation against the baselines.
- **Expected deliverables:** DQN configuration, training and evaluation entry points, and recorded runs.
- **Required tests:** Check action mapping, transition compatibility, a short training and checkpoint reload smoke test, and metric parity with baselines.
- **Completion criteria:** A recorded DQN run can be reproduced under documented conditions and evaluated using the shared metrics.
- **Approval checkpoint:** Review DQN results and limitations before requesting Phase 4 approval.

## Phase 4 — PPO

- **Learning objectives:** Understand actor-critic methods, advantages, and the clipped PPO objective.
- **Implementation objectives:** Train and evaluate a PPO policy using the shared environment and comparable scenario conditions.
- **Expected deliverables:** PPO configuration, training and evaluation entry points, and recorded runs.
- **Required tests:** Check action feasibility, a short training and checkpoint reload smoke test, and consistent evaluation metrics.
- **Completion criteria:** A recorded PPO run can be evaluated alongside DQN and traditional policies under documented conditions.
- **Approval checkpoint:** Discuss policy trade-offs and obtain approval before starting Phase 5.

## Phase 5 — Advanced Inventory Constraints

- **Learning objectives:** Understand how capacity, order limits, and variable supplier delays affect feasibility and policy decisions.
- **Implementation objectives:** Add approved constraints incrementally, with configurable settings and explicit transition rules.
- **Expected deliverables:** Constraint configurations, simulator changes, and compatibility notes for policies.
- **Required tests:** Check boundary quantities, interacting constraints, simultaneous deliveries, and regression behavior with extensions disabled.
- **Completion criteria:** Hand-calculated cases and automated tests verify each approved constraint.
- **Approval checkpoint:** Review each constraint before advancing and request approval for Phase 6.

## Phase 6 — Evaluation and Robustness Testing

- **Learning objectives:** Understand held-out evaluation, seed variability, fair comparisons, and stress testing.
- **Implementation objectives:** Freeze policies and compare them on matched held-out scenarios, including changes in demand and supply conditions.
- **Expected deliverables:** Reproducible evaluation suite, experiment logs, and cost and service summaries.
- **Required tests:** Verify scenario separation, seed pairing, metric aggregation on known inputs, and artifact traceability.
- **Completion criteria:** Results report mean and variability, baseline comparisons, scenario conditions, and limitations.
- **Approval checkpoint:** Review the evidence and confirm core experiments work before requesting dashboard approval.

## Phase 7 — Dashboard and Final Documentation

- **Learning objectives:** Explain policy behavior, measured trade-offs, and limitations to a technical audience.
- **Implementation objectives:** Build a Streamlit dashboard from recorded evaluation artifacts and document reproduction steps.
- **Expected deliverables:** Dashboard, final README, and an interview-ready project walkthrough.
- **Required tests:** Smoke-test the dashboard with real artifacts, verify filters match source metrics, and check empty or missing artifact handling.
- **Completion criteria:** A reader can follow the reproduction steps and interpret policy comparisons using traceable results.
- **Approval checkpoint:** Review the dashboard and reproduction steps with the learner before closing the project.
