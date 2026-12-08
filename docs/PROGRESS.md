# Project Progress

| Field | Current value |
| --- | --- |
| Current Phase | Phase 3 — DQN |
| Status | In Progress |
| Implementation | DQN connected to the inventory simulator |
| Current Sub-step | DQN observation and order interface verified |
| Phase Approval Status | DQN connection approved and complete. Training awaits explicit approval. |
| Approval Required | Yes, before the next sub-step |
| Next Action | Await explicit approval for short seeded DQN training and a model save/load check. |
| Last Completed Milestone | DQN simulator connection |

## Completed tasks

- Initialized the project scaffold and documentation. The learner reported committing and pushing it. The local branch was clean and tracking `origin/main` before this lesson.
- Covered the agent, environment, observation, action, policy, reward, and return using a two-day warehouse example.
- Recorded the assumptions and worked arithmetic in the [learning journal](LEARNING_JOURNAL.md).

- Covered the inventory MDP and recorded a candidate state, action, transition, and reward in the learning journal.
- Covered uncertainty, expected cost, and delayed effects using a two-outcome example.
- Covered state and action values and the Bellman relationship using the same warehouse example.
- Clarified the policy action-value formula and covered reward design and episode boundaries.
- Covered exploration, exploitation, and one illustrative Q-learning update.
- Connected the candidate inventory MDP to a complete daily simulator cycle.
- Delivered a plain-language recap of the full project decision cycle.

- Documented the proposed daily sequence, defaults, costs, capacity, and final-day accounting in the [simulator design](PHASE_1_SIMULATOR_DESIGN.md).

- Implemented the single-product Gymnasium simulator, configurable warehouse settings, and a runnable README example.

- Verified the complete 30-day simulator run with fixed orders and replayed it using the same seed.

- Completed the simulator demonstration and documented the five-day walkthrough.

- Implemented and verified the fixed-quantity reorder policy.

- Implemented the order-up-to policy and documented a seeded walkthrough.

- Compared both baselines on two matched demand scenarios and recorded the results.

- Initialized a DQN model and verified that a greedy order can step the simulator.

## Pending tasks

- Phase 0 teaching is complete. The independent learner check remains unverified. The learner approved starting Phase 1 design.
- Await explicit approval for short seeded DQN training and a model save/load check.

## Tests executed and results

- Passed all 37 tests with the optional DQN dependencies installed. The DQN example returned a valid order with zero training steps.

- Passed all 36 tests and executed the shared evaluation example for seeds 33 and 11.

- Passed all 34 tests, including order-up-to target boundaries, order limits, and the three-day simulator trace.

- Passed all 23 tests, including threshold boundaries, rejected configurations, and an exact seeded replay of the first baseline.

- Re-ran the README example, verified the five-day cost of 51, and passed all 14 tests during handoff.

- Passed all 14 pytest cases. The new test checks stock, order accounting, costs, capacity, and final-day handling over two identical 30-day runs.

- Passed all 13 pytest cases, including Gymnasium API checks, seeded replay, inventory and cost arithmetic, capacity, invalid orders, and the final day.
- Ran the README walkthrough and observed demands of 7 and 3 and rewards of −10 and −1.

- Four standalone design checks passed for one-day delivery, holding cost, capacity overflow, and final-day accounting.

- Passed Python checks for a two-day transition, daily rewards of −$10 and −$1, and discounted return of −$10.90.

- Passed decimal-arithmetic checks for the illustrative learning target of −4.7 and updated estimate of −4.94.

- Passed a Python arithmetic check for the illustrative daily reward of −$10.

- Passed exact-fraction arithmetic checks for action values −3.6 and −2.9.

- Passed Python arithmetic checks for expected costs of $4 and $3 in the lesson example.

- Passed three Python checks for illustrative inventory transitions, delivery timing, and rewards.

- Passed Python arithmetic checks for both daily stock balances and rewards and the discounted return of −10.90.
- Initialization checks passed for 15 Markdown links, TOML parsing and package paths, representative Git ignore cases, and a scan for common secret patterns.

## Known bugs and blockers

The initial DQN dependency download was blocked by sandbox networking. The approved retry installed Stable-Baselines3 and PyTorch in the local virtual environment.
