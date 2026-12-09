# Project Progress

| Field | Current value |
| --- | --- |
| Current Phase | Phase 7 — Dashboard and Final Documentation |
| Status | Complete |
| Implementation | Dashboard, reproduction instructions, and interview walkthrough complete |
| Current Sub-step | Final project handoff complete |
| Phase Approval Status | Original roadmap complete. A follow-on milestone requires separate approval. |
| Approval Required | Yes, for a new milestone |
| Next Action | Await learner direction for any follow-on work. |
| Last Completed Milestone | Phase 7 final handoff |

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

- Trained DQN for 1,000 days, confirmed weight changes, and saved and reloaded the model.

- Compared the saved DQN model with both baselines on ten fresh demand seeds and recorded the results.

- Initialized PPO and verified that its most likely order can step the simulator.

- Trained PPO for 1,000 simulated days and verified the order-selection weights and saved checkpoint.

- Compared PPO, DQN, and both ordering rules on ten fresh demand scenarios.

- Documented the proposed [longer delivery rules and worked examples](PHASE_5_DELIVERY_DESIGN.md).

- Implemented fixed delivery lead times with upcoming deliveries visible in longer-delay observations.

- Updated both traditional policies to include scheduled deliveries when choosing an order.

- Documented the variable delivery proposal and checked the shared-arrival example.

- Implemented supplier delays that vary by order and verified same-day arrivals, capacity handling, and seeded replay.

- Ran four robustness scenarios and saved the per-episode results, settings, and checkpoint checksums.

- Trained and reloaded three DQN and three PPO models, then compared them with both baselines under two longer-delivery settings.

- Built the dashboard and verified both charts and source numbers across all six scenario views.

- Completed the final README and interview walkthrough and reproduced the project from an empty results folder.

## Pending tasks

- Phase 0 teaching is complete. The independent learner check remains unverified. The learner approved starting Phase 1 design.
- No implementation milestones remain in the original roadmap.

## Tests executed and results

- Reproduced both dashboard reports from an empty results folder using an isolated source copy and the existing dependencies. All 560 episode records matched, all 66 tests passed, and automated checks found both charts in all six dashboard views.

- All 66 tests passed. Automated dashboard checks covered filtering, missing and empty files, and six real scenario views.

- All 64 tests passed. All six models passed reload checks, and the 320-episode comparison replayed exactly.

- All 62 tests passed. Verified all 240 episode records, matched seeds, checkpoint checksums, and exact replay.

- All 62 tests passed, and the one-day evaluation matched the previously published results for all four policies.

- Standalone checks passed for shared arrivals, capacity, final-day accounting, and order-independent demand and supplier draws.

- All 53 tests passed, including the new checks for pending deliveries and existing one-day scenarios.

- All 46 tests passed. The one-day evaluation matched the previously published results for all four policies.

- Four standalone design checks passed for two-day timing, final-day orders, capacity overflow, and the original one-day example.

- Matched comparison repeated exactly with unchanged checkpoints. The earlier DQN report retained its published figures. All 38 tests passed.

- PPO placed identical valid orders before and after reload on all 30 days with verification seed 1001. All 38 tests passed.

- Passed all 38 tests. The PPO check verified six order probabilities, a valid order, and zero training steps.

- Matched evaluation repeated exactly without changing the saved model. All 37 tests passed.

- The original and reloaded DQN models chose identical valid orders across 30 days with verification seed 1001. All 37 tests passed.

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
