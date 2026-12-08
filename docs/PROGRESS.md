# Project Progress

| Field | Current value |
| --- | --- |
| Current Phase | Phase 1 — Gymnasium Inventory Environment |
| Status | In Progress |
| Implementation | Daily simulator cycle implemented |
| Current Sub-step | Daily cycle implemented and checked |
| Phase Approval Status | Simulator implementation approved and completed. The next verification milestone awaits approval. |
| Approval Required | Yes, before the next sub-step |
| Next Action | Review the simulator walkthrough and await approval for the focused verification milestone. |
| Last Completed Milestone | Gymnasium daily cycle implemented |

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

## Pending tasks

- Phase 0 teaching is complete. The independent learner check remains unverified. The learner approved starting Phase 1 design.
- Await explicit approval for focused simulator verification before the Phase 1 handoff.

## Tests executed and results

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

The initial dependency download was blocked by sandbox networking. The approved retry installed the dependencies in the local virtual environment.
