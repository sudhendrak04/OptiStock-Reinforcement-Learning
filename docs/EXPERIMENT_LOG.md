# Experiment Log

Record one entry per run or explicitly identified group of runs.

## Experiment entry template

| Field | What to record |
| --- | --- |
| Experiment ID | Unique identifier and related run IDs |
| Date | Run date |
| Algorithm | Policy or training algorithm and version |
| Environment configuration | Config path or snapshot, including demand, lead time, constraints, and costs |
| Random seed | Training and evaluation seeds, or the seed list for grouped runs |
| Hyperparameters | Complete settings used, including policy parameters for baselines |
| Training timesteps | Actual timesteps, or not applicable for a fixed policy |
| Evaluation scenarios | Split, scenario IDs, episode counts, and scenario conditions |
| Mean and variability of results | Metrics, units, aggregation level, mean, and variability measure |
| Baseline comparison | Baseline IDs, matched conditions, and observed differences |
| Observations | What happened during the run |
| Limitations | Conditions affecting interpretation or reproducibility |
| Location of saved artifacts | Paths to configurations, checkpoints, metrics, and figures |

## DQN-001 — First training and reload check

| Field | Recorded value |
| --- | --- |
| Date | 2026-12-09 |
| Algorithm | Stable-Baselines3 2.9.2 DQN with PyTorch 2.15.0 on CPU, using one PyTorch thread |
| Environment | Default InventoryConfig. One product, 30 days per episode, 5 starting units, capacity 10, order limit 8, uniform demand from 0 to 8, one-day delivery, and unit costs of 1 for ordering, 1 for holding, and 3 for shortages. |
| Seeds | Training 33, reload verification 1001 |
| Hyperparameters | Library defaults for 2.9.2. Two hidden layers of 64 units with ReLU, learning rate 0.0001, replay buffer capacity 1,000,000, 100 warm-up steps, batch size 32, discount factor 0.99, one update every four steps, and target refresh interval 10,000 steps. Random-order probability decays from 1.0 to 0.05 over the first 10% of training. |
| Training timesteps | 1,000 observed days |
| Verification | One fresh 30-day episode. Compared both models' greedy orders on each observation and checked simulator completion. |
| Result | Network weights changed. The original and reloaded models chose the same valid order on all 30 days. All 37 project tests passed. |
| Limitations | Single training seed and one reload scenario. The run was shorter than the default target-network refresh interval. A separate benchmark is needed for cost, service, and variability comparisons. |
| Saved artifact | `results/dqn_smoke.zip`, ignored by Git and reproducible with `python scripts/train_dqn.py`. |

## DQN-002 — Matched comparison with the two baselines

| Field | Recorded value |
| --- | --- |
| Date | 2026-12-09 |
| Model | The frozen checkpoint from DQN-001, evaluated by choosing its highest-scoring order. |
| Environment | Same default InventoryConfig as DQN-001. Each policy faced ten 30-day episodes. |
| Seeds | Evaluation seeds 2001 through 2010, separate from training seed 33 and reload seed 1001. |
| Baselines | Fixed quantity orders 5 below stock 4. Order up to targets 7 units with a daily order limit of 8. |
| Artifact and reproduction | `results/dqn_smoke.zip`. Run `python scripts/evaluate_dqn.py` for per-seed and summary results. |
| Limits | One training seed and 1,000 training days. Baseline settings were chosen by hand. The reported spread reflects demand scenarios, with no estimate of variation across trained models. |

All figures are per-episode averages ± sample standard deviation across the ten evaluation seeds.

| Policy | Total cost | Missed units |
| --- | ---: | ---: |
| Fixed quantity | 261.10 ± 15.62 | 55.20 ± 5.41 |
| Order up to | 236.80 ± 18.23 | 36.20 ± 6.65 |
| DQN | 263.70 ± 23.25 | 45.20 ± 9.22 |

The order-up-to rule achieved the lowest averages on both measures. The DQN checkpoint was identical before and after repeated evaluation, and the two runs produced identical results.

## PPO-001 — First training and reload check

| Field | Recorded value |
| --- | --- |
| Date | 2026-12-09 |
| Algorithm | Stable-Baselines3 2.9.2 PPO with PyTorch 2.15.0 on CPU, using one PyTorch thread |
| Environment | Same default warehouse configuration as DQN-001 |
| Seeds | Training seed 33 and reload verification seed 1001 |
| Training setup | 1,000 days collected in groups of 250, with minibatches of 50. Other settings use the library defaults, including ten training passes per group, learning rate 0.0003, discount factor 0.99, advantage estimator factor 0.95, and clipping range 0.2. The network uses two 64-unit tanh layers each for the actor and the critic. |
| Verification | Compared the original and reloaded models' most likely orders on each day of one fresh 30-day episode. Checked that orders were valid and the episode ended on day 30. |
| Result | The order-selection weights changed. All 30 orders matched after reload, and all 38 project tests passed. |
| Limits | One training seed and one reload scenario. The run checks the training and checkpoint workflow. A matched comparison will measure costs and missed demand. |
| Saved artifact | `results/ppo_smoke.zip`, ignored by Git and reproducible with `python scripts/train_ppo.py`. |

## PPO-002 — Matched comparison with DQN and the baselines

| Field | Recorded value |
| --- | --- |
| Date | 2026-12-09 |
| Models | PPO-001 and DQN-001, evaluated on CPU using their preferred orders. Each model was trained for 1,000 simulated days with seed 33. |
| Environment | Default warehouse settings. All four policies ran the same ten 30-day scenarios. |
| Scenario seeds | 3001 through 3010. These are separate from the training seed, reload check, and earlier DQN comparison. |
| Baseline settings | Fixed quantity orders 5 below stock 4. Order up to targets 7 with a daily order limit of 8. |
| Reproduction | Run `python scripts/evaluate_ppo.py` with `results/dqn_smoke.zip` and `results/ppo_smoke.zip` from the training scripts. |
| Limits | One short training run per agent, hand-picked baseline settings, and one warehouse configuration. The variation below describes different demand scenarios. |

Figures are per-episode averages ± sample standard deviation.

| Policy | Total cost | Missed units |
| --- | ---: | ---: |
| Fixed quantity | 265.60 ± 21.69 | 56.40 ± 8.04 |
| Order up to | 239.20 ± 17.30 | 38.00 ± 6.68 |
| DQN | 258.80 ± 14.44 | 47.00 ± 9.68 |
| PPO | 336.50 ± 35.20 | 93.40 ± 14.66 |

Order up to led on both averages. The comparison repeated exactly and left both saved models intact. The earlier DQN report retained its published figures. All 38 project tests passed.

## ROBUST-001 — Standard demand, higher demand, and longer deliveries

| Field | Recorded value |
| --- | --- |
| Date | 2026-12-09 |
| Scenarios | Standard uses the default warehouse. Higher demand changes the maximum daily demand from 8 to 12. Two-day delivery sets every order to two days. Variable delivery chooses one to three days per order. The delivery tests use standard demand. |
| Seeds | 4001 through 4020. Each episode lasts 30 days. The seeds are separate from training, reload checks, and earlier comparisons. Policies share the same seed list. |
| Policies | Fixed quantity orders 5 below inventory position 4. Order up to targets 7. DQN-001 and PPO-001 use their preferred orders under standard and higher demand. |
| Reproduction | Run `python scripts/evaluate_robustness.py` with both saved checkpoints. `results/robustness.json` records 240 episode results, scenario settings, and SHA-256 checksums for both checkpoints. |
| Limits | The agents were trained once and use the original one-day observation. The delivery tests compare the traditional policies. Baseline settings stayed fixed across the four scenarios. |

Results show the average per 30-day episode ± sample standard deviation over the 20 demand seeds. Missed units count demand that the warehouse did not serve.

| Scenario | Policy | Total cost | Missed units |
| --- | --- | ---: | ---: |
| Standard | Fixed quantity | 259.25 ± 41.15 | 54.85 ± 15.39 |
| Standard | Order up to | 235.15 ± 30.47 | 36.80 ± 11.62 |
| Standard | DQN | 258.40 ± 33.09 | 47.25 ± 15.50 |
| Standard | PPO | 324.80 ± 43.75 | 88.15 ± 22.04 |
| Higher demand | Fixed quantity | 421.45 ± 65.70 | 111.60 ± 23.15 |
| Higher demand | Order up to | 385.15 ± 61.98 | 89.15 ± 21.58 |
| Higher demand | DQN | 412.80 ± 59.09 | 103.95 ± 22.61 |
| Higher demand | PPO | 494.25 ± 72.36 | 150.85 ± 27.96 |
| Two-day delivery | Fixed quantity | 291.55 ± 44.84 | 74.90 ± 16.46 |
| Two-day delivery | Order up to | 263.70 ± 42.98 | 59.10 ± 15.43 |
| Variable delivery | Fixed quantity | 287.60 ± 44.29 | 73.20 ± 16.22 |
| Variable delivery | Order up to | 268.60 ± 41.00 | 59.70 ± 15.24 |

## ROBUST-002 — Longer delivery comparison with trained agents

| Field | Recorded value |
| --- | --- |
| Date | 2026-12-09 |
| Training conditions | Default warehouse with variable deliveries of one to three days. Three models per algorithm, each trained for 4,000 simulated days on one CPU thread. |
| Seeds | Training 5001, 5002, 5003. Reload checks 5101, 5102, 5103. Final evaluation 6001 through 6020. |
| Settings | Stable-Baselines3 2.9.2 and PyTorch 2.15.0. DQN uses a 4,000-entry replay buffer and refreshes its target network every 250 steps. Other DQN settings match DQN-001. PPO uses 250-day data collections and minibatches of 50, with other settings matching PPO-001. |
| Evaluation | All six trained models and both traditional rules faced twenty matched 30-day scenarios for each of two delivery settings. Fixed two-day observations add a zero for the extra arrival slot to match the trained models' input width. |
| Baselines | Fixed quantity orders 5 below inventory position 4. Order up to targets 7 units. Both use the same daily order limit of 8. |
| Artifacts | Run `python scripts/train_delayed_agents.py`, then `python scripts/evaluate_delayed_agents.py`. Six checkpoints are stored in `results/delayed_models/`, and 320 episode records and checkpoint checksums are stored in `results/delayed_robustness.json`. |
| Limits | Three brief training runs per method with fixed settings. These results apply to the warehouse settings and model versions above. |

The table reports average cost and missed units per 30-day episode. DQN and PPO averages give equal weight to their three training runs.

| Policy | Variable 1–3 days cost / missed units | Fixed 2 days cost / missed units |
| --- | ---: | ---: |
| Fixed quantity | 287.75 / 72.75 | 285.60 / 73.50 |
| Order up to | 266.15 / 58.30 | 254.45 / 56.90 |
| DQN | 296.05 / 83.20 | 292.85 / 83.00 |
| PPO | 277.27 / 63.70 | 278.78 / 61.33 |

Sample standard deviations across the three training-run means for cost and missed units were 29.98 and 20.56 for DQN under variable delivery, and 33.69 and 20.46 under fixed two-day delivery. The corresponding PPO values were 19.34 and 23.08 under variable delivery, and 20.29 and 35.68 under fixed two-day delivery. Per-model variation across test scenarios is printed by the evaluation script and can be calculated from the episode records.

All six models passed save and reload checks. Repeated evaluation reproduced the full report exactly, and all 64 project tests passed.
