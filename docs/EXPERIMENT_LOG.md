# Experiment Log

Record one entry per run or explicitly identified group of runs. No experiments have been run.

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
