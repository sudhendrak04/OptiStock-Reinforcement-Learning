# Technical Decision Log

The entries below record proposed technology choices as of 2026-12-07. Each choice is pending review at the milestone that needs it.

| Decision ID | Date | Problem or context | Alternatives considered | Final choice | Proposed choice and reasoning | Trade-offs |
| --- | --- | --- | --- | --- | --- | --- |
| DEC-001 | 2026-12-07 | Implementation language and numerical operations | Python standard library alone, Julia | Pending | Python and NumPy fit the learning goals and provide readable numerical operations. | NumPy adds a dependency and requires care with array shapes and random state. |
| DEC-002 | 2026-12-07 | Inventory simulator interface | Custom Python interface, Gymnasium | Pending | Gymnasium defines an environment interface that can be shared by policies and checked with standard tools. | Inventory event timing and state design still need explicit project decisions. |
| DEC-003 | 2026-12-07 | DQN and PPO training | Implement algorithms from scratch in PyTorch, use Stable-Baselines3 with PyTorch | Pending | Use Stable-Baselines3 with PyTorch to spend more time on environment design, policy behavior, and evaluation. | Library abstractions hide some internals, which will need separate study. |
| DEC-004 | 2026-12-07 | Aggregate metrics and plot evaluation results | Standard-library CSV with manual summaries, Pandas and Matplotlib | Pending | Pandas supports grouped summaries and Matplotlib supports reproducible plots. | Adds dependencies and requires validation of metric aggregation. |
| DEC-005 | 2026-12-07 | Present policy comparisons interactively | Static reports, Streamlit | Pending | Streamlit can display saved evaluation results using Python. | Adds an app runtime and requires a stable result format. |
