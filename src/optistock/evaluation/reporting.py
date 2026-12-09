"""Print comparable costs and missed units for matched episodes."""

from statistics import mean, stdev

from .baselines import EpisodeResult


def print_comparison(results: dict[str, list[EpisodeResult]], *, episode_days: int) -> None:
    """Print a summary and per-seed results for two or more episodes per policy."""
    episode_count = len(next(iter(results.values())))
    print(f"{episode_count} episodes per policy, {episode_days} days each.")
    print(f"{'Policy':<16}{'Cost mean':>11}{'Cost SD':>10}{'Missed mean':>14}{'Missed SD':>12}")
    for name, episodes in results.items():
        costs = [episode.total_cost for episode in episodes]
        missed = [episode.unmet_demand for episode in episodes]
        print(f"{name:<16}{mean(costs):>11.2f}{stdev(costs):>10.2f}"
              f"{mean(missed):>14.2f}{stdev(missed):>12.2f}")

    print()
    print(f"{'Seed':>4}{'Demand':>8}" + "".join(f"{name:>18}" for name in results))
    print(" " * 12 + f"{'cost / missed':>18}" * len(results))
    for episodes in zip(*results.values(), strict=True):
        first = episodes[0]
        if any(
            (episode.seed, episode.total_demand) != (first.seed, first.total_demand)
            for episode in episodes[1:]
        ):
            raise ValueError("Policies must share the same demand scenarios.")
        cells = [f"{episode.total_cost:.2f} / {episode.unmet_demand}" for episode in episodes]
        print(f"{first.seed:>4}{first.total_demand:>8}" + "".join(f"{cell:>18}" for cell in cells))
