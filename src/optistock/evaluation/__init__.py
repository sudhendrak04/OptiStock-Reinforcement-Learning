"""Shared evaluation for inventory ordering policies."""

from .baselines import EpisodeResult, evaluate_baselines

__all__ = ["EpisodeResult", "evaluate_baselines"]
