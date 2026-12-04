from typing import Any

from visualization.compare_policies import (
    VisualComparisonConfig,
    run_visual_comparison,
)
from visualization.layout_plotter import plot_policy_comparison
from visualization.layout_runner import PolicyLayoutRunResult, run_policy_on_graph

# performance_boxplots imports experiments.fr_experiment_settings, which imports this
# package. Importing it eagerly here caused a circular import whenever
# fr_experiment_settings was imported first, so these names are loaded on first use.
_LAZY_FROM_PERFORMANCE_BOXPLOTS = (
    "collect_figure_set1_records",
    "generate_figure_set1",
    "plot_layout_improvement_boxplots",
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_FROM_PERFORMANCE_BOXPLOTS:
        from visualization import performance_boxplots

        return getattr(performance_boxplots, name)
    raise AttributeError(f"module 'visualization' has no attribute {name!r}")


__all__ = [
    "PolicyLayoutRunResult",
    "VisualComparisonConfig",
    "plot_policy_comparison",
    "run_policy_on_graph",
    "run_visual_comparison",
    *_LAZY_FROM_PERFORMANCE_BOXPLOTS,
]
