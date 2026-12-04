from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from textwrap import fill
from typing import List, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.axes import Axes

from visualization.layout_runner import PolicyLayoutRunResult
from utils.paths import prepare_output_file


logger = logging.getLogger(__name__)


PositionDict = Mapping[object, np.ndarray]


def plot_policy_comparison(
    results: List[PolicyLayoutRunResult],
    output_path: str,
    title: str = "Policy layout comparison",
) -> None:
    """
    Plot initial layout and final layouts from multiple policies.

    This version is designed to avoid text overlap:
        - main title is placed at the top
        - subplot titles are short
        - action summaries are placed below each subplot
    """
    if not results:
        raise ValueError("At least one result is required for plotting.")

    output_file = Path(output_path)
    output_file = prepare_output_file(output_file)

    reference = results[0]

    num_panels = 1 + len(results)

    fig_width = max(4.6 * num_panels, 16.0)
    fig_height = 6.8

    fig, axes = plt.subplots(
        1,
        num_panels,
        figsize=(fig_width, fig_height),
        squeeze=False,
        constrained_layout=False,
    )

    axes_row = axes[0]

    graph_info = (
        f"Graph: {reference.graph_id} | "
        f"Family: {reference.family} | "
        f"Size: {reference.size_label} | "
        f"n={reference.graph.number_of_nodes()}, "
        f"m={reference.graph.number_of_edges()}"
    )

    fig.suptitle(
        f"{title}\n{graph_info}",
        fontsize=12,
        y=0.98,
    )

    _draw_graph_layout(
        axis=axes_row[0],
        graph=reference.graph,
        positions=reference.initial_positions,
        title_text=(
            "Initial\n"
            f"score={reference.initial_score:.4f}"
        ),
    )

    _add_bottom_text(
        axis=axes_row[0],
        text="",
    )

    for index, result in enumerate(results, start=1):
        panel_title = (
            f"{result.policy_name}\n"
            f"final={result.final_score:.4f}, "
            f"Δ={result.improvement:+.4f}"
        )

        _draw_graph_layout(
            axis=axes_row[index],
            graph=result.graph,
            positions=result.final_positions,
            title_text=panel_title,
        )

        _add_bottom_text(
            axis=axes_row[index],
            text=_summarize_actions(result.action_sequence),
        )

    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.76,
        bottom=0.18,
        wspace=0.22,
    )

    fig.savefig(output_file, dpi=220, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Saved visual comparison to: {output_file}")


def _draw_graph_layout(
    axis: Axes,
    graph: nx.Graph,
    positions: PositionDict,
    title_text: str,
) -> None:
    """
    Draw one graph layout on one Matplotlib axis.
    """
    axis.set_title(title_text, fontsize=9, pad=10)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")

    pos_2d = {
        node: (
            float(np.asarray(position)[0]),
            float(np.asarray(position)[1]),
        )
        for node, position in positions.items()
    }

    nx.draw_networkx_edges(
        graph,
        pos=pos_2d,
        ax=axis,
        width=0.8,
        alpha=0.65,
    )

    nx.draw_networkx_nodes(
        graph,
        pos=pos_2d,
        ax=axis,
        node_size=45,
        linewidths=0.4,
        edgecolors="black",
    )

    _set_equal_axis_limits(
        axis=axis,
        positions=pos_2d,
    )


def _add_bottom_text(
    axis: Axes,
    text: str,
) -> None:
    """
    Add wrapped action text below each subplot.
    """
    if not text:
        return

    wrapped_text = fill(text, width=34)

    axis.text(
        0.5,
        -0.12,
        wrapped_text,
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=7,
    )


def _set_equal_axis_limits(
    axis: Axes,
    positions: Mapping[object, tuple[float, float]],
) -> None:
    """
    Set equal-looking axis limits with padding.
    """
    if not positions:
        return

    xs = [value[0] for value in positions.values()]
    ys = [value[1] for value in positions.values()]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    x_span = max(1e-9, x_max - x_min)
    y_span = max(1e-9, y_max - y_min)
    span = max(x_span, y_span)

    x_center = 0.5 * (x_min + x_max)
    y_center = 0.5 * (y_min + y_max)

    padding = 0.18 * span

    axis.set_xlim(
        x_center - 0.5 * span - padding,
        x_center + 0.5 * span + padding,
    )

    axis.set_ylim(
        y_center - 0.5 * span - padding,
        y_center + 0.5 * span + padding,
    )


def _summarize_actions(
    action_sequence: List[str],
    max_items: int = 3,
) -> str:
    """
    Return compact action summary for figure annotation.
    """
    if not action_sequence:
        return "actions: none"

    counts = Counter(action_sequence)
    most_common = counts.most_common(max_items)

    parts = [f"{name}×{count}" for name, count in most_common]

    return "actions: " + ", ".join(parts)