"""Compact late-trial examples selected for successful free-beta rollouts."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .plot_trajectories import (
    COLORS,
    END,
    GOAL,
    MODELS,
    START,
    TITLES,
    _draw_path,
    _maze_axis,
)


def make_late_success_figures(examples, mazes, output: Path):
    """Render six supplied success-selected cases, preserving their order.

    The first three cases form page 1 and the remaining cases form page 2.
    ``display_seed`` labels the paired sampled session; ``goal_rate`` describes
    all sampled seeds, not the conditional success-selected display subset.
    """
    mazes = np.asarray(mazes)
    if mazes.ndim != 3 or mazes.shape[1:] != (10, 10):
        raise ValueError("Expected original 10-by-10 maze layouts")
    if len(examples) != 6:
        raise ValueError("Expected six selected late-trial cases")
    for example in examples:
        if example["trial"] not in (8, 9, 10):
            raise ValueError("Late-trial examples must use trial 8, 9 or 10")
        if not example["outcomes"]["free"]["reached_goal"]:
            raise ValueError("The selected free-beta path must reach the goal")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "savefig.facecolor": "white",
    }
    names = []
    with plt.rc_context(style):
        for page in range(2):
            fig, axes = plt.subplots(3, 3, figsize=(10.8, 11.8))
            fig.subplots_adjust(
                left=0.12, right=0.985, top=0.92, bottom=0.075, wspace=0.07, hspace=0.27
            )
            fig.suptitle(
                f"Selected successes · {page + 1}/2",
                y=0.98,
                fontsize=15,
                fontweight="medium",
            )
            for row, example in enumerate(examples[page * 3 : (page + 1) * 3]):
                maze = mazes[int(example["maze"]) - 1]
                label = (
                    f"P{example['participant']:02d}\n"
                    f"M{example['maze']:02d} · T{example['trial']:02d}\n"
                    f"seed {example['display_seed']}"
                )
                axes[row, 0].text(
                    -0.09,
                    0.5,
                    label,
                    transform=axes[row, 0].transAxes,
                    ha="right",
                    va="center",
                    fontsize=9,
                    color="#39434D",
                    linespacing=1.6,
                )
                for col, model in enumerate(MODELS):
                    ax = axes[row, col]
                    _maze_axis(ax, maze)
                    _draw_path(ax, example["paths"][model], COLORS[model])
                    if row == 0:
                        ax.set_title(TITLES[col], color=COLORS[model], pad=10)
                    outcome = example["outcomes"][model]
                    status = (
                        "goal"
                        if outcome["reached_goal"]
                        else ("no goal" if model == "human" else "cap")
                    )
                    caption = f"{int(outcome['steps'])} steps · {status}"
                    if model != "human":
                        caption += f"\nGoal: {outcome['goal_rate']:.1%} ({outcome['seed_count']} seeds)"
                    ax.text(
                        0.5,
                        -0.035,
                        caption,
                        transform=ax.transAxes,
                        ha="center",
                        va="top",
                        fontsize=9,
                        color="#40464D",
                        linespacing=1.55,
                    )
            handles = [
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="none",
                    color=START,
                    markersize=6,
                    label="Start",
                ),
                Line2D(
                    [],
                    [],
                    marker="*",
                    linestyle="none",
                    color=GOAL,
                    markersize=9,
                    label="Goal",
                ),
                Line2D(
                    [],
                    [],
                    marker="s",
                    linestyle="none",
                    markerfacecolor="none",
                    markeredgecolor=END,
                    markersize=6,
                    label="End",
                ),
            ]
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.55, 0.012),
                ncol=3,
                frameon=False,
                fontsize=10,
                columnspacing=2,
            )
            name = f"trajectories_late_successes_{page + 1:02d}.png"
            fig.savefig(output / name, dpi=210, facecolor="white")
            plt.close(fig)
            names.append(name)
    return names
