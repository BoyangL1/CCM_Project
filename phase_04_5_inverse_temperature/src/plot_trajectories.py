"""Compact original-maze comparisons of recorded and sampled trajectories."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np


MODELS = ("human", "original", "free")
COLORS = dict(human="#294A70", original="#7C6B8F", free="#167D8D")
TITLES = ("Recorded human", "Original parameters (β=1)", "New parameters (free β)")
FLOOR, WALL = "#F7F5EF", "#414B59"
START, GOAL, END = "#CA7626", "#2B8650", "#26313B"


def _maze_axis(ax, maze):
    ax.imshow(
        maze < 0,
        cmap=ListedColormap([FLOOR, WALL]),
        vmin=0,
        vmax=1,
        origin="upper",
        interpolation="nearest",
    )
    ax.set(xlim=(-0.5, 9.5), ylim=(9.5, -0.5), aspect="equal")
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_path(ax, states, color):
    states = np.asarray(states, dtype=int)
    if states.ndim != 1 or len(states) == 0 or np.any((states < 0) | (states >= 100)):
        raise ValueError("A displayed path must contain valid zero-based states")
    xy = np.column_stack((states % 10, states // 10))
    ax.plot(
        xy[:, 0],
        xy[:, 1],
        color=color,
        linewidth=1.7,
        alpha=0.88,
        solid_capstyle="round",
        zorder=3,
    )
    # Arrows show direction only; repeated segments retain their true positions.
    stride = max(1, int(np.ceil((len(states) - 1) / 8)))
    for i in range(0, len(states) - 1, stride):
        delta = xy[i + 1] - xy[i]
        middle = 0.5 * (xy[i + 1] + xy[i])
        ax.annotate(
            "",
            xy=middle + 0.16 * delta,
            xytext=middle - 0.12 * delta,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, mutation_scale=7),
            zorder=4,
        )
    ax.scatter(
        *xy[0],
        marker="o",
        s=50,
        color=START,
        edgecolors="white",
        linewidths=0.8,
        zorder=6,
    )
    ax.scatter(
        3,
        3,
        marker="*",
        s=113,
        color=GOAL,
        edgecolors="white",
        linewidths=0.6,
        zorder=7,
    )
    ax.scatter(
        *xy[-1],
        marker="s",
        s=66,
        facecolors="none",
        edgecolors=END,
        linewidths=1.15,
        zorder=8,
    )


def make_trajectory_figures(examples, mazes, output: Path):
    """Save two 3-by-3 comparisons without choosing or altering sampled paths.

    Example dictionaries contain participant/maze/trial IDs (one-based), paths
    keyed by human/original/free (zero-based states), and matching outcome data.
    Both trial groups preserve the supplied example ordering. Parameters, RNG
    rules and interpretation belong in the accompanying README and manifest.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mazes = np.asarray(mazes)
    if mazes.ndim != 3 or mazes.shape[1:] != (10, 10):
        raise ValueError("Expected original 10-by-10 maze layouts")
    if len(examples) != 6:
        raise ValueError("Expected exactly six declared examples")
    names = []
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        for trial in (1, 10):
            selected = [example for example in examples if example["trial"] == trial]
            if len(selected) != 3:
                raise ValueError("Each trial figure requires three declared cases")
            fig, axes = plt.subplots(3, 3, figsize=(10.4, 11.8))
            fig.subplots_adjust(
                left=0.095,
                right=0.985,
                top=0.92,
                bottom=0.075,
                wspace=0.07,
                hspace=0.27,
            )
            fig.suptitle(f"Trial {trial}", y=0.98, fontsize=15, fontweight="medium")
            for row, example in enumerate(selected):
                maze = mazes[int(example["maze"]) - 1]
                axes[row, 0].text(
                    -0.10,
                    0.5,
                    f"P{example['participant']:02d}\nM{example['maze']:02d}",
                    transform=axes[row, 0].transAxes,
                    ha="right",
                    va="center",
                    fontsize=10,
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
                        caption += f"\nGoal: {outcome['goal_rate']:.0%} of seeds"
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
                bbox_to_anchor=(0.54, 0.012),
                ncol=3,
                frameon=False,
                fontsize=10,
                columnspacing=2,
            )
            name = f"trajectories_trial_{trial:02d}.png"
            fig.savefig(output / name, dpi=210, facecolor="white")
            plt.close(fig)
            names.append(name)
    return names
