"""PNG-only participant occupancy comparisons with explicit shared color scales."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from ccm.data import GOAL


MODEL_ORDER = ("human", "hybrid", "sr", "mb", "mf")
LABELS = ("Human", "Hybrid", "Pure SR", "Model-based", "Model-free")


def _load(folder):
    with np.load(folder / "results/occupancy.npz", allow_pickle=False) as saved:
        probabilities = saved["probabilities"]
        participants = saved["participants"]
        mazes = saved["mazes"]
        models = saved["models"].astype(str)
        counts = saved["counts"]
    if tuple(models) != MODEL_ORDER:
        raise ValueError("Expected human, hybrid, sr, mb, mf model order")
    expected = (len(participants), len(models), len(mazes), 100)
    if probabilities.shape != expected or counts.shape != expected:
        raise ValueError(f"Expected occupancy shape {expected}")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Occupancies must be nonnegative finite probabilities")
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-12)
    np.testing.assert_allclose(
        probabilities, counts / counts.sum(axis=-1, keepdims=True), atol=1e-12
    )
    metrics = pd.read_csv(folder / "results/metrics.csv")
    if metrics.duplicated(["participant", "maze", "model"]).any():
        raise ValueError("Duplicate participant/maze/model metrics")
    return probabilities, participants, mazes, metrics.set_index(["participant", "maze", "model"])


def make_figures(folder, dataset):
    """Write one five-maze/five-model figure per participant and a TV summary.

    ``folder`` contains results/occupancy.npz and results/metrics.csv. Occupancy
    is the fraction of recorded grid-state visits, including repeated states;
    it is not elapsed dwell time. Maze-specific scales are shared by every
    participant and all five columns, with a separate visible colorbar per row.
    """
    folder = Path(folder)
    figures = folder / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    probabilities, participants, mazes, metrics = _load(folder)
    vmax = probabilities.max(axis=(0, 1, 3))
    cmap = plt.colormaps["YlOrRd"].copy()
    cmap.set_bad("#29333c")
    outputs = []
    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    ):
        for p_index, participant in enumerate(participants):
            fig = plt.figure(figsize=(16.5, 16))
            grid = fig.add_gridspec(
                len(mazes),
                6,
                width_ratios=[1, 1, 1, 1, 1, 0.055],
                left=0.075,
                right=0.94,
                top=0.93,
                bottom=0.035,
                wspace=0.15,
                hspace=0.12,
            )
            fig.suptitle(f"Participant {participant:02d}", fontsize=19, x=0.5, y=0.975)
            for m_index, maze in enumerate(mazes):
                walls = dataset.mazes[int(maze) - 1] < 0
                norm = Normalize(vmin=0, vmax=float(vmax[m_index]))
                for model_index, (name, label) in enumerate(zip(MODEL_ORDER, LABELS)):
                    ax = fig.add_subplot(grid[m_index, model_index])
                    density = np.ma.masked_array(
                        probabilities[p_index, model_index, m_index].reshape(10, 10), mask=walls
                    )
                    im = ax.imshow(density, cmap=cmap, norm=norm, interpolation="nearest")
                    ax.scatter(
                        GOAL % 10,
                        GOAL // 10,
                        s=55,
                        marker="*",
                        c="white",
                        edgecolors="#111111",
                        linewidths=0.7,
                        zorder=3,
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if m_index == 0:
                        ax.set_title(label, fontsize=14, pad=13, fontweight="bold")
                    if model_index == 0:
                        ax.set_ylabel(f"Maze {maze}", fontsize=12, labelpad=18)
                color_ax = fig.add_subplot(grid[m_index, -1])
                bar = fig.colorbar(im, cax=color_ax)
                bar.locator = MaxNLocator(nbins=4)
                bar.formatter = PercentFormatter(xmax=1, decimals=1)
                bar.update_ticks()
                bar.set_label("Share of state visits", fontsize=9, labelpad=8)
                bar.ax.tick_params(labelsize=8)
            target = figures / f"participant_{participant:02d}_heatmaps.png"
            fig.savefig(target, dpi=180, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            outputs.append(target)
        outputs.append(_summary(figures, participants, metrics))
    return outputs


def _summary(figures, participants, metrics):
    means = (
        metrics.reset_index()
        .query("model != 'human'")
        .groupby(["participant", "model"])
        .occupancy_tv.mean()
    )
    matrix = means.unstack("model").reindex(index=participants, columns=MODEL_ORDER[1:]).to_numpy()
    if not np.isfinite(matrix).all():
        raise ValueError("Missing participant/model occupancy summary")
    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    for p, row in enumerate(matrix):
        for model, value in enumerate(row):
            ax.text(
                model,
                p,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value > 0.65 else "#222222",
            )
    ax.set_xticks(range(4), LABELS[1:])
    ax.set_yticks(range(len(participants)), [f"P{p:02d}" for p in participants])
    ax.set_ylabel("Participant")
    ax.set_title("Human–model occupancy difference", pad=16)
    fig.colorbar(im, ax=ax, label="Mean TV")
    fig.tight_layout()
    target = figures / "occupancy_similarity_summary.png"
    fig.savefig(target, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target
