"""Three compact figures for the free-inverse-temperature experiment."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np


FREE_COLOR = "#167D8D"
FIXED_COLOR = "#7C6B8F"
NEGATIVE_COLOR = "#B56B47"
BETA_COLORS = {1.0: "#167D8D", 5.0: "#C08A32", 20.0: "#8661A1"}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.linewidth": 0.7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "savefig.facecolor": "white",
}


def _clean_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("0.45")
    ax.tick_params(width=0.7, color="0.45")
    ax.grid(axis="y", color="0.91", linewidth=0.6)
    ax.set_axisbelow(True)


def _participant_axis(ax, participants):
    ax.set_xlim(float(participants.min()) - 0.7, float(participants.max()) + 0.7)
    ticks = np.unique(np.r_[participants[::3], participants[-1]])
    ax.set_xticks(ticks)
    ax.set_xlabel("Participant")
    _clean_axis(ax)


def _save(fig, output, name):
    fig.savefig(output / name, dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _human_parameters(human, output):
    frame = human.loc[human.fit_scope == "full"].sort_values("participant")
    participants = frame.participant.to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4))
    labels = {"alpha": "Learning rate α", "gamma": "Discount γ"}
    for ax, parameter in zip(axes[:2], ("alpha", "gamma")):
        fixed = frame[f"fixed_{parameter}"].to_numpy(dtype=float)
        free = frame[f"free_{parameter}"].to_numpy(dtype=float)
        for x, before, after in zip(participants, fixed, free):
            ax.plot([x - 0.12, x + 0.12], [before, after], color="0.72", lw=0.8)
        ax.scatter(
            participants - 0.12,
            fixed,
            s=27,
            facecolors="white",
            edgecolors=FIXED_COLOR,
            linewidths=1.1,
            zorder=3,
        )
        ax.scatter(
            participants + 0.12,
            free,
            s=25,
            color=FREE_COLOR,
            edgecolors="none",
            zorder=4,
        )
        ax.set_ylabel(labels[parameter])
        ax.set_ylim(-0.04, 1.04)
        _participant_axis(ax, participants)
    beta = frame.free_beta.to_numpy(dtype=float)
    axes[2].axhline(1, color=FIXED_COLOR, linestyle="--", lw=1.1)
    axes[2].scatter(participants, beta, s=25, color=FREE_COLOR, zorder=3)
    axes[2].set_yscale("log")
    axes[2].set_ylim(
        min(0.7, float(beta.min()) / 1.5), max(1.5, float(beta.max()) * 1.5)
    )
    axes[2].set_ylabel("Inverse temperature β")
    _participant_axis(axes[2], participants)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=FIXED_COLOR,
            label="Fixed β = 1",
        ),
        Line2D([], [], marker="o", linestyle="none", color=FREE_COLOR, label="Free β"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2)
    _save(fig, output, "human_parameters.png")


def _model_comparison(human, output):
    full = human.loc[human.fit_scope == "full"].sort_values("participant")
    train = human.loc[human.fit_scope == "train"].sort_values("participant")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    panels = (
        (full, "delta_bic", "Full-data fit", "ΔBIC"),
        (train, "heldout_gain_per_action", "Held-out prediction", "Δlog L per action"),
    )
    for ax, (frame, column, title, ylabel) in zip(axes, panels):
        x = frame.participant.to_numpy(dtype=float)
        y = frame[column].to_numpy(dtype=float)
        colors = np.where(y >= 0, FREE_COLOR, NEGATIVE_COLOR)
        ax.bar(x, y, color=colors, width=0.72, linewidth=0, zorder=3)
        ax.axhline(0, color="0.3", lw=0.8, zorder=4)
        ax.set_title(title, pad=9)
        ax.set_ylabel(ylabel)
        _participant_axis(ax, x)
    fig.tight_layout(w_pad=2.6)
    _save(fig, output, "model_comparison.png")


def _parameter_recovery(recovery, output):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65))
    for ax, parameter, symbol in zip(axes, ("alpha", "gamma", "beta"), ("α", "γ", "β")):
        for beta, color in BETA_COLORS.items():
            subset = recovery.loc[recovery.beta_true == beta]
            ax.scatter(
                subset[f"{parameter}_true"],
                subset[f"free_{parameter}"],
                color=color,
                s=16,
                alpha=0.26,
                edgecolors="none",
                zorder=3,
            )
        if parameter == "beta":
            values = recovery[["beta_true", "free_beta"]].to_numpy(dtype=float)
            lower = min(0.7, float(values.min()) / 1.5)
            upper = max(30.0, float(values.max()) * 1.5)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_xticks(list(BETA_COLORS))
            ax.xaxis.set_major_formatter(ScalarFormatter())
        else:
            lower, upper = -0.04, 1.04
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
        ax.plot(
            [lower, upper], [lower, upper], color="0.35", linestyle="--", lw=1, zorder=2
        )
        ax.set_xlabel(f"Generating {symbol}")
        ax.set_ylabel(f"Estimated {symbol}")
        ax.set_box_aspect(1)
        _clean_axis(ax)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=color,
            label=f"β = {beta:g}",
            markersize=5,
        )
        for beta, color in BETA_COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2)
    _save(fig, output, "parameter_recovery.png")


def make_plots(human, recovery, output: Path):
    """Render only the three declared PNGs from the saved result-table schema."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not {"full", "train"}.issubset(set(human.fit_scope)) or recovery.empty:
        raise ValueError("Both human fit scopes and recovery results are required")
    beta_values = np.r_[
        human.free_beta.to_numpy(dtype=float), recovery.free_beta.to_numpy(dtype=float)
    ]
    if not np.all(np.isfinite(beta_values) & (beta_values > 0)):
        raise ValueError("Logarithmic beta panels require finite positive estimates")
    with plt.rc_context(STYLE):
        _human_parameters(human, output)
        _model_comparison(human, output)
        _parameter_recovery(recovery, output)
