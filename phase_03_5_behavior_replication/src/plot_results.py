"""Plot source-protocol simulations against the release's saved SR behavior.

All curves and intervals come from this phase's saved CSV summaries.
This module never runs simulations or reads Phase 5 results.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


PROTOCOLS = {
    "archived_original": ("Original release: archived SR", "#276b8e", "o"),
    "python_replication": ("Python: original SR protocol", "#c37528", "s"),
}
INTERVAL_NOTE = (
    "Shading: 95% Monte Carlo intervals, conditional on the 18 fitted participants "
    "and 25 fixed mazes.\nThese intervals describe simulation variation, "
    "not uncertainty about the human population."
)


def _values(frame, column):
    return frame[column].to_numpy(dtype=float)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#cbd5e1", alpha=0.45, linewidth=0.7, zorder=0)
    ax.tick_params(labelsize=10)


def _save(fig, figures, name):
    path = figures / f"{name}.png"
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)
    return [path]


def _curves(phase):
    curves = pd.read_csv(phase / "results" / "learning_curves.csv")
    required = {
        "protocol",
        "trial",
        "success_rate",
        "success_ci95_low",
        "success_ci95_high",
        "mean_epl",
        "epl_ci95_low",
        "epl_ci95_high",
        "completed_mean_epl",
        "mean_optimal_path_length",
        "cap_only_epl",
    }
    if not required.issubset(curves.columns):
        raise ValueError(
            f"Missing learning-curve columns: {sorted(required - set(curves.columns))}"
        )
    if set(curves.protocol) != set(PROTOCOLS):
        raise ValueError(
            "Learning curves must contain archived_original and python_replication only"
        )
    result = {}
    for protocol in PROTOCOLS:
        part = curves[curves.protocol == protocol].sort_values("trial")
        if not np.array_equal(_values(part, "trial"), np.arange(1, 11)):
            raise ValueError(
                f"{protocol} requires one summary for each trial 1 through 10"
            )
        finite_columns = required - {"protocol", "completed_mean_epl"}
        if not np.isfinite(part[sorted(finite_columns)].to_numpy(dtype=float)).all():
            raise ValueError(f"{protocol} has nonfinite summaries")
        if not part.success_rate.between(0, 1).all():
            raise ValueError("Success rates must lie in [0, 1]")
        for mean, low, high in (
            ("success_rate", "success_ci95_low", "success_ci95_high"),
            ("mean_epl", "epl_ci95_low", "epl_ci95_high"),
        ):
            if not ((part[low] <= part[mean]) & (part[mean] <= part[high])).all():
                raise ValueError(f"{protocol}: {mean} is outside its supplied interval")
        if np.isinf(_values(part, "completed_mean_epl")).any():
            raise ValueError(
                "Completed-route EPL must be finite or missing when no trial completed"
            )
        result[protocol] = part
    for column in ("mean_optimal_path_length", "cap_only_epl"):
        if not np.allclose(*[_values(result[p], column) for p in PROTOCOLS]):
            raise ValueError(f"Protocols disagree about the shared {column} design")
    return result


def _line(ax, part, protocol, column, interval=None):
    label, color, marker = PROTOCOLS[protocol]
    x = _values(part, "trial")
    if interval is not None:
        low, high = interval
        ax.fill_between(
            x,
            _values(part, low),
            _values(part, high),
            color=color,
            alpha=0.17,
            linewidth=0,
            zorder=1,
        )
    ax.plot(
        x,
        _values(part, column),
        color=color,
        marker=marker,
        linestyle="--" if protocol == "python_replication" else "-",
        markerfacecolor="white",
        markeredgewidth=1.5,
        markersize=6,
        linewidth=1.8,
        label=label,
        zorder=3,
    )


def make_figures(phase: Path):
    """Read Phase 3.5 results and return paths to three PNG/PDF figure pairs."""
    phase = Path(phase)
    curves = _curves(phase)
    figures = phase / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    archived = curves["archived_original"]
    trial = _values(archived, "trial")

    fig, ax = plt.subplots(figsize=(10.6, 7.3))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.33, top=0.83)
    for protocol, part in curves.items():
        _line(
            ax,
            part,
            protocol,
            "success_rate",
            ("success_ci95_low", "success_ci95_high"),
        )
    ax.set(
        xlabel="Trial within maze",
        ylabel="Trials reaching the goal",
        xticks=np.arange(1, 11),
        xlim=(0.75, 10.25),
        ylim=(0, 1.02),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    _style(ax)
    fig.suptitle(
        "Original SR behavior: goal-reaching success",
        fontsize=18,
        fontweight="semibold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.904,
        "ε-greedy policy · TD(λ = 0.5) · source human-history replay · 45-step cap",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.150),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.075,
        INTERVAL_NOTE,
        ha="center",
        fontsize=9,
        color="#475569",
        linespacing=1.5,
    )
    paths = _save(fig, figures, "success_by_trial")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.5))
    fig.subplots_adjust(left=0.065, right=0.975, wspace=0.25, bottom=0.39, top=0.80)
    for protocol, part in curves.items():
        _line(axes[0], part, protocol, "mean_epl", ("epl_ci95_low", "epl_ci95_high"))
        _line(axes[1], part, protocol, "completed_mean_epl")
    axes[0].plot(
        trial,
        _values(archived, "cap_only_epl"),
        linestyle=":",
        linewidth=1.7,
        color="#667381",
        label="Always 45 steps: cap-only reference",
        zorder=2,
    )
    axes[0].set_title(
        "All trials: observed EPL, including timeouts", fontsize=11, pad=12
    )
    axes[1].set_title("Successful trials only: descriptive EPL", fontsize=11, pad=12)
    for ax in axes:
        ax.set(
            xlabel="Trial within maze",
            ylabel="Mean EPL (grid transitions)",
            xticks=np.arange(1, 11),
            xlim=(0.75, 10.25),
        )
        ax.axhline(0, color="#94a3b8", linewidth=0.8, zorder=0)
        ax.set_ylim(bottom=0)
        _style(ax)
    fig.suptitle(
        "Original SR behavior: excess path length",
        fontsize=18,
        fontweight="semibold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.906,
        "EPL = observed agent path length − A* shortest-path length · both measured in grid transitions",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.180),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.135,
        INTERVAL_NOTE,
        ha="center",
        fontsize=9,
        color="#475569",
        linespacing=1.5,
    )
    fig.text(
        0.5,
        0.055,
        "All-trial EPL includes censored paths and can decline when optimal start distances increase.\n"
        "Success-only EPL uses a changing subset of completed trials; read it alongside goal-reaching success.",
        ha="center",
        fontsize=9.2,
        color="#475569",
        linespacing=1.5,
    )
    paths += _save(fig, figures, "epl_by_trial")

    participants = pd.read_csv(
        phase / "results" / "participant_comparison.csv"
    ).sort_values("participant")
    required = {
        "participant",
        "archived_success_rate",
        "python_success_rate",
        "archived_mean_epl",
        "python_mean_epl",
    }
    if not required.issubset(participants.columns):
        raise ValueError(
            f"Missing participant columns: {sorted(required - set(participants.columns))}"
        )
    if not np.array_equal(_values(participants, "participant"), np.arange(1, 19)):
        raise ValueError(
            "Participant comparison must contain the original 18 participants exactly once"
        )
    if not np.isfinite(participants[sorted(required)].to_numpy(dtype=float)).all():
        raise ValueError("Participant comparison contains nonfinite summaries")
    original = _values(participants, "archived_success_rate")
    python = _values(participants, "python_success_rate")
    if np.any(np.r_[original, python] < 0) or np.any(np.r_[original, python] > 1):
        raise ValueError("Participant success rates must lie in [0, 1]")
    ids = _values(participants, "participant")
    fig, axes = plt.subplots(
        1, 2, figsize=(12.8, 6.5), gridspec_kw={"width_ratios": [1.65, 1]}
    )
    fig.subplots_adjust(left=0.065, right=0.97, wspace=0.29, top=0.79, bottom=0.24)
    for values, protocol in (
        (original, "archived_original"),
        (python, "python_replication"),
    ):
        label, color, marker = PROTOCOLS[protocol]
        axes[0].plot(
            ids,
            values,
            color=color,
            marker=marker,
            markersize=5.5,
            linestyle="--" if protocol == "python_replication" else "-",
            linewidth=1.2,
            markerfacecolor="white",
            markeredgewidth=1.3,
            label=label,
        )
    axes[0].set(
        xlabel="Participant parameter set and human history",
        ylabel="Trials reaching the goal",
        xticks=np.arange(1, 19),
        xlim=(0.6, 18.4),
        ylim=(0, 1),
    )
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_title(
        "Participant averages across mazes and trials", fontsize=10.5, pad=12
    )
    _style(axes[0])
    lo = max(0.0, float(min(original.min(), python.min())) - 0.025)
    hi = min(1.0, float(max(original.max(), python.max())) + 0.025)
    axes[1].plot([lo, hi], [lo, hi], linestyle="--", color="#94a3b8", linewidth=1.2)
    axes[1].scatter(
        original,
        python,
        color=PROTOCOLS["python_replication"][1],
        s=34,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )
    axes[1].set(
        xlabel="Original archived success rate",
        ylabel="Python success rate",
        xlim=(lo, hi),
        ylim=(lo, hi),
    )
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1].set_title("Detail: each dot is one participant", fontsize=10.5, pad=12)
    _style(axes[1])
    fig.suptitle(
        "Original SR behavior: participant comparison",
        fontsize=18,
        fontweight="semibold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.892,
        "Same original fitted α and γ for each participant; original replay and trial schedule",
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.04,
        "Descriptive means for the 18 fixed participants. The dashed diagonal marks equality; this is not a parameter-recovery plot.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    paths += _save(fig, figures, "participant_success")
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    for output in make_figures(args.phase):
        print(output)
