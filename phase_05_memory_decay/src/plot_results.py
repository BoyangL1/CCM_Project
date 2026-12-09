"""Plot observed summaries from the original-behavior SR decay experiment."""

import argparse
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

PHASE = Path(__file__).resolve().parents[1]
COLORS = ["#34587f", "#288d87", "#6a9f49", "#d29033", "#b44d6b"]
MARKERS = ["o", "s", "^", "D", "v"]


def _array(frame, column):
    return frame[column].to_numpy(dtype=float)


def _intervals(frame, mean, low, high):
    values = [_array(frame, column) for column in (mean, low, high)]
    center, lower, upper = values
    if (
        not np.isfinite(values).all()
        or np.any(lower > center)
        or np.any(upper < center)
    ):
        raise ValueError(f"Invalid {mean} estimates or Monte Carlo intervals")
    return center, lower, upper


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18, zorder=0)
    ax.tick_params(labelsize=10)
    ax.xaxis.labelpad = 10
    ax.yaxis.labelpad = 10


def _canvas(title, subtitle):
    fig, ax = plt.subplots(figsize=(12, 8.2))
    # Keep the x label, figure legend and explanatory footer in separate bands.
    fig.subplots_adjust(left=0.105, right=0.97, top=0.82, bottom=0.35)
    fig.suptitle(title, fontsize=18, fontweight="semibold", y=0.965)
    fig.text(0.5, 0.906, subtitle, ha="center", fontsize=10.3, color="#475569")
    _style(ax)
    return fig, ax


def _legend(fig, ax, ncol):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.235),
        ncol=ncol,
        frameon=False,
        fontsize=10,
    )


def _footer(fig, interval_note, detail):
    fig.text(
        0.5,
        0.115,
        interval_note,
        ha="center",
        fontsize=9.3,
        color="#475569",
        linespacing=1.6,
    )
    fig.text(
        0.5, 0.035, detail, ha="center", fontsize=9.3, color="#475569", linespacing=1.6
    )


def _save(fig, figures, basename):
    path = figures / f"{basename}.png"
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)
    return [path]


def _trial_curves(ax, curves, deltas, mean, low, high):
    for delta, color, marker in zip(deltas, COLORS, MARKERS):
        part = curves[np.isclose(curves.delta, delta)]
        center, lower, upper = _intervals(part, mean, low, high)
        trial = _array(part, "trial")
        ax.fill_between(trial, lower, upper, color=color, alpha=0.12, linewidth=0)
        ax.plot(
            trial,
            center,
            color=color,
            marker=marker,
            markerfacecolor="white",
            markeredgewidth=1.3,
            markersize=6,
            linewidth=1.8,
            label=f"δ = {delta:g}",
            zorder=3,
        )
    ax.set(xlabel="Trial within maze", xticks=np.arange(1, 11), xlim=(0.75, 10.25))


def _delta_points(ax, deltas, center, lower, upper, compact=False):
    ax.plot(deltas, center, color="#697584", linewidth=1.2, zorder=2)
    for delta, mean, low, high, color, marker in zip(
        deltas, center, lower, upper, COLORS, MARKERS
    ):
        ax.errorbar(
            delta,
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt=marker,
            color=color,
            markersize=6 if compact else 8,
            capsize=3 if compact else 5,
            linewidth=1.5,
            markerfacecolor="white",
            markeredgewidth=1.5,
            zorder=4,
        )
    ax.set_xticks(deltas, labels=[f"{delta:g}" for delta in deltas])
    padding = max(float(np.ptp(deltas)) * 0.05, 0.025)
    ax.set_xlim(float(deltas.min()) - padding, float(deltas.max()) + padding)


def make_figures(curves, summary, reference, config, phase=PHASE):
    """Save two main figures and two success diagnostics, as PNG.

    Supplied intervals describe seed-cohort variation conditional on fitted
    parameters, mazes and the fixed human trajectories used by the protocol.
    No smoothing, synthetic bands or monotonic fit is introduced.
    """
    if config.get("baseline_protocol") != "original_behavior_sr_td":
        raise ValueError("Phase 05 figures require the original-behavior SR baseline")
    curves = curves.sort_values(["delta", "trial"])
    summary = summary.sort_values("delta")
    reference = reference.sort_values("trial")
    deltas = np.asarray(config["delta_values"], dtype=float)
    if len(deltas) != 5 or not np.array_equal(deltas, _array(summary, "delta")):
        raise ValueError("Expected the five configured decay values in the summary")
    if not np.array_equal(_array(reference, "trial"), np.arange(1, 11)):
        raise ValueError("The cap-only reference must contain trials 1 through 10")
    for delta in deltas:
        part = curves[np.isclose(curves.delta, delta)]
        if not np.array_equal(_array(part, "trial"), np.arange(1, 11)):
            raise ValueError("Every decay level must contain trials 1 through 10")
        _intervals(part, "mean_epl", "mc_ci95_low", "mc_ci95_high")
        _intervals(part, "success_rate", "success_mc_ci95_low", "success_mc_ci95_high")
    slopes, slope_low, slope_high = _intervals(
        summary, "mean_learning_slope", "mc_ci95_low", "mc_ci95_high"
    )
    success, success_low, success_high = _intervals(
        summary, "success_rate", "success_mc_ci95_low", "success_mc_ci95_high"
    )

    figures = Path(phase) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    baseline = summary[np.isclose(summary.delta, 0)].iloc[0]
    seeds = int(baseline.seed_cohorts)
    cap = int(config["max_steps"])
    subtitle = (
        f"Original behavior SR · ε-greedy · TD(λ = 0.5) · {cap}-transition cap · "
        "fixed fitted α and γ"
    )
    interval_note = (
        f"95% Monte Carlo intervals across {seeds} independent seed cohorts.\n"
        "Conditional on fitted parameters, mazes and the same recorded human histories."
    )
    baseline_note = f"δ = 0 goal-reaching rate: {baseline.success_rate:.2%}."

    fig, ax = _canvas("SR memory decay: EPL across trials", subtitle)
    _trial_curves(ax, curves, deltas, "mean_epl", "mc_ci95_low", "mc_ci95_high")
    ax.plot(
        _array(reference, "trial"),
        _array(reference, "cap_only_epl"),
        color="#56616d",
        linestyle="--",
        linewidth=1.5,
        label=f"Always {cap} steps: cap-only reference",
    )
    ax.set_ylabel("Mean observed EPL (grid transitions)")
    _legend(fig, ax, 3)
    _footer(
        fig,
        interval_note,
        baseline_note + " Incomplete-route EPL uses observed capped path lengths.\n"
        "Changing trial starts can produce an EPL slope; inspect goal-reaching rates alongside it.",
    )
    paths = _save(fig, figures, "epl_by_trial_and_decay")

    fig, ax = _canvas("SR memory decay: learning-curve slope", subtitle)
    _delta_points(ax, deltas, slopes, slope_low, slope_high)
    cap_slope = float(baseline.cap_only_reference_slope)
    ax.axhline(0, color="#7a8491", linestyle=":", linewidth=1.2, label="Zero slope")
    ax.axhline(
        cap_slope,
        color="#56616d",
        linestyle="--",
        linewidth=1.5,
        label=f"Cap-only reference: {cap_slope:.4f}",
    )
    lower, upper = min(float(slope_low.min()), cap_slope, 0.0), max(
        float(slope_high.max()), cap_slope, 0.0
    )
    span = max(upper - lower, 0.05)
    ax.set_ylim(lower - 0.1 * span, upper + 0.08 * span)
    ax.set(
        xlabel="Between-trial memory decay δ",
        ylabel="OLS slope of mean EPL across trials 1–10\n(transitions per trial)",
    )
    local_span = max(float(slope_high.max() - slope_low.min()), 0.001)
    if local_span < 0.35 * span:
        inset = ax.inset_axes([0.51, 0.48, 0.45, 0.39])
        _delta_points(inset, deltas, slopes, slope_low, slope_high, compact=True)
        inset.set_ylim(
            float(slope_low.min()) - 0.18 * local_span,
            float(slope_high.max()) + 0.18 * local_span,
        )
        inset.set_title("Local detail · same estimates and intervals", fontsize=8.5)
        inset.tick_params(labelsize=8)
        inset.grid(axis="y", alpha=0.16)
        inset.yaxis.get_major_formatter().set_useOffset(False)
    _legend(fig, ax, 2)
    _footer(
        fig,
        interval_note,
        "Means are connected as a visual guide; no dose-response pattern is imposed.\n"
        "Decay moves both representations toward the pretrained prior; it need not impair navigation.",
    )
    paths += _save(fig, figures, "learning_slope_vs_decay")

    fig, ax = _canvas("SR memory decay: goal-reaching rate across trials", subtitle)
    _trial_curves(
        ax,
        curves,
        deltas,
        "success_rate",
        "success_mc_ci95_low",
        "success_mc_ci95_high",
    )
    ax.set(ylabel="Goal-reaching rate", ylim=(-0.02, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    _legend(fig, ax, 5)
    _footer(
        fig,
        interval_note,
        f"Success means reaching the grid goal within {cap} transitions. {baseline_note}\n"
        "The simulated and human-history representations each decay once after their respective trial.",
    )
    paths += _save(fig, figures, "success_by_trial_and_decay")

    fig, ax = _canvas("SR memory decay: overall goal-reaching rate", subtitle)
    _delta_points(ax, deltas, success, success_low, success_high)
    ax.axhline(
        float(baseline.success_rate),
        color="#56616d",
        linestyle="--",
        linewidth=1.3,
        label=f"δ = 0 baseline: {baseline.success_rate:.2%}",
    )
    ax.set(
        xlabel="Between-trial memory decay δ",
        ylabel="Goal-reaching rate",
        ylim=(-0.02, 1.02),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    _legend(fig, ax, 1)
    _footer(
        fig,
        interval_note,
        "Each point pools all participants, mazes and trial positions within each seed cohort.\n"
        "Numerical validation does not establish a clinical impairment mechanism; recovery remains FAIL.",
    )
    paths += _save(fig, figures, "success_rate_vs_decay")
    return paths


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    results = PHASE / "results"
    outputs = make_figures(
        pd.read_csv(results / "epl_by_trial_and_decay.csv"),
        pd.read_csv(results / "learning_slope_summary.csv"),
        pd.read_csv(results / "cap_only_reference.csv"),
        json.loads((results / "protocol.json").read_text()),
    )
    for output in outputs:
        print(output)
