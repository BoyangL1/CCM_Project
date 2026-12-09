"""Plot discrete observed EPL separately for trial positions 1 through 10."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from ccm.data import ROOT

GROUPS = [
    ("successful_with_grid_goal", "Successful + grid-goal visit", "#26747c"),
    ("failure_with_grid_goal", "Failed label + grid-goal visit", "#8996a5"),
    ("no_grid_goal", "No grid-goal visit (incomplete)", "#dc8b3a"),
]


def summarize(frame):
    rows = []
    for trial, part in frame.groupby("trial", sort=True):
        successful = (part.success == 1) & part.ever_reached_grid_goal
        for name, subset in [
            ("all_observed", part),
            ("successful_with_grid_goal", part[successful]),
        ]:
            epl = subset.EPL
            rows.append(
                dict(
                    trial=trial,
                    group=name,
                    n=len(subset),
                    mean_epl=epl.mean(),
                    median_epl=epl.median(),
                    p90_epl=epl.quantile(0.9),
                    zero_count=int((epl == 0).sum()),
                    zero_percent=100 * (epl == 0).mean(),
                    near_zero_count=int(epl.between(0, 2).sum()),
                    near_zero_percent=100 * epl.between(0, 2).mean(),
                    above_10_percent=100 * (epl > 10).mean(),
                    negative_epl_count=int((epl < 0).sum()),
                    incomplete_count=int(subset.route_censored.sum()),
                    task_failure_count=int((subset.success == 0).sum()),
                    mean_human_path_length=subset.human_path_length.mean(),
                    mean_optimal_path_length=subset.optimal_path_length.mean(),
                )
            )
    return pd.DataFrame(rows)


def build_histograms(frame):
    low, high = int(frame.EPL.min()), int(frame.EPL.max())
    if not np.allclose(frame.EPL, np.rint(frame.EPL), atol=0):
        raise ValueError("Expected integer-valued grid EPL")
    centers = np.arange(low, high + 1)
    bins = np.arange(low - 0.5, high + 1.5, 1)
    records = []
    for trial, part in frame.groupby("trial", sort=True):
        categories = {
            "successful_with_grid_goal": (part.success == 1)
            & part.ever_reached_grid_goal,
            "failure_with_grid_goal": (part.success == 0) & part.ever_reached_grid_goal,
            "no_grid_goal": ~part.ever_reached_grid_goal,
        }
        counted = 0
        for name, mask in categories.items():
            counts, _ = np.histogram(part.loc[mask, "EPL"], bins=bins)
            counted += int(counts.sum())
            for center, count in zip(centers, counts):
                records.append(
                    dict(
                        trial=trial,
                        category=name,
                        epl=int(center),
                        count=int(count),
                        trial_total=len(part),
                        percent_of_all_records=100 * count / len(part),
                    )
                )
        if counted != len(part):
            raise AssertionError(
                "Every record must belong to exactly one plotted category"
            )
    return centers, pd.DataFrame(records)


def plot_trial(
    ax, trial, summary, histograms, centers, ymax, *, compact=False, zoom=False
):
    bottom = np.zeros(len(centers))
    part = histograms[histograms.trial == trial]
    for name, label, color in GROUPS:
        values = (
            part[part.category == name]
            .sort_values("epl")
            .percent_of_all_records.to_numpy()
        )
        ax.bar(
            centers,
            values,
            width=0.86,
            bottom=bottom,
            color=color,
            linewidth=0,
            label=label,
            zorder=3,
        )
        bottom += values
    ax.axvline(0, color="#172a36", ls="--", lw=1, zorder=4)
    if zoom:
        ax.axvspan(-0.5, 2.5, color="#d9eadf", alpha=0.6, zorder=0)
    ax.set(
        xlim=(-0.5, 10.5) if zoom else (centers[0] - 0.8, centers[-1] + 0.8),
        ylim=(0, ymax),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xticks([0, 2, 4, 6, 8, 10] if zoom else [-10, 0, 10, 20, 30, 40])
    ax.grid(axis="y", alpha=0.2, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    all_row = summary[
        (summary.trial == trial) & (summary.group == "all_observed")
    ].iloc[0]
    complete_row = summary[
        (summary.trial == trial) & (summary.group == "successful_with_grid_goal")
    ].iloc[0]
    ax.set_title(
        f"Trial {int(trial):02d} · n={int(all_row.n)}",
        fontsize=12 if compact else 17,
        pad=10,
    )
    if compact:
        note = (
            f"Mean {all_row.mean_epl:.2f} · median {all_row.median_epl:g}\n"
            f"EPL = 0: {all_row.zero_percent:.1f}%\n"
            f"0 ≤ EPL ≤ 2: {all_row.near_zero_percent:.1f}%\n"
            f"Incomplete: {int(all_row.incomplete_count)}"
        )
    else:
        note = (
            f"All {int(all_row.n)} records\n"
            f"Mean EPL: {all_row.mean_epl:.2f}   |   Median: {all_row.median_epl:g}\n"
            f"EPL = 0: {all_row.zero_percent:.1f}%\n"
            f"0 ≤ EPL ≤ 2: {all_row.near_zero_percent:.1f}%\n"
            f"Incomplete routes: {int(all_row.incomplete_count)}\n\n"
            f"Successful + grid goal only (n={int(complete_row.n)})\n"
            f"Mean EPL: {complete_row.mean_epl:.2f}   |   Median: {complete_row.median_epl:g}\n"
            f"EPL = 0: {complete_row.zero_percent:.1f}%\n"
            f"0 ≤ EPL ≤ 2: {complete_row.near_zero_percent:.1f}%"
        )
    ax.text(
        0.97,
        0.96,
        note,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9 if compact else 10.5,
        linespacing=1.45,
        bbox=dict(
            boxstyle="round,pad=.45", facecolor="white", edgecolor="#e2e8ed", alpha=0.94
        ),
        zorder=5,
    )


def generate_trial_distributions(frame=None):
    phase = ROOT / "phase_02_epl"
    if frame is None:
        frame = pd.read_csv(phase / "results/human_epl.csv")
    if sorted(frame.trial.unique()) != list(range(1, 11)) or len(frame) != 4500:
        raise ValueError("Expected all 4,500 records across trial positions 1–10")
    if not np.array_equal(
        frame.route_censored.to_numpy(), ~frame.ever_reached_grid_goal.to_numpy()
    ):
        raise ValueError("Inconsistent incompleteness flags")
    summary = summarize(frame)
    centers, histograms = build_histograms(frame)
    summary.to_csv(phase / "results/epl_distribution_by_trial_summary.csv", index=False)
    histograms.to_csv(phase / "results/epl_distribution_by_trial_bins.csv", index=False)
    peaks = histograms.groupby(["trial", "epl"]).percent_of_all_records.sum()
    ymax = float(np.ceil((peaks.max() + 4) / 10) * 10)
    legend = [Patch(facecolor=color, label=label) for _, label, color in GROUPS]
    figures = phase / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for trial in range(1, 11):
        fig, ax = plt.subplots(figsize=(10, 6.7))
        fig.subplots_adjust(top=0.88, bottom=0.24, left=0.10, right=0.97)
        plot_trial(ax, trial, summary, histograms, centers, ymax)
        ax.set(
            xlabel="Excess path length (recorded transitions − optimal transitions)",
            ylabel="Percentage of all records in this trial",
        )
        fig.legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.085),
            ncol=3,
            frameon=False,
            fontsize=9,
        )
        fig.text(
            0.5,
            0.035,
            "Common axes and integer-centered 1-step bins; the dashed line marks EPL = 0.\n"
            "Incomplete-route EPL is observed arithmetic, not completed-route efficiency.",
            ha="center",
            fontsize=9,
            color="#475569",
        )
        fig.savefig(
            figures / f"epl_distribution_trial_{trial:02d}.png",
            dpi=180,
            facecolor="white",
        )
        plt.close(fig)
    for zoom, filename, title in [
        (
            False,
            "epl_distribution_by_trial.png",
            "Human EPL distributions across trials 1–10",
        ),
        (
            True,
            "epl_distribution_near_zero_by_trial.png",
            "Near-zero detail across trials 1–10",
        ),
    ]:
        fig, axes = plt.subplots(2, 5, figsize=(20, 9), sharex=True, sharey=True)
        fig.subplots_adjust(
            top=0.86, bottom=0.20, left=0.055, right=0.985, hspace=0.30, wspace=0.15
        )
        for trial, ax in enumerate(axes.flat, 1):
            plot_trial(
                ax, trial, summary, histograms, centers, ymax, compact=True, zoom=zoom
            )
            ax.tick_params(labelbottom=True)
        fig.suptitle(title, fontsize=20, y=0.97, fontweight="semibold")
        subtitle = (
            "EPL 0–10 only; percentages still use all 450 records per trial. Green shading marks EPL 0–2."
            if zoom
            else "Full range retained, including negative incomplete-route values. All panels share the same axes and bins."
        )
        fig.text(0.5, 0.923, subtitle, ha="center", fontsize=11, color="#475569")
        fig.supxlabel("Excess path length (grid transitions)", y=0.135, fontsize=12)
        fig.supylabel("Percentage of all records in this trial", x=0.012, fontsize=12)
        fig.legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.075),
            ncol=3,
            frameon=False,
            fontsize=11,
        )
        fig.text(
            0.5,
            0.027,
            "Annotations use all records. Success labels and grid-goal visits are distinct; incomplete routes are not completed efficiency scores.",
            ha="center",
            fontsize=10,
            color="#475569",
        )
        fig.savefig(figures / filename, dpi=180, facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.subplots_adjust(top=0.78, bottom=0.28, left=0.06, right=0.985, wspace=0.28)
    for ax, metric, title in zip(
        axes,
        ["mean_epl", "zero_percent", "near_zero_percent"],
        ["Mean EPL", "Exactly zero: EPL = 0", "Near zero: 0 ≤ EPL ≤ 2"],
    ):
        for group, color, label, ls in [
            ("all_observed", "#788696", "All observed records", "--"),
            (
                "successful_with_grid_goal",
                "#26747c",
                "Successful + grid-goal visit",
                "-",
            ),
        ]:
            part = summary[summary.group == group]
            ax.plot(
                part.trial,
                part[metric],
                marker="o",
                color=color,
                ls=ls,
                lw=2,
                ms=5,
                label=label,
            )
        ax.set(
            title=title,
            xlabel="Trial within maze",
            xticks=range(1, 11),
            ylim=(0, 10) if metric == "mean_epl" else (0, 100),
        )
        ax.set_ylabel(
            "Transitions"
            if metric == "mean_epl"
            else "Percentage within the labeled group"
        )
        if metric != "mean_epl":
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
    fig.suptitle(
        "Does EPL become more concentrated near zero?",
        fontsize=18,
        y=0.965,
        fontweight="semibold",
    )
    fig.text(
        0.5,
        0.875,
        "The right tail shrinks overall; exact-zero and near-zero proportions fluctuate between trial positions.",
        ha="center",
        fontsize=11,
        color="#475569",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.12),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.045,
        "Descriptive pooled distributions, not an independent-samples significance test.\n"
        "Starts change across trials; the successful subset conditions on outcome and uses a different denominator.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.savefig(figures / "epl_concentration_by_trial.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(
        "Generated 10 individual trial distributions, 2 shared-axis overviews, and 1 concentration summary."
    )
    return summary, histograms


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    generate_trial_distributions()
