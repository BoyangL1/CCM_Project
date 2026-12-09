"""Plot the 18 saved SR anchor estimates without refitting the hybrid."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_parameters(phase):
    frame = pd.read_csv(phase / "results/sr_parameters.csv").sort_values("participant")
    model = json.loads((phase / "results/model.json").read_text())
    np.testing.assert_array_equal(frame.participant, np.arange(1, 19))
    np.testing.assert_allclose(frame[["alpha", "gamma", "beta"]], model["parameters"], atol=1e-12)
    panels = [
        ("alpha", r"$\alpha$  Learning rate", "#377bb5", (-0.04, 1.02), [0, 0.25, 0.5, 0.75, 1]),
        ("beta", r"$\beta$  SR value sensitivity", "#ba7929", (-1, 32), [0, 10, 20, 30]),
        ("gamma", r"$\gamma$  Discount factor", "#218575", (0.68, 1.045), [0.7, 0.8, 0.9, 1]),
    ]
    with plt.rc_context(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    ):
        fig, axes = plt.subplots(1, 3, figsize=(13, 8.5), sharey=True)
        for ax, (key, title, color, limits, ticks) in zip(axes, panels):
            values = frame[key].to_numpy()
            ax.set(xlim=limits, xticks=ticks, title=title, xlabel="Fitted value")
            ax.set_title(title, pad=28)
            ax.set_yticks(frame.participant, [f"P{i:02d}" for i in frame.participant])
            ax.set_ylim(18.8, 0.2)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="y", color="#e6ebef", linewidth=0.8)
            ax.set_axisbelow(True)
            median = float(np.median(values))
            ax.axvline(median, color=color, alpha=0.5, linestyle="--", linewidth=1)
            ax.scatter(values, frame.participant, s=42, color=color, zorder=3)
            offset = (limits[1] - limits[0]) * 0.027
            for row in frame.itertuples():
                value = getattr(row, key)
                label = f"{value:.2f}" if key == "beta" else f"{value:.4f}"
                ax.text(
                    value + offset, row.participant, label, va="center", fontsize=9, color="#253340"
                )
                if getattr(row, "boundary_" + key):
                    ax.scatter(
                        [value],
                        [row.participant],
                        marker="D",
                        s=55,
                        color="#b53c38",
                        edgecolor="white",
                        zorder=4,
                    )
            ax.text(
                0.5,
                1.02,
                f"Median = {median:.3f}",
                transform=ax.transAxes,
                ha="center",
                fontsize=10,
                color=color,
            )
        axes[0].set_ylabel("Participant (same order in all panels)")
        fig.suptitle("Individual parameters retained in the hybrid model", fontsize=17, y=0.98)
        fig.text(
            0.5,
            0.936,
            "18 participants  |  Fitted to human mazes 1–15  |  Fixed during hybrid evaluation",
            ha="center",
            fontsize=11,
            color="#52616e",
        )
        fig.text(
            0.055,
            0.025,
            "Dashed lines: across-participant medians.  Red diamond: fitted boundary (P06, alpha = 0).\n"
            "Independent x-scales; gamma axis is zoomed. Point estimates only, without confidence intervals.",
            fontsize=10,
            color="#52616e",
        )
        fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.16, wspace=0.22)
        (phase / "figures").mkdir(exist_ok=True)
        target = phase / "figures/participant_alpha_beta_gamma.png"
        fig.savefig(target, dpi=180, bbox_inches="tight")
        plt.close(fig)
    return target


if __name__ == "__main__":
    print(plot_parameters(Path(__file__).resolve().parents[1]))
