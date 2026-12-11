"""Compare participant-bootstrap and seed Monte Carlo intervals in one PNG.

Both interval types use the same point estimate. The figure reads only the
saved summary table and does not resample, simulate, or select outcomes.
"""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
MEMORY_ORDER = ("sr_intact", "sr_impaired", "sr_difference")
MEMORY_LABELS = (
    "Route loss:\nSR intact",
    "Route loss:\nSR forgetting",
    "Difference:\nSR forgetting − intact",
)
JOINT_SETTINGS = ((0.05, 0.05), (0.05, 0.35), (0.5, 0.05), (0.5, 0.35))
INTERVALS = (
    ("bootstrap", "#0072B2", "o", -0.10, 2.0, "95% participant bootstrap"),
    ("seed", "#777777", "s", 0.10, 1.2, "95% seed Monte Carlo"),
)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(folder):
    table = pd.read_csv(folder / "results/summary.csv", float_precision="round_trip")
    keys = ["analysis", "condition_id", "metric"]
    if table.duplicated(keys).any():
        raise ValueError("Duplicate summary estimates")
    required = [
        *keys,
        "estimate",
        "bootstrap_low",
        "bootstrap_high",
        "seed_low",
        "seed_high",
        "n_participants",
        "n_seeds",
    ]
    if not set(required).issubset(table.columns):
        raise ValueError("Missing bootstrap summary fields")
    memory = table[
        table.analysis.eq("memory")
        & table.metric.eq("route_success_loss")
        & table.condition_id.isin(MEMORY_ORDER)
    ].set_index("condition_id")
    if set(memory.index) != set(MEMORY_ORDER):
        raise ValueError("Expected three prespecified memory contrasts")
    memory = memory.loc[list(MEMORY_ORDER)].reset_index()
    panels = [memory]
    for metric in ("mechanism_unique_correct", "complete_recovery"):
        rows = []
        for delta, epsilon in JOINT_SETTINGS:
            group = table[
                table.analysis.eq("recovery")
                & table.metric.eq(metric)
                & table.condition_id.eq(f"joint:d={delta:g}:e={epsilon:g}")
            ]
            if len(group) != 1:
                raise ValueError(
                    "Expected one recovery row per joint setting and metric"
                )
            rows.append(group.iloc[0])
        panels.append(pd.DataFrame(rows).reset_index(drop=True))
    for i, panel in enumerate(panels):
        if not panel.n_participants.eq(18).all():
            raise ValueError("Final figure requires all 18 participant profiles")
        if not panel.n_seeds.eq(100 if i == 0 else 20).all():
            raise ValueError("Unexpected number of retained simulation seeds")
        numeric = panel[
            ["estimate", "bootstrap_low", "bootstrap_high", "seed_low", "seed_high"]
        ].to_numpy(float)
        if not np.isfinite(numeric).all():
            raise ValueError("Nonfinite plotted estimate or interval")
        for prefix, *_ in INTERVALS:
            if (panel[prefix + "_low"] > panel[prefix + "_high"]).any():
                raise ValueError("Reversed interval bounds")
    return panels


def _draw(ax, panel, letter, audit):
    """Draw horizontal intervals and verify the plotted artists exactly."""
    positions = np.arange(len(panel))
    estimate = panel.estimate.to_numpy(float) * 100
    for prefix, color, marker, offset, width, label in INTERVALS:
        low = panel[prefix + "_low"].to_numpy(float) * 100
        high = panel[prefix + "_high"].to_numpy(float) * 100
        y = positions + offset
        bars = ax.hlines(y, low, high, color=color, linewidth=width, zorder=2)
        # Separate markers permit a percentile interval that does not contain
        # its original estimate; unlike xerr, this assumes no symmetric center.
        (points,) = ax.plot(
            estimate,
            y,
            linestyle="none",
            marker=marker,
            markersize=4.8,
            color=color,
            zorder=3,
        )
        np.testing.assert_array_equal(points.get_xdata(), estimate)
        np.testing.assert_array_equal(points.get_ydata(), y)
        segments = np.asarray(bars.get_segments())
        np.testing.assert_allclose(
            segments[:, :, 0], np.column_stack([low, high]), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            segments[:, :, 1], np.column_stack([y, y]), atol=1e-12, rtol=0
        )
        for row, point, lower, upper in zip(panel.itertuples(), estimate, low, high):
            audit.append(
                dict(
                    panel=letter,
                    condition_id=row.condition_id,
                    metric=row.metric,
                    interval=prefix,
                    estimate=float(point),
                    low=float(lower),
                    high=float(upper),
                )
            )
    ax.set_ylim(len(panel) - 0.55, -0.55)
    ax.set_yticks(positions)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.grid(axis="x", color="#E4E4E4", linewidth=0.6, zorder=0)
    ax.spines["left"].set_visible(False)


def _render(folder, plt):
    from matplotlib.lines import Line2D

    panels = _load(folder)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 3, figsize=(12.7, 4.7), gridspec_kw={"width_ratios": [1.18, 1, 1]}
        )
        fig.subplots_adjust(left=0.16, right=0.985, bottom=0.19, top=0.78, wspace=0.58)
        audit = []
        titles = (
            "Route-memory contribution",
            "Mechanism recovery",
            "Complete recovery",
        )
        for letter, ax, panel, title in zip("ABC", axes, panels, titles):
            _draw(ax, panel, letter, audit)
            ax.set_title(title, pad=14)
            ax.text(
                -0.18,
                1.08,
                letter,
                transform=ax.transAxes,
                fontsize=13,
                fontweight="bold",
            )
        axes[0].set_yticklabels(MEMORY_LABELS)
        axes[0].axvline(0, color="#333333", linewidth=0.9, linestyle="--", zorder=1)
        axes[0].set_xlabel("Success loss (percentage points)")
        bounds = (
            panels[0][
                ["bootstrap_low", "bootstrap_high", "seed_low", "seed_high"]
            ].to_numpy(float)
            * 100
        )
        span = max(float(bounds.max() - min(bounds.min(), 0)), 1.0)
        axes[0].set_xlim(
            min(float(bounds.min()), 0) - 0.06 * span, float(bounds.max()) + 0.08 * span
        )
        from matplotlib.ticker import MaxNLocator

        axes[0].xaxis.set_major_locator(MaxNLocator(nbins=4))

        labels = [f"$\\delta={d:g}$, $\\epsilon={e:g}$" for d, e in JOINT_SETTINGS]
        axes[1].set_yticklabels(labels)
        axes[2].set_yticklabels([])
        recovery_bounds = (
            pd.concat(panels[1:])[
                ["bootstrap_low", "bootstrap_high", "seed_low", "seed_high"]
            ].to_numpy(float)
            * 100
        )
        limits = (
            min(0, float(recovery_bounds.min()) - 2),
            max(103, float(recovery_bounds.max()) + 2),
        )
        for ax in axes[1:]:
            ax.set_xlim(*limits)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlabel("Recovery (%)")
        handles = [
            Line2D(
                [0],
                [0],
                color=color,
                marker=marker,
                linewidth=width,
                markersize=4.8,
                label=label,
            )
            for _, color, marker, _, width, label in INTERVALS
        ]
        legend = fig.legend(
            handles=handles,
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.58, 0.98),
            fontsize=10.5,
        )
        fig.canvas.draw()
        renderer, canvas = fig.canvas.get_renderer(), fig.bbox
        text_items = list(legend.get_texts())
        for ax in axes:
            text_items.extend(
                [
                    ax.title,
                    ax.xaxis.label,
                    ax.yaxis.label,
                    *ax.get_xticklabels(),
                    *ax.get_yticklabels(),
                    *ax.texts,
                ]
            )
        for text_item in text_items:
            if not text_item.get_visible() or not text_item.get_text():
                continue
            box = text_item.get_window_extent(renderer)
            if (
                box.x0 < -1
                or box.y0 < -1
                or box.x1 > canvas.x1 + 1
                or box.y1 > canvas.y1 + 1
            ):
                raise AssertionError(
                    "Figure text outside canvas: " + text_item.get_text()
                )
        destination = folder / "figures/participant_bootstrap.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=350)
        plt.close(fig)
    return dict(
        file="figures/participant_bootstrap.png",
        dpi=350,
        pixel_size=[4445, 1645],
        sha256=_hash(destination),
        source_sha256={"summary.csv": _hash(folder / "results/summary.csv")},
        estimates_checked=11,
        interval_artists_checked=22,
        identical_point_estimates_across_interval_types=True,
        all_text_within_canvas=True,
    )


def render(folder=FOLDER):
    """Render one final PNG from the saved table and return its audit."""
    with tempfile.TemporaryDirectory(prefix="ccm_bootstrap_plot_") as temporary:
        os.environ.setdefault("MPLCONFIGDIR", temporary)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return _render(Path(folder), plt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    result = render(args.folder)
    print(f"Saved {result['file']}; all estimates and intervals checked.")
