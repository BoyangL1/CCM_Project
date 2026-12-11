"""Draw the memory-component experiment from its saved estimates and contrasts.

One PNG shows absolute success, within-SR memory losses, revisits, and the
change in memory contribution when SR is impaired. This module never simulates
paths or chooses conditions from their outcomes.
"""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
SCOPES = ("none", "route", "visits", "both")
SCOPE_LABELS = ("None", "Route", "Visits", "Both")
SR_STATES = (
    ("sr_intact", 0.0, "#0072B2", "o", "SR intact"),
    ("sr_impaired", 0.5, "#D55E00", "s", r"SR forgetting ($\delta_{SR}=0.5$)"),
)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_tables(folder):
    """Require the complete prespecified factorial and contrast set."""
    summary = pd.read_csv(folder / "results/summary.csv", float_precision="round_trip")
    contrasts = pd.read_csv(
        folder / "results/contrasts.csv", float_precision="round_trip"
    )
    expected_ids = [f"{state}__{scope}" for state, *_ in SR_STATES for scope in SCOPES]
    if len(summary) != 8 or set(summary.condition_id) != set(expected_ids):
        raise ValueError("Expected exactly the eight memory-factorial conditions")
    if summary.condition_id.duplicated().any():
        raise ValueError("Duplicate factorial conditions")
    summary = summary.set_index("condition_id").loc[expected_ids]
    for state, sr_decay, *_ in SR_STATES:
        for scope in SCOPES:
            row = summary.loc[f"{state}__{scope}"]
            expected = [
                sr_decay,
                0.5 if scope in ("route", "both") else 0.0,
                0.5 if scope in ("visits", "both") else 0.0,
            ]
            np.testing.assert_array_equal(
                row[["sr_decay", "route_decay", "history_decay"]], expected
            )
    for metric in (
        "success",
        "penalized_excess",
        "capped_excess",
        "revisit_rate",
        "reverse_rate",
    ):
        values = summary[[metric, metric + "_low", metric + "_high"]].to_numpy(float)
        _validate_estimates(values[:, 0], values[:, 1], values[:, 2])
    if not contrasts.metric.eq("success_loss").all() or len(contrasts) != 11:
        raise ValueError("Expected eleven success-loss contrasts")
    expected_contrasts = {
        *(("within_sr", scope, sr) for scope in SCOPES[1:] for sr in (0.0, 0.5)),
        *(("difference_in_differences", scope, None) for scope in SCOPES[1:]),
        *(("history_interaction", "both", sr) for sr in (0.0, 0.5)),
    }
    actual = [
        (
            row.kind,
            row.history_scope,
            None if pd.isna(row.sr_decay) else float(row.sr_decay),
        )
        for row in contrasts.itertuples()
    ]
    if len(set(actual)) != len(actual) or set(actual) != expected_contrasts:
        raise ValueError("Missing, duplicate or unexpected factorial contrasts")
    _validate_estimates(contrasts.estimate, contrasts.low, contrasts.high)
    if not contrasts.n_seeds.eq(100).all():
        raise ValueError("Final figures require the complete 100-seed experiment")
    return summary, contrasts


def _validate_estimates(estimate, low, high):
    values = np.column_stack([estimate, low, high]).astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite plotted estimate or interval")
    if np.any(values[:, 1] > values[:, 0] + 1e-12) or np.any(
        values[:, 2] < values[:, 0] - 1e-12
    ):
        raise ValueError("Interval does not contain its estimate")


def _points(ax, x, estimate, low, high, color, marker, panel, labels, audit):
    """Check the actual point and error-bar artists against the source table."""
    estimate, low, high = (
        np.asarray(v, dtype=float) * 100 for v in (estimate, low, high)
    )
    plotted = ax.errorbar(
        x,
        estimate,
        yerr=np.vstack([estimate - low, high - estimate]),
        fmt=marker,
        linestyle="none",
        color=color,
        markersize=5.6,
        capsize=3.2,
        capthick=1.1,
        elinewidth=1.2,
        markeredgewidth=1.0,
        zorder=3,
    )
    np.testing.assert_array_equal(plotted.lines[0].get_ydata(), estimate)
    segments = np.asarray(plotted.lines[2][0].get_segments())
    np.testing.assert_allclose(
        segments[:, :, 1], np.column_stack([low, high]), rtol=0, atol=1e-12
    )
    for name, value, lower, upper in zip(labels, estimate, low, high):
        audit.append(
            dict(
                panel=panel,
                condition=name,
                estimate=float(value),
                low=float(lower),
                high=float(upper),
            )
        )


def _limits(ax, low, high, *, include_zero=False, bounds=None):
    lower, upper = float(np.min(low)), float(np.max(high))
    if include_zero:
        lower, upper = min(0.0, lower), max(0.0, upper)
    padding = max((upper - lower) * 0.18, 0.6)
    lower, upper = lower - padding, upper + padding
    if bounds is not None:
        lower, upper = max(bounds[0], lower), min(bounds[1], upper)
    ax.set_ylim(lower, upper)


def _render(folder, plt):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    summary, contrasts = _load_tables(folder)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8))
        fig.subplots_adjust(
            left=0.105, right=0.985, bottom=0.13, top=0.88, hspace=0.34, wspace=0.32
        )
        audit = []
        for label, ax in zip("ABCD", axes.flat):
            ax.text(
                -0.15,
                1.04,
                label,
                transform=ax.transAxes,
                fontweight="bold",
                fontsize=13,
            )
            ax.grid(axis="y", color="#E2E2E2", linewidth=0.6, zorder=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(direction="out", length=3, width=0.8)
        absolute_specs = [
            (axes[0, 0], "success", "A", "Goal reaching (%)"),
            (axes[1, 0], "revisit_rate", "C", "Revisit moves (%)"),
        ]
        for ax, metric, panel, ylabel in absolute_specs:
            for index, (state, _, color, marker, _) in enumerate(SR_STATES):
                ids = [f"{state}__{scope}" for scope in SCOPES]
                rows = summary.loc[ids]
                _points(
                    ax,
                    np.arange(4) + (index - 0.5) * 0.18,
                    rows[metric],
                    rows[metric + "_low"],
                    rows[metric + "_high"],
                    color,
                    marker,
                    panel,
                    ids,
                    audit,
                )
            ax.set_xticks(np.arange(4), SCOPE_LABELS)
            ax.set_xlim(-0.4, 3.4)
            ax.set_ylabel(ylabel)
            if metric == "success":
                ax.set_ylim(0, 100)
                ax.set_yticks([0, 25, 50, 75, 100])
            else:
                _limits(
                    ax,
                    summary[metric + "_low"] * 100,
                    summary[metric + "_high"] * 100,
                    bounds=(0, 100),
                )
        ax = axes[0, 1]
        within = contrasts[contrasts.kind.eq("within_sr")]
        for index, (state, sr, color, marker, _) in enumerate(SR_STATES):
            rows = (
                within[within.sr_decay.eq(sr)]
                .set_index("history_scope")
                .loc[list(SCOPES[1:])]
            )
            _points(
                ax,
                np.arange(3) + (index - 0.5) * 0.18,
                rows.estimate,
                rows.low,
                rows.high,
                color,
                marker,
                "B",
                [f"{state}__{scope}_loss" for scope in SCOPES[1:]],
                audit,
            )
        ax.axhline(0, color="#666666", linewidth=0.9, linestyle="--", zorder=1)
        ax.set_ylabel("Success loss (pp)\nvs no history decay")
        _limits(ax, within.low * 100, within.high * 100, include_zero=True)
        ax = axes[1, 1]
        difference = (
            contrasts[contrasts.kind.eq("difference_in_differences")]
            .set_index("history_scope")
            .loc[list(SCOPES[1:])]
        )
        _points(
            ax,
            np.arange(3),
            difference.estimate,
            difference.low,
            difference.high,
            "#333333",
            "D",
            "D",
            list(SCOPES[1:]),
            audit,
        )
        ax.axhline(0, color="#666666", linewidth=0.9, linestyle="--", zorder=1)
        ax.set_ylabel("Change in success loss (pp)\nSR forgetting − intact")
        _limits(ax, difference.low * 100, difference.high * 100, include_zero=True)
        for ax in axes[:, 1]:
            ax.set_xticks(np.arange(3), SCOPE_LABELS[1:])
            ax.set_xlim(-0.4, 2.4)
        legend = [
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                linestyle="none",
                markersize=6,
                label=label,
            )
            for _, _, color, marker, label in SR_STATES
        ]
        fig.legend(
            handles=legend,
            loc="upper center",
            bbox_to_anchor=(0.55, 0.98),
            ncol=2,
            frameon=False,
            handletextpad=0.4,
            columnspacing=2.5,
        )
        fig.supxlabel(
            r"Cross-trial history stores decayed ($\delta=0.5$)",
            x=0.55,
            y=0.025,
            fontsize=11,
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in axes.flat:
            if ax.yaxis.label.get_window_extent(renderer).overlaps(
                ax.texts[0].get_window_extent(renderer)
            ):
                raise AssertionError("A y-axis label overlaps its panel letter")
            box = ax.get_tightbbox(renderer)
            if not (
                0 <= box.x0
                and box.x1 <= fig.bbox.width
                and 0 <= box.y0
                and box.y1 <= fig.bbox.height
            ):
                raise AssertionError("An axis label or tick extends beyond the figure")
        output = folder / "figures/memory_components.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=350)
        plt.close(fig)
    return {
        "file": "figures/memory_components.png",
        "dpi": 350,
        "pixel_size": [3640, 2380],
        "sha256": _hash(output),
        "source_sha256": {
            name: _hash(folder / "results" / name)
            for name in ("summary.csv", "contrasts.csv")
        },
        "plotted_points_checked": len(audit),
        "point_and_interval_artists_match_tables": True,
        "all_axis_labels_within_canvas": True,
        "panel_letters_clear_of_axis_labels": True,
    }


def render(folder=FOLDER):
    """Write the final PNG and return its source/value checks for run validation."""
    with tempfile.TemporaryDirectory(prefix="ccm_phase8_plot_") as temporary:
        previous = os.environ.get("MPLCONFIGDIR")
        if previous is None:
            os.environ["MPLCONFIGDIR"] = temporary
        try:
            import matplotlib

            matplotlib.use("Agg")
            from matplotlib import pyplot as plt

            return _render(Path(folder), plt)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder",
        type=Path,
        default=FOLDER,
        help="Experiment directory containing saved results/",
    )
    args = parser.parse_args()
    report = render(args.folder)
    print(
        f"Saved {args.folder / report['file']}; checked {report['plotted_points_checked']} plotted estimates and intervals."
    )


if __name__ == "__main__":
    main()
