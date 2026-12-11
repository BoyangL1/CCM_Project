"""Plot mechanism and strength recovery from saved individual sessions.

The single PNG separates held-out mechanism classification from strength
recovery conditional on knowing the generating family. No paths are simulated.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
FAMILIES = ("sr_forgetting", "all_memory")
TRUE_LEVELS = np.array([0.05, 0.2, 0.5])
GRID = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1])
TRUTH = ("baseline", *FAMILIES)
PREDICTIONS = (*TRUTH, "ambiguous")
COLORS = ("#0072B2", "#D55E00")
LABELS = ("SR-only", "All-memory")
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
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
    sessions = pd.read_csv(
        folder / "results/sessions.csv", float_precision="round_trip"
    )
    summary = pd.read_csv(folder / "results/summary.csv", float_precision="round_trip")
    if "unit" in sessions and not sessions.unit.eq("individual").all():
        raise ValueError("This figure requires individual recovery sessions only")
    keys = ["generating_mechanism", "generating_level", "participant", "seed"]
    if sessions.duplicated(keys).any():
        raise ValueError("Duplicate recovery sessions")
    expected = {("baseline", 0.0)} | {
        (family, float(level)) for family in FAMILIES for level in TRUE_LEVELS
    }
    actual = set(map(tuple, sessions[keys[:2]].drop_duplicates().to_numpy()))
    if actual != expected or not sessions.predicted_mechanism.isin(PREDICTIONS).all():
        raise ValueError("Unexpected generating condition or recovered mechanism")
    reference = None
    for _, group in sessions.groupby(keys[:2]):
        index = set(map(tuple, group[["participant", "seed"]].to_numpy()))
        if reference is None:
            reference = index
        elif index != reference:
            raise ValueError("Conditions must share every participant and seed")
    # Validate the plotted rate against individual classifications, not merely
    # against a second copy of a saved aggregate.
    correct = sessions.predicted_mechanism.eq(sessions.generating_mechanism)
    np.testing.assert_array_equal(
        sessions.mechanism_unique_correct.astype(bool), correct
    )
    for family in FAMILIES:
        for level in TRUE_LEVELS:
            group = sessions[
                sessions.generating_mechanism.eq(family)
                & np.isclose(sessions.generating_level, level, atol=1e-12, rtol=0)
            ]
            selected = group.strength_selected_levels.map(json.loads)
            unique = np.array([v[0] if len(v) == 1 else np.nan for v in selected])
            np.testing.assert_allclose(
                unique, group.strength_unique_value, equal_nan=True
            )
            if not all(
                len(v) and all(np.isclose(GRID, x, atol=1e-12, rtol=0).any() for x in v)
                for v in selected
            ):
                raise ValueError("Recovered strength lies outside the candidate grid")
    return sessions, summary


def _confusion(sessions):
    counts = np.array(
        [
            [
                int(
                    (
                        sessions.generating_mechanism.eq(truth)
                        & sessions.predicted_mechanism.eq(prediction)
                    ).sum()
                )
                for prediction in PREDICTIONS
            ]
            for truth in TRUTH
        ]
    )
    return counts, counts / counts.sum(axis=1, keepdims=True) * 100


def _strength(sessions, family):
    counts = np.zeros((len(TRUE_LEVELS), len(GRID) + 1), dtype=int)
    for row, level in enumerate(TRUE_LEVELS):
        group = sessions[
            sessions.generating_mechanism.eq(family)
            & np.isclose(sessions.generating_level, level, atol=1e-12, rtol=0)
        ]
        for column, estimate in enumerate(GRID):
            counts[row, column] = np.isclose(
                group.strength_unique_value, estimate, atol=1e-12, rtol=0
            ).sum()
        counts[row, -1] = group.strength_unique_value.isna().sum()
        if counts[row].sum() != len(group):
            raise AssertionError("Strength histogram lost or duplicated sessions")
    return counts, counts / counts.sum(axis=1, keepdims=True) * 100


def _heatmap(ax, matrix, xlabels, ylabels, *, small=False):
    artist = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    np.testing.assert_array_equal(artist.get_array(), matrix)
    ax.set_xticks(np.arange(matrix.shape[1]), xlabels)
    ax.set_yticks(np.arange(matrix.shape[0]), ylabels)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (row, column), value in np.ndenumerate(matrix):
        if small and value == 0:
            continue
        label = f"{value:.1f}" if 0 < value < 99.95 else f"{value:.0f}"
        ax.text(
            column,
            row,
            label,
            ha="center",
            va="center",
            color="white" if value >= 55 else "#202020",
            fontsize=8 if small else 10.5,
        )
    return artist


def _render(folder, plt):
    from matplotlib.patches import Rectangle
    from scipy.stats import t as student_t

    sessions, summary = _load(folder)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2))
        fig.subplots_adjust(
            left=0.105, right=0.92, bottom=0.145, top=0.92, hspace=0.70, wspace=0.34
        )
        audit = {"heatmaps": {}, "rate_points": []}
        titles = (
            "Mechanism recovery",
            "Mechanism recovery by strength",
            "Strength recovery: known SR-only family",
            "Strength recovery: known all-memory family",
        )
        for letter, ax, title in zip("ABCD", axes.flat, titles):
            ax.set_title(title, pad=11)
            ax.text(
                -0.15,
                1.08,
                letter,
                transform=ax.transAxes,
                fontsize=13,
                fontweight="bold",
            )

        counts, values = _confusion(sessions)
        image = _heatmap(
            axes[0, 0],
            values,
            ("None", "SR-only", "All-memory", "Ambiguous"),
            ("None", "SR-only", "All-memory"),
        )
        axes[0, 0].set_xlabel("Identified mechanism")
        axes[0, 0].set_ylabel("Generating mechanism")
        audit["heatmaps"]["A"] = {
            "counts": counts.tolist(),
            "percentages": values.tolist(),
        }

        ax = axes[0, 1]
        for family, label, color, marker in zip(FAMILIES, LABELS, COLORS, ("o", "s")):
            rows = summary[
                summary.generating_mechanism.eq(family)
                & summary.metric.eq("mechanism_unique_correct")
            ].sort_values("generating_level")
            np.testing.assert_allclose(
                rows.generating_level, TRUE_LEVELS, atol=1e-12, rtol=0
            )
            estimate, low, high = (
                rows[field].to_numpy(float) * 100 for field in ("mean", "low", "high")
            )
            if not np.isfinite([estimate, low, high]).all():
                raise ValueError("Nonfinite rate or interval")
            for row in rows.itertuples():
                group = sessions[
                    sessions.generating_mechanism.eq(family)
                    & np.isclose(
                        sessions.generating_level,
                        row.generating_level,
                        atol=1e-12,
                        rtol=0,
                    )
                ]
                rates = group.groupby("seed").mechanism_unique_correct.mean().to_numpy()
                half = (
                    student_t.ppf(0.975, len(rates) - 1)
                    * rates.std(ddof=1)
                    / np.sqrt(len(rates))
                )
                expected = [rates.mean(), rates.mean() - half, rates.mean() + half]
                np.testing.assert_allclose(
                    [row.mean, row.low, row.high], expected, atol=1e-12, rtol=0
                )
            drawn = ax.errorbar(
                TRUE_LEVELS,
                estimate,
                yerr=[estimate - low, high - estimate],
                fmt=marker + "-",
                color=color,
                label=label,
                linewidth=1.3,
                markersize=5.4,
                capsize=3.2,
                elinewidth=1.1,
            )
            np.testing.assert_array_equal(drawn.lines[0].get_ydata(), estimate)
            segments = np.asarray(drawn.lines[2][0].get_segments())
            np.testing.assert_allclose(
                segments[:, :, 1], np.column_stack([low, high]), atol=1e-12, rtol=0
            )
            for level, mean, lower, upper in zip(TRUE_LEVELS, estimate, low, high):
                audit["rate_points"].append(
                    dict(
                        family=family,
                        level=float(level),
                        mean=float(mean),
                        low=float(lower),
                        high=float(upper),
                    )
                )
        ax.set_xlabel(r"Generating forgetting rate, $\delta$")
        ax.set_ylabel("Correct mechanism (%)")
        ax.set_xticks(TRUE_LEVELS, [f"{v:g}" for v in TRUE_LEVELS])
        ax.set_xlim(0.02, 0.53)
        interval_values = [r[k] for r in audit["rate_points"] for k in ("low", "high")]
        # Leave room for the marker at 100% and for untruncated Monte Carlo
        # intervals that may extend slightly beyond the probability boundary.
        ax.set_ylim(
            min(0, min(interval_values) - 1), max(103, max(interval_values) + 2)
        )
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
        ax.legend(frameon=False, loc="lower right", fontsize=9.5)

        for letter, ax, family in zip("CD", axes[1], FAMILIES):
            counts, values = _strength(sessions, family)
            image = _heatmap(
                ax,
                values,
                [f"{v:g}" for v in GRID] + ["Amb."],
                [f"{v:g}" for v in TRUE_LEVELS],
                small=True,
            )
            ax.tick_params(axis="x", labelrotation=45, labelsize=8.5)
            ax.set_xlabel(r"Estimated forgetting rate, $\delta$")
            ax.set_ylabel(r"Generating $\delta$")
            for row, level in enumerate(TRUE_LEVELS):
                column = int(
                    np.flatnonzero(np.isclose(GRID, level, atol=1e-12, rtol=0))[0]
                )
                ax.add_patch(
                    Rectangle(
                        (column - 0.48, row - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#202020",
                        linewidth=1.1,
                    )
                )
            audit["heatmaps"][letter] = {
                "counts": counts.tolist(),
                "percentages": values.tolist(),
            }

        color_axis = fig.add_axes([0.935, 0.145, 0.010, 0.285])
        colorbar = fig.colorbar(image, cax=color_axis, ticks=[0, 50, 100])
        colorbar.set_label("Sessions (%)", labelpad=4, fontsize=9.5)
        colorbar.ax.tick_params(labelsize=8.5, length=3)
        colorbar.outline.set_visible(False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        canvas = fig.bbox
        for ax in fig.axes:
            for text in [
                ax.title,
                ax.xaxis.label,
                ax.yaxis.label,
                *ax.get_xticklabels(),
                *ax.get_yticklabels(),
                *ax.texts,
            ]:
                if text.get_visible() and text.get_text():
                    box = text.get_window_extent(renderer)
                    if (
                        box.x0 < -1
                        or box.y0 < -1
                        or box.x1 > canvas.x1 + 1
                        or box.y1 > canvas.y1 + 1
                    ):
                        raise AssertionError(
                            "Figure text lies outside the canvas: " + text.get_text()
                        )
        destination = folder / "figures/recovery.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=350)
        plt.close(fig)
    return dict(
        file="figures/recovery.png",
        dpi=350,
        pixel_size=[4130, 2520],
        sha256=_hash(destination),
        source_sha256={
            name: _hash(folder / "results" / name)
            for name in ("sessions.csv", "summary.csv")
        },
        heatmap_cells_checked=84,
        rate_points_checked=6,
        rate_intervals_recomputed_from_seed_cohorts=True,
        all_text_within_canvas=True,
    )


def render(folder=FOLDER):
    """Render one PNG and return its numerical/provenance audit."""
    with tempfile.TemporaryDirectory(prefix="ccm_recovery_plot_") as temporary:
        os.environ.setdefault("MPLCONFIGDIR", temporary)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return _render(Path(folder), plt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    audit = render(args.folder)
    print(f"Saved {audit['file']}; all plotted values checked.")
