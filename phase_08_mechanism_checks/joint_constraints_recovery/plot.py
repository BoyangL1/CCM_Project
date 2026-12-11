"""Render one PNG separating combined-mechanism and parameter recovery.

The figure uses saved individual sessions only. Every displayed rate is checked
against its session decisions, and intervals are recomputed across seed cohorts.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

FOLDER = Path(__file__).resolve().parent
DELTAS = (0.05, 0.5)
EPSILONS = (0.05, 0.35)
JOINT_SETTINGS = tuple((d, e) for d in DELTAS for e in EPSILONS)
TRUTH = ("baseline", "all_memory", "lapses", "joint")
PREDICTIONS = (*TRUTH, "ambiguous")
LABELS = ("None", "All-memory", "Lapses", "Both", "Ambiguous")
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
    keys = ["generating_mechanism", "delta", "epsilon", "participant", "seed"]
    expected = {("baseline", 0.0, 0.0)}
    expected |= {("all_memory", d, 0.0) for d in DELTAS}
    expected |= {("lapses", 0.0, e) for e in EPSILONS}
    expected |= {("joint", d, e) for d, e in JOINT_SETTINGS}
    if set(map(tuple, sessions[keys[:3]].drop_duplicates().to_numpy())) != expected:
        raise ValueError("Unexpected generating conditions")
    if sessions.duplicated(keys).any():
        raise ValueError("Duplicate participant/seed/condition sessions")
    if not sessions.predicted_mechanism.isin(PREDICTIONS).all():
        raise ValueError("Unknown mechanism prediction")
    reference = None
    for _, group in sessions.groupby(keys[:3]):
        index = set(map(tuple, group[["participant", "seed"]].to_numpy()))
        if reference is None:
            reference = index
        elif index != reference:
            raise ValueError("Conditions must share every participant and seed")
    np.testing.assert_array_equal(
        sessions.mechanism_unique_correct.astype(bool),
        sessions.predicted_mechanism.eq(sessions.generating_mechanism),
    )
    # Validate the two marginal-strength decisions from the actual selected pairs.
    joint = sessions.loc[sessions.generating_mechanism.eq("joint")]
    for row in joint.itertuples():
        pairs = np.asarray(json.loads(row.selected_pairs), dtype=float)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
            raise ValueError("Each joint-family fit must retain its minimizing pairs")
        d_values, e_values = np.unique(pairs[:, 0]), np.unique(pairs[:, 1])
        d_correct = len(d_values) == 1 and np.isclose(
            d_values[0], row.delta, atol=1e-12, rtol=0
        )
        e_correct = len(e_values) == 1 and np.isclose(
            e_values[0], row.epsilon, atol=1e-12, rtol=0
        )
        if (
            bool(row.delta_unique_exact) != d_correct
            or bool(row.epsilon_unique_exact) != e_correct
        ):
            raise AssertionError(
                "Marginal strength decision disagrees with selected pairs"
            )
        if bool(row.parameters_unique_exact) != (d_correct and e_correct):
            raise AssertionError("Pair recovery disagrees with marginal decisions")
        if bool(row.complete_recovery) != (
            row.mechanism_unique_correct and d_correct and e_correct
        ):
            raise AssertionError("Complete recovery must also recover the mechanism")
    return sessions, summary


def _joint_rows(sessions, delta, epsilon):
    return sessions[
        sessions.generating_mechanism.eq("joint")
        & np.isclose(sessions.delta, delta, atol=1e-12, rtol=0)
        & np.isclose(sessions.epsilon, epsilon, atol=1e-12, rtol=0)
    ]


def _checked_rate(sessions, summary, delta, epsilon, metric):
    group = _joint_rows(sessions, delta, epsilon)
    rates = (
        group.assign(value=group[metric].astype(float))
        .groupby("seed")
        .value.mean()
        .to_numpy()
    )
    half = (
        student_t.ppf(0.975, len(rates) - 1) * rates.std(ddof=1) / np.sqrt(len(rates))
    )
    expected = np.array([rates.mean(), rates.mean() - half, rates.mean() + half])
    saved = summary[
        summary.generating_mechanism.eq("joint")
        & np.isclose(summary.delta, delta, atol=1e-12, rtol=0)
        & np.isclose(summary.epsilon, epsilon, atol=1e-12, rtol=0)
        & summary.metric.eq(metric)
    ]
    if len(saved) != 1:
        raise ValueError("Expected one summary row per condition and metric")
    np.testing.assert_allclose(
        saved[["mean", "low", "high"]].iloc[0].to_numpy(float),
        expected,
        atol=1e-12,
        rtol=0,
    )
    return expected * 100


def _heatmap(ax, values, xlabels, ylabels):
    artist = ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    np.testing.assert_array_equal(artist.get_array(), values)
    ax.set_xticks(np.arange(len(xlabels)), xlabels)
    ax.set_yticks(np.arange(len(ylabels)), ylabels)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (row, column), value in np.ndenumerate(values):
        label = f"{value:.1f}" if 0 < value < 99.95 else f"{value:.0f}"
        ax.text(
            column,
            row,
            label,
            ha="center",
            va="center",
            fontsize=11,
            color="white" if value >= 55 else "#202020",
        )
    return artist


def _render(folder, plt):
    sessions, summary = _load(folder)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.3))
        fig.subplots_adjust(
            left=0.105, right=0.91, bottom=0.115, top=0.92, hspace=0.62, wspace=0.35
        )
        titles = (
            "Mechanism recovery",
            "Recovery when both constraints act",
            r"$\delta$ recovery: joint family known",
            r"$\epsilon$ recovery: joint family known",
        )
        for letter, ax, title in zip("ABCD", axes.flat, titles):
            ax.set_title(title, pad=11)
            ax.text(
                -0.16,
                1.08,
                letter,
                transform=ax.transAxes,
                fontsize=13,
                fontweight="bold",
            )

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
        confusion = counts / counts.sum(axis=1, keepdims=True) * 100
        _heatmap(axes[0, 0], confusion, LABELS, LABELS[:4])
        axes[0, 0].set_xlabel("Identified mechanism")
        axes[0, 0].set_ylabel("Generating mechanism")
        audit = {
            "confusion": {"counts": counts.tolist(), "percentages": confusion.tolist()},
            "rate_points": [],
            "strength_maps": {},
        }

        ax = axes[0, 1]
        for offset, metric, label, color, marker in (
            (
                -0.08,
                "mechanism_unique_correct",
                "Both constraints identified",
                "#0072B2",
                "o",
            ),
            (
                0.08,
                "complete_recovery",
                "Mechanism + both rates correct",
                "#D55E00",
                "s",
            ),
        ):
            values = np.array(
                [
                    _checked_rate(sessions, summary, d, e, metric)
                    for d, e in JOINT_SETTINGS
                ]
            )
            mean, low, high = values.T
            points = np.arange(len(JOINT_SETTINGS)) + offset
            drawn = ax.errorbar(
                points,
                mean,
                yerr=[mean - low, high - mean],
                fmt=marker,
                color=color,
                markersize=5.4,
                capsize=3.2,
                elinewidth=1.1,
                label=label,
            )
            np.testing.assert_array_equal(drawn.lines[0].get_ydata(), mean)
            np.testing.assert_allclose(
                np.asarray(drawn.lines[2][0].get_segments())[:, :, 1],
                np.column_stack([low, high]),
                atol=1e-12,
                rtol=0,
            )
            for (delta, epsilon), (estimate, lower, upper) in zip(
                JOINT_SETTINGS, values
            ):
                audit["rate_points"].append(
                    dict(
                        metric=metric,
                        delta=delta,
                        epsilon=epsilon,
                        mean=float(estimate),
                        low=float(lower),
                        high=float(upper),
                    )
                )
        intervals = [r[k] for r in audit["rate_points"] for k in ("low", "high")]
        ax.set_ylim(min(0, min(intervals) - 2), max(103, max(intervals) + 2))
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.4, 3.4)
        ax.set_xticks(
            np.arange(4),
            [f"$\\delta={d:g}$\n$\\epsilon={e:g}$" for d, e in JOINT_SETTINGS],
        )
        ax.set_ylabel("Recovery (%)")
        ax.set_xlabel("Generating rates")
        ax.grid(axis="y", color="#E3E3E3", linewidth=0.6)
        ax.legend(frameon=False, fontsize=8.3, loc="lower right")

        for letter, ax, metric in zip(
            "CD", axes[1], ("delta_unique_exact", "epsilon_unique_exact")
        ):
            matrix = np.array(
                [
                    [
                        _checked_rate(sessions, summary, d, e, metric)[0]
                        for e in EPSILONS
                    ]
                    for d in DELTAS
                ]
            )
            image = _heatmap(
                ax, matrix, [f"{e:g}" for e in EPSILONS], [f"{d:g}" for d in DELTAS]
            )
            ax.set_xlabel(r"Generating lapse rate, $\epsilon$")
            ax.set_ylabel(r"Generating forgetting rate, $\delta$")
            audit["strength_maps"][letter] = dict(
                metric=metric, percentages=matrix.tolist()
            )
        color_axis = fig.add_axes([0.926, 0.115, 0.010, 0.305])
        colorbar = fig.colorbar(image, cax=color_axis, ticks=[0, 50, 100])
        colorbar.set_label("Sessions (%)", labelpad=4, fontsize=9.5)
        colorbar.ax.tick_params(labelsize=8.5, length=3)
        colorbar.outline.set_visible(False)

        fig.canvas.draw()
        renderer, canvas = fig.canvas.get_renderer(), fig.bbox
        for ax in fig.axes:
            for text in (
                ax.title,
                ax.xaxis.label,
                ax.yaxis.label,
                *ax.get_xticklabels(),
                *ax.get_yticklabels(),
                *ax.texts,
            ):
                if text.get_visible() and text.get_text():
                    box = text.get_window_extent(renderer)
                    if (
                        box.x0 < -1
                        or box.y0 < -1
                        or box.x1 > canvas.x1 + 1
                        or box.y1 > canvas.y1 + 1
                    ):
                        raise AssertionError(
                            "Figure text outside canvas: " + text.get_text()
                        )
        destination = folder / "figures/joint_recovery.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=350)
        plt.close(fig)
    return dict(
        file="figures/joint_recovery.png",
        dpi=350,
        pixel_size=[4130, 2555],
        sha256=_hash(destination),
        source_sha256={
            name: _hash(folder / "results" / name)
            for name in ("sessions.csv", "summary.csv")
        },
        heatmap_cells_checked=28,
        rate_points_checked=8,
        intervals_recomputed_from_seed_cohorts=True,
        all_text_within_canvas=True,
    )


def render(folder=FOLDER):
    """Create the final PNG and return numerical and provenance checks."""
    with tempfile.TemporaryDirectory(prefix="ccm_joint_plot_") as temporary:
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
    print(f"Saved {result['file']}; all displayed rates checked.")
