"""Static scientific figures drawn exclusively from saved Phase 7 tables.

All plotted uncertainty is the saved 95% seed-cohort Monte Carlo interval.
No trajectories are regenerated and no result selection occurs while plotting.
"""

from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from phase_07_cognitive_constraints.common import (
    PHASE,
    METRICS,
    digest,
    summarize_cohorts,
)

COLORS = {
    "memory_decay": "#0072B2",
    "limited_planning": "#D55E00",
    "lapses": "#009E73",
    "baseline": "#303030",
    "ambiguous": "#777777",
}
LABELS = {
    "memory_decay": "Memory decay",
    "limited_planning": "Prediction horizon",
    "lapses": "Lapses",
    "baseline": "Baseline",
    "ambiguous": "Ambiguous",
}
MODEL_LABELS = {"pure_sr": "Pure SR", "hybrid": "Local Hybrid"}
SYMBOLS = {
    "memory_decay": r"$\delta$",
    "limited_planning": r"$k$",
    "lapses": r"$\epsilon$",
}
ORDER = ("memory_decay", "limited_planning", "lapses")
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.labelsize": 10.0,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _level_label(mechanism, value):
    if mechanism == "limited_planning":
        return r"$\infty$" if value < 0 else str(int(value))
    return f"{float(value):g}"


def _condition_label(mechanism, value):
    return (
        f"{LABELS[mechanism]} ({SYMBOLS[mechanism]}={_level_label(mechanism, value)})"
    )


def _model_name(folder):
    protocol = folder / "results/protocol.json"
    name = json.loads(protocol.read_text()).get("model")
    if name not in MODEL_LABELS:
        raise ValueError("Phase 7 figures require Pure SR or Local Hybrid results")
    return name


def _read_cohorts(folder):
    source = folder / "results/cohorts.csv"
    return pd.read_csv(source), [source]


def _tested_levels(frame, mechanism):
    values = (
        frame.loc[
            (frame.mechanism == mechanism)
            & (frame.split == "evaluation")
            & (frame.group == "overall"),
            "level",
        ]
        .unique()
        .tolist()
    )
    if mechanism == "limited_planning":
        return sorted(values, key=lambda x: (x >= 0, -x))
    return sorted(values)


def _select(frame, mechanism, level, group, split="evaluation"):
    selected = frame[
        (frame.mechanism == mechanism)
        & np.isclose(frame.level, level)
        & (frame.split == split)
        & (frame.group == group)
    ].copy()
    if selected.empty:
        raise ValueError(
            f"Missing plotted condition: {mechanism}, {level}, {split}, {group}"
        )
    if group == "trial":
        selected["_position"] = pd.to_numeric(selected["bin"])
    elif group == "complexity":
        selected["_position"] = selected["bin"].map(
            {"short": 0, "medium": 1, "long": 2}
        )
    else:
        selected["_position"] = 0
    return selected.sort_values("_position")


def _panel(ax, letter):
    ax.text(
        -0.16,
        1.045,
        letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=11,
        va="bottom",
        ha="left",
    )
    ax.grid(axis="y", color="#E7E7E7", lw=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=3)


def _limits(frames, metric, scale=1.0, zero=False):
    low = min(float(x[metric + "_low"].min()) * scale for x in frames)
    high = max(float(x[metric + "_high"].max()) * scale for x in frames)
    margin = max((high - low) * 0.12, 0.8 if scale == 100 else 0.25)
    return (0.0 if zero else max(0.0, low - margin), high + margin)


def _independent_limits(frame, metric, scale=1.0):
    """Bound a point/interval panel by its own data, retaining every CI endpoint."""
    low = float(frame[metric + "_low"].min()) * scale
    high = float(frame[metric + "_high"].max()) * scale
    margin = max((high - low) * 0.14, 0.001)
    lower = max(0.0, low - margin) if low >= 0.0 else low - margin
    upper = (
        min(100.0, high + margin) if scale == 100.0 and high <= 100.0 else high + margin
    )
    if not lower <= low <= high <= upper:
        raise AssertionError("Independent axis limits exclude a confidence interval")
    return lower, upper


def _numeric_y_ticks(ax):
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)


def _line(
    ax, x, frame, metric, color, audit, scale=1.0, label=None, marker="o", linestyle="-"
):
    y = frame[metric].to_numpy(dtype=float) * scale
    lo = frame[metric + "_low"].to_numpy(dtype=float) * scale
    hi = frame[metric + "_high"].to_numpy(dtype=float) * scale
    if not (np.all(lo <= y + 1e-12) and np.all(hi >= y - 1e-12)):
        raise AssertionError("Saved intervals do not bracket plotted estimates")
    (artist,) = ax.plot(
        x, y, marker=marker, color=color, label=label, linestyle=linestyle, zorder=3
    )
    ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0.0, zorder=2)
    np.testing.assert_array_equal(artist.get_ydata(), y)
    np.testing.assert_array_equal(artist.get_xdata(), np.asarray(x))
    audit.append(np.column_stack([x, y, lo, hi]))
    return artist


def _save(fig, folder, name, arrays, source_paths):
    folder.mkdir(parents=True, exist_ok=True)
    # Layout is also checked on the actual output canvas before saving.
    fig.canvas.draw()
    png = folder / (name + ".png")
    fig.savefig(png, dpi=350, bbox_inches="tight", pad_inches=0.06)
    values = b"".join(np.asarray(a, dtype="<f8").tobytes() for a in arrays)
    source_root = Path(
        os.path.commonpath([str(p.resolve().parent) for p in source_paths])
    )
    result = {
        "name": name,
        "png": str(png.name),
        "png_dpi": 350,
        "source_sha256": {
            str(p.resolve().relative_to(source_root)): digest(p) for p in source_paths
        },
        "plotted_numeric_sha256": hashlib.sha256(values).hexdigest(),
        "plotted_series": len(arrays),
        "numeric_arrays_checked": True,
        "png_sha256": digest(png),
    }
    return result


def dose_response(frame, folder, source_path, model="hybrid"):
    plt = _pyplot()
    fig, axes = plt.subplots(3, 3, figsize=(11.4, 8.2), sharex="col")
    fig.subplots_adjust(
        left=0.085, right=0.985, top=0.925, bottom=0.085, hspace=0.22, wspace=0.34
    )
    audit, axis_limits = [], []
    selected = []
    tested_levels = {m: _tested_levels(frame, m) for m in ORDER}
    for mechanism in ORDER:
        frames = [
            _select(frame, mechanism, level, "overall")
            for level in tested_levels[mechanism]
        ]
        selected.append(pd.concat(frames, ignore_index=True))
    specifications = [
        ("success", "Goal reaching (%)", 100.0),
        ("penalized_excess", "Failure-penalized excess (steps)", 1.0),
        ("revisit_rate", "Revisit moves (%)", 100.0),
    ]
    baseline = _select(frame, "memory_decay", 0.0, "overall").iloc[0]
    for row, (metric, ylabel, scale) in enumerate(specifications):
        for col, mechanism in enumerate(ORDER):
            ax = axes[row, col]
            _panel(ax, chr(65 + 3 * row + col))
            part = selected[col]
            x = np.arange(len(part))
            _line(ax, x, part, metric, COLORS[mechanism], audit, scale=scale)
            ax.axhline(
                float(baseline[metric]) * scale,
                color=COLORS["baseline"],
                linestyle=":",
                lw=1.1,
            )
            ax.plot(
                x[0],
                part[metric].iloc[0] * scale,
                marker="D",
                linestyle="none",
                markerfacecolor="white",
                markeredgecolor=COLORS["baseline"],
                markeredgewidth=1.2,
                markersize=5.3,
                zorder=5,
                clip_on=False,
            )
            ylim = _independent_limits(part, metric, scale)
            ax.set_ylim(*ylim)
            _numeric_y_ticks(ax)
            axis_limits.append(
                {"mechanism": mechanism, "metric": metric, "limits": list(ylim)}
            )
            ax.set_xlim(-0.22, len(part) - 0.78)
            ax.set_xticks(
                x, [_level_label(mechanism, v) for v in tested_levels[mechanism]]
            )
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(LABELS[mechanism], pad=10.0)
            if row == 2:
                axis_label = {
                    "memory_decay": r"Decay per trial, $\delta$",
                    "limited_planning": r"Prediction horizon, $k$ (transitions)",
                    "lapses": r"Lapse probability, $\epsilon$",
                }[mechanism]
                ax.set_xlabel(axis_label, labelpad=7.0)
    from matplotlib.lines import Line2D

    fig.legend(
        [
            Line2D(
                [],
                [],
                color=COLORS["baseline"],
                linestyle=":",
                marker="D",
                markerfacecolor="white",
                markersize=5,
            )
        ],
        [MODEL_LABELS[model] + " baseline"],
        loc="upper right",
        bbox_to_anchor=(0.99, 1.002),
        frameon=False,
    )
    fig.text(0.085, 0.982, "Independent y scales", fontsize=9.0, va="top")
    report = _save(fig, folder, "dose_response", audit, [source_path])
    report.update(
        independent_y_axes=True,
        axis_limits=axis_limits,
        axis_scale_note="Compare numeric values, not visual distances across panels.",
        all_confidence_intervals_within_axes=True,
    )
    plt.close(fig)
    return report


def lapse_effects(frame, folder, source_path, model="hybrid"):
    """Show all lapse settings, including path habits, using validated cohort CIs."""
    plt = _pyplot()
    levels = _tested_levels(frame, "lapses")
    part = pd.concat(
        [_select(frame, "lapses", level, "overall") for level in levels],
        ignore_index=True,
    )
    if not levels or levels[0] != 0.0:
        raise AssertionError("The lapse figure requires its unconstrained baseline")
    x = np.asarray(levels, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.85, wspace=0.38)
    specifications = [
        ("success", "Goal reaching (%)"),
        ("revisit_rate", "Revisit moves (%)"),
        ("reverse_rate", "Immediate reversals (%)"),
    ]
    audit, axis_limits = [], []
    for col, (metric, ylabel) in enumerate(specifications):
        ax = axes[col]
        _panel(ax, chr(65 + col))
        _line(ax, x, part, metric, COLORS["lapses"], audit, scale=100.0)
        baseline = float(part[metric].iloc[0]) * 100.0
        ax.axhline(baseline, color=COLORS["baseline"], linestyle=":", lw=1.1)
        ax.plot(
            0.0,
            baseline,
            marker="D",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=COLORS["baseline"],
            markeredgewidth=1.2,
            markersize=5.3,
            zorder=5,
            clip_on=False,
        )
        ylim = _independent_limits(part, metric, 100.0)
        ax.set_ylim(*ylim)
        _numeric_y_ticks(ax)
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks(np.linspace(0.0, 1.0, 6))
        ax.set_xlabel(r"Lapse probability, $\epsilon$", labelpad=7.0)
        ax.set_ylabel(ylabel)
        axis_limits.append({"metric": metric, "limits": list(ylim)})
    from matplotlib.lines import Line2D

    fig.legend(
        [
            Line2D(
                [],
                [],
                color=COLORS["baseline"],
                linestyle=":",
                marker="D",
                markerfacecolor="white",
                markersize=5,
            )
        ],
        [MODEL_LABELS[model] + " baseline"],
        loc="upper right",
        bbox_to_anchor=(0.99, 1.002),
        frameon=False,
    )
    report = _save(fig, folder, "lapse_effects", audit, [source_path])
    report.update(
        levels=levels,
        metrics=[name for name, _ in specifications],
        split="evaluation",
        group="overall",
        independent_y_axes=True,
        x_axis="Actual lapse probabilities; linear numeric spacing.",
        axis_limits=axis_limits,
        all_confidence_intervals_within_axes=True,
        uncertainty_unit="independent seed cohorts; fixed participants, tasks and parameters",
    )
    plt.close(fig)
    return report


def behavior_profiles(frame, matching, folder, sources, model="hybrid"):
    plt = _pyplot()
    conditions = [
        (
            "memory_decay",
            0.0,
            MODEL_LABELS[model] + " baseline",
            COLORS["baseline"],
            "D",
            ":",
        )
    ]
    for item in matching["profile_conditions"]:
        mechanism, level = item["mechanism"], float(item["level"])
        if (mechanism == "limited_planning" and level < 0) or (
            mechanism != "limited_planning" and level == 0
        ):
            continue
        label = item.get("label") or _condition_label(mechanism, level)
        conditions.append(
            (
                mechanism,
                level,
                label,
                COLORS[mechanism],
                {"memory_decay": "o", "limited_planning": "s", "lapses": "^"}[
                    mechanism
                ],
                item.get("linestyle", "-"),
            )
        )
    if len(conditions) < 2:
        raise ValueError(
            "Behavior figure needs at least one prespecified constrained condition"
        )
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), sharex="col", sharey="row")
    fig.subplots_adjust(
        left=0.085, right=0.985, bottom=0.1, top=0.86, hspace=0.22, wspace=0.13
    )
    audit = []
    for row, (metric, ylabel) in enumerate(
        (("success", "Goal reaching (%)"), ("revisit_rate", "Revisit moves (%)"))
    ):
        frames = [
            _select(frame, m, v, group)
            for group in ("trial", "complexity")
            for m, v, *_ in conditions
        ]
        ylim = _limits(frames, metric, 100.0, zero=(metric == "success"))
        for col, group in enumerate(("trial", "complexity")):
            ax = axes[row, col]
            _panel(ax, chr(65 + row * 2 + col))
            for mechanism, level, label, color, marker, linestyle in conditions:
                part = _select(frame, mechanism, level, group)
                x = part["_position"].to_numpy(dtype=float)
                _line(
                    ax,
                    x,
                    part,
                    metric,
                    color,
                    audit,
                    scale=100.0,
                    label=label,
                    marker=marker,
                    linestyle=linestyle,
                )
            ax.set_ylim(*ylim)
            if col == 0:
                ax.set_ylabel(ylabel)
                ax.set_xticks([1, 2, 4, 6, 8, 10])
                ax.set_xlim(0.75, 10.25)
                if row == 1:
                    ax.set_xlabel("Trial within maze")
            else:
                cuts = matching.get("complexity_cutpoints")
                labels = ["Short", "Medium", "Long"]
                if cuts:
                    a, b = (float(x) for x in cuts)
                    labels = [f"≤ {a:g}", f"> {a:g} to {b:g}", f"> {b:g}"]
                ax.set_xticks([0, 1, 2], labels)
                ax.set_xlim(-0.12, 2.12)
                if row == 1:
                    ax.set_xlabel("Shortest route length (steps)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=min(3, len(conditions)),
        frameon=False,
        columnspacing=1.5,
        handlelength=2.4,
    )
    report = _save(fig, folder, "behavior_profiles", audit, sources)
    report["profile_conditions"] = matching["profile_conditions"]
    plt.close(fig)
    return report


def recovery_figure(summary, folder, source_path, model="hybrid"):
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))
    fig.subplots_adjust(
        left=0.12, right=0.985, bottom=0.09, top=0.94, hspace=0.49, wspace=0.3
    )
    audit = []
    strength_rows = [
        r
        for r in summary["condition_summaries"]
        if r["generating_mechanism"] != "baseline"
    ]
    lower_bounds = [
        float(r["rates"][key]["low"])
        for r in strength_rows
        for key in ("strength_unique_exact", "strength_exact_in_set")
    ]
    upper_bounds = [
        float(r["rates"][key]["high"])
        for r in strength_rows
        for key in ("strength_unique_exact", "strength_exact_in_set")
    ]
    strength_low = max(0.0, np.floor((min(lower_bounds) - 0.03) * 20) / 20)
    strength_high = max(1.025, max(upper_bounds) + 0.03)
    short = {
        "baseline": MODEL_LABELS[model] + "\nbaseline",
        "memory_decay": "Memory\ndecay",
        "limited_planning": "Prediction\nhorizon",
        "lapses": "Lapses",
        "ambiguous": "Ambiguous",
    }
    for col, unit in enumerate(("individual", "pooled")):
        ax = axes[0, col]
        conf = summary["mechanism_confusion"][unit]
        values = np.asarray(conf["row_proportions"], dtype=float)
        if not np.allclose(values.sum(axis=1), 1.0):
            raise AssertionError("Confusion rows do not sum to one")
        image = ax.imshow(
            values,
            vmin=0.0,
            vmax=1.0,
            cmap="Greys",
            aspect="auto",
            interpolation="nearest",
        )
        np.testing.assert_array_equal(np.asarray(image.get_array()), values)
        audit.append(values)
        ax.set_xticks(
            np.arange(len(conf["prediction_order"])),
            [short[x] for x in conf["prediction_order"]],
        )
        ax.set_yticks(
            np.arange(len(conf["truth_order"])), [short[x] for x in conf["truth_order"]]
        )
        ax.tick_params(length=0, pad=6)
        for label, name in zip(ax.get_xticklabels(), conf["prediction_order"]):
            label.set_color(COLORS[name])
        for label, name in zip(ax.get_yticklabels(), conf["truth_order"]):
            label.set_color(COLORS[name])
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{100*values[i,j]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if values[i, j] > 0.55 else "#202020",
                )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Recovered mechanism", labelpad=7)
        ax.set_ylabel("Generating mechanism")
        ax.set_title(
            (
                "Individual participant"
                if unit == "individual"
                else "18 participants pooled"
            ),
            pad=12,
        )
        ax.text(
            -0.20,
            1.045,
            chr(65 + col),
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=11,
        )

        ax = axes[1, col]
        _panel(ax, chr(67 + col))
        rows = [
            r
            for r in summary["condition_summaries"]
            if r["unit"] == unit and r["generating_mechanism"] != "baseline"
        ]
        rows.sort(
            key=lambda r: (
                ORDER.index(r["generating_mechanism"]),
                (
                    -r["generating_level"]
                    if r["generating_mechanism"] == "limited_planning"
                    else r["generating_level"]
                ),
            )
        )
        x = np.arange(len(rows))
        for i, row in enumerate(rows):
            color = COLORS[row["generating_mechanism"]]
            for key, marker, offset in (
                ("strength_unique_exact", "o", -0.12),
                ("strength_exact_in_set", "s", 0.12),
            ):
                values = row["rates"][key]
                mean, low, high = (
                    float(values[name]) for name in ("mean", "low", "high")
                )
                point = ax.errorbar(
                    i + offset,
                    mean,
                    yerr=[[mean - low], [high - mean]],
                    fmt=marker,
                    color=color,
                    markerfacecolor=(
                        color if key == "strength_unique_exact" else "white"
                    ),
                    markeredgewidth=1.3,
                    markersize=5.5,
                    capsize=2.0,
                    elinewidth=1.0,
                    zorder=3,
                )
                np.testing.assert_allclose(
                    np.asarray(point.lines[0].get_ydata(), dtype=float), [mean]
                )
                audit.append(np.array([[i + offset, mean, low, high]]))
        labels = [
            SYMBOLS[r["generating_mechanism"]]
            + "="
            + _level_label(r["generating_mechanism"], r["generating_level"])
            for r in rows
        ]
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.set_ylim(strength_low, strength_high)
        ticks = np.arange(
            np.ceil(strength_low * 10) / 10, min(1.0, strength_high) + 0.001, 0.1
        )
        ax.set_yticks(ticks, [f"{100*v:.0f}%" for v in ticks])
        ax.set_ylabel("Correct strength recovery")
        ax.set_xlabel("Generating strength (correct family supplied)", labelpad=8)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], linestyle="none", marker="o", color="#303030", markersize=5.5),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            color="#303030",
            markerfacecolor="white",
            markersize=5.5,
        ),
    ]
    fig.legend(
        handles,
        ["Unique exact estimate", "Truth among tied optima"],
        loc="center",
        bbox_to_anchor=(0.55, 0.492),
        ncol=2,
        frameon=False,
        columnspacing=2.0,
    )
    report = _save(fig, folder, "recovery", audit, [source_path])
    plt.close(fig)
    return report


def _validate_summary(folder, summary):
    """Verify the actual plotted aggregates against retained cohort sufficient statistics."""
    cohorts, sources = _read_cohorts(folder)
    recalculated = summarize_cohorts(cohorts)
    keys = ["mechanism", "level", "split", "group", "bin"]
    for value in (summary, recalculated):
        value["bin"] = value["bin"].astype(str)
    columns = [m + suffix for m in METRICS for suffix in ("", "_low", "_high")]
    a = summary.sort_values(keys).reset_index(drop=True)
    b = recalculated.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[keys], b[keys], check_dtype=False)
    np.testing.assert_allclose(a[columns], b[columns], rtol=1e-11, atol=1e-12)
    return {
        "cohort_rows": len(cohorts),
        "summary_rows": len(summary),
        "cohort_source_sha256": {
            str(p.relative_to(folder)): digest(p) for p in sources
        },
        "all_plotted_summary_metrics_recomputed": True,
        "uncertainty_unit": "independent seed cohorts; fixed participants, parameters, mazes and starts",
    }


def render(folder=PHASE / "hybrid"):
    folder = Path(folder)
    if (
        not (folder / "results/summary.csv").exists()
        and (folder / "hybrid/results/summary.csv").exists()
    ):
        folder = folder / "hybrid"
    model = _model_name(folder)
    # A private cache is removed after plotting; no persistent task-specific cache artifacts.
    with tempfile.TemporaryDirectory(prefix="ccm_phase7_plot_") as cache:
        old = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            plt = _pyplot()
            summary_path = folder / "results/summary.csv"
            summary = pd.read_csv(summary_path)
            audit = _validate_summary(folder, summary)
            audit["model"] = model
            figures = folder / "figures"
            with plt.rc_context(STYLE):
                audit["figures"] = [
                    dose_response(summary, figures, summary_path, model),
                    lapse_effects(summary, figures, summary_path, model),
                ]
                matching_path = folder / "results/matching.json"
                if matching_path.exists():
                    matching = json.loads(matching_path.read_text())
                    audit["figures"].append(
                        behavior_profiles(
                            summary,
                            matching,
                            figures,
                            [summary_path, matching_path],
                            model,
                        )
                    )
                recovery_path = folder / "results/recovery_summary.json"
                if recovery_path.exists():
                    recovery = json.loads(recovery_path.read_text())
                    audit["figures"].append(
                        recovery_figure(recovery, figures, recovery_path, model)
                    )
            return audit
        finally:
            if old is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old


def render_map_information(stage):
    """Compare map access and refitting using saved summaries of all eight settings."""
    stage = Path(stage)
    source = stage / "results/map_information_summary.csv"
    frame = pd.read_csv(source)
    variants = ("full", "frozen_no_layout", "refit_no_layout")
    variant_labels = ("Full map", "No map: frozen", "No map: refitted")
    variant_colors = ("#303030", "#7E5A8F", "#56B4E9")
    variant_markers = ("o", "s", "^")
    conditions = (
        "baseline",
        "memory",
        "horizon",
        "lapse",
        "memory_horizon",
        "memory_lapse",
        "horizon_lapse",
        "combined",
    )
    labels = (
        "Baseline",
        "Memory",
        "Horizon",
        "Lapse",
        "Memory + horizon",
        "Memory + lapse",
        "Horizon + lapse",
        "All three",
    )
    selected = frame[
        (frame["split"] == "evaluation")
        & (frame["group"] == "overall")
        & (frame["bin"].astype(str) == "all")
    ].copy()
    if selected.duplicated(["variant", "mechanism"]).any():
        raise AssertionError("Duplicate map-information variant/condition summary")
    if set(selected["variant"]) != set(variants) or not np.allclose(
        selected["level"], 0.0
    ):
        raise AssertionError("Unexpected map-information variant or condition level")
    for variant in variants:
        if set(selected.loc[selected["variant"] == variant, "mechanism"]) != set(
            conditions
        ):
            raise AssertionError(
                "Every map-information variant must contain all eight conditions"
            )
    sources = [source]
    cohort_source = stage / "results/map_information_cohorts.csv"
    recomputed = False
    if cohort_source.exists():
        cohorts = pd.read_csv(cohort_source)
        keys = ["mechanism", "level", "split", "group", "bin"]
        columns = [m + suffix for m in METRICS for suffix in ("", "_low", "_high")]
        if set(cohorts["variant"]) != set(variants):
            raise AssertionError(
                "Map-information cohorts and summaries use different variants"
            )
        for variant in variants:
            actual = selected[selected["variant"] == variant].copy()
            expected = summarize_cohorts(cohorts[cohorts["variant"] == variant].copy())
            expected = expected[
                (expected["split"] == "evaluation")
                & (expected["group"] == "overall")
                & (expected["bin"].astype(str) == "all")
            ].copy()
            for table in (actual, expected):
                table["bin"] = table["bin"].astype(str)
            actual = actual.sort_values(keys).reset_index(drop=True)
            expected = expected.sort_values(keys).reset_index(drop=True)
            pd.testing.assert_frame_equal(
                actual[keys], expected[keys], check_dtype=False
            )
            np.testing.assert_allclose(
                actual[columns], expected[columns], rtol=1e-11, atol=1e-12
            )
        sources.append(cohort_source)
        recomputed = True
    with tempfile.TemporaryDirectory(prefix="ccm_phase7_map_plot_") as cache:
        old = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            plt = _pyplot()
            with plt.rc_context(STYLE):
                fig, axes = plt.subplots(1, 3, figsize=(11.8, 6.1), sharey=True)
                fig.subplots_adjust(
                    left=0.165, right=0.99, bottom=0.125, top=0.88, wspace=0.23
                )
                specifications = [
                    ("success", "Goal reaching (%)", 100.0),
                    ("penalized_excess", "Failure-penalized excess (steps)", 1.0),
                    ("revisit_rate", "Revisit moves (%)", 100.0),
                ]
                audit, axis_limits, handles = [], [], []
                for col, (metric, xlabel, scale) in enumerate(specifications):
                    ax = axes[col]
                    _panel(ax, chr(65 + col))
                    ax.grid(False)
                    ax.grid(axis="x", color="#E7E7E7", lw=0.55, zorder=0)
                    lows, highs = [], []
                    for j, (variant, label, color, marker) in enumerate(
                        zip(variants, variant_labels, variant_colors, variant_markers)
                    ):
                        rows = (
                            selected[selected["variant"] == variant]
                            .set_index("mechanism")
                            .loc[list(conditions)]
                        )
                        y = np.arange(len(conditions), dtype=float) + (j - 1) * 0.22
                        means = rows[metric].to_numpy(dtype=float) * scale
                        low = rows[metric + "_low"].to_numpy(dtype=float) * scale
                        high = rows[metric + "_high"].to_numpy(dtype=float) * scale
                        if not np.isfinite(np.column_stack([means, low, high])).all():
                            raise AssertionError(
                                "Map-information estimates and intervals must be finite"
                            )
                        if not (
                            np.all(low <= means + 1e-12)
                            and np.all(high >= means - 1e-12)
                        ):
                            raise AssertionError(
                                "Map-information intervals do not bracket their estimates"
                            )
                        points = ax.errorbar(
                            means,
                            y,
                            xerr=[means - low, high - means],
                            fmt=marker,
                            color=color,
                            markersize=4.8,
                            capsize=2.0,
                            elinewidth=1.1,
                            markeredgewidth=1.0,
                            label=label,
                            clip_on=False,
                            zorder=3,
                        )
                        np.testing.assert_allclose(
                            np.asarray(points.lines[0].get_xdata(), float), means
                        )
                        np.testing.assert_allclose(
                            np.asarray(points.lines[0].get_ydata(), float), y
                        )
                        segments = np.stack(
                            [np.column_stack([low, y]), np.column_stack([high, y])],
                            axis=1,
                        )
                        np.testing.assert_allclose(
                            points.lines[2][0].get_segments(), segments
                        )
                        audit.append(np.column_stack([y, means, low, high]))
                        lows.extend(low)
                        highs.extend(high)
                        if col == 0:
                            handles.append(points)
                    low, high = min(lows), max(highs)
                    if metric == "success":
                        xlim = (min(0.0, low), max(100.0, high))
                        ax.set_xticks([0, 25, 50, 75, 100])
                    else:
                        margin = max((high - low) * 0.12, 0.25)
                        xlim = (
                            max(0.0, low - margin) if low >= 0.0 else low - margin,
                            high + margin,
                        )
                    if not xlim[0] <= low <= high <= xlim[1]:
                        raise AssertionError(
                            "Map-information limits exclude a confidence interval"
                        )
                    ax.set_xlim(*xlim)
                    ax.set_ylim(len(conditions) - 0.5, -0.5)
                    ax.set_yticks(np.arange(len(conditions)), labels)
                    ax.tick_params(axis="y", length=0)
                    ax.set_xlabel(xlabel, labelpad=8.0)
                    axis_limits.append({"metric": metric, "limits": list(xlim)})
                fig.legend(
                    handles,
                    variant_labels,
                    loc="upper center",
                    bbox_to_anchor=(0.56, 0.995),
                    ncol=3,
                    frameon=False,
                    columnspacing=1.8,
                    handletextpad=0.6,
                )
                report = _save(
                    fig, stage / "figures", "map_information", audit, sources
                )
                report.update(
                    variants=list(variants),
                    conditions=list(conditions),
                    split="evaluation",
                    group="overall",
                    axis_limits=axis_limits,
                    all_confidence_intervals_within_axes=True,
                    plotted_intervals_checked=True,
                    plotted_cohort_summaries_recomputed=recomputed,
                    uncertainty_unit="independent seed cohorts; fixed participants, tasks and parameters",
                )
                plt.close(fig)
                return report
        finally:
            if old is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        default=PHASE,
        help="A model output directory, or the Phase 7 root to render all available models",
    )
    args = parser.parse_args()
    if (args.directory / "results/summary.csv").exists():
        report = render(args.directory)
    else:
        branches = [
            name
            for name in MODEL_LABELS
            if (args.directory / name / "results/summary.csv").exists()
        ]
        if not branches:
            raise FileNotFoundError("No Phase 7 model summaries found")
        report = {"models": {name: render(args.directory / name) for name in branches}}
    print(json.dumps(report, indent=2))
