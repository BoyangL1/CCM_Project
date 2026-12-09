"""PNG figures for the three forgetting scopes, using saved results only."""

from pathlib import Path
import argparse
from collections import Counter
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from phase_07_cognitive_constraints.common import METRICS, PHASE
from phase_07_cognitive_constraints.plot import (
    STYLE,
    _independent_limits,
    _line,
    _numeric_y_ticks,
    _panel,
    _pyplot,
    _save,
    _select,
    _validate_summary,
)
from phase_07_cognitive_constraints.plot_exploration import ROUTE_GROUPS, _checked_path

SCOPES = ("prior_reversion", "sr_forgetting", "all_memory")
LEVELS = (0.0, 0.01, 0.05, 0.2, 0.5, 1.0)
LABELS = {
    "baseline": "Baseline",
    "prior_reversion": "Prior reversion",
    "sr_forgetting": "SR forgetting",
    "all_memory": "All-memory forgetting",
}
COLORS = {
    "baseline": "#303030",
    "prior_reversion": "#777777",
    "sr_forgetting": "#0072B2",
    "all_memory": "#7E5A8F",
}
MARKERS = {
    "baseline": "D",
    "prior_reversion": "o",
    "sr_forgetting": "s",
    "all_memory": "^",
}
LINESTYLES = {
    "baseline": ":",
    "prior_reversion": "--",
    "sr_forgetting": "-",
    "all_memory": "-",
}
PROFILE_LEVEL = 0.5
ROUTE_CONDITIONS = ("baseline", *SCOPES)


def _checked_line(ax, x, frame, metric, scope, audit, scale=100.0):
    """Check both the point artist and the actual shaded confidence band."""
    artist = _line(
        ax,
        np.asarray(x, dtype=float),
        frame,
        metric,
        COLORS[scope],
        audit,
        scale=scale,
        label=LABELS[scope],
        marker=MARKERS[scope],
        linestyle=LINESTYLES[scope],
    )
    if scope == "baseline":
        artist.set_markerfacecolor("white")
    band = ax.collections[-1]
    vertices = np.concatenate([path.vertices for path in band.get_paths()])
    low = frame[metric + "_low"].to_numpy(dtype=float) * scale
    high = frame[metric + "_high"].to_numpy(dtype=float) * scale
    for position, expected_low, expected_high in zip(x, low, high):
        values = vertices[np.isclose(vertices[:, 0], position, rtol=0.0, atol=1e-12), 1]
        np.testing.assert_allclose(
            [values.min(), values.max()],
            [expected_low, expected_high],
            rtol=1e-12,
            atol=1e-12,
        )
    return artist


def _legend(fig):
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=COLORS[name],
            linestyle=LINESTYLES[name],
            marker=MARKERS[name],
            markersize=4.5,
            markerfacecolor="white" if name == "baseline" else COLORS[name],
            label=LABELS[name],
        )
        for name in ROUTE_CONDITIONS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.005),
        ncol=2,
        frameon=False,
        columnspacing=1.8,
        handlelength=2.5,
    )


def _baseline_aliases(summary):
    keys = ["split", "group", "bin"]
    columns = [
        metric + suffix for metric in METRICS for suffix in ("", "_low", "_high")
    ]
    baseline = summary[
        (summary["mechanism"] == SCOPES[0]) & np.isclose(summary["level"], 0.0)
    ]
    baseline = baseline.sort_values(keys).reset_index(drop=True)
    if baseline.empty:
        raise AssertionError(
            "The forgetting experiment requires its zero-dose baseline"
        )
    for scope in SCOPES[1:]:
        other = summary[
            (summary["mechanism"] == scope) & np.isclose(summary["level"], 0.0)
        ]
        other = other.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(baseline[keys], other[keys], check_dtype=False)
        np.testing.assert_array_equal(
            baseline[columns].to_numpy(), other[columns].to_numpy()
        )


def dose_response(summary, folder, source):
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), sharex=True)
    fig.subplots_adjust(
        left=0.10, right=0.985, bottom=0.105, top=0.855, hspace=0.25, wspace=0.27
    )
    selected = {}
    for scope in SCOPES:
        rows = summary[
            (summary["mechanism"] == scope)
            & (summary["split"] == "evaluation")
            & (summary["group"] == "overall")
            & (summary["bin"].astype(str) == "all")
        ]
        rows = rows.sort_values("level")
        np.testing.assert_allclose(
            rows["level"].to_numpy(), LEVELS, rtol=0.0, atol=1e-12
        )
        selected[scope] = rows
    specs = [
        ("success", "Goal reaching (%)", 100.0),
        ("penalized_excess", "Failure-penalized excess (steps)", 1.0),
        ("revisit_rate", "Revisit moves (%)", 100.0),
        ("reverse_rate", "Immediate reversals (%)", 100.0),
    ]
    audit, axis_limits = [], []
    for i, (metric, ylabel, scale) in enumerate(specs):
        ax = axes.flat[i]
        _panel(ax, chr(65 + i))
        for scope in SCOPES:
            rows = selected[scope]
            _checked_line(
                ax, rows["level"].to_numpy(), rows, metric, scope, audit, scale
            )
        baseline = float(selected[SCOPES[0]][metric].iloc[0]) * scale
        ax.axhline(baseline, color=COLORS["baseline"], ls=":", lw=1.1)
        ax.plot(
            0.0,
            baseline,
            marker="D",
            ls="none",
            markerfacecolor="white",
            markeredgecolor=COLORS["baseline"],
            markeredgewidth=1.2,
            markersize=5.3,
            clip_on=False,
            zorder=5,
        )
        limits = _independent_limits(
            pd.concat(list(selected.values()), ignore_index=True), metric, scale
        )
        ax.set_ylim(*limits)
        _numeric_y_ticks(ax)
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks(np.linspace(0.0, 1.0, 6))
        ax.set_ylabel(ylabel)
        if i >= 2:
            ax.set_xlabel(r"Decay per trial, $\delta$", labelpad=7.0)
        axis_limits.append(dict(metric=metric, limits=list(limits)))
    _legend(fig)
    report = _save(fig, folder, "dose_response", audit, [source])
    report.update(
        scopes=list(SCOPES),
        levels=list(LEVELS),
        split="evaluation",
        group="overall",
        x_axis="Actual decay probabilities; linear numeric spacing.",
        axis_limits=axis_limits,
        plotted_intervals_checked=True,
        all_confidence_intervals_within_axes=True,
    )
    plt.close(fig)
    return report


def behavior_profiles(summary, folder, source, protocol_path=None):
    plt = _pyplot()
    cuts, sources = None, [source]
    if protocol_path is not None and protocol_path.exists():
        cuts = json.loads(protocol_path.read_text()).get("complexity_cutpoints")
        sources.append(protocol_path)
    conditions = [
        ("baseline", SCOPES[0], 0.0),
        *[(name, name, PROFILE_LEVEL) for name in SCOPES],
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), sharex="col", sharey="row")
    fig.subplots_adjust(
        left=0.10, right=0.985, bottom=0.105, top=0.855, hspace=0.25, wspace=0.17
    )
    audit, axis_limits = [], []
    for row, (metric, ylabel) in enumerate(
        (("success", "Goal reaching (%)"), ("revisit_rate", "Revisit moves (%)"))
    ):
        selected = {
            group: [
                (label, _select(summary, scope, level, group))
                for label, scope, level in conditions
            ]
            for group in ("trial", "complexity")
        }
        combined = pd.concat(
            [part for values in selected.values() for _, part in values],
            ignore_index=True,
        )
        limits = _independent_limits(combined, metric, 100.0)
        for col, group in enumerate(("trial", "complexity")):
            ax = axes[row, col]
            _panel(ax, chr(65 + 2 * row + col))
            for label, part in selected[group]:
                _checked_line(
                    ax, part["_position"].to_numpy(), part, metric, label, audit
                )
            ax.set_ylim(*limits)
            _numeric_y_ticks(ax)
            if col == 0:
                ax.set_ylabel(ylabel)
                ax.set_xticks([1, 2, 4, 6, 8, 10])
                ax.set_xlim(0.75, 10.25)
                if row == 1:
                    ax.set_xlabel("Trial within maze")
            else:
                labels = ["Short", "Medium", "Long"]
                if cuts:
                    a, b = (float(x) for x in cuts)
                    labels = [f"≤ {a:g}", f"> {a:g} to {b:g}", f"> {b:g}"]
                ax.set_xticks([0, 1, 2], labels)
                ax.set_xlim(-0.12, 2.12)
                if row == 1:
                    ax.set_xlabel(
                        "Shortest route length (steps)"
                        if cuts
                        else "Shortest-route category"
                    )
        axis_limits.append(dict(metric=metric, limits=list(limits)))
    _legend(fig)
    report = _save(fig, folder, "behavior_profiles", audit, sources)
    report.update(
        scopes=list(SCOPES),
        constrained_level=PROFILE_LEVEL,
        baseline_level=0.0,
        split="evaluation",
        groups=["trial", "complexity"],
        axis_limits=axis_limits,
        plotted_intervals_checked=True,
        all_confidence_intervals_within_axes=True,
    )
    plt.close(fig)
    return report


def _route_group(cases, folder, source, complexity, practice, selection_rule):
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    plt = _pyplot()
    fig, axes = plt.subplots(3, 4, figsize=(10.3, 7.8))
    fig.subplots_adjust(
        left=0.125, right=0.995, top=0.94, bottom=0.075, hspace=0.31, wspace=0.13
    )
    audit, case_reports = [], []
    for row, case in enumerate(cases):
        grid = np.asarray(case["maze_grid"])
        if grid.shape != (10, 10):
            raise AssertionError("Examples require 10 by 10 maze grids")
        start, goal = int(case["start"]), int(case["goal"])
        if not (0 <= start < 100 and 0 <= goal < 100):
            raise AssertionError("Invalid start/goal state")
        if grid[start // 10, start % 10] == -1 or grid[goal // 10, goal % 10] == -1:
            raise AssertionError("Example start/goal lies in a wall")
        if set(case["paths"]) != set(ROUTE_CONDITIONS):
            raise AssertionError("Example scopes do not match the figure")
        record = {
            key: case[key]
            for key in (
                "participant",
                "maze",
                "trial",
                "seed",
                "optimal",
                "start",
                "goal",
                "complexity",
                "practice",
            )
        }
        record["paths"] = {}
        audit.append(np.asarray(grid, dtype=float))
        for col, name in enumerate(ROUTE_CONDITIONS):
            ax = axes[row, col]
            values, coordinates = _checked_path(case, name, grid)
            for r, c in np.argwhere(grid == -1):
                ax.add_patch(
                    Rectangle(
                        (c - 0.5, r - 0.5),
                        1.0,
                        1.0,
                        facecolor="#D3D3D3",
                        edgecolor="white",
                        lw=0.25,
                        zorder=1,
                    )
                )
            counts = Counter(
                tuple(sorted((int(a), int(b)))) for a, b in zip(values[:-1], values[1:])
            )
            segments, widths = [], []
            for (a, b), count in sorted(counts.items()):
                segments.append([[a % 10, a // 10], [b % 10, b // 10]])
                widths.append(0.95 + 0.55 * np.log2(count))
            if segments:
                line = LineCollection(
                    segments,
                    colors=COLORS[name],
                    linewidths=widths,
                    alpha=0.88,
                    zorder=3,
                )
                ax.add_collection(line)
                np.testing.assert_array_equal(line.get_segments(), segments)
                np.testing.assert_allclose(line.get_linewidths(), widths)
            ax.scatter(
                start % 10,
                start // 10,
                s=83.0,
                marker="o",
                facecolor="white",
                edgecolor=COLORS["baseline"],
                linewidth=0.9,
                zorder=5,
            )
            ax.text(
                start % 10,
                start // 10,
                "S",
                ha="center",
                va="center",
                fontsize=9.0,
                zorder=6,
            )
            ax.scatter(
                goal % 10,
                goal // 10,
                s=112.0,
                marker="*",
                color=COLORS["baseline"],
                edgecolor="white",
                linewidth=0.6,
                zorder=6,
            )
            reached, steps = bool(values[-1] == goal), len(values) - 1
            ax.set_xlabel(
                f'{"Reached" if reached else "Timeout"} · {steps} steps',
                fontsize=9.0,
                labelpad=5.0,
            )
            if row == 0:
                ax.set_title(LABELS[name], color=COLORS[name], pad=9.0, fontsize=10.0)
            ax.text(
                0.0,
                1.035,
                chr(65 + 4 * row + col),
                transform=ax.transAxes,
                fontweight="bold",
                fontsize=10.0,
                ha="left",
                va="bottom",
            )
            if col == 0:
                ax.set_ylabel(
                    f'Participant {case["participant"]}\nMaze {case["maze"]}, trial {case["trial"]}',
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=12.0,
                    fontsize=9.0,
                )
            ax.set_xlim(-0.5, 9.5)
            ax.set_ylim(9.5, -0.5)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.add_patch(
                Rectangle(
                    (-0.5, -0.5),
                    10.0,
                    10.0,
                    fill=False,
                    edgecolor="#BBBBBB",
                    lw=0.6,
                    clip_on=False,
                    zorder=2,
                )
            )
            audit.append(np.asarray(values, dtype=float))
            record["paths"][name] = dict(
                success=reached,
                steps=steps,
                unique_edges=len(counts),
                maximum_edge_traversals=max(counts.values(), default=0),
            )
        case_reports.append(record)
    legend = [
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=COLORS["baseline"],
            ls="none",
            markersize=7.0,
            label="Start (S)",
        ),
        Line2D(
            [],
            [],
            marker="*",
            color=COLORS["baseline"],
            ls="none",
            markersize=10.0,
            label="Goal",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.012),
        ncol=2,
        frameon=False,
        columnspacing=2.0,
    )
    report = _save(fig, folder, f"routes_{complexity}_{practice}", audit, [source])
    report.update(
        selection_rule=selection_rule,
        complexity=complexity,
        practice=practice,
        constrained_level=PROFILE_LEVEL,
        baseline_level=0.0,
        cases=case_reports,
        path_coordinates_checked=True,
        path_displacement="none; actual visited cell centers",
        edge_width="0.95 + 0.55 * log2(number of traversals of an undirected edge), in points",
    )
    plt.close(fig)
    return report


def routes(source, folder):
    examples = json.loads(source.read_text())
    cases = examples["cases"]
    if len(cases) != 12:
        raise AssertionError("Expected the twelve prespecified example tasks")
    grouped = {key: [] for key in ROUTE_GROUPS}
    for case in cases:
        key = (case["complexity"], case["practice"])
        if key not in grouped:
            raise AssertionError("Unknown example task stratum")
        grouped[key].append(case)
    participants = [case["participant"] for case in grouped[ROUTE_GROUPS[0]]]
    if len(participants) != 3 or len(set(participants)) != 3:
        raise AssertionError(
            "Each example stratum must contain three distinct participants"
        )
    reports = []
    for complexity, practice in ROUTE_GROUPS:
        group = grouped[complexity, practice]
        if len(group) != 3 or {case["participant"] for case in group} != set(
            participants
        ):
            raise AssertionError(
                "The same three participants must occur once in each stratum"
            )
        group.sort(key=lambda case: participants.index(case["participant"]))
        reports.append(
            _route_group(
                group, folder, source, complexity, practice, examples["selection_rule"]
            )
        )
    return reports


def render(folder=PHASE / "all_memory_forgetting"):
    """Read saved aggregates/examples; return the shared numeric/source/image audits."""
    folder = Path(folder)
    source = folder / "results/summary.csv"
    summary = pd.read_csv(source)
    audit = _validate_summary(folder, summary)
    _baseline_aliases(summary)
    with tempfile.TemporaryDirectory(prefix="ccm_phase7_forgetting_plot_") as cache:
        old = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            plt = _pyplot()
            with plt.rc_context(STYLE):
                figures = [
                    dose_response(summary, folder / "figures", source),
                    behavior_profiles(
                        summary,
                        folder / "figures",
                        source,
                        folder / "results/protocol.json",
                    ),
                ]
                figures.extend(
                    routes(folder / "results/examples.json", folder / "figures")
                )
            audit.update(
                model="hybrid",
                experiment="all_memory_forgetting",
                zero_dose_summary_aliases_exact=True,
                figures=figures,
            )
            return audit
        finally:
            if old is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=PHASE / "all_memory_forgetting"
    )
    args = parser.parse_args()
    print(json.dumps(render(args.directory), indent=2))
