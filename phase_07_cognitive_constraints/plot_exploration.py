"""Saved-table figures for the exploratory joint-constraint factorial.

This module never simulates, selects a representative trajectory, or fits a
model. Its eight settings and the example tasks are supplied by the runner.
"""

from pathlib import Path
import argparse
from collections import Counter
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from phase_07_cognitive_constraints.plot import (
    COLORS,
    MODEL_LABELS,
    STYLE,
    _panel,
    _pyplot,
    _save,
)

CONDITIONS = (
    "baseline",
    "memory",
    "horizon",
    "lapse",
    "memory_horizon",
    "memory_lapse",
    "horizon_lapse",
    "combined",
)
ROUTE_CONDITIONS = ("baseline", "memory", "horizon", "lapse", "combined")
ROUTE_GROUPS = (
    ("short", "early"),
    ("short", "late"),
    ("medium", "late"),
    ("long", "late"),
)
LABELS = {
    "baseline": "Baseline",
    "memory": "Memory",
    "horizon": "Horizon",
    "lapse": "Lapse",
    "memory_horizon": "Memory + horizon",
    "memory_lapse": "Memory + lapse",
    "horizon_lapse": "Horizon + lapse",
    "combined": "All three",
}
CONDITION_COLORS = {
    "baseline": COLORS["baseline"],
    "memory": COLORS["memory_decay"],
    "horizon": COLORS["limited_planning"],
    "lapse": COLORS["lapses"],
    **{name: "#7E5A8F" for name in CONDITIONS[4:]},
}


def _effect_rows(table):
    selected = table[
        (table["split"] == "evaluation")
        & (table["group"] == "overall")
        & (table["bin"].astype(str) == "all")
    ].copy()
    if selected["mechanism"].duplicated().any():
        raise ValueError("Expected one evaluation/overall row per factorial condition")
    if set(selected["mechanism"]) != set(CONDITIONS):
        raise ValueError(
            "The exploratory summary must contain all eight factorial conditions"
        )
    if not np.allclose(selected["level"], 0.0):
        raise ValueError(
            "Joint settings must use level=0; the condition identifies the setting"
        )
    return selected.set_index("mechanism").loc[list(CONDITIONS)]


def effects_figure(source, folder):
    plt = _pyplot()
    selected = _effect_rows(pd.read_csv(source))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.3), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.14, top=0.91, wspace=0.2)
    specifications = [
        ("success", "Goal reaching (%)", 100.0),
        ("penalized_excess", "Failure-penalized excess (steps)", 1.0),
        ("revisit_rate", "Revisit moves (%)", 100.0),
    ]
    audit = []
    for col, (metric, xlabel, scale) in enumerate(specifications):
        ax = axes[col]
        _panel(ax, chr(65 + col))
        ax.grid(False)
        ax.grid(axis="x", color="#E7E7E7", lw=0.55, zorder=0)
        means = selected[metric].to_numpy(dtype=float) * scale
        lows = selected[metric + "_low"].to_numpy(dtype=float) * scale
        highs = selected[metric + "_high"].to_numpy(dtype=float) * scale
        if not np.isfinite(np.column_stack([means, lows, highs])).all():
            raise ValueError(
                "All plotted factorial estimates and intervals must be finite"
            )
        if not (np.all(lows <= means + 1e-12) and np.all(highs >= means - 1e-12)):
            raise AssertionError("Saved intervals do not bracket their estimates")
        for i, name in enumerate(CONDITIONS):
            point = ax.errorbar(
                means[i],
                i,
                xerr=[[means[i] - lows[i]], [highs[i] - means[i]]],
                fmt="D" if name == "baseline" else "o",
                color=CONDITION_COLORS[name],
                markersize=5.5,
                capsize=2.5,
                markerfacecolor=(
                    "white" if name == "baseline" else CONDITION_COLORS[name]
                ),
                markeredgewidth=1.1,
                elinewidth=1.1,
                zorder=3,
            )
            np.testing.assert_allclose(
                np.asarray(point.lines[0].get_xdata(), dtype=float), [means[i]]
            )
            np.testing.assert_allclose(
                np.asarray(point.lines[0].get_ydata(), dtype=float), [i]
            )
            expected_segment = np.array([[lows[i], i], [highs[i], i]])
            np.testing.assert_allclose(
                point.lines[2][0].get_segments()[0], expected_segment
            )
            audit.append(np.array([[i, means[i], lows[i], highs[i]]]))
        ax.axvline(means[0], color=COLORS["baseline"], ls=":", lw=1.0, zorder=1)
        # These are interval points, not bars: explicitly labelled data-bounded
        # axes keep the eight conditions legible without implying a zero origin.
        lo, hi = float(lows.min()), float(highs.max())
        pad = max((hi - lo) * 0.16, 1.0 if scale == 100.0 else 0.5)
        ax.set_xlim(min(lo, max(0.0, lo - pad)), hi + pad)
        ax.set_ylim(len(CONDITIONS) - 0.5, -0.5)
        ax.set_yticks(np.arange(len(CONDITIONS)), [LABELS[x] for x in CONDITIONS])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(xlabel, labelpad=8.0)
    report = _save(fig, folder, "exploration_effects", audit, [source])
    report.update(
        conditions=list(CONDITIONS),
        split="evaluation",
        group="overall",
        plotted_intervals_checked=True,
        uncertainty_unit="independent seed cohorts; fixed participants, tasks and parameters",
    )
    plt.close(fig)
    return report


def _checked_path(case, condition, grid):
    values = np.asarray(case["paths"][condition], dtype=int)
    if (
        values.ndim != 1
        or len(values) == 0
        or np.any(values < 0)
        or np.any(values >= 100)
    ):
        raise ValueError(
            "Example paths must be nonempty, unpadded state sequences in 0..99"
        )
    if values[0] != int(case["start"]):
        raise AssertionError("Example path does not begin at the supplied start")
    if np.any(grid[values // 10, values % 10] == -1):
        raise AssertionError("Example path enters a wall")
    coordinates = np.column_stack([values % 10, values // 10])
    if len(values) > 1 and not np.all(
        np.abs(np.diff(coordinates, axis=0)).sum(axis=1) == 1
    ):
        raise AssertionError("Example path contains a nonadjacent or stationary move")
    if int(case["goal"]) in values[:-1]:
        raise AssertionError("Example path continues after reaching the goal")
    return values, coordinates


def _route_group_figure(cases, source, folder, complexity, practice, selection_rule):
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    plt = _pyplot()
    fig, axes = plt.subplots(3, 5, figsize=(12.1, 7.8))
    fig.subplots_adjust(
        left=0.105, right=0.995, top=0.94, bottom=0.075, hspace=0.31, wspace=0.12
    )
    audit, case_reports = [], []
    for row, case in enumerate(cases):
        grid = np.asarray(case["maze_grid"])
        if grid.shape != (10, 10):
            raise ValueError("The supplied maze must be a 10 by 10 grid")
        start, goal = int(case["start"]), int(case["goal"])
        if not (0 <= start < 100 and 0 <= goal < 100):
            raise ValueError("Invalid start or goal state")
        if grid[start // 10, start % 10] == -1 or grid[goal // 10, goal % 10] == -1:
            raise AssertionError("Start and goal must be traversable")
        case_report = {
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
        case_report["paths"] = {}
        audit.append(np.asarray(grid, dtype=float))
        for col, condition in enumerate(ROUTE_CONDITIONS):
            ax = axes[row, col]
            values, coordinates = _checked_path(case, condition, grid)
            color = CONDITION_COLORS[condition]
            # Vector wall patches and exact cell-center route coordinates. Repeated
            # undirected edges are drawn once, with width encoding traversal count.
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
                    segments, colors=color, linewidths=widths, alpha=0.88, zorder=3
                )
                ax.add_collection(line)
                np.testing.assert_array_equal(
                    np.asarray(line.get_segments()), np.asarray(segments)
                )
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
            reached = bool(values[-1] == goal)
            steps = len(values) - 1
            ax.set_xlabel(
                f'{"Reached" if reached else "Timeout"} · {steps} steps',
                fontsize=9.0,
                labelpad=5.0,
            )
            if row == 0:
                ax.set_title(LABELS[condition], color=color, pad=9.0, fontsize=10.0)
            ax.text(
                0.0,
                1.035,
                chr(65 + 5 * row + col),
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
            case_report["paths"][condition] = {
                "success": reached,
                "steps": steps,
                "unique_edges": len(counts),
                "maximum_edge_traversals": max(counts.values(), default=0),
            }
        case_reports.append(case_report)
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
        bbox_to_anchor=(0.55, 0.012),
        ncol=2,
        frameon=False,
        columnspacing=2.0,
    )
    report = _save(
        fig, folder, f"exploration_routes_{complexity}_{practice}", audit, [source]
    )
    report.update(
        selection_rule=selection_rule,
        complexity=complexity,
        practice=practice,
        cases=case_reports,
        path_coordinates_checked=True,
        edge_width="0.95 + 0.55 * log2(number of traversals of an undirected edge), in points",
        path_displacement="none; every segment joins the actual visited cell centers",
    )
    plt.close(fig)
    return report


def routes_figures(source, folder):
    """Render the four prespecified groups; never choose cases by their outcomes."""
    examples = json.loads(source.read_text())
    cases = examples["cases"]
    if len(cases) != 12:
        raise ValueError(
            "Expected twelve prespecified cases: three participants in each of four groups"
        )
    grouped = {key: [] for key in ROUTE_GROUPS}
    for case in cases:
        key = (case["complexity"], case["practice"])
        if key not in grouped:
            raise ValueError(f"Unknown route-example group: {key}")
        grouped[key].append(case)
    # The supplied order in the first group defines participant order everywhere.
    # This preserves the runner's alpha-quantile order without reading parameters.
    participant_order = [case["participant"] for case in grouped[ROUTE_GROUPS[0]]]
    if len(participant_order) != 3 or len(set(participant_order)) != 3:
        raise ValueError("Each route group must contain three distinct participants")
    reports = []
    for complexity, practice in ROUTE_GROUPS:
        group = grouped[complexity, practice]
        if len(group) != 3 or {case["participant"] for case in group} != set(
            participant_order
        ):
            raise ValueError(
                "All four route groups must contain the same three participants once each"
            )
        group.sort(key=lambda case: participant_order.index(case["participant"]))
        reports.append(
            _route_group_figure(
                group, source, folder, complexity, practice, examples["selection_rule"]
            )
        )
    return reports


def plot_model(stage, model=None):
    """Render one model branch and return artifact/source/artist checks for its audit."""
    stage = Path(stage)
    if model is not None and not (stage / "results/exploration_summary.csv").exists():
        stage = stage / model
    protocol = json.loads((stage / "results/exploration_protocol.json").read_text())
    recorded_model = protocol["model"]
    if model is None:
        model = recorded_model
    if model not in MODEL_LABELS:
        raise ValueError(model)
    if model != recorded_model:
        raise ValueError("Requested model differs from the saved exploration protocol")
    with tempfile.TemporaryDirectory(prefix="ccm_phase7_exploration_plot_") as cache:
        old = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            plt = _pyplot()
            with plt.rc_context(STYLE):
                reports = [
                    effects_figure(
                        stage / "results/exploration_summary.csv", stage / "figures"
                    )
                ]
                reports.extend(
                    routes_figures(
                        stage / "results/exploration_examples.json", stage / "figures"
                    )
                )
            return {"model": model, "figures": reports}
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
        default=Path(__file__).resolve().parent,
        help="A model output directory, or the Phase 7 root",
    )
    parser.add_argument(
        "--model", choices=tuple(MODEL_LABELS), help="Render only this model"
    )
    args = parser.parse_args()
    if (
        args.model is not None
        or (args.directory / "results/exploration_summary.csv").exists()
    ):
        report = plot_model(args.directory, args.model)
    else:
        branches = [
            name
            for name in MODEL_LABELS
            if (args.directory / name / "results/exploration_summary.csv").exists()
        ]
        if not branches:
            raise FileNotFoundError("No Phase 7 exploration summaries found")
        report = {
            "models": {
                name: plot_model(args.directory / name, name) for name in branches
            }
        }
    print(json.dumps(report, indent=2))
