"""Paired Pure SR / Local Hybrid comparison from saved exploration cohorts.

Settings have identical constraint strengths, not matched behavioral severity.
This module neither simulates trajectories nor fits or changes either model.
"""

from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from phase_07_cognitive_constraints.common import PHASE, digest
from phase_07_cognitive_constraints.plot import (
    COLORS,
    MODEL_LABELS,
    STYLE,
    _panel,
    _pyplot,
    _save,
)

SETTINGS = {
    "baseline": {"delta": 0.0, "k": -1, "epsilon": 0.0},
    "memory": {"delta": 0.5, "k": -1, "epsilon": 0.0},
    "horizon": {"delta": 0.0, "k": 4, "epsilon": 0.0},
    "lapse": {"delta": 0.0, "k": -1, "epsilon": 0.35},
    "combined": {"delta": 0.5, "k": 4, "epsilon": 0.35},
}
CONDITION_LABELS = (
    "Baseline",
    r"Memory ($\delta=0.5$)",
    r"Horizon ($k=4$)",
    r"Lapse ($\epsilon=0.35$)",
    "All three",
)
CONDITION_COLORS = (
    COLORS["baseline"],
    COLORS["memory_decay"],
    COLORS["limited_planning"],
    COLORS["lapses"],
    "#7E5A8F",
)
METRICS = ("success", "revisit_rate")


def _interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Comparison requires at least two finite paired seed cohorts")
    mean = float(values.mean())
    half = float(
        student_t.ppf(0.975, len(values) - 1)
        * values.std(ddof=1)
        / np.sqrt(len(values))
    )
    return mean, mean - half, mean + half


def comparison_table(root=PHASE):
    """Pair each seed within/between models; retain absolute and change estimates."""
    root = Path(root)
    frames, protocols, sources = {}, {}, []
    for model in MODEL_LABELS:
        directory = root / model / "results"
        path = directory / "exploration_cohorts.csv"
        protocol_path = directory / "exploration_protocol.json"
        protocol = json.loads(protocol_path.read_text())
        if protocol["model"] != model:
            raise AssertionError("Saved comparison model does not match its directory")
        if model == "hybrid" and not protocol.get("local_only", False):
            raise AssertionError(
                "The primary comparison requires the Local Hybrid policy"
            )
        for condition, setting in SETTINGS.items():
            if protocol["scenarios"][condition] != setting:
                raise AssertionError(
                    f"Unexpected comparison strengths for {model}/{condition}"
                )
        frame = pd.read_csv(path)
        frame = frame[
            (frame["split"] == "evaluation")
            & (frame["group"] == "overall")
            & (frame["bin"].astype(str) == "all")
            & frame["mechanism"].isin(SETTINGS)
        ].copy()
        if frame.duplicated(["mechanism", "seed"]).any() or not np.allclose(
            frame["level"], 0.0
        ):
            raise AssertionError("Expected one evaluation cohort per setting and seed")
        expected_seeds = sorted(protocol["main_seeds"])
        for condition in SETTINGS:
            if (
                sorted(frame.loc[frame["mechanism"] == condition, "seed"].tolist())
                != expected_seeds
            ):
                raise AssertionError(
                    "Every comparison setting must use the complete saved seed schedule"
                )
        baseline = frame[frame["mechanism"] == "baseline"][["seed", *METRICS]]
        joint = frame.merge(
            baseline, on="seed", suffixes=("", "_baseline"), validate="many_to_one"
        )
        for metric in METRICS:
            joint[metric + "_change"] = joint[metric] - joint[metric + "_baseline"]
        values = [
            "trials",
            *[name + suffix for name in METRICS for suffix in ("", "_change")],
        ]
        frames[model] = joint[["mechanism", "seed", *values]].rename(
            columns={column: model + "_" + column for column in values}
        )
        protocols[model] = protocol
        sources.extend((path, protocol_path))
    for key in ("training_mazes", "evaluation_mazes", "cap", "main_seeds"):
        if protocols["pure_sr"][key] != protocols["hybrid"][key]:
            raise AssertionError(f"The model comparison requires matching {key}")
    paired = frames["pure_sr"].merge(
        frames["hybrid"],
        on=["mechanism", "seed"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not (paired["_merge"] == "both").all():
        raise AssertionError("Every model/setting/seed must have a paired counterpart")
    if not (paired["pure_sr_trials"] == paired["hybrid_trials"]).all():
        raise AssertionError("Paired comparison cohorts have unequal trial counts")
    if paired["pure_sr_trials"].nunique() != 1:
        raise AssertionError("Comparison settings must share the same trial schedule")
    rows = []
    for condition, setting in SETTINGS.items():
        group = paired[paired["mechanism"] == condition].sort_values("seed")
        for metric in METRICS:
            row = dict(
                condition=condition,
                **setting,
                metric=metric,
                unit="fraction",
                seed_cohorts=len(group),
                trials_per_seed=int(group["pure_sr_trials"].iloc[0]),
                severity_matched=False,
            )
            for model in MODEL_LABELS:
                for suffix in ("", "_change"):
                    for field, value in zip(
                        ("mean", "low", "high"),
                        _interval(group[model + "_" + metric + suffix]),
                    ):
                        row[model + suffix + "_" + field] = value
            difference = (
                group["hybrid_" + metric + "_change"]
                - group["pure_sr_" + metric + "_change"]
            )
            for field, value in zip(("mean", "low", "high"), _interval(difference)):
                row["hybrid_minus_pure_sr_change_" + field] = value
            rows.append(row)
    return pd.DataFrame(rows), sources


def render_comparison(root=PHASE):
    """Save one compact table outside figures/ and one PNG with checked artists."""
    root = Path(root)
    table, sources = comparison_table(root)
    result_dir = root / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    table_path = result_dir / "model_comparison.csv"
    table.to_csv(table_path, index=False)
    saved = pd.read_csv(table_path, float_precision="round_trip")
    pd.testing.assert_frame_equal(table, saved, check_dtype=False, check_exact=True)
    with tempfile.TemporaryDirectory(prefix="ccm_phase7_comparison_plot_") as cache:
        old = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            plt = _pyplot()
            with plt.rc_context(STYLE):
                fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.9), sharey=True)
                fig.subplots_adjust(
                    left=0.20,
                    right=0.99,
                    bottom=0.10,
                    top=0.88,
                    hspace=0.35,
                    wspace=0.20,
                )
                audit, axis_limits = [], []
                for row, suffix in enumerate(("", "_change")):
                    for col, metric in enumerate(METRICS):
                        ax = axes[row, col]
                        _panel(ax, chr(65 + 2 * row + col))
                        ax.grid(False)
                        ax.grid(axis="x", color="#E7E7E7", lw=0.55, zorder=0)
                        values = (
                            saved[saved["metric"] == metric]
                            .set_index("condition")
                            .loc[list(SETTINGS)]
                        )
                        lows, highs = [], []
                        for j, (model, marker) in enumerate(
                            (("pure_sr", "o"), ("hybrid", "s"))
                        ):
                            y = np.arange(len(SETTINGS), dtype=float) + (j - 0.5) * 0.28
                            means = (
                                values[model + suffix + "_mean"].to_numpy(dtype=float)
                                * 100.0
                            )
                            low = (
                                values[model + suffix + "_low"].to_numpy(dtype=float)
                                * 100.0
                            )
                            high = (
                                values[model + suffix + "_high"].to_numpy(dtype=float)
                                * 100.0
                            )
                            if not (
                                np.all(low <= means + 1e-12)
                                and np.all(high >= means - 1e-12)
                            ):
                                raise AssertionError(
                                    "Comparison intervals do not bracket their means"
                                )
                            for i, color in enumerate(CONDITION_COLORS):
                                point = ax.errorbar(
                                    means[i],
                                    y[i],
                                    xerr=[[means[i] - low[i]], [high[i] - means[i]]],
                                    fmt=marker,
                                    color=color,
                                    markerfacecolor=(
                                        "white" if model == "pure_sr" else color
                                    ),
                                    markeredgewidth=1.2,
                                    markersize=5.2,
                                    capsize=2.0,
                                    elinewidth=1.1,
                                    clip_on=False,
                                    zorder=3,
                                )
                                np.testing.assert_allclose(
                                    np.asarray(point.lines[0].get_xdata(), float),
                                    [means[i]],
                                )
                                np.testing.assert_allclose(
                                    np.asarray(point.lines[0].get_ydata(), float),
                                    [y[i]],
                                )
                                np.testing.assert_allclose(
                                    point.lines[2][0].get_segments()[0],
                                    [[low[i], y[i]], [high[i], y[i]]],
                                )
                            audit.append(np.column_stack([y, means, low, high]))
                            lows.extend(low)
                            highs.extend(high)
                        low, high = min(lows), max(highs)
                        if not suffix:
                            xlim = (
                                (min(0.0, low), max(100.0, high))
                                if metric == "success"
                                else (min(0.0, low), high * 1.10)
                            )
                        else:
                            low, high = min(0.0, low), max(0.0, high)
                            margin = max((high - low) * 0.12, 0.25)
                            xlim = (low - margin, high + margin)
                            ax.axvline(
                                0.0, color=COLORS["baseline"], ls=":", lw=1.0, zorder=1
                            )
                        if not xlim[0] <= min(lows) <= max(highs) <= xlim[1]:
                            raise AssertionError(
                                "Comparison axes exclude a confidence interval"
                            )
                        ax.set_xlim(*xlim)
                        ax.set_ylim(len(SETTINGS) - 0.5, -0.5)
                        ax.set_yticks(np.arange(len(SETTINGS)), CONDITION_LABELS)
                        ax.tick_params(axis="y", length=0)
                        measure = (
                            "goal reaching" if metric == "success" else "revisit moves"
                        )
                        ax.set_xlabel(
                            (
                                f"Change in {measure} (pp)"
                                if suffix
                                else measure.capitalize() + " (%)"
                            ),
                            labelpad=8.0,
                        )
                        axis_limits.append(
                            dict(
                                metric=metric,
                                contrast="change" if suffix else "absolute",
                                limits=list(xlim),
                            )
                        )
                from matplotlib.lines import Line2D

                handles = [
                    Line2D(
                        [],
                        [],
                        marker=marker,
                        ls="none",
                        color=COLORS["baseline"],
                        markerfacecolor=(
                            "white" if model == "pure_sr" else COLORS["baseline"]
                        ),
                        markersize=5.2,
                        markeredgewidth=1.2,
                        label=MODEL_LABELS[model],
                    )
                    for model, marker in (("pure_sr", "o"), ("hybrid", "s"))
                ]
                fig.legend(
                    handles=handles,
                    loc="upper right",
                    bbox_to_anchor=(0.99, 1.005),
                    ncol=2,
                    frameon=False,
                    columnspacing=1.4,
                    handletextpad=0.5,
                )
                fig.text(
                    0.20,
                    0.978,
                    "Same strengths; severity not matched",
                    fontsize=9.0,
                    va="top",
                )
                report = _save(
                    fig,
                    root / "figures",
                    "model_comparison",
                    audit,
                    [*sources, table_path],
                )
                report.update(
                    table=str(table_path.relative_to(root)),
                    table_sha256=digest(table_path),
                    table_rows=len(saved),
                    settings=SETTINGS,
                    severity_matched=False,
                    paired_seeds_within_and_between_models=True,
                    axis_limits=axis_limits,
                    all_confidence_intervals_within_axes=True,
                    plotted_intervals_checked=True,
                    uncertainty_unit="95% t intervals over matched seed cohorts; fixed participants, mazes and fitted parameters",
                    change_definition="Each condition minus its own model baseline, paired by seed.",
                    table_between_model_contrast="Local Hybrid change minus Pure SR change, paired by seed.",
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
        help="Phase 7 root containing both model directories",
    )
    args = parser.parse_args()
    print(json.dumps(render_comparison(args.directory), indent=2))
