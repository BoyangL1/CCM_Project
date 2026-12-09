"""Render the single hybrid's saved metrics and fixed examples, as PNG only."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from ccm.data import GOAL, load_dataset
from phase_06_behavior.src.features import NAMES
from phase_06_behavior.src.plot_parameters import plot_parameters
from phase_06_behavior.src.simulation import human_paths


COLORS = {"human": "#20262d", "hybrid": "#187f6d"}


def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def write_report(phase):
    """Regenerate the five final PNGs and README without changing result data."""
    results, figures = phase / "results", phase / "figures"
    figures.mkdir(exist_ok=True)
    plot_parameters(phase)
    metrics = json.loads((results / "test_metrics.json").read_text())
    model = json.loads((results / "model.json").read_text())
    curves = pd.read_csv(results / "test_learning_curves.csv")
    participants = pd.read_csv(results / "participant_prediction.csv")
    trials = pd.read_csv(results / "prediction_by_trial.csv")
    temperature = model["temperature"]
    constant_temperature = temperature["early"] == temperature["late"]
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150}
    )

    columns = [
        ("epl", "Mean capped EPL (transitions)"),
        ("success", "Goal-reaching rate"),
        ("reverse_rate", "Immediate reversal rate"),
        ("revisit_rate", "Within-trial revisit rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (column, label) in zip(axes.flat, columns):
        if column not in curves:
            ax.set_visible(False)
            continue
        for name in ("human", "hybrid"):
            rows = curves[curves.model == name].sort_values("trial")
            ax.plot(
                rows.trial, rows[column], "-o", label=name.title(), color=COLORS[name], markersize=4
            )
            if name == "hybrid" and column + "_mc_low" in rows:
                low, high = rows[column + "_mc_low"], rows[column + "_mc_high"]
                ax.fill_between(rows.trial, low, high, color=COLORS[name], alpha=0.17)
        ax.set(xlabel="Trial within maze", ylabel=label, xticks=range(1, 11))
        if column != "epl":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.15)
    axes[0, 0].legend()
    fig.suptitle("Human and hybrid behavior across repeated trials — mazes 21–25")
    save_figure(fig, figures, "learning_curves")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].bar(participants.participant, participants.accuracy, color=COLORS["hybrid"])
    axes[0].set(xlabel="Participant", xticks=range(1, 19), ylabel="Next-action accuracy")
    axes[1].plot(trials.trial, trials.accuracy, "-o", color=COLORS["hybrid"])
    axes[1].set(xlabel="Trial within maze", xticks=range(1, 11))
    for ax in axes:
        ax.axhline(
            metrics["accuracy"],
            color=COLORS["human"],
            linestyle="--",
            label=f"Pooled: {metrics['accuracy']:.2%}",
        )
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="lower right")
    fig.suptitle("Predicting the next human action from observed history")
    save_figure(fig, figures, "prediction_accuracy")

    data = load_dataset()
    human = human_paths(data, 20, 25)
    with np.load(results / "paths_hybrid.npz") as saved:
        simulated = saved["paths"]
    # Cases and first seed are fixed before looking at generated outcomes.
    fig, axes = plt.subplots(2, 3, figsize=(10, 8), layout="constrained")
    for j, (p, m, t) in enumerate([(0, 0, 0), (1, 2, 4), (2, 4, 9)]):
        for row, paths in enumerate([human, simulated]):
            ax = axes[row, j]
            ax.imshow(data.mazes[20 + m] < 0, cmap="Greys", vmin=0, vmax=1)
            path = paths[p, 0, m, t]
            path = path[path >= 0]
            ax.plot(path % 10, path // 10, "-o", color=COLORS["hybrid"], markersize=3)
            ax.scatter(GOAL % 10, GOAL // 10, marker="*", s=150, c="#c34c35", zorder=4)
            ax.scatter(path[0] % 10, path[0] // 10, marker="s", s=45, c="#3776ab", zorder=4)
            status = "goal" if path[-1] == GOAL else "incomplete"
            title = "Human" if row == 0 else "Hybrid / seed 1000"
            ax.set_title(
                f"{title}\nP{p+1}, maze {m+21}, trial {t+1}; {len(path)-1} steps, {status}"
            )
            ax.set_xticks([])
            ax.set_yticks([])
    save_figure(fig, figures, "fixed_case_paths")

    focus = [
        "sr_value",
        "geodesic_progress",
        "straight",
        "reverse",
        "log_trial_visits",
        "log_maze_visits",
        "successful_edge",
    ]
    weights = pd.Series(model["coefficients"], index=NAMES).loc[focus]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].barh(weights.index, weights.values, color=COLORS["hybrid"])
    axes[0].axvline(0, color="#555555", linewidth=0.7)
    axes[0].set_xlabel("Shared logit coefficient before temperature calibration")
    t = np.arange(10)
    temps = temperature["late"] + (temperature["early"] - temperature["late"]) * np.exp(
        -t / temperature["tau"]
    )
    axes[1].plot(t + 1, temps, "-o", color=COLORS["hybrid"])
    axes[1].set(
        xlabel="Trial within maze",
        ylabel="Softmax temperature",
        xticks=range(1, 11),
        title=(
            "Selected constant temperature"
            if constant_temperature
            else "Selected temperature schedule"
        ),
    )
    save_figure(fig, figures, "interpretable_parameters")

    write_readme(phase, metrics, model)


def write_readme(phase, metrics, model):
    """Write a concise guide from the saved checkpoint and evaluation metrics."""
    temperature = model["temperature"]
    if temperature["early"] == temperature["late"]:
        temperature_note = f"constant T={temperature['early']:.3g}"
    else:
        temperature_note = (
            f"early={temperature['early']:.3g}, late={temperature['late']:.3g}, "
            f"tau={temperature['tau']:.3g} trials"
        )
    text = f"""# Phase 06 — Full-map Hybrid

This phase fits a shared feature policy around participant-specific SR estimates. It supplies the paper's full-map performance benchmark. [Phase 07](../phase_07_cognitive_constraints/README.md) uses a separately refitted local Hybrid for the main constraint experiments.

## Model and protocol

The legal-action softmax combines 16 features: SR progress, complete-map shortest distances, Manhattan distance, heading, visits, successful-route counts, local geometry, and trial/step interactions. SR starts from an informative open-maze prior with a known goal. Complete-map features give Hybrid more information than the locally observing MB baseline; performance differences do not establish human strategy mixing.

| Block | Use |
|---|---|
| Mazes 1–15 | Fit each participant's alpha/gamma/beta, then shared feature weights |
| Mazes 16–20 | Calibrate temperature against human behavior, subject to an NLL safeguard |
| Mazes 21–25 | Evaluate the fixed policy in the same 18 participants |

The selected temperature is **{temperature_note}**. The calibration objective, candidate counts, seeds, and selection rule are in [model.json](results/model.json). Conditional prediction scores each action before updating from it. Autonomous simulation warms SR on human mazes 1–15, then follows its own actions through mazes 16–25. Recorded starts are task inputs; human evaluation paths are not replayed. SR persists across mazes; route/maze-visit histories reset per maze and within-trial memory resets per trial.

Each generated path stops at the goal or 45 moves. All 90,000 evaluation trials are retained: 18 participants × 100 seeds × 50 trials. **Evaluation mazes were inspected during earlier development**, so this is exploratory evaluation, not an untouched confirmatory test or a test on new participants. Fitted parameters are not validated clinical measurements.

## Saved results

| Outcome | Hybrid | Meaning |
|---|---:|---|
| Next-action accuracy | {metrics['accuracy']:.2%} | {metrics['actions']:,} observed actions |
| Action NLL | {metrics['nll']:.4f} | Nats/action; lower is better |
| Goal reaching | {metrics['success']:.2%} | Human: {metrics['human_success']:.2%} under the same cap |
| Whole-path exact match | {metrics['trajectory_exact_match']:.2%} | Same participant/maze/trial; every seed included |
| Mean capped EPL | {metrics['mean_epl']:.3f} | Human: {metrics['human_epl']:.3f} moves |

Here EPL is observed moves minus shortest distance, including timeouts; it is not the eventual length of failed journeys. Phase 07 instead assigns a 46-move timeout penalty. Accuracy intervals resample participants; learning-curve intervals reflect seed variability conditional on fixed participants and fits. The [heatmap comparison](heatmap_comparison/README.md) is a supplementary occupancy diagnostic.

## Reproduce

Run from the project root after installing `requirements.txt`:

```bash
# Check saved results; no refitting or simulation.
python phase_06_behavior/src/audit.py
# Redraw PNGs and this guide from saved outputs.
python -m phase_06_behavior.src.report
# Expensive: regenerate paths using the saved checkpoint.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/run.py --stage evaluate
# Expensive: refit, calibrate, and evaluate.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/run.py --stage all
```

Checkpoint reuse checks fitted-model source hashes. Changing these dependencies requires explicit refitting; stored provenance is not rewritten to hide changes.

## Code and retained files

| Module | Purpose |
|---|---|
| `src/features.py` | Pre-action SR, geometry, and history features |
| `src/policy.py` | Penalized likelihood fit and softmax probabilities |
| `src/simulation.py` | Training warmup, causal rollouts, and behavioral metrics |
| `src/run.py` | Fit → calibrate → evaluate; stage outputs in a temporary directory |
| `src/audit.py` | Recompute choice scores and check saved paths independently |
| `src/report.py`, `src/plot_parameters.py` | PNGs and this guide from saved results |
| `src/compare_heatmaps.py`, `src/plot_heatmaps.py` | Supplementary baseline occupancy comparison |

`results/` retains the checkpoint, SR estimates, aggregate/per-participant/per-trial metrics, learning curves, validation record, and one compressed path archive. The archive is needed for independent audits, heatmaps, and paper route examples. `figures/` contains only the five final PNGs.
"""
    (phase / "README.md").write_text(text)


if __name__ == "__main__":
    from pathlib import Path

    write_report(Path(__file__).resolve().parents[1])
