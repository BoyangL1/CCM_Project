"""Validate and export the original human data; run from any directory."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from ccm.data import ROOT, allowed_next, iter_trials, load_dataset


def main() -> None:
    ds = load_dataset()
    result = ROOT / "phase_01_data/results"
    figure = ROOT / "phase_01_data/figures"
    processed = ROOT / "data/processed"
    for folder in (result, figure, processed):
        folder.mkdir(parents=True, exist_ok=True)
    next_states = allowed_next(ds.mazes)
    rows, transition_errors, blocked_visits = [], 0, 0
    for trial in iter_trials(ds):
        a = trial.states
        indices = np.flatnonzero(a == ds.goal)
        for state, following in zip(a[:-1], a[1:]):
            transition_errors += int(
                following not in next_states[trial.maze - 1, state]
            )
        blocked_visits += int(np.sum(ds.mazes[trial.maze - 1].reshape(-1)[a] < 0))
        rows.append(
            dict(
                participant=trial.participant,
                maze=trial.maze,
                trial=trial.trial,
                success=trial.success,
                states=len(a),
                transitions=max(len(a) - 1, 0),
                start_state=int(a[0]) + 1 if len(a) else None,
                design_start_state=trial.design_start + 1,
                goal_state=ds.goal + 1,
                terminal_state=int(a[-1]) + 1 if len(a) else None,
                ever_reached_grid_goal=bool(len(indices)),
                first_goal_transition=int(indices[0]) if len(indices) else None,
                continued_after_first_goal=bool(
                    len(indices) and indices[0] < len(a) - 1
                ),
                start_matches_design=trial.start == trial.design_start,
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(processed / "human_trials.csv", index=False)
    with (processed / "human_trajectories.jsonl").open("w") as stream:
        for trial in iter_trials(ds):
            stream.write(
                json.dumps(
                    dict(
                        participant=trial.participant,
                        maze=trial.maze,
                        trial=trial.trial,
                        states_matlab=(trial.states + 1).tolist(),
                    )
                )
                + "\n"
            )
    np.savez_compressed(
        processed / "mazes.npz", mazes=ds.mazes, goal_state_zero_based=ds.goal
    )
    parameter_rows = []
    for model, parameters in ds.params.items():
        for p, values in enumerate(parameters):
            parameter_rows.append(
                dict(
                    model=model,
                    participant=p + 1,
                    alpha=values[0] if model != "MB" else np.nan,
                    gamma=values[-1],
                    original_log_likelihood=ds.stored_ll[model][p].sum(),
                )
            )
    pd.DataFrame(parameter_rows).to_csv(
        processed / "original_parameters.csv", index=False
    )
    mismatch = frame.loc[
        (~frame.start_matches_design)
        | (frame.success.astype(bool) != frame.ever_reached_grid_goal)
        | (frame.success.astype(bool) != (frame.terminal_state == 34))
    ]
    mismatch.to_csv(result / "data_discrepancies.csv", index=False)
    metrics = {
        "participants": ds.trajectories.shape[0],
        "mazes": ds.trajectories.shape[1],
        "trials_per_maze": ds.trajectories.shape[2],
        "total_trials": len(frame),
        "nonempty_trials": int((frame.states > 0).sum()),
        "successful_trials": int((frame.success == 1).sum()),
        "failed_trials": int((frame.success == 0).sum()),
        "success_rate": float(frame.success.mean()),
        "total_recorded_transitions": int(frame.transitions.sum()),
        "invalid_transitions": transition_errors,
        "blocked_state_visits": blocked_visits,
        "actual_design_start_disagreements": int((~frame.start_matches_design).sum()),
        "success_without_grid_goal": int(
            ((frame.success == 1) & ~frame.ever_reached_grid_goal).sum()
        ),
        "failure_with_grid_goal": int(
            ((frame.success == 0) & frame.ever_reached_grid_goal).sum()
        ),
        "success_terminal_state_disagreements": int(
            (frame.success.astype(bool) != (frame.terminal_state == 34)).sum()
        ),
        "continued_after_first_goal": int(frame.continued_after_first_goal.sum()),
        "sr_alpha_within_1e_minus5_of_upper_bound": int(
            np.sum(ds.params["SR"][:, 0] >= 1 - 1e-5)
        ),
        "goal_state_matlab": ds.goal + 1,
    }
    metrics.update(
        {
            f"{name.lower()}_stored_total_log_likelihood": float(ll.sum())
            for name, ll in ds.stored_ll.items()
        }
    )
    pd.DataFrame([metrics]).to_csv(result / "dataset_summary.csv", index=False)
    checks = {
        "observed_dimensions_match_expected": ds.trajectories.shape == (18, 25, 10),
        "all_trials_nonempty": bool((frame.states > 0).all()),
        "labels_are_binary": bool(np.isin(ds.success, [0, 1]).all()),
        "states_in_range": all(
            np.all((a >= 0) & (a < 100)) for a in ds.trajectories.flat
        ),
        "all_transitions_legal": transition_errors == 0,
        "all_visited_states_traversable": blocked_visits == 0,
        "goal_traversable_every_maze": bool((ds.mazes[:, 3, 3] >= 0).all()),
        "one_design_start_per_trial": all(
            np.sum(maze == t) == 1 for maze in ds.mazes for t in range(1, 11)
        ),
        "stored_likelihoods_finite": all(
            np.isfinite(v).all() for v in ds.stored_ll.values()
        ),
        "original_params_finite": all(np.isfinite(v).all() for v in ds.params.values()),
    }
    reference = load_dataset_from_standard()
    checks["shared_and_analysis_trajectories_identical"] = all(
        np.array_equal(a, b) for a, b in zip(ds.trajectories.flat, reference.flat)
    )
    status = "PASS" if all(checks.values()) else "FAIL"
    (result / "validation.json").write_text(
        json.dumps({"status": status, "checks": checks, "metrics": metrics}, indent=2)
        + "\n"
    )
    p, m, t = 14, 10, 0
    trajectory = ds.trajectories[p, m, t]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(
        ds.mazes[m] < 0,
        cmap=ListedColormap(["#f6f5f1", "#364152"]),
        vmin=0,
        vmax=1,
        origin="upper",
    )
    xy = np.column_stack((trajectory % 10, trajectory // 10))
    ax.plot(
        xy[:, 0],
        xy[:, 1],
        color="#26747c",
        linewidth=2,
        alpha=0.9,
        label="Recorded human trajectory",
    )
    ax.scatter(
        *xy[0],
        s=110,
        marker="o",
        color="#d27828",
        edgecolor="white",
        zorder=4,
        label="Actual start",
    )
    ax.scatter(
        ds.goal % 10,
        ds.goal // 10,
        s=240,
        marker="*",
        color="#3f8d51",
        edgecolor="white",
        zorder=5,
        label="Fixed goal",
    )
    ax.set_xticks(np.arange(10), labels=np.arange(1, 11))
    ax.set_yticks(np.arange(10), labels=np.arange(1, 11))
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.set(
        xlabel="x (source coordinate)",
        ylabel="y (source coordinate)",
        title=f"Participant {p+1} · maze {m+1} · trial {t+1}",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False, ncol=1)
    fig.tight_layout()
    fig.savefig(figure / "example_maze.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    # Keep the original figure and add a documented gallery of actual examples.
    from phase_01_data.src.examples import generate_examples

    generate_examples(ds)
    print(
        json.dumps(
            {
                "phase": 1,
                "status": status,
                "trials": len(frame),
                "success_rate": frame.success.mean(),
            }
        )
    )
    if status != "PASS":
        raise RuntimeError("Dataset validation failed; inspect validation.json")


def load_dataset_from_standard():
    from scipy.io import loadmat

    source = loadmat(ROOT / "data/raw/Standard Functions (add to path)/humans.mat")[
        "humans"
    ]
    normalized = np.empty(source.shape, dtype=object)
    for ix in np.ndindex(source.shape):
        normalized[ix] = source[ix].reshape(-1).astype(np.int64) - 1
    return normalized


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
