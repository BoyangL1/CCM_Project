"""Compute full recorded-path EPL; preserve and flag incomplete goal routes."""

from __future__ import annotations
import argparse
from collections import deque
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ccm.astar import path, distance
from ccm.data import ROOT, iter_trials, load_dataset


def literal_matlab_node_count(maze, start, goal=33):
    """Independent direct array translation of ASTARPATH.m for valid starts.

    Mirrors single-precision scores, min/find order and node count. Unlike the
    release, handle unreachable and start==goal explicitly to make checks safe.
    """
    height, width = maze.shape
    sy, sx = divmod(start, width)
    gy, gx = divmod(goal, width)
    if maze[sy, sx] < 0 or maze[gy, gx] < 0:
        return np.inf
    if start == goal:
        return 1
    g = np.zeros(maze.shape)
    f = np.full(maze.shape, np.inf, dtype=np.float32)
    yy, xx = np.indices(maze.shape)
    heuristic = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2).astype(np.float32)
    opened = np.zeros(maze.shape, bool)
    closed = maze < 0
    parent = np.full((height, width, 2), -1, dtype=int)
    f[sy, sx] = heuristic[sy, sx]
    opened[sy, sx] = True
    while True:
        best = np.min(f)
        if np.isinf(best):
            return np.inf
        cy, cx = np.unravel_index(
            np.flatnonzero(f.ravel(order="F") == best)[0], maze.shape, order="F"
        )
        if (cy, cx) == (gy, gx):
            break
        opened[cy, cx] = False
        f[cy, cx] = np.inf
        closed[cy, cx] = True
        for dy, dx in ((0, -1), (-1, 0), (1, 0), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if ny < 0 or ny >= height or nx < 0 or nx >= width or closed[ny, nx]:
                continue
            tentative = g[cy, cx] + 1
            if not opened[ny, nx]:
                opened[ny, nx] = True
            elif tentative >= g[ny, nx]:
                continue
            parent[ny, nx] = (cy, cx)
            g[ny, nx] = tentative
            f[ny, nx] = tentative + heuristic[ny, nx]
    length = 1
    while (cy, cx) != (sy, sx):
        cy, cx = parent[cy, cx]
        length += 1
    return length


def bfs_distances(maze, goal=33):
    height, width = maze.shape
    result = np.full(height * width, np.inf)
    result[goal] = 0
    queue = deque([goal])
    while queue:
        current = queue.popleft()
        y, x = divmod(current, width)
        for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < height and 0 <= nx < width) or maze[ny, nx] < 0:
                continue
            other = ny * width + nx
            if np.isinf(result[other]):
                result[other] = result[current] + 1
                queue.append(other)
    return result


def main():
    ds = load_dataset()
    result = ROOT / "phase_02_epl/results"
    figure = ROOT / "phase_02_epl/figures"
    for folder in (result, figure):
        folder.mkdir(parents=True, exist_ok=True)
    validations = []
    for m, maze in enumerate(ds.mazes):
        bfs = bfs_distances(maze)
        for start in np.flatnonzero(maze.ravel() >= 0):
            route = path(maze, int(start))
            edges = len(route) - 1 if route is not None else np.inf
            reference = literal_matlab_node_count(maze, int(start))
            validations.append(
                dict(
                    maze=m + 1,
                    start_state=int(start) + 1,
                    python_edges=edges,
                    bfs_edges=bfs[start],
                    matlab_translation_nodes=reference,
                    passed=bool(edges == bfs[start] and edges + 1 == reference),
                )
            )
    validation_frame = pd.DataFrame(validations)
    validation_frame.to_csv(result / "astar_validation.csv", index=False)
    assert validation_frame.passed.all(), "A* validation failed"
    rows = []
    for trial in iter_trials(ds):
        states = trial.states
        goal_indices = np.flatnonzero(states == ds.goal)
        optimal = (
            distance(ds.mazes[trial.maze - 1], trial.start, ds.goal)
            if trial.start is not None
            else np.nan
        )
        observed_length = len(states) - 1 if len(states) else np.nan
        first_goal = float(goal_indices[0]) if len(goal_indices) else np.nan
        rows.append(
            dict(
                participant=trial.participant,
                maze=trial.maze,
                trial=trial.trial,
                success=int(trial.success),
                human_path_length=observed_length,
                optimal_path_length=int(optimal),
                EPL=observed_length - optimal,
                human_node_count=len(states),
                optimal_node_count=int(optimal) + 1,
                start_state=trial.start + 1,
                design_start_state=trial.design_start + 1,
                goal_state=ds.goal + 1,
                ever_reached_grid_goal=bool(len(goal_indices)),
                route_censored=bool(not len(goal_indices)),
                task_failed=bool(trial.success == 0),
                first_goal_path_length=first_goal,
                first_goal_EPL=first_goal - optimal,
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(result / "human_epl.csv", index=False)
    complete = (frame.success == 1) & frame.ever_reached_grid_goal
    curves = []
    for label, subset in [
        ("all_observed", frame),
        ("successful_with_grid_goal", frame.loc[complete]),
    ]:
        participant_means = subset.groupby(["participant", "trial"]).EPL.mean()
        summary = participant_means.groupby("trial").agg(["mean", "std", "count"])
        summary["sem"] = summary["std"] / np.sqrt(summary["count"])
        summary["group"] = label
        curves.append(summary.reset_index())
    curve = pd.concat(curves, ignore_index=True)
    curve.to_csv(result / "human_epl_by_trial.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.arange(np.floor(frame.EPL.min()) - 0.5, np.ceil(frame.EPL.max()) + 1.5, 2)
    ax.hist(
        frame.loc[complete, "EPL"],
        bins=bins,
        color="#26747c",
        alpha=0.85,
        label="Successful, visited grid goal",
    )
    ax.hist(
        frame.loc[~complete, "EPL"],
        bins=bins,
        color="#d27828",
        alpha=0.75,
        label="Other recorded trials",
    )
    ax.set(
        xlabel="Excess path length (grid transitions)",
        ylabel="Trials",
        title="Human observed EPL; all 4,500 trials retained",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure / "epl_distribution.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, color, pretty in [
        ("all_observed", "#87939d", "All recorded trials"),
        ("successful_with_grid_goal", "#26747c", "Successful, visited grid goal"),
    ]:
        subset = curve[curve.group == label]
        x = subset.trial.to_numpy()
        y = subset["mean"].to_numpy()
        sem = subset["sem"].to_numpy()
        ax.plot(x, y, "o-", color=color, label=pretty)
        ax.fill_between(x, y - sem, y + sem, color=color, alpha=0.16)
    ax.set(
        xlabel="Trial within maze",
        ylabel="Mean EPL (grid transitions)",
        title="Human learning across repeated maze exposure",
        xticks=range(1, 11),
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure / "epl_by_trial.png", dpi=180)
    plt.close(fig)
    from phase_02_epl.src.trial_distributions import generate_trial_distributions

    generate_trial_distributions(frame)
    checks = {
        "astar_matches_literal_translation_and_bfs": bool(
            validation_frame.passed.all()
        ),
        "all_4500_trials_retained": len(frame) == 4500,
        "all_optimal_routes_finite": bool(np.isfinite(frame.optimal_path_length).all()),
        "epl_arithmetic_exact": bool(
            (frame.EPL == frame.human_path_length - frame.optimal_path_length).all()
        ),
        "completed_route_epl_nonnegative": bool(
            (frame.loc[frame.ever_reached_grid_goal, "EPL"] >= 0).all()
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    report = {
        "status": status,
        "checks": checks,
        "astar_start_goal_pairs": len(validations),
        "matlab_runtime_executed": False,
        "all_observed_mean_epl": float(frame.EPL.mean()),
        "successful_with_grid_goal_mean_epl": float(frame.loc[complete, "EPL"].mean()),
        "censored_routes": int(frame.route_censored.sum()),
        "negative_observed_epl": int((frame.EPL < 0).sum()),
        "note": "Unreached-goal EPL is incomplete-route arithmetic, not completed-navigation inefficiency.",
    }
    (result / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"phase": 2, **report}))
    if status != "PASS":
        raise RuntimeError("EPL validation failed")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
