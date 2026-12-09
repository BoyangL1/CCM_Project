"""Original-maze illustrations of human paths and autonomous SR rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ccm-matplotlib")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ccm.data import allowed_next, load_dataset
from ccm.sr import simulate_sr
from ccm.sr_beta import simulate_sr_beta
from phase_04_5_inverse_temperature.src.plot_trajectories import make_trajectory_figures

PHASE = ROOT / "phase_04_5_inverse_temperature"
CASES = ((1, 1), (15, 11), (10, 25))
TRIALS = (1, 10)
DISPLAY_SEED = 0
N_SEEDS = 100
MAX_STEPS = 45


def first_goal_prefix(path, goal):
    hits = np.flatnonzero(path == goal)
    return path[: hits[0] + 1] if len(hits) else path.copy()


def check_path(path, maze, start, goal, allowed, *, simulated):
    if not len(path) or path[0] != start:
        raise AssertionError("Displayed paths must share the recorded start")
    if any(state < 0 or state >= 100 or maze.ravel()[state] < 0 for state in path):
        raise AssertionError("Path leaves the traversable maze")
    for state, nxt in zip(path[:-1], path[1:]):
        if nxt not in allowed[state]:
            raise AssertionError("Non-cardinal or blocked transition")
    if goal in path[:-1]:
        raise AssertionError("Displayed path continues beyond its first goal visit")
    if simulated and (
        len(path) > MAX_STEPS + 1 or (path[-1] != goal and len(path) != MAX_STEPS + 1)
    ):
        raise AssertionError("Simulated path violates stopping or step-cap rules")


def build_examples(data, fits, n_seeds=N_SEEDS):
    """Sample complete sessions; select fixed cases only after simulation."""
    if n_seeds < 1:
        raise ValueError("At least one seed is required")
    allowed = allowed_next(data.mazes)
    full = fits[fits.fit_scope == "full"].set_index(
        "participant", verify_integrity=True
    )
    examples, rows = [], []
    original_matches = 0
    for participant, maze_id in CASES:
        estimate = full.loc[participant]
        parameters = {
            "original": (*map(float, data.params["SR"][participant - 1]), 1.0),
            "free": (
                float(estimate.free_alpha),
                float(estimate.free_gamma),
                float(estimate.free_beta),
            ),
        }
        samples, rates, means = {}, {}, {}
        for model, theta in parameters.items():
            counts = {trial: [] for trial in TRIALS}
            steps = {trial: [] for trial in TRIALS}
            for seed in range(n_seeds):
                # Every run begins at maze1/trial1 with its own learned history.
                paths = simulate_sr_beta(
                    data.mazes,
                    *theta,
                    data.train_T,
                    seed,
                    max_steps=MAX_STEPS,
                    allowed=allowed,
                )
                for trial in TRIALS:
                    path = paths[maze_id - 1, trial - 1]
                    counts[trial].append(bool(path[-1] == data.goal))
                    steps[trial].append(len(path) - 1)
                if seed == DISPLAY_SEED:
                    samples[model] = {
                        trial: paths[maze_id - 1, trial - 1].copy() for trial in TRIALS
                    }
                    if model == "original":
                        reference = simulate_sr(
                            data.mazes,
                            *theta[:2],
                            data.train_T,
                            seed,
                            max_steps=MAX_STEPS,
                            allowed=allowed,
                        )
                        assert all(
                            np.array_equal(paths[ix], reference[ix])
                            for ix in np.ndindex(paths.shape)
                        )
                        original_matches += paths.size
            rates[model] = {trial: float(np.mean(counts[trial])) for trial in TRIALS}
            means[model] = {trial: float(np.mean(steps[trial])) for trial in TRIALS}

        for trial in TRIALS:
            raw = data.trajectories[participant - 1, maze_id - 1, trial - 1]
            human = first_goal_prefix(raw, data.goal)
            design = int(np.flatnonzero(data.mazes[maze_id - 1].ravel() == trial)[0])
            assert int(raw[0]) == design, "Selected human and design starts differ"
            paths = {
                "human": human,
                **{model: samples[model][trial] for model in parameters},
            }
            outcomes = {}
            for model, path in paths.items():
                check_path(
                    path,
                    data.mazes[maze_id - 1],
                    int(raw[0]),
                    data.goal,
                    allowed[maze_id - 1],
                    simulated=model != "human",
                )
                outcome = dict(
                    steps=len(path) - 1, reached_goal=bool(path[-1] == data.goal)
                )
                row = dict(
                    participant=participant,
                    maze=maze_id,
                    trial=trial,
                    model=model,
                    displayed_steps=outcome["steps"],
                    displayed_reached_goal=outcome["reached_goal"],
                    actual_start_state=int(raw[0]) + 1,
                    goal_state=data.goal + 1,
                )
                if model == "human":
                    outcome["source_success"] = int(
                        data.success[participant - 1, maze_id - 1, trial - 1]
                    )
                    row.update(
                        source_success=outcome["source_success"],
                        recorded_steps=len(raw) - 1,
                    )
                else:
                    outcome["goal_rate"] = rates[model][trial]
                    row.update(
                        alpha=parameters[model][0],
                        gamma=parameters[model][1],
                        beta=parameters[model][2],
                        display_seed=DISPLAY_SEED,
                        seed_count=n_seeds,
                        seed_goal_rate=rates[model][trial],
                        seed_mean_steps=means[model][trial],
                    )
                rows.append(row)
                outcomes[model] = outcome
            examples.append(
                dict(
                    participant=participant,
                    maze=maze_id,
                    trial=trial,
                    paths={name: path.tolist() for name, path in paths.items()},
                    outcomes=outcomes,
                    parameters={
                        name: dict(zip(["alpha", "gamma", "beta"], theta))
                        for name, theta in parameters.items()
                    },
                )
            )
    return examples, pd.DataFrame(rows), original_matches


def generate_trajectory_examples(output, human_fits_path, data=None):
    """Write two figures, one 18-row summary and one compact path/provenance file."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = load_dataset() if data is None else data
    fits = pd.read_csv(human_fits_path, float_precision="round_trip")
    with threadpool_limits(limits=1):
        examples, table, original_matches = build_examples(data, fits)
    files = make_trajectory_figures(examples, data.mazes, output)
    table.to_csv(output / "trajectory_comparison.csv", index=False)
    pd.testing.assert_frame_equal(
        table,
        pd.read_csv(output / "trajectory_comparison.csv", float_precision="round_trip"),
        check_dtype=False,
    )
    source_paths = [
        "data/raw/Analyses/Humans/humans.mat",
        "data/raw/Standard Functions (add to path)/mazes.mat",
        "data/raw/Modelling/SR/human_params.mat",
        "data/raw/Modelling/SR/train_T.mat",
        "ccm/sr.py",
        "ccm/sr_beta.py",
        "ccm/data.py",
        "phase_04_5_inverse_temperature/src/trajectory_examples.py",
        "phase_04_5_inverse_temperature/src/plot_trajectories.py",
    ]
    metadata = dict(
        status="PASS",
        protocol="autonomous_full_session_illustrations_v1",
        cases=CASES,
        trials=TRIALS,
        display_seed=DISPLAY_SEED,
        summary_seeds=list(range(N_SEEDS)),
        max_steps=MAX_STEPS,
        simulated_sessions=len(CASES) * 2 * N_SEEDS,
        selection="Fixed IDs and seed, chosen before inspecting sampled paths; no outcome-based selection",
        original_parameters="Published human alpha/gamma in Phase04, from original human_params.mat; beta=1",
        new_parameters="Full-data individual alpha/gamma/beta estimates in human_fits.csv",
        scope="In-sample autonomous simulation, not held-out trajectory prediction or observed-history replay",
        memory="Each session starts from its pretrained prior; learning follows simulated actions across all250trials",
        seed_pairing="Same seed identifiers; different path lengths change later random-number consumption",
        human_display="Full path through first grid-goal visit, or complete recorded failure; no45-step human truncation",
        state_numbering="paths: zero-based; CSV state labels: original MATLAB one-based",
        human_source_success_distinct_from_grid_goal=True,
        all_displayed_transitions_legal=True,
        shared_actual_and_design_starts=True,
        original_generator_trajectories_exactly_matched=int(original_matches),
        human_fits_sha256=hashlib.sha256(
            Path(human_fits_path).read_bytes()
        ).hexdigest(),
        source_sha256={
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in source_paths
        },
        output_sha256={
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in [*files, "trajectory_comparison.csv"]
        },
        examples=examples,
    )
    (output / "trajectory_examples.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    return metadata


def main():
    with tempfile.TemporaryDirectory(prefix="ccm_trajectories_") as temporary:
        stage = Path(temporary)
        result = generate_trajectory_examples(stage, PHASE / "results/human_fits.csv")
        for path in stage.iterdir():
            destination = (
                PHASE / ("figures" if path.suffix == ".png" else "results") / path.name
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(path.read_bytes())
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "status",
                    "cases",
                    "display_seed",
                    "simulated_sessions",
                    "original_generator_trajectories_exactly_matched",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
