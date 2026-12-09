"""Explicitly selected successful rollouts at late maze/trial positions."""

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
from phase_04_5_inverse_temperature.src.trajectory_examples import (
    check_path,
    first_goal_prefix,
)
from phase_04_5_inverse_temperature.src.plot_late_successes import (
    make_late_success_figures,
)

PHASE = ROOT / "phase_04_5_inverse_temperature"
N_SEEDS = 500
MAX_STEPS = 45
# An ordered fallback is explicit for the P15/T9 slot. Selection stops at the
# first eligible maze with any success, not at the maze with the highest rate.
CANDIDATE_GROUPS = (
    ((1, 21, 8),),
    ((15, 23, 9), (15, 24, 9), (15, 25, 9)),
    ((10, 25, 10),),
    ((1, 22, 10),),
    ((15, 24, 8),),
    ((10, 25, 9),),
)


def select_case(candidates, results):
    """Use the first eligible case with a new-model success; preserve rejections."""
    rejected = []
    for case in candidates:
        result = results[case]
        if result["eligible"] and result["free_goal_count"] > 0:
            return case, rejected
        rejected.append(
            dict(
                case=case,
                eligible=result["eligible"],
                free_goal_count=result["free_goal_count"],
                reason=result.get("reason")
                or "No new-model goal among the searched seeds",
            )
        )
    raise RuntimeError(
        f"No successful example in the declared candidate group: {rejected}"
    )


def build_late_successes(data, fits, n_seeds=N_SEEDS):
    if n_seeds < 1:
        raise ValueError("At least one seed is required")
    candidates = list(
        dict.fromkeys(case for group in CANDIDATE_GROUPS for case in group)
    )
    full = fits[fits.fit_scope == "full"].set_index(
        "participant", verify_integrity=True
    )
    allowed = allowed_next(data.mazes)
    results, parameter_sets = {}, {}
    for case in candidates:
        p, m, t = case
        raw = data.trajectories[p - 1, m - 1, t - 1]
        design = int(np.flatnonzero(data.mazes[m - 1].ravel() == t)[0])
        eligible = bool(
            len(raw)
            and raw[0] == design
            and data.goal in raw
            and data.success[p - 1, m - 1, t - 1] == 1
        )
        results[case] = dict(
            eligible=eligible,
            original_goal_count=0,
            free_goal_count=0,
            original_steps=0,
            free_steps=0,
            selected_seed=None,
            reason=(
                None
                if eligible
                else "Human goal/task success or shared start requirement failed"
            ),
        )
    for participant in dict.fromkeys(case[0] for case in candidates):
        fit = full.loc[participant]
        original = tuple(map(float, data.params["SR"][participant - 1]))
        free = (float(fit.free_alpha), float(fit.free_gamma), float(fit.free_beta))
        parameter_sets[participant] = dict(original=(*original, 1.0), free=free)
        active = [
            case
            for case in candidates
            if case[0] == participant and results[case]["eligible"]
        ]
        for seed in range(n_seeds):
            sessions = {
                "original": simulate_sr(
                    data.mazes,
                    *original,
                    data.train_T,
                    seed,
                    max_steps=MAX_STEPS,
                    allowed=allowed,
                ),
                "free": simulate_sr_beta(
                    data.mazes,
                    *free,
                    data.train_T,
                    seed,
                    max_steps=MAX_STEPS,
                    allowed=allowed,
                ),
            }
            for case in active:
                _, maze, trial = case
                result = results[case]
                paths = {
                    model: session[maze - 1, trial - 1]
                    for model, session in sessions.items()
                }
                for model, path in paths.items():
                    result[f"{model}_goal_count"] += int(path[-1] == data.goal)
                    result[f"{model}_steps"] += len(path) - 1
                if result["selected_seed"] is None and paths["free"][-1] == data.goal:
                    result["selected_seed"] = seed
                    result["paths"] = {
                        model: path.copy() for model, path in paths.items()
                    }
    examples, selection = [], []
    for slot, group in enumerate(CANDIDATE_GROUPS, start=1):
        case, rejected = select_case(group, results)
        participant, maze, trial = case
        result = results[case]
        raw = data.trajectories[participant - 1, maze - 1, trial - 1]
        paths = {"human": first_goal_prefix(raw, data.goal), **result["paths"]}
        outcomes = {}
        for model, path in paths.items():
            check_path(
                path,
                data.mazes[maze - 1],
                int(raw[0]),
                data.goal,
                allowed[maze - 1],
                simulated=model != "human",
            )
            outcome = dict(
                steps=len(path) - 1, reached_goal=bool(path[-1] == data.goal)
            )
            if model == "human":
                outcome.update(
                    source_success=int(
                        data.success[participant - 1, maze - 1, trial - 1]
                    ),
                    recorded_steps=len(raw) - 1,
                )
            else:
                outcome.update(
                    goal_count=result[f"{model}_goal_count"],
                    seed_count=n_seeds,
                    goal_rate=result[f"{model}_goal_count"] / n_seeds,
                    seed_mean_steps=result[f"{model}_steps"] / n_seeds,
                )
            outcomes[model] = outcome
        examples.append(
            dict(
                participant=participant,
                maze=maze,
                trial=trial,
                display_seed=result["selected_seed"],
                paths={model: path.tolist() for model, path in paths.items()},
                outcomes=outcomes,
                parameters={
                    model: dict(zip(["alpha", "gamma", "beta"], theta))
                    for model, theta in parameter_sets[participant].items()
                },
            )
        )
        selection.append(
            dict(
                slot=slot,
                candidate_order=group,
                selected=case,
                first_successful_seed=result["selected_seed"],
                rejected=rejected,
            )
        )
    audit = [
        dict(
            case=case, **{key: value for key, value in result.items() if key != "paths"}
        )
        for case, result in results.items()
    ]
    return examples, selection, audit


def generate_late_successes(output, human_fits_path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    fits = pd.read_csv(human_fits_path, float_precision="round_trip")
    with threadpool_limits(limits=1):
        examples, selection, audit = build_late_successes(data, fits)
    files = make_late_success_figures(examples, data.mazes, output)
    sources = [
        "data/raw/Analyses/Humans/humans.mat",
        "data/raw/Standard Functions (add to path)/mazes.mat",
        "data/raw/Modelling/SR/human_params.mat",
        "data/raw/Modelling/SR/train_T.mat",
        "ccm/sr.py",
        "ccm/sr_beta.py",
        "ccm/data.py",
        *[
            f"phase_04_5_inverse_temperature/src/{name}.py"
            for name in [
                "trajectory_examples",
                "plot_trajectories",
                "late_success_examples",
                "plot_late_successes",
            ]
        ],
    ]
    report = dict(
        status="PASS",
        protocol="success_selected_late_autonomous_rollouts_v1",
        selection_requested_by_user=True,
        selection_rule="First eligible candidate in each ordered group; smallest seed at which free beta reaches the goal",
        original_model_outcome_constrained=False,
        seeds=list(range(N_SEEDS)),
        max_steps=MAX_STEPS,
        simulated_sessions=3 * 2 * N_SEEDS,
        scope="Success-selected in-sample illustrations; full-data fits, complete autonomous250-trial sessions",
        original_parameters="Published Phase04 human alpha/gamma, beta=1; not synthetic recovery fits",
        new_parameters="Saved full-data alpha/gamma/beta estimates",
        seed_pairing="Same session seed; state-dependent stopping may change later RNG alignment",
        interpretation="Selected examples are not representative performance estimates; goal rates include all500seeds",
        human_display="Recorded trajectory through first grid-goal visit; original task label retained",
        state_numbering="All saved path states are zero-based",
        all_displayed_transitions_legal=True,
        starts_match_human_and_design=True,
        selection=selection,
        candidate_audit=audit,
        examples=examples,
        human_fits_sha256=hashlib.sha256(
            Path(human_fits_path).read_bytes()
        ).hexdigest(),
        source_sha256={
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in sources
        },
        figure_sha256={
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in files
        },
    )
    (output / "late_success_examples.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def main():
    with tempfile.TemporaryDirectory(prefix="ccm_late_successes_") as temporary:
        stage = Path(temporary)
        report = generate_late_successes(stage, PHASE / "results/human_fits.csv")
        for path in stage.iterdir():
            destination = (
                PHASE / ("figures" if path.suffix == ".png" else "results") / path.name
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(path.read_bytes())
    for example in report["examples"]:
        print(
            f"P{example['participant']:02d}/M{example['maze']:02d}/T{example['trial']:02d} "
            f"seed={example['display_seed']} new_steps={example['outcomes']['free']['steps']} "
            f"new_goal_rate={example['outcomes']['free']['goal_rate']:.1%}"
        )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
