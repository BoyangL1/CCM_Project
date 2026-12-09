"""Paired 2x2x2 scenarios with fixed Pure SR and local-refit Hybrid policies."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from phase_07_cognitive_constraints.common import (
    PHASE,
    MODELS,
    MAIN_SEEDS,
    PILOT_SEEDS,
    prepare_context,
    simulate_constraints,
    audit_paths,
    cohort_table,
    summarize_cohorts,
    paired_effects,
    source_hashes,
    save_json,
    digest,
    path_digest,
)

# Fixed before this study's simulation; exploratory values, not clinical grades.
SCENARIOS = {
    "baseline": (0.0, -1, 0.0),
    "memory": (0.5, -1, 0.0),
    "horizon": (0.0, 4, 0.0),
    "lapse": (0.0, -1, 0.35),
    "memory_horizon": (0.5, 4, 0.0),
    "memory_lapse": (0.5, -1, 0.35),
    "horizon_lapse": (0.0, 4, 0.35),
    "combined": (0.5, 4, 0.35),
}
SINGLE_ALIASES = {
    "baseline": ("memory_decay", 0),
    "memory": ("memory_decay", 0.5),
    "horizon": ("limited_planning", 4),
    "lapse": ("lapses", 0.35),
}
DISPLAY = ("baseline", "memory", "horizon", "lapse", "combined")
SELECTION_RULE = (
    "No simulated outcomes used. Sort participants by alpha with stable participant-index ties; "
    "take zero-based ranks floor((N-1)*q), q=0.25,0.5,0.75. For each participant "
    "use four available evaluation strata: short/early, short/late, medium/late, long/late "
    "(early=trials1-5, late=trials6-10; no long/early tasks exist in this schedule); "
    "choose distance nearest that participant/stratum/practice median, ties by "
    "maze then trial. Use fixed seed1000 for all 12 tasks, conditions and both models. "
    "These are fixed task illustrations, not representative population trajectories."
)


def selected_cases(context):
    """Select fixed tasks by fitted alpha rank and distance, never by outcome."""
    order = np.argsort(context["parameters"][:, 0], kind="stable")
    participants = order[
        np.floor((len(order) - 1) * np.array([0.25, 0.5, 0.75])).astype(int)
    ]
    cases = []
    strata = (
        (0, "short", "early"),
        (0, "short", "late"),
        (1, "medium", "late"),
        (2, "long", "late"),
    )
    for complexity, label, practice in strata:
        for participant in participants:
            mask = context["complexity"][participant, 20:25] == complexity
            mask &= (np.arange(10) < 5) if practice == "early" else (np.arange(10) >= 5)
            cells = np.argwhere(mask)
            if not len(cells):
                raise ValueError("No task in a prespecified example stratum")
            lengths = context["optimal"][participant, cells[:, 0] + 20, cells[:, 1]]
            index = int(np.argmin(abs(lengths - np.median(lengths))))
            maze, trial = int(cells[index, 0] + 20), int(cells[index, 1])
            cases.append(
                dict(
                    participant=int(participant) + 1,
                    maze=maze + 1,
                    trial=trial + 1,
                    complexity=label,
                    practice=practice,
                    seed=MAIN_SEEDS[0],
                    optimal=int(lengths[index]),
                    start=int(context["starts"][participant, maze, trial]),
                    goal=33,
                    maze_grid=context["dataset"].mazes[maze].tolist(),
                    paths={},
                )
            )
    return cases


def extract_examples(cases, paths, condition):
    for case in cases:
        path = paths[case["participant"] - 1, 0, case["maze"] - 16, case["trial"] - 1]
        case["paths"][condition] = path[path >= 0].astype(int).tolist()


def refresh_examples(context, output):
    """Generate only fixed-seed illustrations, preserving all aggregate results."""
    from ccm.provenance import source_hash_matches

    if context["model"] not in MODELS:
        raise ValueError(context["model"])
    existing = PHASE / context["model"] / "results"
    results = output / "results"
    results.mkdir(parents=True)
    report = json.loads((existing / "exploration_validation.json").read_text())
    current_sources = source_hashes()
    recorded_sources = report["source_hashes"]
    if set(recorded_sources) != set(current_sources) or not all(
        source_hash_matches(ROOT / name, checksum, root=ROOT)
        for name, checksum in recorded_sources.items()
    ):
        raise AssertionError("Source inputs changed; rerun the full experiment")
    if report.get("policy_sha256") != context["policy_sha256"]:
        raise AssertionError(
            "Policy checkpoint changed; rerun the full experiment before refreshing examples"
        )
    cases = selected_cases(context)
    hashes = {}
    for name in DISPLAY:
        paths = simulate_constraints(context, MAIN_SEEDS[:1], *SCENARIOS[name])
        audit_paths(paths, context)
        hashes[name] = path_digest(paths)
        extract_examples(cases, paths, name)
    # Retained tasks reproduce their earlier exact routes; do not reselect outcomes.
    old_cases = json.loads((existing / "exploration_examples.json").read_text())[
        "cases"
    ]
    lookup = {(c["participant"], c["maze"], c["trial"], c["seed"]): c for c in cases}
    retained = 0
    for old in old_cases:
        key = tuple(old[k] for k in ("participant", "maze", "trial", "seed"))
        if key in lookup:
            if old["paths"] != lookup[key]["paths"]:
                raise AssertionError("Retained example changed")
            retained += 1
    save_json(
        results / "exploration_examples.json",
        dict(selection_rule=SELECTION_RULE, cases=cases),
    )
    protocol = json.loads((existing / "exploration_protocol.json").read_text())
    protocol["examples"] = SELECTION_RULE
    save_json(results / "exploration_protocol.json", protocol)
    shutil.copy2(
        existing / "exploration_summary.csv", results / "exploration_summary.csv"
    )
    report["example_generation"] = dict(
        tasks_per_model=len(cases),
        paths_per_model=len(cases) * len(DISPLAY),
        seed=MAIN_SEEDS[0],
        all_fixed_seed_paths_sha256=hashes,
        retained_tasks_exact=retained,
        source_code_sha256=digest(PHASE / "explore.py"),
        aggregate_results_recomputed=False,
    )
    return report


def run_model(context, output):
    if context["model"] not in MODELS:
        raise ValueError(context["model"])
    (output / "results").mkdir(parents=True)
    directory = output / "results"
    model = context["model"]
    hybrid = model == "hybrid"
    states = ("prior", "prior_bank", "warm_values", "warm_bank")
    before = {key: hashlib.sha256(context[key].tobytes()).hexdigest() for key in states}
    previous = json.loads((PHASE / model / "results/validation.json").read_text())
    if previous["checks"].get("policy_sha256") != context["policy_sha256"]:
        raise AssertionError(
            "Main and joint studies must use the same saved policy checkpoint"
        )
    archived = {
        (row["mechanism"], row["level"]): row["all_paths_sha256"]
        for row in previous["checks"]["path_hashes"]
    }
    local_reference = {}
    if hybrid:
        diagnostic = json.loads(
            (PHASE / "hybrid/results/map_information_validation.json").read_text()
        )
        local_reference = {
            row["condition"]: row["all_paths_sha256"]
            for row in diagnostic["checks"]
            if row["variant"] == "refit_no_layout"
        }
    pilot_rows, frames, checks = [], [], []
    cases = selected_cases(context)
    for name, (delta, horizon, epsilon) in SCENARIOS.items():
        paths = simulate_constraints(
            context, PILOT_SEEDS, delta, horizon, epsilon, last_maze=20
        )
        audit_paths(paths, context)
        pilot_rows.append(
            summarize_cohorts(
                cohort_table(paths, context, PILOT_SEEDS, name, 0, validation_only=True)
            )
        )
    pilot = pd.concat(pilot_rows, ignore_index=True)
    print(f"Pilot {model}, fixed settings (no retuning):", flush=True)
    print(
        pilot[["mechanism", "success", "penalized_excess"]].to_string(index=False),
        flush=True,
    )
    for name, (delta, horizon, epsilon) in SCENARIOS.items():
        paths = simulate_constraints(context, MAIN_SEEDS, delta, horizon, epsilon)
        count = audit_paths(paths, context)
        checksum = path_digest(paths)
        if hybrid and checksum != local_reference[name]:
            raise AssertionError(f"Local refit diagnostic trajectories changed: {name}")
        if name in SINGLE_ALIASES:
            if checksum != archived[SINGLE_ALIASES[name]]:
                raise AssertionError(
                    f"{model}/{name}: existing single-constraint paths changed"
                )
        # Explicit repeat check on the same first stream, after intervening simulations.
        repeat = simulate_constraints(context, MAIN_SEEDS[:1], delta, horizon, epsilon)
        np.testing.assert_array_equal(paths[:, :1], repeat)
        checks.append(
            dict(
                condition=name,
                trajectories=count,
                all_paths_sha256=checksum,
                repeat_seed_exact=True,
                previous_single_paths_exact=name in SINGLE_ALIASES,
            )
        )
        frames.append(cohort_table(paths, context, MAIN_SEEDS, name, 0))
        if name in DISPLAY:
            extract_examples(cases, paths, name)
        print(
            f"Main {model} {name:16s}: success={(paths[:, :, 5:] == 33).any(-1).mean():.4%}",
            flush=True,
        )
    frame = pd.concat(frames, ignore_index=True)
    # Keep seed-level overall rows for paired uncertainty, not individual trajectories.
    frame[frame.group == "overall"].to_csv(
        directory / "exploration_cohorts.csv", index=False
    )
    summarize_cohorts(frame).to_csv(directory / "exploration_summary.csv", index=False)
    effects = []
    for reference in ("baseline", "lapse"):
        contrast = paired_effects(frame[frame.group == "overall"], reference).drop(
            columns="success_only_excess"
        )
        if reference == "lapse":
            contrast = contrast[contrast.mechanism == "combined"]
        contrast.insert(0, "reference", reference)
        effects.append(contrast)
    pd.concat(effects, ignore_index=True).to_csv(
        directory / "exploration_contrasts.csv", index=False
    )
    save_json(
        directory / "exploration_examples.json",
        dict(selection_rule=SELECTION_RULE, cases=cases),
    )
    for key, checksum in before.items():
        if hashlib.sha256(context[key].tobytes()).hexdigest() != checksum:
            raise AssertionError(f"Shared {key} modified")
    save_json(
        directory / "exploration_protocol.json",
        dict(
            status="EXPLORATORY; no TBI data fitted or used to select values",
            model=model,
            scenarios={
                name: dict(delta=d, k=k, epsilon=e)
                for name, (d, k, e) in SCENARIOS.items()
            },
            frozen=(
                "Phase6 participant alpha/gamma/beta; saved local-refit Hybrid coefficients and temperature"
                if hybrid
                else "Phase6 participant alpha/gamma/beta; SR softmax uses beta directly without Hybrid coefficients or temperature"
            ),
            policy_source=context["policy_source"],
            policy_sha256=context["policy_sha256"],
            local_only=context["local_only"],
            training_mazes=[1, 15],
            pilot_mazes=[16, 20],
            evaluation_mazes=[21, 25],
            evaluation_status="Reused exploratory evaluation, same 18 people; not a new clinical holdout",
            pilot_seeds=PILOT_SEEDS,
            main_seeds=MAIN_SEEDS,
            cap=45,
            level_selection="Preselected from existing single sweeps; no outcome-based retuning in this joint study",
            joint_decay="After each generated trial decay both infinite SR value and all positive finite-horizon "
            "layers toward their own pre-human-learning priors; h=0 goal reward stays fixed",
            initialization="Same informative open-maze goal-directed prior as Phase6; not blank memory",
            limited_horizon="k transitions beyond candidate next cell; -1 is original infinity anchor",
            lapses="Final policy mixture with uniform legal actions; epsilon is not error probability",
            information=(
                "SR, current legal moves, known goal coordinates, heading and causal visit/route memories; no full-layout policy features"
                if hybrid
                else "Learned SR values and current legal moves only; informative open-maze prior and known goal retained; full geometry used only for evaluation"
            ),
            hybrid_bypass=(
                "Known-goal Manhattan progress, heading, visits and learned route edges remain intact under delta/k; full-layout features removed"
                if hybrid
                else "Not used: Pure SR has no Hybrid policy features"
            ),
            state=(
                "SR/bank carry across trials/mazes, reset per participant/seed/condition; online learning retained. "
                + (
                    "Hybrid history and route edges reset per maze, visits and previous action per trial."
                    if hybrid
                    else "No heading, visit or route-memory policy branch."
                )
            ),
            pairing="Same seed+p*100003 and one draw per actual move; trial streams can shift after differing lengths",
            uncertainty="95% t Monte Carlo intervals across 100 seed cohorts pooling fixed 18 people; "
            "paired contrasts by seed; no human-population or parameter-fitting uncertainty",
            failure="All timeouts retained; success includes arrival on move45; penalized_excess "
            "=L-d* on success or45-d*+1 on timeout; assigned loss, not eventual path length",
            examples=SELECTION_RULE,
            identification="Joint mechanism/parameter recovery not performed; earlier single-family recovery "
            "does not establish identification of simultaneous constraints",
        ),
    )
    return dict(
        status="PASS",
        model=model,
        checks=checks,
        shared_states_unchanged=True,
        local_refit_diagnostic_all_paths_exact=bool(local_reference),
        policy_source=context["policy_source"],
        policy_sha256=context["policy_sha256"],
        local_only=context["local_only"],
        evaluation_trials_per_condition=90000,
        generated_trials_per_condition=180000,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["both", *MODELS], default="both")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--figures-only", action="store_true")
    stage.add_argument(
        "--examples-only",
        action="store_true",
        help="Regenerate fixed-seed route examples and figures; keep all aggregate tables",
    )
    args = parser.parse_args()
    from phase_07_cognitive_constraints.plot_exploration import plot_model

    models = MODELS if args.model == "both" else (args.model,)
    if args.figures_only:
        for model in models:
            stage = PHASE / model
            report = json.loads(
                (stage / "results/exploration_validation.json").read_text()
            )
            report["figures"] = plot_model(stage, model)
            report["rendering_code_hash"] = digest(PHASE / "plot_exploration.py")
            report["rendering_shared_code_hash"] = digest(PHASE / "plot.py")
            save_json(stage / "results/exploration_validation.json", report)
        return
    started, inputs = time.perf_counter(), source_hashes()
    with (
        threadpool_limits(limits=1),
        tempfile.TemporaryDirectory(prefix="ccm_joint_") as temporary,
    ):
        stage = Path(temporary)
        os.environ["MPLCONFIGDIR"] = str(stage / "matplotlib")
        for model in models:
            context = prepare_context(model=model)
            output = stage / model
            report = (refresh_examples if args.examples_only else run_model)(
                context, output
            )
            report["figures"] = plot_model(output, model)
            report["source_hashes"] = inputs
            if not args.examples_only:
                report["code_hashes"] = {p.name: digest(p) for p in PHASE.glob("*.py")}
            report["rendering_code_hash"] = digest(PHASE / "plot_exploration.py")
            report["rendering_shared_code_hash"] = digest(PHASE / "plot.py")
            save_json(output / "results/exploration_validation.json", report)
            if digest(ROOT / context["policy_source"]) != context["policy_sha256"]:
                raise AssertionError(
                    "Selected policy checkpoint changed during experiment"
                )
        if source_hashes() != inputs:
            raise AssertionError("Earlier phases changed")
        for model in models:
            for relative in ("results", "figures"):
                target = PHASE / model / relative
                target.mkdir(parents=True, exist_ok=True)
                for artifact in (stage / model / relative).glob("exploration_*"):
                    shutil.copy2(artifact, target / artifact.name)
                if relative == "figures":
                    current = {
                        p.name for p in (stage / model / relative).glob("exploration_*")
                    }
                    for old in target.glob("exploration_*"):
                        if old.is_file() and old.name not in current:
                            old.unlink()
    print(
        f"Completed joint constraints in {time.perf_counter()-started:.1f}s", flush=True
    )


if __name__ == "__main__":
    main()
