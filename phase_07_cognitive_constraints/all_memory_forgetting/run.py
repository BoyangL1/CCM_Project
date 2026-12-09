"""Compare prior reversion, SR forgetting, and three-store Hybrid forgetting.

This study reuses the fixed local Hybrid, shared simulator, and paired metrics.
No policy is fitted and no previously saved experiment is overwritten.
"""

from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from phase_07_cognitive_constraints.common import (
    PHASE,
    MAIN_SEEDS,
    PILOT_SEEDS,
    METRICS,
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
from phase_07_cognitive_constraints.explore import (
    selected_cases,
    extract_examples,
    SELECTION_RULE,
)

VARIANTS = ("prior_reversion", "sr_forgetting", "all_memory")
LEVELS = (0.0, 0.01, 0.05, 0.2, 0.5, 1.0)
PROFILE_DELTA = 0.5


def simulate(context, variant, delta, seeds, last_maze=25):
    """Change only the chosen trial-end memory rule; retain normal learning."""
    if context["model"] != "hybrid" or not context["local_only"]:
        raise ValueError("This experiment requires the fixed no-layout Hybrid")
    if variant not in VARIANTS:
        raise ValueError(variant)
    other_decay = delta if variant == "all_memory" else 0.0
    return simulate_constraints(
        context,
        seeds,
        delta=delta,
        last_maze=last_maze,
        sr_forgetting=variant != "prior_reversion",
        history_decay=other_decay,
        route_decay=other_decay,
    )


def scope_effects(frame):
    """All-memory minus SR-only at the same delta, paired within each seed."""
    keys = ["level", "split", "group", "bin", "seed"]
    reference = frame[frame.mechanism == "sr_forgetting"]
    comparison = frame[frame.mechanism == "all_memory"].merge(
        reference[keys + list(METRICS)],
        on=keys,
        suffixes=("", "_reference"),
        validate="one_to_one",
    )
    if len(comparison) != len(reference):
        raise AssertionError("Unpaired memory-scope conditions")
    for metric in METRICS:
        comparison[metric] -= comparison[metric + "_reference"]
    comparison["mechanism"] = "all_minus_sr"
    return summarize_cohorts(comparison).drop(columns="success_only_excess")


def protocol(context):
    return dict(
        status="EXPLORATORY",
        model="hybrid",
        local_only=True,
        variants=list(VARIANTS),
        levels=list(LEVELS),
        profile_delta=PROFILE_DELTA,
        policy_source=context["policy_source"],
        policy_sha256=context["policy_sha256"],
        fitted_parameters="Phase6 participant alpha/gamma/beta and saved local Hybrid coefficients/temperature, all fixed",
        training_mazes=[1, 15],
        calibration_mazes=[16, 20],
        evaluation_mazes=[21, 25],
        evaluation_status="Previously used mazes and the same 18 participants; exploratory, not an independent clinical holdout",
        prior_reversion="M <- (1-delta)*M + delta*M0; M0 is the informative open-maze goal-directed prior before human replay",
        sr_forgetting="M <- (1-delta)*M + delta*I; goal column non-goal values decay toward zero, goal reward stays one",
        identity_target="I encodes present-state occupancy, not future paths or maze geometry; current state and fixed goal remain known",
        all_memory="Same SR identity-target forgetting; after adding the current trial, raw maze visit counts and successful-edge counts each multiply by (1-delta)",
        count_order="H <- (1-delta)*(H + trial_visits); E <- (1-delta)*(E + successful_trial_edges); failed trials add no edges but still decay E",
        feature_order="Decay raw counts before log1p; do not scale the logged feature",
        timing="After every generated trial, including success, timeout, and empty goal-start trials; first generated trial has no preceding decay",
        state="SR persists across trials/mazes; history and successful edges reset per maze; visits and heading reset per trial; private state per participant/seed/condition",
        constrained_scope="All-memory means three cross-trial stores only: SR, successful edges, and maze visits",
        retained="Within-trial visit counts, heading, position, goal coordinates, Manhattan progress, and fixed policy coefficients remain available",
        other_constraints="Infinite prediction horizon, epsilon=0; beta and temperature unchanged; online TD and memory accumulation remain active",
        goal_handling="Goal value stays one so forgetting does not erase the immediate reward that terminating trajectories never update",
        selection="Fixed prior Phase7 delta grid, no outcome-based retuning; profiles/routes use delta=.5 chosen before simulation",
        pilot_seeds=list(PILOT_SEEDS),
        main_seeds=list(MAIN_SEEDS),
        cap=45,
        goal=33,
        starts="Recorded initial cells; same tasks and streams as archived Hybrid experiments",
        pairing="Same participant/seed and one draw per executed move; unequal trial lengths can shift later streams",
        uncertainty="95% Student-t Monte Carlo intervals across 100 seed cohorts pooling the fixed 18 participants; contrasts paired by seed",
        confidence_scope="Conditional on fixed participants, mazes and fitted parameters; excludes population/fitting uncertainty",
        complexity_cutpoints=context["complexity_cutpoints"],
        success="Goal reached within 45 moves, including arrival on move45; all timeouts retained",
        penalized_excess="L-d* on success; 45-d*+1 on timeout; assigned capped loss, not eventual path length",
        revisit_rate="Moves to cells already visited in the trial / all moves",
        reverse_rate="Immediate A-B-A moves / all moves",
        examples=SELECTION_RULE.replace(
            "conditions and both models", "conditions in this Hybrid study"
        )
        + " Four columns: baseline, prior_reversion, sr_forgetting, all_memory; nonzero delta=.5.",
        comparisons="Same-delta scope contrast isolates adding both count decays to SR forgetting, not either count memory separately",
        caveats=[
            "Forgetting changes SR value amplitude and action preferences; it is an operational manipulation, not a validated memory deficit scale.",
            "Hybrid retains nondecaying cues and within-trial memory; more forgetting need not monotonically worsen navigation.",
            "The maze-visit coefficient is positive, so this feature favors familiar cells rather than being a generic revisit penalty.",
            "Equal delta does not ensure equal impairment across memory scopes; no severity-matched claim.",
            "Trial curves mix experience with changing starts and route lengths.",
            "No TBI data are fitted; recovery of the new forgetting rules and joint clinical mechanisms was not tested.",
        ],
    )


def pilot(context, directory):
    frames = []
    for variant in VARIANTS:
        for delta in LEVELS:
            paths = simulate(context, variant, delta, PILOT_SEEDS, last_maze=20)
            audit_paths(paths, context)
            frames.append(
                summarize_cohorts(
                    cohort_table(
                        paths,
                        context,
                        PILOT_SEEDS,
                        variant,
                        delta,
                        validation_only=True,
                    )
                )
            )
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(directory / "pilot.csv", index=False)
    print("Calibration-only pilot; fixed levels, no retuning:", flush=True)
    print(
        summary[["mechanism", "level", "success", "revisit_rate"]].to_string(
            index=False
        ),
        flush=True,
    )
    return summary


def main_experiment(context, stage):
    directory = stage / "results"
    archived_path = PHASE / "hybrid/results/validation.json"
    archived = json.loads(archived_path.read_text())
    if archived["checks"]["policy_sha256"] != context["policy_sha256"]:
        raise AssertionError("The comparison must use the archived Hybrid checkpoint")
    old_hashes = {
        float(r["level"]): r["all_paths_sha256"]
        for r in archived["checks"]["path_hashes"]
        if r["mechanism"] == "memory_decay"
    }
    old_summary = pd.read_csv(PHASE / "hybrid/results/summary.csv")
    arrays = (
        "prior",
        "prior_bank",
        "warm_values",
        "warm_bank",
        "parameters",
        "starts",
        "allowed",
        "distance",
        "coefficients",
        "temperature",
    )
    initial = {name: context[name].copy() for name in arrays}
    cases = selected_cases(context)
    frames, checks = [], []
    baseline = None
    for variant in VARIANTS:
        for delta in LEVELS:
            paths = simulate(context, variant, delta, MAIN_SEEDS)
            count = audit_paths(paths, context)
            checksum = path_digest(paths)
            if delta == 0:
                if baseline is None:
                    baseline = paths.copy()
                    extract_examples(cases, paths, "baseline")
                else:
                    np.testing.assert_array_equal(paths, baseline)
            if variant == "prior_reversion" and checksum != old_hashes[delta]:
                raise AssertionError(
                    f"Archived prior-reversion trajectories changed at delta={delta}"
                )
            repeated = simulate(context, variant, delta, MAIN_SEEDS[:1])
            np.testing.assert_array_equal(paths[:, :1], repeated)
            frame = cohort_table(paths, context, MAIN_SEEDS, variant, delta)
            frames.append(frame)
            if variant == "prior_reversion":
                fresh = summarize_cohorts(frame)
                previous = old_summary[
                    (old_summary.mechanism == "memory_decay")
                    & (old_summary.level == delta)
                ]
                joined = fresh.merge(
                    previous,
                    on=["split", "group", "bin"],
                    suffixes=("", "_old"),
                    validate="one_to_one",
                )
                if len(joined) != len(fresh):
                    raise AssertionError("Missing archived metric rows")
                for metric in METRICS:
                    for suffix in ("", "_low", "_high"):
                        np.testing.assert_allclose(
                            joined[metric + suffix],
                            joined[metric + suffix + "_old"],
                            atol=1e-12,
                            rtol=0.0,
                        )
            if delta == PROFILE_DELTA:
                extract_examples(cases, paths, variant)
            checks.append(
                dict(
                    variant=variant,
                    delta=delta,
                    generated_trials=count,
                    all_paths_sha256=checksum,
                    repeat_seed_exact=True,
                    archived_paths_exact=variant == "prior_reversion",
                    null_baseline_exact=delta == 0,
                )
            )
            print(
                f"Main {variant:16s} delta={delta:g}: success={(paths[:, :, 5:] == 33).any(-1).mean():.4%}",
                flush=True,
            )
    for name, values in initial.items():
        np.testing.assert_array_equal(context[name], values)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(directory / "cohorts.csv", index=False)
    summarize_cohorts(frame).to_csv(directory / "summary.csv", index=False)
    paired_effects(frame, "prior_reversion", 0.0).drop(
        columns="success_only_excess"
    ).to_csv(directory / "paired_effects.csv", index=False)
    scope_effects(frame).to_csv(directory / "scope_effects.csv", index=False)
    save_json(
        directory / "examples.json",
        dict(
            selection_rule=protocol(context)["examples"],
            delta=PROFILE_DELTA,
            cases=cases,
        ),
    )
    return dict(
        status="PASS",
        checks=checks,
        shared_states_unchanged=True,
        all_three_null_paths_exact=True,
        all_six_prior_reversion_paths_exact=True,
        prior_reversion_metrics_and_intervals_exact=True,
        baseline_trials_compared=int(np.prod(baseline.shape[:-1])),
        distinct_conditions=1 + len(VARIANTS) * (len(LEVELS) - 1),
        generated_trials_per_condition=180000,
        evaluation_trials_per_condition=90000,
        tasks=len(cases),
        route_examples=len(cases) * 4,
        archived_validation_sha256=digest(archived_path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "pilot", "figures"), default="all")
    args = parser.parse_args()
    from phase_07_cognitive_constraints.all_memory_forgetting.plot import render

    if args.stage == "figures":
        report = json.loads((FOLDER / "results/validation.json").read_text())
        report["figures"] = render(FOLDER)
        report["rendering_code_sha256"] = digest(FOLDER / "plot.py")
        save_json(FOLDER / "results/validation.json", report)
        return
    started, inputs = time.perf_counter(), source_hashes()
    with (
        threadpool_limits(limits=1),
        tempfile.TemporaryDirectory(prefix="ccm_forgetting_run_") as temporary,
    ):
        stage = Path(temporary)
        (stage / "results").mkdir()
        os.environ["MPLCONFIGDIR"] = str(stage / "matplotlib")
        context = prepare_context(model="hybrid")
        pilot(context, stage / "results")
        if args.stage == "pilot":
            return
        report = main_experiment(context, stage)
        save_json(stage / "results/protocol.json", protocol(context))
        report["figures"] = render(stage)
        if source_hashes() != inputs:
            raise AssertionError("Earlier-phase inputs changed")
        if digest(ROOT / context["policy_source"]) != context["policy_sha256"]:
            raise AssertionError("Fixed checkpoint changed")
        report.update(
            scientific_status="EXPLORATORY",
            source_hashes=inputs,
            policy_source=context["policy_source"],
            policy_sha256=context["policy_sha256"],
            code_hashes={
                str(p.relative_to(PHASE)): digest(p)
                for p in [
                    PHASE / "common.py",
                    PHASE / "local_features.py",
                    PHASE / "memory_decay.py",
                    PHASE / "limited_planning.py",
                    PHASE / "lapses.py",
                    PHASE / "explore.py",
                    PHASE / "plot.py",
                    PHASE / "plot_exploration.py",
                    FOLDER / "run.py",
                    FOLDER / "plot.py",
                ]
            },
            elapsed_seconds=time.perf_counter() - started,
        )
        save_json(stage / "results/validation.json", report)
        # Only this independent experiment's final output directories are published.
        for name in ("results", "figures"):
            target = FOLDER / name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(stage / name, target)
    print(
        f"Completed all-memory experiment in {time.perf_counter()-started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
