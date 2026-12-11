"""Run the fixed eight-condition memory experiment, or redraw saved results.

Default: calibration-only pilot, then 100 paired seed cohorts and checks. This
runner writes only its own output directory and never refits the local Hybrid.
"""

import argparse
import json
import os
from pathlib import Path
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
    MAIN_SEEDS,
    PILOT_SEEDS,
    METRICS,
    prepare_context,
    audit_paths,
    cohort_table,
    source_hashes,
    digest,
    path_digest,
    save_json,
)
from phase_08_mechanism_checks.memory_components.experiment import (
    STRENGTH,
    conditions,
    simulate_condition,
    summarize_participants,
    cohort_metrics,
    analyze,
)


def upstream_hashes():
    """Protect the reused implementation, checkpoints and anchor evidence."""
    hashes = source_hashes()
    names = [
        "phase_07_cognitive_constraints/common.py",
        "phase_07_cognitive_constraints/local_features.py",
        "phase_07_cognitive_constraints/hybrid/results/map_information_model.json",
        "phase_07_cognitive_constraints/all_memory_forgetting/results/validation.json",
        "phase_07_cognitive_constraints/all_memory_forgetting/results/summary.csv",
    ]
    hashes.update({name: digest(ROOT / name) for name in names})
    return hashes


def protocol(context):
    return dict(
        scientific_status="EXPLORATORY",
        design="2 x 2 x 2 at fixed strength .5",
        conditions=conditions(),
        primary_outcome="success within 45 moves",
        selection="Strength .5 inherited from the previous paper; fixed before this pilot, no retuning.",
        policy_source=context["policy_source"],
        policy_sha256=context["policy_sha256"],
        parameters="All participant alpha/gamma/beta, shared coefficients and temperature fixed; no refit.",
        training_mazes=[1, 15],
        calibration_mazes=[16, 20],
        evaluation_mazes=[21, 25],
        evaluation_status="Same 18 participants and previously inspected evaluation mazes; not a new confirmatory or clinical holdout.",
        sr_rule="M <- (1-delta_SR)*M + delta_SR*I; non-goal values of the goal column shrink, terminal goal value stays 1.",
        route_rule="E <- (1-delta_E)*(E + edges_from_successful_trial); all traversed successful-trial edges count, including loops.",
        visits_rule="H <- (1-delta_H)*(H + trial_visits); includes successful and timeout trials.",
        timing="After each generated trial, after ordinary learning and count accumulation; failed trials still decay existing successful edges.",
        resets="SR persists across trials and mazes. H/E reset per maze. Heading/within-trial visits reset per trial. All state private per participant/seed/condition.",
        rollout="Replay only human mazes1-15, then own actions on16-25. Only the very first generated trial must match across all cells.",
        information="Frozen local Hybrid: current legal moves, position, known goal, Manhattan progress, informative SR prior and causal memories; no full-layout policy features.",
        retained="Within-trial visits, heading, position/goal, online learning, fitted feature coefficients; epsilon=0 and unrestricted prediction horizon.",
        pilot_seeds=list(PILOT_SEEDS),
        main_seeds=list(MAIN_SEEDS),
        cap=45,
        pairing="Same participant and seed across cells; path length differences can shift subsequent random draws.",
        loss="p(SR state, no history forgetting) minus p(SR state, selected history forgetting). Other history remains intact in each single-store contrast.",
        sr_interaction="Success loss under SR forgetting minus success loss under intact SR; positive means greater reliance under SR forgetting, on the probability scale.",
        history_interaction="Joint success loss minus route-only loss minus visits-only loss, within each SR state.",
        uncertainty="Pointwise 95% Student-t Monte Carlo intervals across 100 paired seed cohorts; fixed 18 people, parameters and mazes. Not participant-bootstrap intervals or multiplicity-adjusted confirmatory tests.",
        saved_participants="Additive person/seed counts and sums retained for future participant-level analysis; that bootstrap is not part of this experiment.",
        metrics=dict(
            penalized_excess="L-d* on success; 46-d* on timeout",
            capped_excess="min(observed moves,45)-d*",
            revisits="enter an already visited trial cell / all moves",
            reversals="immediate A-B-A / all moves",
        ),
        interpretation=[
            "Equal .5 retention loss is not equal effective impairment across stores.",
            "Positive maze-visit coefficient favors familiar cells; it is not an anti-revisit penalty.",
            "Changing a store also changes actions and later learned memories; contrasts include this feedback.",
            "Interactions concern this fixed policy and dose; no adaptive switching, TBI mechanism, or general identifiability is established.",
        ],
    )


def verify_aggregation(participants, paths, context, seeds, condition):
    """Check new person-level storage against the unchanged Phase 07 metrics."""
    old = cohort_table(paths, context, seeds, condition["condition_id"], 0.0)
    old = old.loc[old.group.eq("overall")]
    for split in participants.split.unique():
        fresh = cohort_metrics(participants, split).sort_values("seed")
        previous = old.loc[old.split.eq(split)].sort_values("seed")
        for field in [
            "trials",
            "successes",
            "timeouts",
            "moves",
            "revisit_moves",
            "reverse_moves",
            *METRICS,
        ]:
            np.testing.assert_allclose(
                fresh[field], previous[field], atol=1e-12, rtol=0
            )


def simulate_set(context, seeds, last_maze, check_archives=False):
    """Run cells sequentially and discard full paths after summary/checks."""
    rows, checks, first_trial = [], [], None
    arrays = {
        name: value.copy()
        for name, value in context.items()
        if isinstance(value, np.ndarray)
    }
    archived = json.loads(
        (
            ROOT
            / "phase_07_cognitive_constraints/all_memory_forgetting/results/validation.json"
        ).read_text()
    )
    anchors = {
        "sr_intact__none": ("sr_forgetting", 0.0),
        "sr_impaired__none": ("sr_forgetting", STRENGTH),
        "sr_impaired__both": ("all_memory", STRENGTH),
    }
    for condition in conditions():
        paths = simulate_condition(context, condition, seeds, last_maze)
        count = audit_paths(paths, context)
        checksum = path_digest(paths)
        if first_trial is None:
            first_trial = paths[:, :, 0, 0].copy()
        else:
            np.testing.assert_array_equal(paths[:, :, 0, 0], first_trial)
        if check_archives:
            repeated = simulate_condition(context, condition, seeds[:1], last_maze)
            np.testing.assert_array_equal(paths[:, :1], repeated)
        anchor = condition["condition_id"] in anchors and check_archives
        if anchor:
            variant, delta = anchors[condition["condition_id"]]
            expected = next(
                row["all_paths_sha256"]
                for row in archived["checks"]
                if row["variant"] == variant and row["delta"] == delta
            )
            if checksum != expected:
                raise AssertionError(
                    "Phase 07 anchor paths changed: " + condition["condition_id"]
                )
        table = summarize_participants(paths, context, seeds, condition)
        verify_aggregation(table, paths, context, seeds, condition)
        rows.append(table)
        checks.append(
            dict(
                **condition,
                generated_trials=count,
                all_paths_sha256=checksum,
                exact_archived_anchor=anchor,
                repeat_seed_exact=check_archives,
            )
        )
        selected = table.loc[
            table.split.eq("evaluation" if last_maze == 25 else "validation")
        ]
        print(
            f"{condition['condition_id']:25s} success={selected.successes.sum()/selected.trials.sum():.4%}",
            flush=True,
        )
    for name, before in arrays.items():
        np.testing.assert_array_equal(context[name], before)
    return pd.concat(rows, ignore_index=True), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "pilot", "figures"), default="all")
    parser.add_argument(
        "--output",
        type=Path,
        default=FOLDER,
        help="Output folder; defaults to this experiment",
    )
    args = parser.parse_args()
    from phase_08_mechanism_checks.memory_components.plot import render

    if args.stage == "figures":
        figures = render(args.output)
        validation = args.output / "results/validation.json"
        if validation.exists():
            report = json.loads(validation.read_text())
            report["figures"] = figures
            # Preserve simulation provenance when only redrawing the figure.
            report["code_sha256"]["plot.py"] = digest(FOLDER / "plot.py")
            save_json(validation, report)
        return
    before = upstream_hashes()
    started = time.perf_counter()
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(
        prefix="ccm_memory_components_"
    ) as temporary:
        stage = Path(temporary)
        (stage / "results").mkdir()
        os.environ.setdefault("MPLCONFIGDIR", str(stage / "matplotlib"))
        context = prepare_context(max_horizon=1, model="hybrid")
        pilot, pilot_checks = simulate_set(context, PILOT_SEEDS, last_maze=20)
        analyze(pilot, split="validation")
        if args.stage == "pilot":
            print("Calibration pilot complete; fixed design unchanged.", flush=True)
            return
        participants, checks = simulate_set(
            context, MAIN_SEEDS, last_maze=25, check_archives=True
        )
        summary, contrasts = analyze(participants)
        participants.to_csv(stage / "results/participants.csv", index=False)
        summary.to_csv(stage / "results/summary.csv", index=False)
        contrasts.to_csv(stage / "results/contrasts.csv", index=False)
        save_json(stage / "results/protocol.json", protocol(context))
        figures = render(stage)
        if upstream_hashes() != before:
            raise AssertionError("Upstream inputs changed during experiment")
        report = dict(
            status="PASS",
            scientific_status="EXPLORATORY",
            checks=checks,
            pilot_checks=dict(
                status="PASS",
                seeds=list(PILOT_SEEDS),
                conditions=len(pilot_checks),
                generated_trials=sum(c["generated_trials"] for c in pilot_checks),
            ),
            generated_trials=8 * 180000,
            evaluation_trials=8 * 90000,
            archived_anchors_exact=3,
            first_generated_trial_identical=True,
            shared_states_unchanged=True,
            participant_aggregation_matches_phase7=True,
            all_failures_retained=True,
            figures=figures,
            input_sha256=before,
            code_sha256={p.name: digest(p) for p in FOLDER.glob("*.py")},
            elapsed_seconds=time.perf_counter() - started,
        )
        save_json(stage / "results/validation.json", report)
        args.output.mkdir(parents=True, exist_ok=True)
        for name in ("results", "figures"):
            destination = args.output / name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(stage / name, destination)
    print(
        f"Completed memory-components experiment in {time.perf_counter()-started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
