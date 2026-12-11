"""Run the fixed 3 x 3 forgetting/lapse recovery study, or redraw its PNG."""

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
from threadpoolctl import threadpool_limits

from phase_07_cognitive_constraints.common import (
    RECOVERY_SEEDS,
    prepare_context,
    audit_paths,
    path_digest,
    digest,
    save_json,
)
from phase_07_cognitive_constraints.recovery import EXACT_TOL, NEAR_NLL
from phase_08_mechanism_checks.forgetting_recovery.run import (
    first_people,
    upstream_hashes as previous_hashes,
)
from phase_08_mechanism_checks.forgetting_recovery.recovery import (
    score_paths as forgetting_score,
)
from phase_08_mechanism_checks.joint_constraints_recovery.recovery import (
    DELTAS,
    EPSILONS,
    GENERATING,
    simulate,
    score_paths,
    analyze,
)

PREVIOUS = ROOT / "phase_08_mechanism_checks/forgetting_recovery"


def upstream_hashes():
    hashes = previous_hashes()
    lapse_source = "phase_07_cognitive_constraints/lapses.py"
    hashes[lapse_source] = digest(ROOT / lapse_source)
    for name in (
        "run.py",
        "recovery.py",
        "results/validation.json",
    ):
        path = PREVIOUS / name
        hashes[str(path.relative_to(ROOT))] = digest(path)
    return hashes


def protocol(context):
    return dict(
        status="EXPLORATORY",
        model="Frozen local Hybrid",
        policy_source=context["policy_source"],
        policy_sha256=context["policy_sha256"],
        fixed_parameters="Known participant alpha/gamma/beta, shared policy coefficients and calibrated temperatures; no refit",
        generating_conditions=[
            dict(mechanism=f, delta=d, epsilon=e) for f, d, e in GENERATING
        ],
        delta_grid=DELTAS.tolist(),
        epsilon_grid=EPSILONS.tolist(),
        seeds=list(RECOVERY_SEEDS),
        design="9 generating conditions; 110 canonical candidates; baseline, all-memory-only, lapse-only and joint families",
        choice="P(a|history)=(1-epsilon)*P_Hybrid(a|history,delta)+epsilon/number_of_current_legal_actions",
        forgetting="After every trial M<-(1-delta)M+delta*I; after accumulating raw route/visit counts E<-(1-delta)E and H<-(1-delta)H",
        learning="Score before ordinary TD learning on each observed move, including lapse-generated moves; retain online learning and within-trial visits",
        states="Private SR/E/H per delta. SR persists across mazes; E/H reset each maze. Heading and within-trial counts reset each trial. Empty and failed trials still forget",
        score_sharing="Observed history fixes updates: epsilon does not directly alter replay state, so each delta state scores every epsilon",
        information="Local legal moves, goal/position coordinates, informative initialization and causal histories; no full-layout policy features",
        train_mazes=[1, 15],
        strength_selection_mazes=[16, 20],
        mechanism_comparison_mazes=[21, 25],
        unit="One participant and seed: 50 calibration plus 50 evaluation trials; no pooling of individuals' likelihoods",
        candidate_families="Single models include zero; joint searches the full grid including single-model boundaries. Labels reflect actual nonzero rates, not the search family",
        selection="Choose parameters on calibration NLL only; compare those frozen candidates and baseline by evaluation NLL",
        ties="Retain calibration minimizers within tolerance and union all evaluation winning candidates over possible fixed resolutions; no evaluation strength tie-break",
        exact_tolerance_total_nll=EXACT_TOL,
        near_nll=NEAR_NLL,
        near_interpretation="Descriptive likelihood band, not a confidence region",
        mechanism_recovery="Unique canonical mechanism in the evaluation winner set matches the generator",
        parameter_recovery="Delta, epsilon and pair recovery use calibration estimates conditional on knowing the true family; absent fixed-zero parameters are not credited",
        complete_recovery="Evaluation winning-pair union contains exactly one pair, equal to the generating delta and epsilon",
        epsilon_one="Excluded from the fit grid: at epsilon=1 choices are uniform regardless of delta, making forgetting unidentifiable. Verified as a scorer boundary test",
        cap=45,
        failures="Retain all failed trials and their observed actions; stopping and raw memory updates use observed outcomes",
        pilot="First two fitted participants, first two recovery seeds, all fixed conditions; execution checks only, no tuning",
        uncertainty="Pointwise95% Student-t Monte Carlo intervals over20 seed-cohort mean rates, conditional on fixed18 people, parameters and mazes; no participant bootstrap",
        limitations=[
            "Conditional synthetic recovery with known model class, fixed fitted parameters and grid-aligned truths; no clinical validation.",
            "Only all-memory forgetting plus lapses is studied; SR-only mixtures and limited planning are not included.",
            "Same participants and previously inspected mazes; exploratory, not a new confirmatory holdout.",
            "Equal parameter values do not ensure matched navigation impairment.",
            "The joint model has two free parameters; held-out predictive comparison and null/single controls measure its false-positive behavior.",
        ],
    )


def run_conditions(context, seeds, check_archives=False):
    losses, counts, checks = [], [], []
    snapshots = {
        key: value.copy()
        for key, value in context.items()
        if isinstance(value, np.ndarray)
    }
    if check_archives:
        old_checks = json.loads((PREVIOUS / "results/validation.json").read_text())[
            "checks"
        ]
        older = json.loads(
            (
                ROOT
                / "phase_07_cognitive_constraints/hybrid/results/recovery_summary.json"
            ).read_text()
        )
    for family, delta, epsilon in GENERATING:
        started = time.perf_counter()
        paths = simulate(context, delta, epsilon, seeds)
        trials = audit_paths(paths, context)
        nll, actions, _ = score_paths(context, paths)
        moves = (paths[..., 1:] >= 0).sum(axis=(3, 4))
        expected = np.stack((moves[:, :, :5].sum(-1), moves[:, :, 5:].sum(-1)), axis=-1)
        np.testing.assert_array_equal(actions, expected)
        repeated = simulate(context, delta, epsilon, seeds[:1])
        np.testing.assert_array_equal(paths[:, :1], repeated)
        replay, _, _ = score_paths(context, repeated)
        np.testing.assert_array_equal(nll[:, :1], replay)
        old_path, old_score_error = False, None
        if check_archives and epsilon == 0:
            name = "baseline" if delta == 0 else "all_memory"
            saved = next(
                row
                for row in old_checks
                if row["mechanism"] == name and row["delta"] == delta
            )
            if path_digest(paths) != saved["path_sha256"]:
                raise AssertionError("Previously generated forgetting paths changed")
            old_path = True
            # Replay the previous scorer instead of storing a duplicate NLL archive.
            previous_nll, previous_counts, previous_grid = forgetting_score(
                context, paths
            )
            indices = [
                i for i, (mechanism, _) in enumerate(previous_grid["candidates"])
                if mechanism in ("baseline", "all_memory")
            ]
            reference = previous_nll[..., indices]
            fresh = nll[..., :: len(EPSILONS)]
            np.testing.assert_array_equal(fresh, reference)
            np.testing.assert_array_equal(actions, previous_counts)
            old_score_error = float(abs(fresh - reference).max())
        elif check_archives and delta == 0 and epsilon == 0.35:
            saved = next(
                row
                for row in older["generating_paths"]
                if row["condition_id"] == "lapses:0.35"
            )
            if path_digest(paths) != saved["path_sha256"]:
                raise AssertionError("Previously generated lapse paths changed")
            old_path = True
        checks.append(
            dict(
                mechanism=family,
                delta=delta,
                epsilon=epsilon,
                generated_trials=trials,
                path_sha256=path_digest(paths),
                repeat_seed_exact=True,
                repeat_replay_exact=True,
                action_counts_exact=True,
                archived_paths_exact=old_path,
                previous_forgetting_nll_max_error=old_score_error,
            )
        )
        losses.append(nll)
        counts.append(actions)
        print(
            f"{family:10s} delta={delta:g}, epsilon={epsilon:g}: {trials:,} trials in {time.perf_counter()-started:.1f}s",
            flush=True,
        )
    for name, value in snapshots.items():
        np.testing.assert_array_equal(context[name], value)
    return np.asarray(losses), np.asarray(counts), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "pilot", "figures"), default="all")
    parser.add_argument("--output", type=Path, default=FOLDER)
    args = parser.parse_args()
    if args.stage == "figures":
        from phase_08_mechanism_checks.joint_constraints_recovery.plot import render

        figures = render(args.output)
        path = args.output / "results/validation.json"
        if path.exists():
            report = json.loads(path.read_text())
            report["figures"] = figures
            report["code_sha256"]["plot.py"] = digest(FOLDER / "plot.py")
            save_json(path, report)
        return
    started = time.perf_counter()
    before = upstream_hashes()
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(
        prefix="ccm_joint_run_"
    ) as temporary:
        stage = Path(temporary)
        results = stage / "results"
        results.mkdir()
        os.environ.setdefault("MPLCONFIGDIR", str(stage / "matplotlib"))
        context = prepare_context(max_horizon=1, model="hybrid")
        pilot_losses, pilot_counts, pilot_checks = run_conditions(
            first_people(context, 2), RECOVERY_SEEDS[:2]
        )
        analyze(pilot_losses, pilot_counts, RECOVERY_SEEDS[:2])
        pilot = dict(
            status="PASS",
            people=2,
            seeds=list(RECOVERY_SEEDS[:2]),
            generated_trials=sum(row["generated_trials"] for row in pilot_checks),
            condition_count=len(pilot_checks),
            no_tuning=True,
        )
        if args.stage == "pilot":
            print("Pilot passed; protocol unchanged.", flush=True)
            return
        losses, counts, checks = run_conditions(
            context, RECOVERY_SEEDS, check_archives=True
        )
        sessions, summary = analyze(losses, counts, RECOVERY_SEEDS)
        sessions.to_csv(results / "sessions.csv", index=False)
        summary.to_csv(results / "summary.csv", index=False)
        save_json(results / "protocol.json", protocol(context))
        from phase_08_mechanism_checks.joint_constraints_recovery.plot import render

        figures = render(stage)
        if before != upstream_hashes():
            raise AssertionError("Upstream files changed during recovery")
        save_json(
            results / "validation.json",
            dict(
                status="PASS",
                pilot=pilot,
                checks=checks,
                generated_trials=sum(c["generated_trials"] for c in checks),
                individual_sessions=len(sessions),
                shared_states_unchanged=True,
                figures=figures,
                input_sha256=before,
                code_sha256={p.name: digest(p) for p in FOLDER.glob("*.py")},
                elapsed_seconds=time.perf_counter() - started,
            ),
        )
        args.output.mkdir(parents=True, exist_ok=True)
        for name in ("results", "figures"):
            destination = args.output / name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(stage / name, destination)
        print(
            summary[
                summary.metric.isin(
                    [
                        "mechanism_unique_correct",
                        "parameters_unique_exact",
                        "complete_recovery",
                    ]
                )
            ].to_string(index=False),
            flush=True,
        )
    print(f"Completed in {time.perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
